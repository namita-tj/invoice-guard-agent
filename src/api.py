"""HTTP API: upload a document, get its extracted fields, duplicate flag and guardrail findings.

Run with ``uvicorn src.api:app`` (needs the ``api`` extra). The model comes from the same environment
variables as the CLI (``IDP_LLM_PROVIDER``, ``IDP_LLM_MODEL``; default: local Ollama). Nothing is moved or
filed: uploads are kept under ``IDP_API_DIR`` (default: a temp folder) so later uploads can be checked
against them for duplicates.
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import logging
import os
import sys
import time
import uuid
import zipfile
from collections import defaultdict, deque
from io import BytesIO
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from extractors import engine
from src import api_logging, guardrails, llm
from src.classifier import classify_file
from src.cli.extraction import apply_memory, attach_document_fields, attach_duplicates, attach_invoice_fields
from src.duplicates import file_sha256
from src.idp_memory import Memory
from src.storage import get_storage, local_root

SUPPORTED_SUFFIXES = {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".docx", ".xlsx", ".csv", ".txt"}
MAX_BYTES = int(os.environ.get("IDP_MAX_UPLOAD_MB", "10")) * 1024 * 1024
logger = logging.getLogger("invoice_guard.api")
api_logging.configure()

# Leading bytes each binary type must start with; text types must decode as UTF-8 / latin-1 without NULs.
_MAGIC = {".pdf": (b"%PDF",), ".png": (b"\x89PNG\r\n\x1a\n",), ".jpg": (b"\xff\xd8\xff",),
          ".jpeg": (b"\xff\xd8\xff",), ".webp": (b"RIFF",), ".docx": (b"PK\x03\x04",), ".xlsx": (b"PK\x03\x04",)}
_TEXT_SUFFIXES = {".csv", ".txt"}
_OOXML_MARKER = {".docx": "word/", ".xlsx": "xl/"}


def _content_ok(suffix: str, data: bytes) -> bool:
    if suffix in _TEXT_SUFFIXES:
        return b"\x00" not in data[:4096]
    if not any(data.startswith(m) for m in _MAGIC[suffix]):
        return False
    if suffix == ".webp":
        return data[8:12] == b"WEBP"
    if suffix in _OOXML_MARKER:
        try:
            with zipfile.ZipFile(BytesIO(data)) as z:
                return any(n.startswith(_OOXML_MARKER[suffix]) for n in z.namelist())
        except zipfile.BadZipFile:
            return False
    return True


def _keys() -> list[str]:
    return [k.strip() for k in os.environ.get("IDP_API_KEYS", os.environ.get("IDP_API_KEY", "")).split(",") if k.strip()]


_hits: dict[str, deque[float]] = defaultdict(deque)


def require_key(request: Request) -> str:
    """API-key check plus per-key rate limit. Fails closed when no key is configured."""
    keys = _keys()
    if not keys:
        raise HTTPException(503, "server has no API key configured")
    supplied = request.headers.get("x-api-key", "")
    match = next((k for k in keys if hmac.compare_digest(k.encode(), supplied.encode())), None)
    if match is None:
        raise HTTPException(401, "missing or invalid API key")
    limit = int(os.environ.get("IDP_RATE_LIMIT_PER_MIN", "30"))
    now = time.monotonic()
    window = _hits[match]
    while window and now - window[0] > 60:
        window.popleft()
    if len(window) >= limit:
        raise HTTPException(429, "rate limit exceeded; try again in a minute")
    window.append(now)
    return match


class DuplicateMatch(BaseModel):
    name: str | None = None
    reason: str | None = None


class GuardrailResult(BaseModel):
    prompt_injection: list[str] = Field(default_factory=list)
    confidence_capped_at: float | None = None
    flagged: bool = False


class DocumentResult(BaseModel):
    id: str
    name: str
    category: str | None = None
    subcategory: str | None = None
    confidence: float | None = None
    model: str
    is_duplicate: bool = False
    duplicates: list[DuplicateMatch] = Field(default_factory=list)
    guardrails: GuardrailResult = Field(default_factory=GuardrailResult)
    fields: dict[str, Any] = Field(default_factory=dict)
    line_items: list[dict[str, Any]] = Field(default_factory=list)
    needs_review: bool = False
    review_reasons: list[str] = Field(default_factory=list)


# Interactive docs expose the schema; they stay off unless IDP_API_DOCS=1 (and then still need no key, so dev only).
_docs = os.environ.get("IDP_API_DOCS") == "1"
app = FastAPI(title="Invoice Guard Agent", version="1.0.0",
              description="Extract invoice fields and flag duplicates and prompt-injection attempts.",
              docs_url="/docs" if _docs else None, redoc_url=None, openapi_url="/openapi.json" if _docs else None)


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status)


@app.middleware("http")
async def _request_log(request: Request, call_next: Any) -> Any:
    """One structured line per request with a request id (also returned as X-Request-ID)."""
    rid = uuid.uuid4().hex
    api_logging.request_id_var.set(rid)
    api_logging.doc_id_var.set(None)
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["X-Request-ID"] = rid
        return response
    finally:
        logger.info("request", extra={"method": request.method, "path": request.url.path, "status": status,
                                      "duration_ms": round((time.perf_counter() - start) * 1000)})


@app.exception_handler(StarletteHTTPException)
async def _http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
    return _error(exc.status_code, {401: "unauthorized", 404: "not_found", 413: "too_large", 415: "unsupported_media",
                                    429: "rate_limited", 504: "timeout"}.get(exc.status_code, "error"), str(exc.detail))


@app.exception_handler(RequestValidationError)
async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
    # Only field locations: never echo the submitted input.
    where = ", ".join(".".join(str(p) for p in e["loc"]) for e in exc.errors())
    return _error(422, "invalid_request", f"invalid request: {where}")


@app.exception_handler(Exception)
async def _unexpected(request: Request, exc: Exception) -> JSONResponse:
    logger.error("unhandled %s on %s %s", type(exc).__name__, request.method, request.url.path)  # no traceback/text
    return _error(500, "internal_error", "internal error")
_results: dict[str, DocumentResult] = {}
_history: list[dict] = []


def _upload_dir() -> Path:
    """Working copy of each upload (the pipeline reads files from disk); the durable copy is in ``storage``."""
    return local_root()


def _plain(value: Any) -> Any:
    return json.loads(json.dumps(value, ensure_ascii=False, default=str))


def _run(path: Path, doc_id: str) -> DocumentResult:
    memory = Memory()
    engine.LEARNED_LABELS = memory.learned_labels()
    obs = {"name": path.name, "path": str(path), "extension": path.suffix.lower(), "size": path.stat().st_size}
    with contextlib.redirect_stdout(sys.stderr):
        result = classify_file(obs)
        attach_invoice_fields(obs, result)
        attach_document_fields(obs, result)
        attach_duplicates(obs, result, history=_history)
        apply_memory(result, memory)
    record = result.get("invoice_extraction") or result.get("document_extraction") or {}
    found = result.get("evidence", {}).get("guardrails") or {}
    duplicates = record.get("duplicates") or []
    _history.append({"name": path.name, "path": str(path), "sha256": result.get("file_sha256") or file_sha256(path),
                     **record})
    return DocumentResult(
        id=doc_id, name=path.name, category=result.get("category"), subcategory=result.get("subcategory"),
        confidence=result.get("confidence"), model=llm.current().label(), is_duplicate=bool(duplicates),
        duplicates=[DuplicateMatch(**{k: d.get(k) for k in ("name", "reason")}) for d in duplicates],
        guardrails=GuardrailResult(prompt_injection=found.get("prompt_injection", []),
                                   confidence_capped_at=found.get("confidence_capped_at"), flagged=bool(found)),
        fields=_plain(record.get("fields", {})), line_items=_plain(record.get("line_items", [])),
        needs_review=bool(record.get("needs_review")), review_reasons=record.get("review_reasons", []))


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/documents", response_model=DocumentResult, dependencies=[Depends(require_key)])
async def create_document(file: UploadFile) -> DocumentResult:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise HTTPException(415, f"unsupported file type {suffix or '(none)'}; use one of "
                                 + ", ".join(sorted(SUPPORTED_SUFFIXES)))
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"file larger than {MAX_BYTES // (1024 * 1024)} MB")
    if not _content_ok(suffix, data):
        raise HTTPException(415, f"file content does not look like a {suffix} file")
    doc_id = uuid.uuid4().hex
    api_logging.doc_id_var.set(doc_id)
    folder = _upload_dir() / doc_id
    folder.mkdir(parents=True)
    path = folder / guardrails.safe_filename(file.filename or "", suffix)
    path.write_bytes(data)
    store = get_storage()
    store.save_upload(doc_id, path.name, data)
    timeout = float(os.environ.get("IDP_REQUEST_TIMEOUT_S", "120"))
    try:
        result = await asyncio.wait_for(asyncio.to_thread(_run, path, doc_id), timeout)
    except TimeoutError:
        raise HTTPException(504, f"processing took longer than {timeout:g}s") from None
    _results[doc_id] = result
    logger.info("document processed")
    store.save_result(doc_id, result.model_dump_json())
    return result


@app.get("/documents/{doc_id}", response_model=DocumentResult, dependencies=[Depends(require_key)])
def get_document(doc_id: str) -> DocumentResult:
    if doc_id in _results:
        return _results[doc_id]
    stored = get_storage().load_result(doc_id) if doc_id.isalnum() else None
    if stored is not None:
        return DocumentResult.model_validate_json(stored)
    raise HTTPException(404, "no such document")
