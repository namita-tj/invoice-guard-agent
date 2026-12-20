"""HTTP API: upload a document, get its extracted fields, duplicate flag and guardrail findings.

Run with ``uvicorn src.api:app`` (needs the ``api`` extra). The model comes from the same environment
variables as the CLI (``IDP_LLM_PROVIDER``, ``IDP_LLM_MODEL``; default: local Ollama). Nothing is moved or
filed: uploads are kept under ``IDP_API_DIR`` (default: a temp folder) so later uploads can be checked
against them for duplicates.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, UploadFile
from pydantic import BaseModel, Field

from extractors import engine
from src import guardrails, llm
from src.classifier import classify_file
from src.cli.extraction import apply_memory, attach_document_fields, attach_duplicates, attach_invoice_fields
from src.duplicates import file_sha256
from src.idp_memory import Memory

SUPPORTED_SUFFIXES = {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".docx", ".xlsx", ".csv", ".txt"}
MAX_BYTES = 10 * 1024 * 1024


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


app = FastAPI(title="Invoice Guard Agent", version="1.0.0",
              description="Extract invoice fields and flag duplicates and prompt-injection attempts.")
_results: dict[str, DocumentResult] = {}
_history: list[dict] = []


def _upload_dir() -> Path:
    root = Path(os.environ.get("IDP_API_DIR") or Path(tempfile.gettempdir()) / "invoice-guard-api")
    root.mkdir(parents=True, exist_ok=True)
    return root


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


@app.post("/documents", response_model=DocumentResult)
async def create_document(file: UploadFile) -> DocumentResult:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise HTTPException(415, f"unsupported file type {suffix or '(none)'}; use one of "
                                 + ", ".join(sorted(SUPPORTED_SUFFIXES)))
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"file larger than {MAX_BYTES // (1024 * 1024)} MB")
    doc_id = uuid.uuid4().hex
    folder = _upload_dir() / doc_id
    folder.mkdir(parents=True)
    path = folder / guardrails.safe_filename(file.filename or "", suffix)
    path.write_bytes(data)
    result = _run(path, doc_id)
    _results[doc_id] = result
    (folder / "result.json").write_text(result.model_dump_json(), encoding="utf-8")
    return result


@app.get("/documents/{doc_id}", response_model=DocumentResult)
def get_document(doc_id: str) -> DocumentResult:
    if doc_id in _results:
        return _results[doc_id]
    stored = _upload_dir() / Path(doc_id).name / "result.json"
    if doc_id.isalnum() and stored.is_file():
        return DocumentResult.model_validate_json(stored.read_text(encoding="utf-8"))
    raise HTTPException(404, "no such document")
