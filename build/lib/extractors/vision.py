"""
vision.py — Read a scanned or photographed document with a vision-language model (VLM).

The table path needs a text layer and ruled tables. Photos, scans and borderless layouts
have neither, so the page image goes to a VLM that answers with the schema's fields and line
items as JSON. The answer is not trusted as it is:

1. **Grounding**: each value must also appear in the document's own text (the PDF text layer
   or OCR). A value the VLM invented is dropped, and the document is flagged for review.
   Without any text to check against (no OCR installed), values are kept but marked
   ``vlm-unverified`` with low confidence, so a person reviews them.
2. **The same checks** as every other path: quantity x price = amount, items = total,
   net + VAT = total, IBAN validity. A mismatch sends the document to review.

Routing (``route``): images, scanned PDFs without a text layer, and documents whose table
extraction found nothing while required fields are missing.
"""

from __future__ import annotations

import base64
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from extractors import engine
from src import llm
from src.logger import get_logger

log = get_logger(__name__)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
MIN_TEXT_CHARS = 40  # fewer printed characters than this means a scan or a photo
MAX_PAGES = 2
RENDER_DPI = 150

# Evidence labels for engine.CONFIDENCE: a grounded VLM reading is trusted like regex text,
# an unchecked one stays below the review threshold.
engine.CONFIDENCE.setdefault("vlm", 0.7)
engine.CONFIDENCE.setdefault("vlm-unverified", 0.5)


class VisionError(RuntimeError):
    """The page could not be rendered, or the model gave no usable answer."""


@dataclass
class VisionResult:
    doc_type: str | None
    fields: dict[str, Any]
    line_items: list[dict]
    sources: dict[str, dict]
    dropped: list[str] = field(default_factory=list)  # fields dropped as ungrounded
    grounded_against: str = "none"  # text-layer | ocr | none


# ── routing ────────────────────────────────────────────────────────────────────

def route(file_obs: dict, text: str, tables: list[dict], record: dict | None = None) -> str | None:
    """Why this document should go to the VLM, or None when the table/text path is enough."""
    path = Path(file_obs.get("path", ""))
    ext = str(file_obs.get("extension") or path.suffix).lower()
    if ext in IMAGE_EXTENSIONS:
        return "image input"
    if ext != ".pdf":
        return None
    if len((text or "").strip()) < MIN_TEXT_CHARS:
        return "scanned PDF (no text layer)"
    if record and not tables and record.get("review_reasons") and any(
            "missing required" in reason for reason in record["review_reasons"]):
        return "no tables found and required fields missing"
    return None


# ── rendering ──────────────────────────────────────────────────────────────────

def render_pages(path: str | Path, max_pages: int = MAX_PAGES, dpi: int = RENDER_DPI) -> list[bytes]:
    """PNG bytes of the first pages of a PDF, or of an image file (PyMuPDF opens both)."""
    import pymupdf

    try:
        doc = pymupdf.open(path)
    except Exception as exc:
        raise VisionError(f"cannot open {Path(path).name}: {exc}") from exc
    try:
        pages = []
        for page in list(doc)[:max_pages]:
            longest_pt = max(page.rect.width, page.rect.height, 1.0)
            page_dpi = int(min(dpi, max(72, round(1500 * 72 / longest_pt))))
            pages.append(page.get_pixmap(dpi=page_dpi).tobytes("png"))
        return pages
    finally:
        doc.close()


def ocr_text(png_pages: list[bytes]) -> str:
    """Text read by Tesseract from the rendered pages; '' when Tesseract is not installed."""
    try:
        import io

        import pytesseract
        from PIL import Image, ImageOps

        from src.extractor import _adaptive_threshold, _configure_tesseract

        _configure_tesseract(pytesseract)
        parts: list[str] = []
        for png in png_pages:
            gray = Image.open(io.BytesIO(png)).convert("L")
            contrast = ImageOps.autocontrast(gray, cutoff=1)
            parts.append(pytesseract.image_to_string(contrast, config="--psm 6", timeout=15))
            parts.append(pytesseract.image_to_string(_adaptive_threshold(contrast), config="--psm 4", timeout=15))
        return "\n".join(parts)
    except Exception as exc:
        log.warning("OCR failed (%s: %s); vision answers cannot be checked against the page",
                    type(exc).__name__, str(exc)[:100])
        return ""


# ── prompt and parsing ─────────────────────────────────────────────────────────

def build_prompt(schema: engine.DocSchema | None) -> str:
    types = ", ".join(engine.supported_types())
    if schema:
        fields = "\n".join(f'- "{name}" ({spec.type})' for name, spec in schema.fields.items())
        head = f"This is a {schema.title.lower()}. Read these fields:\n{fields}"
        lines = ('\n"line_items": [{"description": text, "quantity": number, "unit_price": number, "amount": number}]'
                 if schema.line_items else "")
        shape = f'{{"doc_type": "{schema.doc_type}", "fields": {{...}}{"," if lines else ""}{lines}}}'
    else:
        head = (f"First decide which kind of document this is, one of: {types}, or unknown. "
                "Then read its fields (for an invoice: vendor, invoice_id, date, due_date, net_amount, vat_rate, "
                "vat_amount, total_amount, currency, iban; for a receipt: merchant, date, total_amount, vat_amount, "
                "payment_method, currency).")
        shape = ('{"doc_type": "...", "fields": {...}, "line_items": [{"description": text, "quantity": number, '
                 '"unit_price": number, "amount": number}]}')
    return (f"{head}\n\nRules: copy values exactly as printed, never calculate or guess; use null for anything "
            "you cannot read. Write money as printed (e.g. 1.428,00 or 12.50). Answer with one JSON object and "
            f"nothing else, shaped like {shape}.")


def parse_reply(content: Any) -> dict:
    """The JSON object in a model reply (tolerates code fences and surrounding text)."""
    if isinstance(content, list):  # content blocks
        content = "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in content)
    text = str(content or "")
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise VisionError("the vision model did not answer with JSON")
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise VisionError(f"the vision model's JSON is invalid: {exc}") from exc
    if not isinstance(data, dict):
        raise VisionError("the vision model's JSON is not an object")
    return data


# ── grounding ──────────────────────────────────────────────────────────────────

def _alnum(text: Any) -> str:
    return re.sub(r"[^0-9a-zа-я]+", "", str(text or "").casefold())


def _numbers_in(text: str) -> set[float]:
    found: set[float] = set()
    # Non-space tokens first so adjacent columns ("2 60,000") are not glued into "260,000",
    # plus OCR thousands-separator tokens with stray spaces ("43 , 000").
    tokens = re.findall(r"\d[\d.,']*\d|\d", text) + re.findall(r"\d{1,3}(?:\s*[.,]\s*\d{3})+", text)
    for token in tokens:
        value = engine.parse_money(token)
        if value is not None:
            found.add(abs(value))
    return found


def is_grounded(kind: str, value: Any, text: str, numbers: set[float] | None = None) -> bool:
    """Whether a value read by the VLM is also printed in the document's own text."""
    if kind == "currency":
        return True  # a symbol or code; the arithmetic and the amounts carry the real risk
    if kind == "money":
        return isinstance(value, int | float) and any(abs(abs(value) - n) < 0.005 for n in (numbers or _numbers_in(text)))
    if kind == "percent":
        shown = round(float(value) * 100, 2) if isinstance(value, int | float) else None
        return shown is not None and any(abs(shown - n) < 0.005 for n in (numbers or _numbers_in(text)))
    needle, haystack = _alnum(value), _alnum(text)
    if not needle:
        return False
    if needle in haystack:
        return True
    # a reformatted date (05.01.2026 vs 2026-01-05): every digit group must be printed somewhere
    groups = [g.lstrip("0") for g in re.findall(r"\d+", str(value))]
    printed = {g.lstrip("0") for g in re.findall(r"\d+", text)}
    return len(groups) >= 2 and all(group in printed for group in groups)


# ── extraction ─────────────────────────────────────────────────────────────────

def _image_message(prompt: str, pages: list[bytes]):
    from langchain_core.messages import HumanMessage

    content: list[dict] = [{"type": "text", "text": prompt}]
    for png in pages:
        url = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": url}})
    return HumanMessage(content=content)


def read_document(path: str | Path, doc_type: str | None = None, *, grounding_text: str = "",
                  ocr_fallback: str = "", model=None, settings: llm.LLMSettings | None = None,
                  document: str | None = None) -> VisionResult:
    """Ask the VLM to read one document and ground its answer. ``model`` is injected in tests."""
    settings = settings or llm.current().for_vision()
    schema = engine.get_schema(doc_type) if doc_type else None
    pages = render_pages(path)
    if not pages:
        raise VisionError("the document has no pages")
    if model is None:
        model = llm.chat_model(settings, json_mode=False, timeout=300)
    started = time.perf_counter()
    try:
        reply = model.invoke([_image_message(build_prompt(schema), pages)])
    except Exception as exc:
        llm.record_call("vision", settings, None, started, document=document, ok=False, error=str(exc))
        raise VisionError(f"the vision model failed: {str(exc)[:120]}") from exc
    llm.record_call("vision", settings, reply, started, document=document)
    data = parse_reply(getattr(reply, "content", reply))

    found_type = str(data.get("doc_type") or doc_type or "").strip().lower().replace(" ", "_") or None
    schema = schema or (engine.get_schema(found_type) if found_type else None)
    if schema is None:
        return VisionResult(None, {}, [], {})
    return _ground(schema, data, grounding_text, pages, ocr_fallback=ocr_fallback)


def _ground(schema: engine.DocSchema, data: dict, grounding_text: str, pages: list[bytes],
            ocr_fallback: str = "") -> VisionResult:
    text, where = (grounding_text, "text-layer") if len(grounding_text.strip()) >= MIN_TEXT_CHARS else ("", "none")
    if not text:
        text = ocr_fallback if ocr_fallback.strip() else ocr_text(pages)
        # If OCR could not read even a single 2+ digit number, it is unreadable noise rather than
        # a usable reference text; keep values as vlm-unverified so a person reviews them.
        where = "ocr" if (text.strip() and re.search(r"\d{2,}", text)) else "none"
    numbers = _numbers_in(text) if text else set()
    verified = where != "none"
    method = "vlm" if verified else "vlm-unverified"

    fields: dict[str, Any] = {}
    sources: dict[str, dict] = {}
    dropped: list[str] = []
    raw_fields = data.get("fields") if isinstance(data.get("fields"), dict) else {}
    for name, spec in schema.fields.items():
        value = engine.parse_value(spec.type, raw_fields.get(name))
        if value is None:
            continue
        if verified and not is_grounded(spec.type, value, text, numbers):
            dropped.append(name)
            continue
        fields[name] = value
        sources[name] = {"method": method, "grounded_in": where}

    items: list[dict] = []
    raw_items = data.get("line_items") if isinstance(data.get("line_items"), list) else []
    if schema.line_items:
        for raw in raw_items:
            if not isinstance(raw, dict):
                continue
            item = {"description": str(raw.get("description") or "").strip() or None,
                    "quantity": engine.parse_money(raw.get("quantity")),
                    "unit_price": engine.parse_money(raw.get("unit_price")),
                    "amount": engine.parse_money(raw.get("amount")), "page": None, "row": "vlm"}
            amount = item["amount"]
            if amount is None or (verified and not is_grounded("money", amount, text, numbers)):
                if amount is not None:
                    dropped.append(f"line item {item['description'] or '?'}")
                continue
            items.append(item)
    return VisionResult(schema.doc_type, fields, items, sources, dropped, where)


def build_record(schema: engine.DocSchema, result: VisionResult) -> dict:
    """A review-ready extraction record from a grounded VLM reading, with the standard checks."""
    fields = {name: result.fields.get(name) for name in schema.fields}
    sources = dict(result.sources)
    for name in schema.derive:
        engine.DERIVATIONS[name](fields, result.line_items, sources)
    checks = engine.run_checks(schema, fields, result.line_items)
    status = engine._status(checks)
    rule_reasons = [reason for name in schema.validators for reason in engine.VALIDATORS[name](fields)]
    reasons = []
    if result.dropped:
        reasons.append("vision model values not found in the document text, dropped: " + ", ".join(result.dropped))
    if result.grounded_against == "none":
        reasons.append("vision model values could not be checked against the document text (no OCR available)")
    record = engine.finalize(schema, fields, result.line_items, checks, status, sources, [], rule_reasons)
    record["review_reasons"] = reasons + record["review_reasons"]
    record["needs_review"] = bool(record["review_reasons"])
    record["vision"] = {"grounded_against": result.grounded_against, "dropped": result.dropped}
    return record
