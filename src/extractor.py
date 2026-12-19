"""
extractor.py — Document extraction adapter for the Invoice Guard Agent.

PDF table and text ingestion is delegated to table-rag (see src/tables.py). DOCX,
XLSX and CSV tables are converted into the same table shape; plain text and
scanned-PDF OCR remain local fallbacks.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

from src.logger import get_logger
from src.tables import (
    TABLE_EXTENSIONS,
    extract_tables,
    ingest_pdf,
    render_table,
    table_rag_available,
    text_from_ingest,
)

log = get_logger(__name__)


def extract_text(file_obs: dict, max_chars: int = 2000, ascii_only: bool = True) -> str:
    """Plain text of a document for classification and field extraction.

    ``ascii_only`` keeps the historical behaviour for the LLM prompt. Field extraction
    passes False so currency symbols and German umlauts survive.
    """
    if "path" not in file_obs:
        return ""

    path = Path(file_obs["path"])
    ext = str(file_obs.get("extension") or path.suffix).lower()

    try:
        if ext == ".pdf":
            text = _extract_pdf(path, max_chars)
        elif ext == ".docx":
            text = _extract_docx(path, max_chars)
        elif ext == ".xlsx":
            text = _extract_xlsx(path, max_chars)
        elif ext == ".csv":
            text = _extract_csv(path, max_chars)
        elif ext in (".txt", ".md"):
            text = path.read_text(encoding="utf-8", errors="replace")[:max_chars]
        else:
            text = ""
        return _clean_text(text, ascii_only=ascii_only)[:max_chars]
    except Exception:
        return ""


def extract_full_text(file_obs: dict, max_chars: int = 40000) -> str:
    """Everything printed in a document, for text-based field extraction.

    For PDFs this is the raw PDF text layer (with its line breaks) followed by table-rag's
    text (page text plus tables). The raw layer is also a safety net: table-rag drops a
    table that has a single row, such as a lone "Net pay | 2,573.10" box, and removes its
    text from the page text.
    """
    text = extract_text(file_obs, max_chars=max_chars, ascii_only=False)
    path = Path(file_obs.get("path", ""))
    if path.suffix.lower() == ".pdf" and path.exists():
        try:
            raw = _extract_pdf_legacy(path, max_chars)
        except Exception:
            raw = ""
        if raw:
            raw = "\n".join(re.sub(r"[ \t]+", " ", line).strip() for line in raw.splitlines() if line.strip())
            text = f"{raw}\n{text}"  # line breaks first: values are matched within their own line
    return text[: max_chars * 2]


def extract_document(file_obs: dict, max_chars: int = 20000) -> dict:
    """Return text plus tables in a stable extraction envelope.

    Tables come from table-rag for PDFs and from the local DOCX/XLSX/CSV readers for
    the other formats, all in the shared shape defined in ``src/tables.py``.
    """
    path_value = file_obs.get("path")
    path = Path(path_value) if path_value else None
    extension = str(file_obs.get("extension") or (path.suffix if path else "")).lower()

    envelope = {
        "path": str(path) if path else None,
        "file_type": extension.lstrip("."),
        "text": "",
        "tables": [],
        "table_engine": None,
        "status": "unsupported",
        "error": None,
    }

    if path is None:
        envelope.update(status="error", error="file observation has no path")
        return envelope

    supported = {".pdf", ".docx", ".xlsx", ".csv", ".txt", ".md"}
    if extension not in supported:
        envelope["error"] = f"unsupported file type: {extension or '(none)'}"
        return envelope

    envelope["text"] = extract_text(file_obs, max_chars=max_chars, ascii_only=False)
    try:
        envelope["tables"] = extract_tables(path)
    except Exception as exc:  # extract_tables already guards; this is belt and braces
        envelope["error"] = f"table extraction failed: {exc}"

    if extension == ".pdf":
        envelope["table_engine"] = "table-rag" if table_rag_available() else None
        if not table_rag_available():
            envelope["error"] = "table-rag is not installed; PDF tables were not extracted"
    elif extension in TABLE_EXTENSIONS:
        envelope["table_engine"] = extension.lstrip(".")

    if envelope["text"] or envelope["tables"]:
        envelope["status"] = "partial" if envelope["error"] else "ok"
    else:
        envelope["status"] = "error" if envelope["error"] else "empty"
    return envelope


def _extract_pdf(path: Path, max_chars: int) -> str:
    """Primary: table-rag (page text plus tables). Fallback: PyMuPDF text, then OCR."""
    text = text_from_ingest(ingest_pdf(path))
    if text.strip():
        return text[:max_chars]
    return _extract_pdf_legacy(path, max_chars)


def _extract_pdf_legacy(path: Path, max_chars: int) -> str:
    import fitz

    doc = fitz.open(path)
    chunks = []
    try:
        for page in doc:
            blocks = page.get_text("blocks")
            if blocks:
                blocks = sorted(blocks, key=lambda block: (block[1], block[0]))
                page_text = "\n".join(block[4] for block in blocks)
            else:
                page_text = _ocr_page(page)
            chunks.append(page_text)
            if sum(len(chunk) for chunk in chunks) >= max_chars:
                break
    finally:
        doc.close()
    return "\n".join(chunks)


def _ocr_page(page) -> str:
    try:
        import io

        import pytesseract
        from PIL import Image

        pix = page.get_pixmap()
        image = Image.open(io.BytesIO(pix.tobytes()))
        return pytesseract.image_to_string(image)
    except Exception as exc:
        _warn_ocr_once(exc)
        return ""


_OCR_WARNED = False


def _warn_ocr_once(exc: Exception) -> None:
    """OCR failing used to look like an empty page; say so once instead of scoring 0 % in silence."""
    global _OCR_WARNED
    if not _OCR_WARNED:
        _OCR_WARNED = True
        log.warning("OCR failed (%s: %s). Pages without a text layer will be read as empty; "
                    "install Tesseract and make sure it is on PATH.", type(exc).__name__, str(exc)[:100])


def _extract_docx(path: Path, max_chars: int) -> str:
    from docx import Document

    doc = Document(path)
    parts = [paragraph.text for paragraph in doc.paragraphs]
    # Paragraph text skips Word tables, where invoices keep their totals.
    parts += [render_table(table) for table in extract_tables(path)]
    return "\n".join(parts)[:max_chars]


def _extract_xlsx(path: Path, max_chars: int) -> str:
    import openpyxl

    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        worksheet = workbook.active
        rows = []
        for index, row in enumerate(worksheet.iter_rows(values_only=True)):
            if index > 20:
                break
            row_text = " | ".join(str(value) for value in row if value is not None)
            if row_text.strip():
                rows.append(row_text)
        return "\n".join(rows)[:max_chars]
    finally:
        workbook.close()


def _extract_csv(path: Path, max_chars: int) -> str:
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        rows = []
        for index, row in enumerate(csv.reader(handle)):
            if index > 20:
                break
            row_text = " | ".join(value for value in row if value)
            if row_text.strip():
                rows.append(row_text)
    return "\n".join(rows)[:max_chars]


def _clean_text(text: str, ascii_only: bool = True) -> str:
    text = re.sub(r"\s+", " ", text)
    if ascii_only:
        text = re.sub(r"[^\x00-\x7F]+", " ", text)
    return text.strip()


def detect_document_type(text: str) -> str:
    """Lightweight heuristic pre-classifier retained for backward compatibility."""
    lowered = text.lower()
    if "invoice" in lowered:
        return "invoice"
    if "contract" in lowered:
        return "contract"
    if "curriculum vitae" in lowered or "resume" in lowered:
        return "resume"
    if "report" in lowered:
        return "report"
    return "unknown"
