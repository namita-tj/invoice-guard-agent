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


def pdf_text_layer(path: Path | str, max_chars: int = 4000) -> str:
    """Embedded PDF text layer only (never OCR), used to detect scanned PDFs."""
    import pymupdf

    path = Path(path)
    if path.suffix.lower() != ".pdf" or not path.exists():
        return ""
    doc = pymupdf.open(path)
    chunks: list[str] = []
    try:
        for page in doc:
            text = page.get_text("text").strip()
            if text:
                chunks.append(text)
            if sum(len(c) for c in chunks) >= max_chars:
                break
    finally:
        doc.close()
    return "\n".join(chunks)[:max_chars]


def _extract_pdf(path: Path, max_chars: int) -> str:
    """Primary: table-rag (page text plus tables). Fallback: PyMuPDF text, then OCR."""
    text = text_from_ingest(ingest_pdf(path))
    if text.strip():
        return text[:max_chars]
    return _extract_pdf_legacy(path, max_chars)


def _extract_pdf_legacy(path: Path, max_chars: int) -> str:
    import pymupdf

    try:
        stat = path.stat()
        file_key: tuple | None = (str(path), stat.st_size, stat.st_mtime_ns)
    except OSError:
        file_key = None

    doc = pymupdf.open(path)
    chunks = []
    try:
        for page in doc:
            blocks = page.get_text("blocks")
            if blocks:
                blocks = sorted(blocks, key=lambda block: (block[1], block[0]))
                page_text = "\n".join(block[4] for block in blocks)
            else:
                page_key = (*file_key, page.number) if file_key is not None else None
                page_text = _ocr_page(page, cache_key=page_key)
            chunks.append(page_text)
            if sum(len(chunk) for chunk in chunks) >= max_chars:
                break
    finally:
        doc.close()
    return "\n".join(chunks)


_TESSERACT_WINDOWS = (r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                      r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe")
_OCR_CACHE: dict[tuple, str] = {}


def clear_ocr_cache() -> None:
    _OCR_CACHE.clear()


def _configure_tesseract(pytesseract) -> None:
    """Use tesseract from PATH, else the default Windows install location."""
    import os
    import shutil

    if shutil.which("tesseract") or os.environ.get("TESSERACT_CMD"):
        if os.environ.get("TESSERACT_CMD"):
            pytesseract.pytesseract.tesseract_cmd = os.environ["TESSERACT_CMD"]
        return
    for candidate in _TESSERACT_WINDOWS:
        if os.path.exists(candidate):
            pytesseract.pytesseract.tesseract_cmd = candidate
            return


def _adaptive_threshold(image, block: int = 41, offset: int = 12):
    """Local-mean binarisation: copes with the uneven lighting of photographed receipts."""
    import numpy as np
    from PIL import Image, ImageFilter

    local_mean = np.asarray(image.filter(ImageFilter.BoxBlur(block // 2)), dtype=np.int16)
    pixels = np.asarray(image, dtype=np.int16)
    return Image.fromarray(np.where(pixels < local_mean - offset, 0, 255).astype(np.uint8))


def _ocr_page(page, cache_key: tuple | None = None) -> str:
    """OCR one page several ways and return all readings, best first.

    No single preprocessing wins on photographed receipts (measured on CORD: adaptive binarisation
    reads 15/43 labelled amounts, plain grayscale 11/43, together 21/43, while the best of any
    variant per receipt is 22/43). Field extraction takes the first match in the text, so the
    readings are simply concatenated. Cached per (file, size, mtime, page) so classification,
    extraction and the benchmark baseline do not re-OCR the same scan.
    """
    if cache_key is not None and cache_key in _OCR_CACHE:
        return _OCR_CACHE[cache_key]
    try:
        import io

        import pytesseract
        from PIL import Image, ImageOps

        _configure_tesseract(pytesseract)
        # Normalise to ~2000 px on the long edge: low-res crops get upscaled (up to 350 dpi),
        # while 12-MP smartphone photos wrapped in PDFs do not blow up to 48-MP images.
        longest_pt = max(page.rect.width, page.rect.height, 1.0)
        dpi = int(min(350, max(72, round(2000 * 72 / longest_pt))))
        pix = page.get_pixmap(dpi=dpi)
        gray = Image.open(io.BytesIO(pix.tobytes())).convert("L")
        contrast = ImageOps.autocontrast(gray, cutoff=1)
        adaptive = _adaptive_threshold(contrast)
        readings = [(adaptive, 4), (adaptive, 6), (contrast, 6), (gray, 6)]
        parts: list[str] = []
        for img, psm in readings:
            try:
                parts.append(pytesseract.image_to_string(img, config=f"--psm {psm}", timeout=15))
            except RuntimeError:  # pytesseract timeout on speckled photo backgrounds
                continue
        text = "\n".join(parts)
        if cache_key is not None:
            _OCR_CACHE[cache_key] = text
        return text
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
