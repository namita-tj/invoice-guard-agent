"""
tables.py — One table layer for every document type.

PDFs are read by table-rag's structure-aware ingestion (``ingest_structured``), which keeps
each table row exactly as printed together with its page, table and row id. DOCX, XLSX and
CSV tables are converted into the same shape, so the classifier and the field extractors
treat every file type the same way.

Each table is a plain dict::

    {
        "table_id": "invoice:t2",
        "title": "...",
        "context": "...",            # section heading the table belongs to (PDF only)
        "headers": ["Description", "Qty", "Unit Price", "Amount"],
        "pages": [1],
        "source": "table-rag" | "docx" | "xlsx" | "csv",
        "rows": [{"row_id": "invoice:t2:r1", "page": 1, "label": "Consulting", "cells": {...}}],
    }

Ingestion results are cached per file (name, size, modification time), so one PDF is parsed
once per run even though the classifier, the invoice extractor and the indexer all need it.
A moved file keeps its name, size and modification time, so indexing after a move reuses
the cached result too.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any

from src.logger import get_logger

log = get_logger(__name__)

TABLE_EXTENSIONS = {".pdf", ".docx", ".xlsx", ".csv"}
MAX_ROWS_PER_TABLE = 500

_INGEST_CACHE: dict[tuple, Any] = {}
_TABLE_CACHE: dict[tuple, list[dict]] = {}


# ── table-rag availability ─────────────────────────────────────────────────────

def table_rag_available() -> bool:
    """True when the table-rag package can be imported in this interpreter."""
    try:
        import tablerag.ingest.structured  # noqa: F401
    except (ImportError, ModuleNotFoundError):
        return False
    return True


def _cache_key(path: Path) -> tuple | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return (path.name, stat.st_size, stat.st_mtime_ns)


def clear_cache() -> None:
    from src.extractor import clear_ocr_cache

    _INGEST_CACHE.clear()
    _TABLE_CACHE.clear()
    clear_ocr_cache()


def ingest_pdf(path: Path | str):
    """Return table-rag's IngestResult for one PDF (cached), or None when unavailable."""
    path = Path(path)
    key = _cache_key(path)
    if key is None:
        return None
    if key in _INGEST_CACHE:
        return _INGEST_CACHE[key]
    try:
        from tablerag.ingest.structured import ingest_structured
    except (ImportError, ModuleNotFoundError):
        return None
    try:
        result = ingest_structured(path)
    except Exception as exc:  # broken or encrypted PDFs must not stop the run
        log.warning("table-rag could not ingest %s: %s", path.name, exc)
        result = None
    _INGEST_CACHE[key] = result
    return result


# ── converting to the shared table shape ───────────────────────────────────────

def tables_from_ingest(ingest) -> list[dict]:
    if ingest is None:
        return []
    return [
        {
            "table_id": table.table_id,
            "title": table.title,
            "context": table.context,
            "headers": list(table.headers),
            "pages": list(table.pages),
            "source": "table-rag",
            "rows": [
                {"row_id": row.row_id, "page": row.page, "label": row.label, "cells": dict(row.cells)}
                for row in table.rows
            ],
        }
        for table in ingest.tables
    ]


def text_from_ingest(ingest) -> str:
    """Page text plus every table rendered as pipe-separated lines.

    table-rag keeps table content out of the page text, so tables are appended
    explicitly; otherwise totals and invoice numbers printed in tables would be invisible
    to text-based extraction.
    """
    if ingest is None:
        return ""
    parts = []
    for chunk in ingest.chunks:
        if chunk.kind != "text" or not chunk.text:
            continue
        lines = [line for line in chunk.text.splitlines() if line.strip() != "(anonymous)"]
        parts.append("\n".join(lines))
    for table in tables_from_ingest(ingest):
        parts.append(render_table(table))
    return "\n".join(part for part in parts if part)


def render_table(table: dict) -> str:
    lines = []
    if table.get("title"):
        lines.append(table["title"])
    lines.append(" | ".join(table["headers"]))
    for row in table["rows"]:
        lines.append(" | ".join(value for value in row["cells"].values() if value))
    return "\n".join(lines)


def _unique_headers(raw: list[Any]) -> list[str]:
    headers, seen = [], {}
    for index, value in enumerate(raw):
        name = str(value).strip() if value is not None and str(value).strip() else f"col{index + 1}"
        if name in seen:
            seen[name] += 1
            name = f"{name} ({seen[name]})"
        else:
            seen[name] = 1
        headers.append(name)
    return headers


def _grid_to_table(grid: list[list[Any]], doc_id: str, index: int, source: str, title: str = "") -> dict | None:
    """First non-empty row becomes the header row, like table-rag does for PDFs."""
    rows = [[("" if cell is None else str(cell).strip()) for cell in row] for row in grid]
    rows = [row for row in rows if any(row)]
    if len(rows) < 2:
        return None
    width = max(len(row) for row in rows)
    rows = [row + [""] * (width - len(row)) for row in rows]
    headers = _unique_headers(rows[0])
    table_id = f"{doc_id}:t{index}"
    stored = []
    for r_index, values in enumerate(rows[1:MAX_ROWS_PER_TABLE + 1], start=1):
        stored.append({
            "row_id": f"{table_id}:r{r_index}",
            "page": 1,
            "label": next((value for value in values if value), ""),
            "cells": dict(zip(headers, values, strict=False)),
        })
    return {
        "table_id": table_id,
        "title": title,
        "context": "",
        "headers": headers,
        "pages": [1],
        "source": source,
        "rows": stored,
    }


def _docx_tables(path: Path) -> list[dict]:
    from docx import Document

    document = Document(path)
    out = []
    for index, table in enumerate(document.tables, start=1):
        grid = [[cell.text for cell in row.cells] for row in table.rows]
        converted = _grid_to_table(grid, path.stem, index, "docx")
        if converted:
            out.append(converted)
    return out


def _xlsx_tables(path: Path) -> list[dict]:
    import openpyxl

    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        out = []
        for index, sheet in enumerate(workbook.worksheets, start=1):
            grid = [list(row) for _, row in zip(range(MAX_ROWS_PER_TABLE + 1), sheet.iter_rows(values_only=True), strict=False)]
            converted = _grid_to_table(grid, path.stem, index, "xlsx", title=sheet.title)
            if converted:
                out.append(converted)
        return out
    finally:
        workbook.close()


def _csv_tables(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        grid = [row for _, row in zip(range(MAX_ROWS_PER_TABLE + 1), csv.reader(handle), strict=False)]
    converted = _grid_to_table(grid, path.stem, 1, "csv")
    return [converted] if converted else []


def extract_tables(path: Path | str) -> list[dict]:
    """Tables of a PDF, DOCX, XLSX or CSV file in the shared shape (cached)."""
    path = Path(path)
    extension = path.suffix.lower()
    if extension not in TABLE_EXTENSIONS:
        return []
    key = _cache_key(path)
    if key is None:
        return []
    if key in _TABLE_CACHE:
        return _TABLE_CACHE[key]
    try:
        if extension == ".pdf":
            tables = tables_from_ingest(ingest_pdf(path))
        elif extension == ".docx":
            tables = _docx_tables(path)
        elif extension == ".xlsx":
            tables = _xlsx_tables(path)
        else:
            tables = _csv_tables(path)
    except Exception as exc:
        log.warning("Could not read tables from %s: %s", path.name, exc)
        tables = []
    _TABLE_CACHE[key] = tables
    return tables


# ── table signals for the classifier ───────────────────────────────────────────

def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).casefold()).strip()


def _has(headers: list[str], words: tuple[str, ...]) -> str | None:
    for header in headers:
        for word in words:
            if re.search(rf"\b{re.escape(word)}\b", header):
                return header
    return None


# Each document type needs every header group to be present in one table.
HEADER_HINTS: dict[str, list[tuple[str, ...]]] = {
    "invoice": [
        ("qty", "quantity", "menge", "anzahl", "units", "hours", "stunden"),
        ("unit price", "price", "rate", "einzelpreis", "preis", "stückpreis"),
        ("amount", "total", "line total", "betrag", "gesamt", "summe", "gesamtpreis"),
    ],
    "bank_statement": [
        ("debit", "withdrawal", "withdrawals", "soll", "belastung"),
        ("credit", "deposit", "deposits", "haben", "gutschrift"),
    ],
    "transcript": [
        ("grade", "note", "mark", "bewertung"),
        ("ects", "credits", "credit points", "cp", "lp", "leistungspunkte"),
    ],
    "payslip": [
        ("gross", "brutto"),
        ("net", "netto"),
        ("deduction", "deductions", "abzüge", "lohnsteuer", "tax"),
    ],
    "timesheet": [
        ("date", "datum", "day", "tag"),
        ("hours", "stunden", "start", "beginn"),
        ("project", "task", "projekt", "tätigkeit", "activity", "end", "ende"),
    ],
}

# Row labels that are typical for one document type even when the headers are not.
ROW_LABEL_HINTS: dict[str, tuple[str, ...]] = {
    "invoice": ("subtotal", "total due", "amount due", "invoice no", "invoice number", "rechnungsnummer",
                "zwischensumme", "rechnungsbetrag", "mwst", "ust"),
    "bank_statement": ("opening balance", "closing balance", "anfangssaldo", "endsaldo"),
}


def table_signals(tables: list[dict]) -> dict:
    """Summarise tables for the classifier: counts, headers and a document-type hint with evidence."""
    signals = {"table_count": len(tables), "headers": [], "titles": [], "doc_type_hint": None, "hint_evidence": []}
    if not tables:
        return signals

    for table in tables:
        signals["headers"].extend(h for h in table["headers"] if h not in signals["headers"])
        if table.get("title"):
            signals["titles"].append(table["title"])
    signals["headers"] = signals["headers"][:30]

    best: tuple[int, str, list[str]] | None = None
    for table in tables:
        headers = [_norm(h) for h in table["headers"]]
        for doc_type, groups in HEADER_HINTS.items():
            matched = [_has(headers, group) for group in groups]
            if all(matched):
                score = len(groups) * 10
                if best is None or score > best[0]:
                    best = (score, doc_type, [f"header:{m}" for m in matched])

    if best is None:
        labels = [_norm(row["label"]) for table in tables for row in table["rows"]]
        labels += [_norm(h) for table in tables for h in table["headers"]]
        for doc_type, words in ROW_LABEL_HINTS.items():
            found = sorted({word for word in words for label in labels if label.startswith(word)})
            if len(found) >= 2 and (best is None or len(found) > best[0]):
                best = (len(found), doc_type, [f"row:{word}" for word in found])

    if best is not None:
        signals["doc_type_hint"] = best[1]
        signals["hint_evidence"] = best[2]
    return signals


def provenance(table: dict, row: dict | None, method: str = "table") -> dict:
    """Where a value came from, in the same shape as table-rag's answer sources."""
    out = {
        "method": method,
        "document": table["table_id"].split(":")[0],
        "table": table["table_id"],
        "table_title": table.get("title", ""),
        "source": table.get("source", ""),
    }
    if row is not None:
        out.update({"page": row.get("page"), "row": row.get("row_id"), "cells": row.get("cells", {})})
    else:
        out["pages"] = table.get("pages", [])
    return out
