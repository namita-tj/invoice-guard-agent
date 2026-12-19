"""A stand-in for the table-rag package with the same public shapes.

Unit tests use it so they run quickly and do not depend on PDF parsing; the real
package is exercised by the integration tests in test_table_rag_integration.py.
"""

from __future__ import annotations

import sys
import types
from dataclasses import dataclass, field


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    pages: list = field(default_factory=list)
    kind: str = "text"
    row_ids: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)


@dataclass
class StoredRow:
    row_id: str
    table_id: str
    cells: dict
    page: int
    label: str


@dataclass
class StoredTable:
    table_id: str
    doc_id: str
    title: str
    context: str
    headers: list
    rows: list
    pages: list


@dataclass
class IngestResult:
    doc_id: str
    chunks: list
    tables: list = field(default_factory=list)
    seconds: float = 0.0
    pages: int = 1
    error: str | None = None


def invoice_ingest(doc_id: str = "invoice", total: str = "1,428.00", iban: str | None = None,
                   invoice_no: str = "INV-2026-001") -> IngestResult:
    rows = [("Due Date", "31/01/2027"), ("Vendor", "Nordlicht GmbH")] + ([("IBAN", iban)] if iban else [])
    meta = StoredTable(f"{doc_id}:t1", doc_id, "", "", ["Invoice No", invoice_no], [
        StoredRow(f"{doc_id}:t1:r{i}", f"{doc_id}:t1", {"Invoice No": label, invoice_no: value}, 1, label)
        for i, (label, value) in enumerate(rows, start=1)
    ], [1])
    headers = ["Description", "Qty", "Unit Price", "Amount"]
    data = [
        ["Consulting hours", "8", "100.00", "800.00"],
        ["Software licence", "2", "200.00", "400.00"],
        ["Subtotal", "", "", "1,200.00"],
        ["VAT 19%", "", "", "228.00"],
        ["Total Due", "", "", total],
    ]
    items = StoredTable(f"{doc_id}:t2", doc_id, "", "", headers, [
        StoredRow(f"{doc_id}:t2:r{i}", f"{doc_id}:t2", dict(zip(headers, row, strict=False)), 1, row[0])
        for i, row in enumerate(data, start=1)
    ], [1])
    chunks = [
        Chunk(f"{doc_id}:t1:r1", doc_id, "row text", [1], "row"),
        Chunk(f"{doc_id}#p1.0", doc_id, "(anonymous)\nInvoice\nNordlicht GmbH, Stuttgart\nCurrency: EUR", [1]),
    ]
    return IngestResult(doc_id, chunks, [meta, items])


def install(monkeypatch, ingest=None) -> list:
    """Put a fake ``tablerag`` package into sys.modules; returns the list of ingested paths."""
    calls: list = []

    def ingest_structured(path, *args, **kwargs):
        from pathlib import Path

        calls.append(Path(path))
        return (ingest or invoice_ingest)(Path(path).stem)

    package = types.ModuleType("tablerag")
    ingest_pkg = types.ModuleType("tablerag.ingest")
    structured = types.ModuleType("tablerag.ingest.structured")
    structured.ingest_structured = ingest_structured
    normalize = types.ModuleType("tablerag.normalize")
    normalize.parse_number = lambda text: 1.0 if any(ch.isdigit() for ch in text) else None
    package.ingest = ingest_pkg
    ingest_pkg.structured = structured
    for name, module in {
        "tablerag": package,
        "tablerag.ingest": ingest_pkg,
        "tablerag.ingest.structured": structured,
        "tablerag.normalize": normalize,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    return calls


def uninstall(monkeypatch) -> None:
    """Make every ``import tablerag...`` fail, as on a machine without table-rag."""
    for name in ("tablerag", "tablerag.ingest", "tablerag.ingest.structured", "tablerag.normalize",
                 "tablerag.store"):
        monkeypatch.setitem(sys.modules, name, None)
