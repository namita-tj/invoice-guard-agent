"""
invoice_tables.py — Invoices on the schema-driven engine, in the shape the pipeline expects.

The invoice knowledge lives in ``extractors/schemas/invoice.yaml`` and the generic
machinery in ``extractors/engine.py``. This module keeps the invoice-specific record
shape used by the audit log, reports and tests: the six public fields plus net amount,
VAT amount, line items and a ``reconciliation`` block.

What the invoice schema gives:

1. **Line items** from the table with description / quantity / price / amount columns,
   each with its page, table and row id.
2. **Totals** (net, VAT, total) and header fields (invoice number, due date, vendor)
   from labelled rows such as "Subtotal | 1,200.00" or "Invoice No | INV-2026-001".
3. **Reconciliation**: quantity x unit price = amount, line items = net amount,
   net + VAT = total. A mismatch sends the invoice to human review.
4. **Provenance**: every field records whether it came from a table row, a table-rag
   answer, the regex, a derivation or a human. When regex and table disagree, the table
   value wins and the disagreement is recorded.
5. **Fallback**: fields still missing can be asked of the document through table-rag.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from extractors import engine
from extractors.engine import AskFn, parse_money, parse_percent  # noqa: F401  (re-exported)

INVOICE_FIELDS = ("vendor", "invoice_id", "total_amount", "vat_rate", "due_date", "currency", "iban")
CONFIDENCE = engine.CONFIDENCE
REVIEW_CONFIDENCE = engine.REVIEW_CONFIDENCE

# kinds reported by label_kind(), kept for callers that think in invoice terms
_KIND = {"net_amount": "net", "vat_amount": "vat", "total_amount": "total"}


class LineItem(BaseModel):
    description: str = ""
    quantity: float | None = None
    unit_price: float | None = None
    amount: float | None = None
    page: int | None = None
    row: str | None = None


class ReconciliationCheck(BaseModel):
    name: str
    ok: bool
    expected: float
    actual: float
    difference: float


class Reconciliation(BaseModel):
    status: str = "insufficient_data"  # ok | mismatch | insufficient_data
    line_items_sum: float | None = None
    net_amount: float | None = None
    vat_amount: float | None = None
    total_amount: float | None = None
    checks: list[ReconciliationCheck] = Field(default_factory=list)


def schema() -> engine.DocSchema:
    return engine.get_schema("invoice")


def label_kind(label: str) -> str | None:
    """What a row label is about: net, vat, total, vat_rate, invoice_id, due_date or vendor."""
    name = engine.match_label(schema(), label)
    return _KIND.get(name, name) if name else None


def _line_item(item: dict) -> LineItem:
    return LineItem(description=str(item.get("description") or ""), quantity=item.get("quantity"),
                    unit_price=item.get("unit_price"), amount=item.get("amount"),
                    page=item.get("page"), row=item.get("row"))


def extract_from_tables(tables: list[dict]) -> dict:
    """Line items, totals and header fields found in the tables, each with provenance."""
    scanned = engine.scan_tables(schema(), tables)
    return {"found": scanned["found"], "line_items": [_line_item(i) for i in scanned["line_items"]],
            "currency": scanned["currency"]}


def reconcile(line_items: list[LineItem], net: float | None, vat: float | None,
              vat_rate: float | None, total: float | None) -> Reconciliation:
    fields = {"net_amount": net, "vat_amount": vat, "vat_rate": vat_rate, "total_amount": total}
    items = [item.model_dump() for item in line_items]
    checks = engine.run_checks(schema(), fields, items)
    amounts = [i.amount for i in line_items if i.amount is not None]
    return Reconciliation(status=engine._status(checks), line_items_sum=round(sum(amounts), 2) if amounts else None,
                          net_amount=net, vat_amount=vat, total_amount=total,
                          checks=[ReconciliationCheck(**c) for c in checks])


def _invoice_shape(record: dict) -> dict:
    fields = record["fields"]
    items = [_line_item(i) for i in record["line_items"]]
    amounts = [i.amount for i in items if i.amount is not None]
    return {
        "doc_type": "invoice",
        "fields": {name: fields.get(name) for name in INVOICE_FIELDS},
        "net_amount": fields.get("net_amount"),
        "vat_amount": fields.get("vat_amount"),
        "line_items": [i.model_dump() for i in items],
        "reconciliation": {
            "status": record["status"],
            "line_items_sum": round(sum(amounts), 2) if amounts else None,
            "net_amount": fields.get("net_amount"),
            "vat_amount": fields.get("vat_amount"),
            "total_amount": fields.get("total_amount"),
            "checks": record["checks"],
        },
        "field_sources": record["field_sources"],
        "field_confidence": record["field_confidence"],
        "conflicts": record["conflicts"],
        "confidence": record["confidence"],
        "needs_review": record["needs_review"],
        "review_reasons": record["review_reasons"],
    }


def build_invoice_record(regex_fields: dict, tables: list[dict], ask_fn: AskFn | None = None) -> dict:
    """Merge regex fields with table evidence, reconcile, and decide whether a human must review."""
    record = engine.extract(schema(), tables, text_fields=dict(regex_fields), ask_fn=ask_fn)
    return _invoice_shape(record)


def apply_corrections(record: dict, corrections: dict, reviewer: str = "human") -> dict:
    """Apply a reviewer's answers: corrected fields become 'human' evidence and the review closes.

    The reconciliation is recalculated with the corrected values, so the record still says
    honestly whether the printed numbers add up.
    """
    record = dict(record)
    fields = dict(record["fields"])
    sources = dict(record.get("field_sources", {}))
    confidence = dict(record.get("field_confidence", {}))

    for name, value in corrections.items():
        if name == "total_amount" and value is not None and not isinstance(value, (int, float)):
            value = parse_money(value)
        if name == "vat_rate" and isinstance(value, str):
            value = parse_percent(value if "%" in value else value + "%")
        fields[name] = value
        sources[name] = {"method": reviewer}
        confidence[name] = CONFIDENCE["human"]

    line_items = [LineItem(**item) for item in record.get("line_items", [])]
    record["reconciliation"] = reconcile(line_items, record.get("net_amount"), record.get("vat_amount"),
                                         fields.get("vat_rate"), fields.get("total_amount")).model_dump()
    record.update(fields=fields, field_sources=sources, field_confidence=confidence,
                  needs_review=False, reviewed_by=reviewer,
                  review_reasons=[], resolved_reasons=record.get("review_reasons", []))
    return record
