"""
reports.py — Reports and exports across every processed invoice.

Reads ``extractions.jsonl`` (written by the organiser for each extracted document, in dry runs too),
so the numbers come from the same table-grounded, reconciled extraction the audit trail
shows. Questions that need the documents themselves go to table-rag with
``--table-rag-ask-corpus``.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

from src.idp_store import load_extractions, pending_reviews

REPORTS = ("documents", "invoices", "spend-by-vendor", "vat-summary", "review", "payments")

# The figure that best summarises each document type in the documents report.
KEY_FIGURE = {"invoice": "total_amount", "receipt": "total_amount", "bank_statement": "closing_balance",
              "payslip": "net_pay"}

EXPORT_COLUMNS = [
    "name", "path", "vendor", "invoice_id", "due_date", "currency", "net_amount", "vat_rate", "vat_amount",
    "total_amount", "line_items", "reconciliation", "confidence", "needs_review", "reviewed_by", "duplicate_of",
    "review_reasons",
]


def document_rows() -> list[dict]:
    """Every extracted document, whatever its type."""
    rows = []
    for record in load_extractions():
        fields = record.get("fields") or {}
        doc_type = record.get("doc_type", "invoice")
        key = KEY_FIGURE.get(doc_type)
        status = record.get("status") or (record.get("reconciliation") or {}).get("status")
        rows.append({
            "name": record.get("name"),
            "doc_type": doc_type,
            "key_figure": key,
            "value": fields.get(key) if key else None,
            "currency": fields.get("currency"),
            "line_items": len(record.get("line_items") or []),
            "check": status,
            "confidence": record.get("confidence"),
            "needs_review": record.get("needs_review", False),
            "duplicate_of": ", ".join(d["name"] for d in record.get("duplicates", [])),
            "path": record.get("path"),
        })
    return sorted(rows, key=lambda r: (r["doc_type"], r["name"] or ""))


def invoice_rows() -> list[dict]:
    rows = []
    for record in load_extractions():
        if record.get("doc_type", "invoice") != "invoice":
            continue
        fields = record.get("fields") or {}
        rows.append({
            "name": record.get("name"),
            "path": record.get("path"),
            "vendor": fields.get("vendor"),
            "invoice_id": fields.get("invoice_id"),
            "due_date": fields.get("due_date"),
            "currency": fields.get("currency"),
            "net_amount": record.get("net_amount"),
            "vat_rate": fields.get("vat_rate"),
            "vat_amount": record.get("vat_amount"),
            "total_amount": fields.get("total_amount"),
            "line_items": len(record.get("line_items") or []),
            "reconciliation": (record.get("reconciliation") or {}).get("status"),
            "confidence": record.get("confidence"),
            "needs_review": record.get("needs_review", False),
            "reviewed_by": record.get("reviewed_by"),
            "duplicate_of": ", ".join(d["name"] for d in record.get("duplicates", [])),
            "review_reasons": "; ".join(record.get("review_reasons") or []),
        })
    return rows


def spend_by_vendor(rows: list[dict] | None = None) -> list[dict]:
    rows = invoice_rows() if rows is None else rows
    groups: dict[tuple, dict] = defaultdict(lambda: {"invoices": 0, "total": 0.0, "unverified": 0})
    for row in rows:
        key = (row["vendor"] or "(unknown vendor)", row["currency"] or "?")
        group = groups[key]
        group["invoices"] += 1
        group["total"] += row["total_amount"] or 0.0
        if row["reconciliation"] != "ok" or row["needs_review"]:
            group["unverified"] += 1
    out = [{"vendor": v, "currency": c, "invoices": g["invoices"], "total": round(g["total"], 2),
            "unverified": g["unverified"]} for (v, c), g in groups.items()]
    return sorted(out, key=lambda r: (-r["total"], r["vendor"]))


def vat_summary(rows: list[dict] | None = None) -> list[dict]:
    rows = invoice_rows() if rows is None else rows
    groups: dict[tuple, dict] = defaultdict(lambda: {"invoices": 0, "net": 0.0, "vat": 0.0, "total": 0.0})
    for row in rows:
        rate = f"{round(row['vat_rate'] * 100, 2):g}%" if row["vat_rate"] is not None else "?"
        group = groups[(row["currency"] or "?", rate)]
        group["invoices"] += 1
        group["net"] += row["net_amount"] or 0.0
        group["vat"] += row["vat_amount"] or 0.0
        group["total"] += row["total_amount"] or 0.0
    return [{"currency": c, "vat_rate": r, "invoices": g["invoices"], "net": round(g["net"], 2),
             "vat": round(g["vat"], 2), "total": round(g["total"], 2)} for (c, r), g in sorted(groups.items())]


def review_rows() -> list[dict]:
    return [{"name": r.get("name"), "doc_type": r.get("doc_type", "invoice"), "path": r.get("path"),
             "reasons": "; ".join(r.get("reasons") or []),
             "timestamp": r.get("timestamp", "")[:19]} for r in pending_reviews()]


def build_report(name: str) -> list[dict]:
    if name == "documents":
        return document_rows()
    if name == "invoices":
        return invoice_rows()
    if name == "spend-by-vendor":
        return spend_by_vendor()
    if name == "vat-summary":
        return vat_summary()
    if name == "review":
        return review_rows()
    if name == "payments":
        from src.matching import match_payments

        return match_payments()
    raise ValueError(f"unknown report: {name}")


def _fmt(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:,.2f}"
    return str(value)


def print_report(name: str, rows: list[dict]) -> None:
    print(f"\n── Report: {name} ({len(rows)} row(s)) ──────────")
    if not rows:
        print("  Nothing yet. Run the organiser on a folder with invoices first.")
        print("─────────────────────────────────────────\n")
        return
    columns = list(rows[0].keys())
    if name == "invoices":
        columns = ["name", "vendor", "invoice_id", "currency", "total_amount", "reconciliation", "needs_review"]
    if name == "documents":
        columns = ["name", "doc_type", "key_figure", "value", "currency", "check", "needs_review", "duplicate_of"]
    widths = {c: min(32, max(len(c), *(len(_fmt(r.get(c))) for r in rows))) for c in columns}
    print("  " + "  ".join(c.ljust(widths[c]) for c in columns))
    for row in rows:
        print("  " + "  ".join(_fmt(row.get(c))[:widths[c]].ljust(widths[c]) for c in columns))
    print("─────────────────────────────────────────\n")


def export_rows(rows: list[dict], path: Path | str) -> Path:
    """Write rows to .csv or .json (chosen by the file extension)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".json":
        path.write_text(json.dumps(rows, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    elif path.suffix.lower() == ".csv":
        columns = list(rows[0].keys()) if rows else EXPORT_COLUMNS
        with open(path, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
    else:
        raise ValueError("export path must end in .csv or .json")
    return path
