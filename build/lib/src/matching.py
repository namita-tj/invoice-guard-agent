"""
matching.py — Link invoices to the bank-statement payments that settled them.

Deterministic, so it works without any model; the corpus and action agents use it as a tool.

* **paid**: a debit of exactly the invoice total whose text names the vendor or the
  invoice number
* **possible**: a debit of exactly the total, but nothing in its text links it
* **unpaid**: no debit of that amount in any processed statement

Each debit settles at most one invoice; named matches are assigned before amount-only ones.
"""

from __future__ import annotations

import re

from src.idp_store import load_extractions


def _norm(text) -> str:
    return re.sub(r"[^a-z0-9äöüß]+", " ", str(text or "").casefold()).strip()


def _vendor_words(vendor: str | None) -> list[str]:
    stop = {"gmbh", "ag", "kg", "ltd", "inc", "llc", "co", "und", "and", "the", "partner"}
    return [w for w in _norm(vendor).split() if len(w) >= 3 and w not in stop]


def debits(records: list[dict]) -> list[dict]:
    out = []
    for record in records:
        if record.get("doc_type") != "bank_statement":
            continue
        for item in record.get("line_items") or []:
            if item.get("debit"):
                out.append({"statement": record.get("name"), "date": item.get("date"),
                            "text": str(item.get("description") or ""), "amount": float(item["debit"]),
                            "row": item.get("row")})
    return out


def match_payments(records: list[dict] | None = None) -> list[dict]:
    records = load_extractions() if records is None else records
    invoices = [r for r in records if r.get("doc_type", "invoice") == "invoice"
                and (r.get("fields") or {}).get("total_amount") is not None]
    payments = debits(records)
    used: set[int] = set()
    results: dict[int, dict] = {}

    def find(invoice: dict, named: bool) -> int | None:
        fields = invoice["fields"]
        words = _vendor_words(fields.get("vendor"))
        number = _norm(fields.get("invoice_id"))
        for index, payment in enumerate(payments):
            if index in used or abs(payment["amount"] - float(fields["total_amount"])) > 0.01:
                continue
            text = _norm(payment["text"])
            linked = bool(number and number in text) or any(w in text.split() for w in words)
            if linked == named:
                return index
        return None

    for status, named in (("paid", True), ("possible", False)):
        for i, invoice in enumerate(invoices):
            if i in results:
                continue
            index = find(invoice, named)
            if index is not None:
                used.add(index)
                results[i] = {"status": status, **{f"payment_{k}": v for k, v in payments[index].items()}}

    rows = []
    for i, invoice in enumerate(invoices):
        fields = invoice["fields"]
        match = results.get(i, {"status": "unpaid"})
        rows.append({
            "invoice": invoice.get("name"),
            "vendor": fields.get("vendor"),
            "invoice_id": fields.get("invoice_id"),
            "total": fields.get("total_amount"),
            "currency": fields.get("currency"),
            "due_date": fields.get("due_date"),
            "status": match["status"],
            "statement": match.get("payment_statement"),
            "payment_date": match.get("payment_date"),
            "payment_text": match.get("payment_text"),
        })
    return rows
