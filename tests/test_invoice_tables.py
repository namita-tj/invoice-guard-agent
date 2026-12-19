"""Tests for table-grounded invoice extraction (extractors/invoice_tables.py)."""

import pytest

from extractors.invoice_tables import (
    LineItem,
    apply_corrections,
    build_invoice_record,
    extract_from_tables,
    label_kind,
    parse_money,
    parse_percent,
    reconcile,
)
from src.tables import tables_from_ingest
from tests.helpers.fake_tablerag import invoice_ingest

EMPTY = {"vendor": None, "invoice_id": None, "total_amount": None, "vat_rate": None, "due_date": None,
         "currency": None}


def tables(total="1,428.00"):
    return tables_from_ingest(invoice_ingest(total=total))


def table(headers, rows, table_id="d:t1"):
    return {"table_id": table_id, "title": "", "context": "", "headers": headers, "pages": [1], "source": "csv",
            "rows": [{"row_id": f"{table_id}:r{i}", "page": 1, "label": r[0], "cells": dict(zip(headers, r, strict=False))}
                     for i, r in enumerate(rows, 1)]}


class TestParsing:
    @pytest.mark.parametrize("cell,expected", [
        ("1,428.00", 1428.0), ("1.428,00 €", 1428.0), ("EUR 1,428.00", 1428.0), ("€ 99", 99.0),
        ("800.00", 800.0), ("12,5", 12.5), ("(50.00)", -50.0), ("-20.00", -20.0), ("1 234,56", 1234.56),
        ("19%", None), ("", None), (None, None), ("n/a", None),
    ])
    def test_parse_money(self, cell, expected):
        assert parse_money(cell) == expected

    @pytest.mark.parametrize("text,expected", [("VAT 19%", 0.19), ("MwSt 7 %", 0.07), ("USt 7,7%", 0.077),
                                               ("Total", None)])
    def test_parse_percent(self, text, expected):
        assert parse_percent(text) == expected

    @pytest.mark.parametrize("label,kind", [
        ("Subtotal", "net"), ("Zwischensumme", "net"), ("Total excl. VAT", "net"), ("Nettobetrag", "net"),
        ("VAT 19%", "vat"), ("zzgl. MwSt. 19%", "vat"), ("Umsatzsteuer", "vat"),
        ("Total Due", "total"), ("Gesamtbetrag", "total"), ("Total incl. VAT", "total"), ("Summe", "total"),
        ("Invoice No.", "invoice_id"), ("Rechnungsnummer", "invoice_id"), ("Due Date", "due_date"),
        ("Fällig am", "due_date"), ("Supplier", "vendor"), ("VAT rate", "vat_rate"),
        ("Consulting hours", None), ("", None),
    ])
    def test_label_kind(self, label, kind):
        assert label_kind(label) == kind


class TestTableExtraction:
    def test_line_items_totals_and_header_fields(self):
        data = extract_from_tables(tables())
        items = data["line_items"]
        assert [(i.description, i.quantity, i.unit_price, i.amount) for i in items] == [
            ("Consulting hours", 8.0, 100.0, 800.0), ("Software licence", 2.0, 200.0, 400.0)]
        assert items[0].row == "invoice:t2:r1" and items[0].page == 1
        found = {k: v for k, (v, _) in data["found"].items()}
        assert found == {"invoice_id": "INV-2026-001", "due_date": "31/01/2027", "vendor": "Nordlicht GmbH",
                         "net_amount": 1200.0, "vat_rate": 0.19, "vat_amount": 228.0, "total_amount": 1428.0}

    def test_key_value_header_row_has_provenance(self):
        _, source = extract_from_tables(tables())["found"]["invoice_id"]
        assert source["row"] == "invoice:t1:header" and source["method"] == "table"

    def test_header_style_table(self):
        t = table(["Invoice Number", "Date", "Due Date"], [["R-77", "01.12.2026", "31.12.2026"]])
        found = {k: v for k, (v, _) in extract_from_tables([t])["found"].items()}
        assert found == {"invoice_id": "R-77", "due_date": "31.12.2026"}

    def test_german_invoice(self):
        t = table(["Pos", "Bezeichnung", "Menge", "Einzelpreis", "Gesamt"], [
            ["1", "Beratung", "10", "95,00 €", "950,00 €"],
            ["2", "Reisekosten", "1", "50,00 €", "50,00 €"],
            ["", "Nettobetrag", "", "", "1.000,00 €"],
            ["", "zzgl. MwSt. 19%", "", "", "190,00 €"],
            ["", "Gesamtbetrag", "", "", "1.190,00 €"],
        ])
        record = build_invoice_record(dict(EMPTY), [t])
        assert record["fields"]["total_amount"] == 1190.0
        assert record["fields"]["currency"] == "EUR"
        assert record["net_amount"] == 1000.0 and record["vat_amount"] == 190.0
        assert record["reconciliation"]["status"] == "ok"
        assert [i["description"] for i in record["line_items"]] == ["Beratung", "Reisekosten"]

    def test_non_invoice_tables_find_nothing(self):
        t = table(["Course", "ECTS", "Grade"], [["Robotics", "5", "1.3"]])
        data = extract_from_tables([t])
        assert data["found"] == {} and data["line_items"] == []


class TestReconciliation:
    def test_all_checks_pass(self):
        rec = reconcile([LineItem(description="a", quantity=2, unit_price=5, amount=10)], 10, 1.9, 0.19, 11.9)
        assert rec.status == "ok" and all(c.ok for c in rec.checks)

    def test_line_arithmetic_mismatch(self):
        rec = reconcile([LineItem(description="a", quantity=2, unit_price=5, amount=12)], None, None, None, None)
        assert rec.status == "mismatch"

    def test_total_mismatch(self):
        rec = reconcile([LineItem(amount=10)], 10, 1.9, None, 12.9)
        assert rec.status == "mismatch"
        failed = next(c for c in rec.checks if not c.ok)
        assert failed.name == "net + VAT = total" and failed.difference == 1.0

    def test_vat_from_rate(self):
        assert reconcile([], 100, None, 0.19, 119).status == "ok"

    def test_no_vat_info_and_total_equals_net(self):
        assert reconcile([LineItem(amount=50)], None, None, None, 50).status == "ok"

    def test_nothing_to_check(self):
        assert reconcile([], None, None, None, 100).status == "insufficient_data"

    def test_rounding_tolerance(self):
        assert reconcile([LineItem(amount=33.33)] * 3, 100.0, None, None, None).status == "ok"


class TestInvoiceRecord:
    def test_tables_fill_and_fix_regex_fields(self):
        regex = {**EMPTY, "invoice_id": "INV-2026", "vat_rate": 0.19, "currency": "EUR"}
        record = build_invoice_record(regex, tables())
        assert record["fields"]["invoice_id"] == "INV-2026-001"
        assert record["fields"]["total_amount"] == 1428.0
        assert record["conflicts"][0]["resolved"] is True  # truncated regex hit, not a dispute
        assert record["needs_review"] is False
        assert record["confidence"] == 1.0
        assert record["field_sources"]["total_amount"]["cells"]["Amount"] == "1,428.00"

    def test_numeric_conflict_settled_by_the_arithmetic(self):
        regex = {**EMPTY, "invoice_id": "INV-2026-001", "total_amount": 1200.0}  # regex read "Subtotal"
        record = build_invoice_record(regex, tables())
        assert record["fields"]["total_amount"] == 1428.0
        assert record["conflicts"][0]["resolved_by"] == "checks"
        assert record["needs_review"] is False

    def test_numeric_conflict_without_passing_checks_goes_to_review(self):
        regex = {**EMPTY, "invoice_id": "INV-2026-001", "total_amount": 1428.0}
        record = build_invoice_record(regex, tables(total="1,482.00"))
        assert record["fields"]["total_amount"] == 1482.0  # the table still wins ...
        assert record["needs_review"] is True             # ... but a human has to look
        assert any("total_amount" in r for r in record["review_reasons"])

    def test_text_conflict_is_never_settled_by_numbers(self):
        regex = {**EMPTY, "invoice_id": "INV-9999-999", "total_amount": 1428.0}
        record = build_invoice_record(regex, tables())
        assert record["reconciliation"]["status"] == "ok"
        assert record["needs_review"] is True
        assert any("invoice_id" in r for r in record["review_reasons"])

    def test_wrong_printed_total_goes_to_review(self):
        record = build_invoice_record(dict(EMPTY), tables(total="1,482.00"))
        assert record["reconciliation"]["status"] == "mismatch"
        assert record["needs_review"] is True

    def test_regex_only_invoice_does_not_need_review(self):
        regex = {**EMPTY, "invoice_id": "INV-1", "total_amount": 10.0}
        record = build_invoice_record(regex, [])
        assert record["needs_review"] is False
        assert record["confidence"] == 0.7
        assert record["reconciliation"]["status"] == "insufficient_data"

    def test_missing_required_fields(self):
        record = build_invoice_record(dict(EMPTY), [])
        assert record["needs_review"] is True
        assert "missing required field(s): invoice_id, total_amount" in record["review_reasons"]

    def test_vat_rate_derived_when_not_printed(self):
        t = table(["Item", "Amount"], [["Widget", "100.00"], ["Net", "100.00"], ["Tax", "7.00"],
                                       ["Total", "107.00"]])
        record = build_invoice_record({**EMPTY, "invoice_id": "X-1"}, [t])
        assert record["fields"]["vat_rate"] == 0.07
        assert record["field_sources"]["vat_rate"]["method"] == "derived"

    def test_table_rag_fallback_fills_missing_fields(self):
        asked = []

        def ask(field, question):
            asked.append(field)
            answers = {"invoice_id": {"answer": "R-9", "how": "reader", "source": [{"document": "d", "page": 2}]},
                       "total_amount": {"answer": "€ 42,00", "how": "reader", "source": [{"page": 2}]},
                       "vendor": {"answer": "NOT FOUND", "source": []}}
            return answers.get(field)

        record = build_invoice_record(dict(EMPTY), [], ask_fn=ask)
        assert record["fields"]["invoice_id"] == "R-9"
        assert record["fields"]["total_amount"] == 42.0
        assert record["fields"]["vendor"] is None
        assert record["field_sources"]["invoice_id"]["method"] == "table-rag"
        assert record["field_confidence"]["total_amount"] == 0.85
        assert set(asked) == {"invoice_id", "total_amount", "due_date", "vendor"}

    def test_fallback_is_not_asked_for_found_fields_and_errors_are_ignored(self):
        def ask(field, question):
            raise RuntimeError("model missing")

        record = build_invoice_record({**EMPTY, "invoice_id": "A"}, tables(), ask_fn=ask)
        assert record["fields"]["total_amount"] == 1428.0

    def test_answers_without_source_are_rejected(self):
        record = build_invoice_record(dict(EMPTY), [], ask_fn=lambda f, q: {"answer": "R-1", "source": []})
        assert record["fields"]["invoice_id"] is None


class TestCorrections:
    def test_corrections_close_the_review(self):
        record = build_invoice_record(dict(EMPTY), tables(total="1,482.00"))
        fixed = apply_corrections(record, {"total_amount": "1.428,00"})
        assert fixed["fields"]["total_amount"] == 1428.0
        assert fixed["needs_review"] is False and fixed["reviewed_by"] == "human"
        assert fixed["field_sources"]["total_amount"] == {"method": "human"}
        assert fixed["reconciliation"]["status"] == "ok"
        assert fixed["resolved_reasons"]

    def test_accept_without_changes_keeps_honest_reconciliation(self):
        record = build_invoice_record(dict(EMPTY), tables(total="1,482.00"))
        accepted = apply_corrections(record, {})
        assert accepted["needs_review"] is False
        assert accepted["reconciliation"]["status"] == "mismatch"

    def test_vat_rate_correction_without_percent_sign(self):
        record = build_invoice_record(dict(EMPTY), [])
        assert apply_corrections(record, {"vat_rate": "19"})["fields"]["vat_rate"] == 0.19
