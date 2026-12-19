"""Tests for the shared table layer (src/tables.py) and the extractor wiring."""

import csv

import pytest

from src import tables as tables_module
from src.classifier import classify_file
from src.extractor import extract_document, extract_text
from src.tables import extract_tables, table_rag_available, table_signals, text_from_ingest
from tests.helpers import fake_tablerag


@pytest.fixture
def pdf(tmp_path):
    path = tmp_path / "invoice.pdf"
    path.write_bytes(b"%PDF-1.4 fake")
    return path


@pytest.fixture(autouse=True)
def isolate_memory(tmp_path, monkeypatch):
    monkeypatch.setattr("src.memory.MEMORY_FILE", tmp_path / "memory.json")


class TestTableRagImport:
    def test_available_when_installed(self, monkeypatch):
        fake_tablerag.install(monkeypatch)
        assert table_rag_available()

    def test_unavailable_without_package(self, monkeypatch):
        fake_tablerag.uninstall(monkeypatch)
        assert not table_rag_available()

    def test_pdf_tables_come_from_table_rag(self, monkeypatch, pdf):
        fake_tablerag.install(monkeypatch)
        found = extract_tables(pdf)
        assert [t["table_id"] for t in found] == ["invoice:t1", "invoice:t2"]
        assert found[1]["headers"] == ["Description", "Qty", "Unit Price", "Amount"]
        assert found[1]["rows"][0]["cells"]["Amount"] == "800.00"
        assert found[1]["rows"][0]["row_id"] == "invoice:t2:r1"
        assert found[1]["source"] == "table-rag"

    def test_one_pdf_is_ingested_once_per_run(self, monkeypatch, pdf):
        calls = fake_tablerag.install(monkeypatch)
        file_obs = {"name": pdf.name, "path": str(pdf), "extension": ".pdf", "size_bytes": 10}
        monkeypatch.setattr("src.classifier._call_llm", lambda _: None)
        classify_file(file_obs)
        extract_text(file_obs, max_chars=20000, ascii_only=False)
        extract_document(file_obs)
        assert len(calls) == 1

    def test_changed_file_is_ingested_again(self, monkeypatch, pdf):
        calls = fake_tablerag.install(monkeypatch)
        extract_tables(pdf)
        pdf.write_bytes(b"%PDF-1.4 changed and longer")
        extract_tables(pdf)
        assert len(calls) == 2

    def test_pdf_text_includes_tables_and_drops_placeholder_title(self, monkeypatch):
        text = text_from_ingest(fake_tablerag.invoice_ingest())
        assert "(anonymous)" not in text
        assert "Nordlicht GmbH, Stuttgart" in text
        assert "Total Due | 1,428.00" in text
        assert "Invoice No | INV-2026-001" in text

    def test_extract_text_reads_totals_from_pdf_tables(self, monkeypatch, pdf):
        fake_tablerag.install(monkeypatch)
        text = extract_text({"path": str(pdf), "extension": ".pdf"}, max_chars=20000)
        assert "1,428.00" in text

    def test_without_table_rag_pdf_tables_are_empty_and_reported(self, monkeypatch, pdf):
        fake_tablerag.uninstall(monkeypatch)
        monkeypatch.setattr("src.extractor._extract_pdf_legacy", lambda path, max_chars: "Invoice text")
        envelope = extract_document({"path": str(pdf), "extension": ".pdf"})
        assert envelope["tables"] == []
        assert envelope["status"] == "partial"
        assert "not installed" in envelope["error"]

    def test_ingestion_crash_falls_back_to_legacy_text(self, monkeypatch, pdf):
        def broken(_):
            raise RuntimeError("encrypted")

        fake_tablerag.install(monkeypatch, ingest=broken)
        monkeypatch.setattr("src.extractor._extract_pdf_legacy", lambda path, max_chars: "legacy text")
        assert extract_text({"path": str(pdf), "extension": ".pdf"}) == "legacy text"
        assert extract_tables(pdf) == []


class TestOtherFormats:
    def test_csv_tables(self, tmp_path):
        path = tmp_path / "items.csv"
        with open(path, "w", newline="") as handle:
            csv.writer(handle).writerows([["Item", "Qty", "Price", "Amount"], ["Widget", "2", "5.00", "10.00"]])
        found = extract_tables(path)
        assert found[0]["headers"] == ["Item", "Qty", "Price", "Amount"]
        assert found[0]["rows"][0]["cells"]["Amount"] == "10.00"
        assert found[0]["source"] == "csv"

    def test_xlsx_tables_one_per_sheet(self, tmp_path):
        import openpyxl

        path = tmp_path / "statement.xlsx"
        workbook = openpyxl.Workbook()
        sheet = workbook.active
        sheet.title = "March"
        for row in [["Date", "Debit", "Credit"], ["01.03.2026", 50, None]]:
            sheet.append(row)
        workbook.save(path)
        found = extract_tables(path)
        assert found[0]["title"] == "March"
        assert found[0]["rows"][0]["cells"]["Debit"] == "50"

    def test_docx_tables_and_text(self, tmp_path):
        from docx import Document

        path = tmp_path / "invoice.docx"
        document = Document()
        document.add_paragraph("Invoice")
        table = document.add_table(rows=2, cols=2)
        table.cell(0, 0).text, table.cell(0, 1).text = "Total Due", "99.00"
        table.cell(1, 0).text, table.cell(1, 1).text = "Invoice No", "INV-7"
        document.save(path)
        assert extract_tables(path)[0]["headers"] == ["Total Due", "99.00"]
        assert "Total Due | 99.00" in extract_text({"path": str(path), "extension": ".docx"})

    def test_duplicate_and_empty_headers_get_unique_names(self, tmp_path):
        path = tmp_path / "x.csv"
        path.write_text("Amount,Amount,\n1,2,3\n")
        assert extract_tables(path)[0]["headers"] == ["Amount", "Amount (2)", "col3"]

    def test_unsupported_and_missing_files(self, tmp_path):
        assert extract_tables(tmp_path / "photo.png") == []
        assert extract_tables(tmp_path / "missing.pdf") == []


class TestTableSignals:
    def _table(self, headers, rows=()):
        return {"table_id": "d:t1", "title": "", "headers": headers, "pages": [1], "source": "csv",
                "rows": [{"row_id": f"d:t1:r{i}", "page": 1, "label": r[0], "cells": dict(zip(headers, r, strict=False))}
                         for i, r in enumerate(rows, 1)]}

    @pytest.mark.parametrize("headers,expected", [
        (["Description", "Qty", "Unit Price", "Amount"], "invoice"),
        (["Bezeichnung", "Menge", "Einzelpreis", "Gesamt"], "invoice"),
        (["Date", "Description", "Debit", "Credit", "Balance"], "bank_statement"),
        (["Course", "ECTS", "Grade"], "transcript"),
        (["Name", "Age"], None),
    ])
    def test_header_hints(self, headers, expected):
        assert table_signals([self._table(headers)])["doc_type_hint"] == expected

    def test_row_label_hint(self):
        table = self._table(["Item", "Value"], [["Subtotal", "10"], ["Total Due", "11.90"]])
        signals = table_signals([table])
        assert signals["doc_type_hint"] == "invoice"
        assert "row:subtotal" in signals["hint_evidence"]

    def test_no_tables(self):
        assert table_signals([]) == {"table_count": 0, "headers": [], "titles": [], "doc_type_hint": None,
                                     "hint_evidence": []}


class TestClassifierUsesTables:
    def test_table_hint_sets_document_type_and_evidence(self, monkeypatch, pdf):
        fake_tablerag.install(monkeypatch)
        monkeypatch.setattr("src.classifier._call_llm", lambda _: None)
        result = classify_file({"name": pdf.name, "path": str(pdf), "extension": ".pdf", "size_bytes": 10})
        assert result["entities"]["document_type"] == "invoice"
        assert result["subcategory"] == "invoice"
        assert result["evidence"]["content_signals"]["tables"]["doc_type_hint"] == "invoice"

    def test_tables_reach_the_llm_prompt(self, monkeypatch, pdf):
        fake_tablerag.install(monkeypatch)
        seen = {}

        def fake_llm(obs):
            seen.update(obs)
            return None

        monkeypatch.setattr("src.classifier._call_llm", fake_llm)
        classify_file({"name": pdf.name, "path": str(pdf), "extension": ".pdf", "size_bytes": 10})
        from src.classifier import describe_tables

        description = describe_tables(seen["table_signals"])
        assert "2 table(s)" in description and "Unit Price" in description and "invoice" in description

    def test_text_type_wins_over_table_hint(self, monkeypatch, tmp_path):
        path = tmp_path / "report.csv"
        path.write_text("Description,Qty,Unit Price,Amount\nx,1,1,1\n")
        monkeypatch.setattr("src.classifier.extract_entities",
                            lambda text: {"document_type": "report", "is_sensitive": False})
        monkeypatch.setattr("src.classifier._call_llm", lambda _: None)
        result = classify_file({"name": path.name, "path": str(path), "extension": ".csv", "size_bytes": 10})
        assert result["entities"]["document_type"] == "report"


def test_cache_is_module_level(monkeypatch, pdf):
    fake_tablerag.install(monkeypatch)
    extract_tables(pdf)
    assert tables_module._TABLE_CACHE
