"""The IDP features wired into the organiser: invoice records, auto-indexing, review, undo and reports."""

import csv
import json

import pytest

from src import reports
from src.actor import undo_last_run
from src.cli import commands, pipeline
from src.idp_store import append_extraction, load_extractions, pending_reviews
from tests.helpers import fake_tablerag

LLM_INVOICE = {"category": "Documents", "subcategory": "invoice", "confidence": 0.95, "reasoning": "Invoice"}


@pytest.fixture
def env(tmp_path, monkeypatch):
    """A desktop with one invoice PDF, fake table-rag, and every log redirected to tmp_path."""
    desktop = tmp_path / "Desktop"
    desktop.mkdir()
    pdf = desktop / "nordlicht_invoice.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake invoice")
    logs = tmp_path / "logs"
    monkeypatch.setattr("src.actor.ORGANISED_ROOT", tmp_path / "Organised")
    monkeypatch.setattr("src.actor.MOVES_LOG", logs / "moves.log")
    monkeypatch.setattr("src.memory.MEMORY_FILE", tmp_path / "memory.json")
    monkeypatch.setattr("src.classifier._call_llm", lambda _: dict(LLM_INVOICE))
    file_obs = {"name": pdf.name, "path": str(pdf), "extension": ".pdf", "size_bytes": pdf.stat().st_size}
    monkeypatch.setattr(pipeline, "observe_desktop", lambda path=None: [dict(file_obs)])
    fake_tablerag.install(monkeypatch)

    indexed = []

    def fake_index(path, db):
        indexed.append((str(path), str(db)))
        return {"status": "added", "doc_id": "x", "path": str(path), "db": str(db), "tables": 2, "rows": 7}

    monkeypatch.setattr(pipeline, "index_document", fake_index)
    monkeypatch.setattr(commands, "index_document", fake_index)  # undo re-indexes too
    return {"tmp": tmp_path, "pdf": pdf, "logs": logs, "indexed": indexed, "db": str(tmp_path / "idx.db")}


def _audit(env):
    return [json.loads(line) for line in (env["logs"] / "moves.log").read_text().splitlines()]


def test_moved_invoice_has_table_fields_check_and_index(env):
    pipeline.run_agent(dry_run=False, table_rag_db=env["db"])
    entry = _audit(env)[0]
    assert entry["invoice_fields"]["total_amount"] == 1428.0
    assert entry["invoice_fields"]["invoice_id"] == "INV-2026-001"
    assert entry["invoice_fields"]["vendor"] == "Nordlicht GmbH"
    assert entry["invoice_check"] == {"reconciliation": "ok", "confidence": 1.0, "needs_review": False,
                                      "reviewed_by": None, "review_reasons": [], "line_items": 2,
                                      "duplicate_of": [], "memory_alerts": [], "agent": None}
    assert env["indexed"] == [(entry["destination"], env["db"])]

    record = load_extractions()[0]
    assert record["path"] == entry["destination"] and record["action"] == "moved"
    assert len(record["line_items"]) == 2
    log = [json.loads(line) for line in (env["logs"] / "table-rag.log").read_text().splitlines()]
    assert log[0]["trigger"] == "auto"


def test_custom_scan_path_organises_files_inside_that_path(env):
    scan_path = env["pdf"].parent
    pipeline.run_agent(scan_path=str(scan_path), dry_run=False, auto_index=False)

    entry = _audit(env)[0]
    assert entry["destination"] == str(
        scan_path / "Organised" / "Documents" / env["pdf"].name
    )


def test_dry_run_records_but_does_not_index(env):
    pipeline.run_agent(dry_run=True, table_rag_db=env["db"])
    assert env["indexed"] == []
    assert load_extractions()[0]["action"] == "dry_run"


def test_no_index_flag(env):
    pipeline.run_agent(dry_run=False, table_rag_db=env["db"], auto_index=False)
    assert env["indexed"] == []


def test_sensitive_documents_are_not_indexed_unless_allowed(env, monkeypatch):
    monkeypatch.setattr("src.classifier.extract_entities",
                        lambda text: {"document_type": "invoice", "is_sensitive": True})
    pipeline.run_agent(dry_run=False, table_rag_db=env["db"])
    assert env["indexed"] == []


def test_sensitive_documents_indexed_with_flag(env, monkeypatch):
    monkeypatch.setattr("src.classifier.extract_entities",
                        lambda text: {"document_type": "invoice", "is_sensitive": True})
    pipeline.run_agent(dry_run=False, table_rag_db=env["db"], index_sensitive=True)
    assert len(env["indexed"]) == 1


def test_mismatch_goes_to_review_queue(env, monkeypatch):
    fake_tablerag.install(monkeypatch, ingest=lambda doc: fake_tablerag.invoice_ingest(doc, total="1,482.00"))
    pipeline.run_agent(dry_run=True)
    pending = pending_reviews()
    assert pending[0]["name"] == "nordlicht_invoice.pdf"
    assert "numbers do not add up" in pending[0]["reasons"][0]


def test_feedback_review_corrects_fields_before_the_move(env, monkeypatch):
    fake_tablerag.install(monkeypatch, ingest=lambda doc: fake_tablerag.invoice_ingest(doc, total="1,482.00"))
    answers = iter(["e", "", "", "1428.00", "", "", "", "y"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    pipeline.run_agent(dry_run=False, collect_feedback=True, table_rag_db=env["db"])
    entry = _audit(env)[0]
    assert entry["invoice_fields"]["total_amount"] == 1428.0
    assert entry["invoice_check"]["reviewed_by"] == "human"
    assert pending_reviews() == []


def test_skipped_review_holds_file_in_place(env, monkeypatch):
    fake_tablerag.install(monkeypatch, ingest=lambda doc: fake_tablerag.invoice_ingest(doc, total="1,482.00"))
    answers = iter(["s", "s"])  # skip the review, skip the feedback question
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    pipeline.run_agent(dry_run=False, collect_feedback=True, table_rag_db=env["db"])
    assert env["pdf"].exists()
    assert not (env["tmp"] / "Organised").exists()
    assert _audit(env)[0]["action"] == "held"
    assert pending_reviews()[0]["path"] == str(env["pdf"])
    assert env["indexed"] == []


def test_flagged_invoice_without_feedback_is_held(env, monkeypatch):
    fake_tablerag.install(monkeypatch, ingest=lambda doc: fake_tablerag.invoice_ingest(doc, total="1,482.00"))
    pipeline.run_agent(dry_run=False, table_rag_db=env["db"])
    assert env["pdf"].exists()
    assert _audit(env)[0]["action"] == "held"


def test_reader_enables_table_rag_fallback(env, monkeypatch):
    seen = {}

    def fake_asker(pdf, db, reader):
        seen.update(pdf=str(pdf), reader=reader)
        return lambda field, question: None

    monkeypatch.setattr(pipeline, "make_document_asker", fake_asker)
    pipeline.run_agent(dry_run=True, table_rag_db=env["db"], table_rag_reader="some/reader")
    assert seen == {"pdf": str(env["pdf"]), "reader": "some/reader"}
    assert env["indexed"][0][0] == str(env["pdf"])  # indexed before asking


def test_no_reader_no_fallback(env, monkeypatch):
    monkeypatch.setattr(pipeline, "make_document_asker", lambda *a, **k: pytest.fail("should not ask"))
    pipeline.run_agent(dry_run=True)


def test_undo_returns_restored_and_reindexes(env):
    pipeline.run_agent(dry_run=False, table_rag_db=env["db"])
    env["indexed"].clear()
    commands.run_undo(env["db"])
    assert env["pdf"].exists()
    assert env["indexed"] == [(str(env["pdf"]), env["db"])]


def test_undo_without_log_returns_empty(env):
    assert undo_last_run() == []


class TestReports:
    def _seed(self):
        base = {"line_items": [{}], "reconciliation": {"status": "ok"}, "needs_review": False, "confidence": 1.0}
        append_extraction({"name": "a.pdf", "fields": {"vendor": "Acme", "invoice_id": "1", "currency": "EUR",
                                                        "total_amount": 119.0, "vat_rate": 0.19},
                           "net_amount": 100.0, "vat_amount": 19.0, **base})
        append_extraction({"name": "b.pdf", "fields": {"vendor": "Acme", "invoice_id": "2", "currency": "EUR",
                                                        "total_amount": 238.0, "vat_rate": 0.19},
                           "net_amount": 200.0, "vat_amount": 38.0, **base})
        append_extraction({"name": "c.pdf", "fields": {"vendor": "Bolt", "invoice_id": "3", "currency": "EUR",
                                                        "total_amount": 50.0, "vat_rate": None},
                           "net_amount": None, "vat_amount": None, **base, "needs_review": True})
        # a later run of a.pdf replaces the earlier record
        append_extraction({"name": "a.pdf", "fields": {"vendor": "Acme", "invoice_id": "1", "currency": "EUR",
                                                        "total_amount": 119.0, "vat_rate": 0.19},
                           "net_amount": 100.0, "vat_amount": 19.0, **base})

    def test_spend_by_vendor(self, env):
        self._seed()
        assert reports.spend_by_vendor() == [
            {"vendor": "Acme", "currency": "EUR", "invoices": 2, "total": 357.0, "unverified": 0},
            {"vendor": "Bolt", "currency": "EUR", "invoices": 1, "total": 50.0, "unverified": 1},
        ]

    def test_vat_summary(self, env):
        self._seed()
        assert reports.vat_summary() == [
            {"currency": "EUR", "vat_rate": "19%", "invoices": 2, "net": 300.0, "vat": 57.0, "total": 357.0},
            {"currency": "EUR", "vat_rate": "?", "invoices": 1, "net": 0.0, "vat": 0.0, "total": 50.0},
        ]

    def test_export_csv_and_json(self, env):
        self._seed()
        csv_path = reports.export_rows(reports.invoice_rows(), env["tmp"] / "out" / "invoices.csv")
        rows = list(csv.DictReader(open(csv_path)))
        assert [r["invoice_id"] for r in rows] == ["1", "2", "3"]
        json_path = reports.export_rows(reports.spend_by_vendor(), env["tmp"] / "spend.json")
        assert json.loads(json_path.read_text())[0]["vendor"] == "Acme"
        with pytest.raises(ValueError):
            reports.export_rows([], env["tmp"] / "x.txt")

    def test_run_report_prints_and_exports(self, env, capsys):
        self._seed()
        assert commands.run_report("spend-by-vendor", str(env["tmp"] / "s.csv")) == 0
        out = capsys.readouterr().out
        assert "Acme" in out and "Exported 2 row(s)" in out

    def test_empty_report(self, env, capsys):
        commands.run_report("invoices")
        assert "Nothing yet" in capsys.readouterr().out

    def test_review_report(self, env, monkeypatch):
        fake_tablerag.install(monkeypatch, ingest=lambda doc: fake_tablerag.invoice_ingest(doc, total="1,482.00"))
        pipeline.run_agent(dry_run=True)
        rows = reports.build_report("review")
        assert rows[0]["name"] == "nordlicht_invoice.pdf"


def test_clear_records_removes_duplicate_history(env):
    append_extraction({"name": "a.pdf", "path": "x", "fields": {"invoice_id": "1"}})
    from src.idp_store import clear_records
    assert clear_records() == 1
    assert load_extractions() == []
