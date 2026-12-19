"""Bank statements, payslips and receipts through the organiser pipeline (main.py)."""

import csv
import json

import pytest

from src import reports
from src.cli import extraction, pipeline
from src.idp_store import load_extractions, pending_reviews

ROWS = [["Date", "Description", "Debit", "Credit", "Balance"],
        ["", "Opening balance", "", "", "1,000.00"],
        ["01.03.2026", "Salary", "", "2,500.00", "3,500.00"],
        ["02.03.2026", "Rent", "1,200.00", "", "2,300.00"],
        ["", "Closing balance", "", "", "2,300.00"]]


@pytest.fixture
def env(tmp_path, monkeypatch):
    desktop = tmp_path / "Desktop"
    desktop.mkdir()
    monkeypatch.setattr("src.actor.ORGANISED_ROOT", tmp_path / "Organised")
    monkeypatch.setattr("src.actor.MOVES_LOG", tmp_path / "logs" / "moves.log")
    monkeypatch.setattr("src.memory.MEMORY_FILE", tmp_path / "memory.json")
    monkeypatch.setattr("src.classifier._call_llm", lambda _: None)
    indexed = []
    monkeypatch.setattr(pipeline, "index_document", lambda path, db: indexed.append(str(path)) or {
        "status": "added", "doc_id": "x", "path": str(path), "db": db, "tables": 1, "rows": 1})
    return {"desktop": desktop, "tmp": tmp_path, "indexed": indexed, "monkeypatch": monkeypatch}


def _run(env, files, **kwargs):
    observations = [{"name": f.name, "path": str(f), "extension": f.suffix, "size_bytes": f.stat().st_size}
                    for f in files]
    env["monkeypatch"].setattr(pipeline, "observe_desktop", lambda path=None: [dict(o) for o in observations])
    pipeline.run_agent(**kwargs)


def _csv(path, rows):
    with open(path, "w", newline="") as handle:
        csv.writer(handle).writerows(rows)
    return path


def test_bank_statement_csv_is_extracted_and_audited(env):
    statement = _csv(env["desktop"] / "statement_march.csv", ROWS)
    _run(env, [statement], dry_run=False)
    entry = json.loads((env["tmp"] / "logs" / "moves.log").read_text().splitlines()[0])
    assert entry["document_check"]["doc_type"] == "bank_statement"
    assert entry["document_check"]["status"] == "ok"
    assert entry["document_fields"]["closing_balance"] == 2300.0
    assert entry["is_sensitive"] is True  # bank statements are sensitive by schema
    record = load_extractions()[0]
    assert record["doc_type"] == "bank_statement" and len(record["line_items"]) == 2


def test_broken_statement_goes_to_review(env):
    rows = [r[:] for r in ROWS]
    rows[-1][-1] = "2,400.00"
    _run(env, [_csv(env["desktop"] / "statement.csv", rows)], dry_run=True)
    pending = pending_reviews()
    assert pending[0]["doc_type"] == "bank_statement"
    assert "opening + credits - debits = closing" in pending[0]["reasons"][0]


def test_feedback_review_for_other_types(env, monkeypatch):
    rows = [r[:] for r in ROWS]
    rows[-1][-1] = "2,400.00"
    answers = iter(["e", "", "", "", "", "2300", "", "", "", "y"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    _run(env, [_csv(env["desktop"] / "statement.csv", rows)], dry_run=False, collect_feedback=True)
    entry = json.loads((env["tmp"] / "logs" / "moves.log").read_text().splitlines()[0])
    assert entry["document_check"]["reviewed_by"] == "human"
    assert entry["document_fields"]["closing_balance"] == 2300.0
    assert pending_reviews() == []


def test_documents_report_covers_every_type(env):
    _run(env, [_csv(env["desktop"] / "statement.csv", ROWS)], dry_run=True)
    rows = reports.build_report("documents")
    assert rows[0]["doc_type"] == "bank_statement"
    assert (rows[0]["key_figure"], rows[0]["value"], rows[0]["check"]) == ("closing_balance", 2300.0, "ok")
    assert reports.build_report("invoices") == []  # other types stay out of invoice reports


@pytest.mark.parametrize("classification,expected", [
    ({"subcategory": "invoice"}, "invoice"),
    ({"subcategory": "Bank statement"}, "bank_statement"),
    ({"subcategory": "", "entities": {"document_type": "payslip"}}, "payslip"),
    ({"subcategory": "Kassenbon"}, "receipt"),
    ({"subcategory": "lohnabrechnung"}, "payslip"),
    ({"subcategory": "contract"}, None),
    ({"entities": {"document_type": "unknown"}}, None),
])
def test_document_type_mapping(classification, expected):
    assert extraction.document_type(classification) == expected
