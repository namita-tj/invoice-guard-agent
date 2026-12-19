"""Duplicate detection (src/duplicates.py) and its place in the pipeline."""

import json
import shutil

import pytest

from src.cli import pipeline
from src.duplicates import file_sha256, find_duplicates
from src.idp_store import pending_reviews
from tests.helpers import fake_tablerag

KEYS = [["vendor", "invoice_id"], ["vendor", "total_amount", "due_date"]]
FIELDS = {"vendor": "Nordlicht GmbH", "invoice_id": "INV-1", "total_amount": 1428.0, "due_date": "31/01/2027"}


def earlier(tmp_path, name="a.pdf", sha="x", fields=None, exists=True, doc_type="invoice"):
    path = tmp_path / name
    if exists:
        path.write_text("content")
    return {"name": name, "path": str(path), "sha256": sha, "doc_type": doc_type, "fields": fields or FIELDS}


class TestFindDuplicates:
    def test_identical_file_elsewhere(self, tmp_path):
        found = find_duplicates("invoice", {}, "abc", str(tmp_path / "copy.pdf"),
                                [earlier(tmp_path, sha="abc", fields={})], KEYS)
        assert found == [{"name": "a.pdf", "path": str(tmp_path / "a.pdf"), "reason": "identical file"}]

    def test_same_vendor_and_number_in_a_different_file(self, tmp_path):
        found = find_duplicates("invoice", dict(FIELDS), "new", str(tmp_path / "resent.pdf"),
                                [earlier(tmp_path)], KEYS)
        assert found[0]["reason"] == "same vendor, invoice id"

    def test_second_key_matches(self, tmp_path):
        fields = {**FIELDS, "invoice_id": None}
        found = find_duplicates("invoice", fields, "new", str(tmp_path / "b.pdf"), [earlier(tmp_path)], KEYS)
        assert found[0]["reason"] == "same vendor, total amount, due date"

    def test_normalisation(self, tmp_path):
        fields = {**FIELDS, "vendor": "  nordlicht   gmbh. ", "total_amount": 1428.001}
        assert find_duplicates("invoice", fields, "new", str(tmp_path / "b.pdf"), [earlier(tmp_path)], KEYS)

    def test_rerun_of_the_same_file_is_not_a_duplicate(self, tmp_path):
        record = earlier(tmp_path, sha="abc")
        assert find_duplicates("invoice", dict(FIELDS), "abc", record["path"], [record], KEYS) == []

    def test_moved_file_is_not_a_duplicate(self, tmp_path):
        record = earlier(tmp_path, sha="abc", exists=False)  # the agent moved it away since
        assert find_duplicates("invoice", dict(FIELDS), "abc", str(tmp_path / "Organised" / "a.pdf"),
                               [record], KEYS) == []

    def test_different_invoices_are_not_duplicates(self, tmp_path):
        fields = {**FIELDS, "invoice_id": "INV-2", "total_amount": 99.0}
        assert find_duplicates("invoice", fields, "new", str(tmp_path / "b.pdf"), [earlier(tmp_path)], KEYS) == []

    def test_incomplete_key_never_matches(self, tmp_path):
        fields = {"vendor": "Nordlicht GmbH", "invoice_id": None, "total_amount": None, "due_date": None}
        assert find_duplicates("invoice", fields, "new", str(tmp_path / "b.pdf"), [earlier(tmp_path)], KEYS) == []

    def test_other_document_types_are_ignored(self, tmp_path):
        record = earlier(tmp_path, doc_type="receipt")
        assert find_duplicates("invoice", dict(FIELDS), "new", str(tmp_path / "b.pdf"), [record], KEYS) == []

    def test_reported_once_per_earlier_document(self, tmp_path):
        record = earlier(tmp_path)
        assert len(find_duplicates("invoice", dict(FIELDS), "n", str(tmp_path / "b.pdf"), [record, record], KEYS)) == 1

    def test_sha256(self, tmp_path):
        (tmp_path / "f").write_bytes(b"abc")
        assert file_sha256(tmp_path / "f").startswith("ba7816bf")
        assert file_sha256(tmp_path / "missing") is None


@pytest.fixture
def env(tmp_path, monkeypatch):
    desktop = tmp_path / "Desktop"
    desktop.mkdir()
    monkeypatch.setattr("src.actor.ORGANISED_ROOT", tmp_path / "Organised")
    monkeypatch.setattr("src.actor.MOVES_LOG", tmp_path / "logs" / "moves.log")
    monkeypatch.setattr("src.memory.MEMORY_FILE", tmp_path / "memory.json")
    monkeypatch.setattr("src.classifier._call_llm", lambda _: {"category": "Documents", "subcategory": "invoice",
                                                               "confidence": 0.95})
    monkeypatch.setattr(pipeline, "index_document", lambda path, db: {"status": "added", "doc_id": "x", "path": str(path),
                                                                  "db": db, "tables": 2, "rows": 7})
    fake_tablerag.install(monkeypatch)
    return {"desktop": desktop, "tmp": tmp_path, "mp": monkeypatch}


def _run(env, paths, **kwargs):
    obs = [{"name": p.name, "path": str(p), "extension": p.suffix, "size_bytes": p.stat().st_size} for p in paths]
    env["mp"].setattr(pipeline, "observe_desktop", lambda path=None: [dict(o) for o in obs])
    pipeline.run_agent(**kwargs)


def _audit(env):
    return [json.loads(line) for line in (env["tmp"] / "logs" / "moves.log").read_text().splitlines()]


def test_copy_in_the_same_run_is_flagged(env):
    first = env["desktop"] / "nordlicht_invoice.pdf"
    first.write_bytes(b"%PDF fake invoice")
    copy = env["desktop"] / "nordlicht_invoice_copy.pdf"
    shutil.copy(first, copy)
    _run(env, [first, copy], dry_run=True)
    pending = pending_reviews()
    assert [p["name"] for p in pending] == ["nordlicht_invoice_copy.pdf"]
    assert pending[0]["reasons"] == ["possible duplicate of nordlicht_invoice.pdf (identical file)"]


def test_resent_invoice_in_a_later_run_is_flagged(env, monkeypatch):
    first = env["desktop"] / "nordlicht_invoice.pdf"
    first.write_bytes(b"%PDF first version")
    _run(env, [first], dry_run=False)
    resent = env["desktop"] / "nordlicht_invoice_resent.pdf"
    resent.write_bytes(b"%PDF a different file, same invoice")
    _run(env, [resent], dry_run=False)
    entries = _audit(env)
    assert entries[0]["invoice_check"]["duplicate_of"] == []
    assert entries[1]["invoice_check"]["duplicate_of"] == ["nordlicht_invoice.pdf"]
    assert entries[1]["invoice_check"]["needs_review"] is True
    assert "same vendor, invoice id" in entries[1]["invoice_check"]["review_reasons"][0]


def test_dry_run_then_live_run_is_not_a_duplicate(env):
    first = env["desktop"] / "nordlicht_invoice.pdf"
    first.write_bytes(b"%PDF once")
    _run(env, [first], dry_run=True)
    _run(env, [first], dry_run=False)
    assert _audit(env)[0]["invoice_check"]["duplicate_of"] == []
    assert pending_reviews() == []


def test_duplicates_in_reports(env):
    from src.reports import build_report

    first = env["desktop"] / "a_invoice.pdf"
    first.write_bytes(b"%PDF one")
    second = env["desktop"] / "b_invoice.pdf"
    second.write_bytes(b"%PDF two")
    _run(env, [first, second], dry_run=True)
    rows = {r["name"]: r for r in build_report("invoices")}
    assert rows["a_invoice.pdf"]["duplicate_of"] == ""
    assert rows["b_invoice.pdf"]["duplicate_of"] == "a_invoice.pdf"
