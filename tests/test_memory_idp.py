"""Vendor profiles and learned labels (src/idp_memory.py), and how the pipeline uses them."""

import json

import pytest

from extractors import engine
from src.cli import commands, extraction, pipeline
from src.idp_memory import Memory, learn_labels_from_corrections, mask, number_shape
from tests.helpers import fake_tablerag

IBAN_A = "DE89 3704 0044 0532 0130 00"
IBAN_B = "DE02 1203 0000 0000 2020 51"


def invoice(**changes):
    return {"vendor": "Nordlicht GmbH", "invoice_id": "INV-2026-001", "total_amount": 1428.0, "vat_rate": 0.19,
            "currency": "EUR", "iban": IBAN_A, **changes}


@pytest.fixture
def memory(tmp_path):
    return Memory(tmp_path / "memory.json")


class TestProfiles:
    def test_first_document_creates_a_profile_and_no_alerts(self, memory):
        assert memory.check("invoice", invoice()) == []
        assert memory.learn_document("invoice", invoice(), "a.pdf", "sha-a", "verified")
        profile = memory.profile("invoice", invoice())
        assert profile["fields"]["iban"]["value"] == IBAN_A and profile["amounts"]["count"] == 1

    def test_changed_iban_needs_review(self, memory):
        memory.learn_document("invoice", invoice(), "a.pdf", "sha-a", "verified")
        alerts = memory.check("invoice", invoice(iban=IBAN_B, invoice_id="INV-2026-002"))
        assert [(a["field"], a["severity"]) for a in alerts] == [("iban", "review")]
        assert "IBAN changed for Nordlicht GmbH" in alerts[0]["message"] and "DE02…2051" in alerts[0]["message"]

    def test_iban_formatting_is_not_a_change(self, memory):
        memory.learn_document("invoice", invoice(), "a.pdf", "sha-a", "verified")
        assert memory.check("invoice", invoice(iban=IBAN_A.replace(" ", "").lower())) == []

    def test_currency_change_needs_review_vat_change_is_a_note(self, memory):
        memory.learn_document("invoice", invoice(), "a.pdf", "sha-a", "verified")
        alerts = {a["field"]: a["severity"] for a in memory.check("invoice", invoice(currency="USD", vat_rate=0.07))}
        assert alerts == {"currency": "review", "vat_rate": "note"}

    def test_unusual_amount_is_a_note_after_three_documents(self, memory):
        for i, amount in enumerate((100.0, 120.0, 90.0)):
            memory.learn_document("invoice", invoice(total_amount=amount), f"{i}.pdf", f"sha{i}", "verified")
        alerts = memory.check("invoice", invoice(total_amount=1000.0))
        assert [(a["field"], a["severity"]) for a in alerts] == [("total_amount", "note")]

    def test_invoice_number_format(self, memory):
        for i in range(2):
            memory.learn_document("invoice", invoice(invoice_id=f"INV-2026-00{i}"), f"{i}.pdf", f"s{i}", "verified")
        assert number_shape("INV-2026-361") == "AAA-9999-999"
        alerts = memory.check("invoice", invoice(invoice_id="2026/77"))
        assert [a["field"] for a in alerts] == ["invoice_id"] and alerts[0]["severity"] == "note"

    def test_rerun_is_not_another_confirmation(self, memory):
        assert memory.learn_document("invoice", invoice(), "a.pdf", "sha-a", "verified")
        assert not memory.learn_document("invoice", invoice(), "a.pdf", "sha-a", "verified")
        assert memory.profile("invoice", invoice())["fields"]["iban"]["confirmed"] == 1

    def test_human_confirmed_change_replaces_the_value_and_keeps_history(self, memory):
        memory.learn_document("invoice", invoice(), "a.pdf", "sha-a", "verified")
        memory.learn_document("invoice", invoice(iban=IBAN_B), "b.pdf", "sha-b", "human")
        field = memory.profile("invoice", invoice())["fields"]["iban"]
        assert field["value"] == IBAN_B and field["confirmed"] == 1 and field["previous"][0]["value"] == IBAN_A
        assert memory.check("invoice", invoice(iban=IBAN_B)) == []

    def test_only_verified_documents_and_people_can_write(self, memory):
        with pytest.raises(ValueError):
            memory.learn_document("invoice", invoice(), "a.pdf", "sha", "agent")

    def test_sensitive_types_are_not_profiled(self, memory):
        assert not memory.learn_document("payslip", {"employer": "X"}, "p.pdf", "s", "verified")
        assert not memory.learn_document("bank_statement", {"iban": IBAN_A}, "b.pdf", "s", "verified")

    def test_persistence_forget_and_broken_files(self, tmp_path):
        path = tmp_path / "m.json"
        first = Memory(path)
        first.learn_document("invoice", invoice(), "a.pdf", "sha", "verified")
        first.save()
        again = Memory(path)
        assert again.profile("invoice", invoice())
        assert again.forget_vendor("nordlicht gmbh") == ["invoice:nordlicht gmbh"]
        path.write_text("{ not json")
        assert Memory(path).data == {"vendors": {}, "labels": {}}

    def test_summary_masks_ibans(self, memory):
        memory.learn_document("invoice", invoice(), "a.pdf", "sha", "verified")
        text = memory.summary()
        assert "Nordlicht GmbH" in text and "DE89…3000" in text and "0532" not in text
        assert mask("DE89370400440532013000") == "DE89…3000"


class TestLearnedLabels:
    def table(self):
        headers = ["Item", "Amount"]
        rows = [["Consulting", "1,200.00"], ["Endbetrag", "1,428.00"]]
        return [{"table_id": "d:t1", "title": "", "context": "", "headers": headers, "pages": [1], "source": "csv",
                 "rows": [{"row_id": f"d:t1:r{i}", "page": 1, "label": r[0], "cells": dict(zip(headers, r, strict=True))}
                          for i, r in enumerate(rows, 1)]}]

    def test_two_corrections_activate_a_label(self, memory):
        schema = engine.get_schema("invoice")
        assert engine.match_label(schema, "Zahlbetrag") is None  # a word no schema rule knows
        tables = self.table()
        tables[0]["rows"][1]["cells"]["Item"] = "Zahlbetrag"
        for name in ("a.pdf", "b.pdf"):
            assert learn_labels_from_corrections(memory, "invoice", tables, {"total_amount": "1.428,00"}, name) == [
                ("Zahlbetrag", "total_amount")]
        assert memory.learned_labels() == {"invoice": {"zahlbetrag": "total_amount"}}
        engine.LEARNED_LABELS = memory.learned_labels()
        assert engine.match_label(schema, "Zahlbetrag") == "total_amount"

    def test_one_correction_is_not_enough_and_same_document_counts_once(self, memory):
        tables = self.table()
        tables[0]["rows"][1]["cells"]["Item"] = "Zahlbetrag"
        learn_labels_from_corrections(memory, "invoice", tables, {"total_amount": "1,428.00"}, "a.pdf")
        learn_labels_from_corrections(memory, "invoice", tables, {"total_amount": "1,428.00"}, "a.pdf")
        assert memory.learned_labels() == {"invoice": {}}

    def test_labels_the_schema_knows_are_not_learned(self, memory):
        tables = self.table()  # "Endbetrag" is already a total rule
        assert learn_labels_from_corrections(memory, "invoice", tables, {"total_amount": "1,428.00"}, "a.pdf") == []

    def test_forget_label(self, memory):
        memory.learn_label("invoice", "Zahlbetrag", "total_amount", "a.pdf")
        assert memory.forget_label("zahlbetrag") and memory.data["labels"]["invoice"] == {}


# ── in the pipeline ────────────────────────────────────────────────────────────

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
    return {"desktop": desktop, "tmp": tmp_path, "mp": monkeypatch}


def _process(env, name, iban, invoice_no, **kwargs):
    fake_tablerag.install(env["mp"], ingest=lambda doc: fake_tablerag.invoice_ingest(doc, iban=iban,
                                                                                    invoice_no=invoice_no))
    path = env["desktop"] / name
    path.write_bytes(f"%PDF {name}".encode())
    obs = {"name": path.name, "path": str(path), "extension": ".pdf", "size_bytes": path.stat().st_size}
    env["mp"].setattr(pipeline, "observe_desktop", lambda path=None: [dict(obs)])
    pipeline.run_agent(**kwargs)
    return [json.loads(line) for line in (env["tmp"] / "logs" / "moves.log").read_text().splitlines()][-1]


def test_changed_iban_is_caught_and_a_person_can_accept_it(env, monkeypatch):
    first = _process(env, "nordlicht_jan.pdf", IBAN_A, "INV-2026-001", dry_run=False)
    assert first["invoice_check"]["needs_review"] is False
    assert Memory().profile("invoice", {"vendor": "Nordlicht GmbH"})["fields"]["iban"]["value"] == IBAN_A

    second = _process(env, "nordlicht_feb.pdf", IBAN_B, "INV-2026-002", dry_run=False)
    assert second["invoice_check"]["needs_review"] is True
    assert second["invoice_check"]["memory_alerts"][0].startswith("IBAN changed for Nordlicht GmbH")
    assert Memory().profile("invoice", {"vendor": "Nordlicht GmbH"})["fields"]["iban"]["value"] == IBAN_A

    answers = iter(["a", "y"])  # the person confirms the new bank details, then the category
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    third = _process(env, "nordlicht_mar.pdf", IBAN_B, "INV-2026-003", dry_run=False, collect_feedback=True)
    assert third["invoice_check"]["reviewed_by"] == "human"
    profile = Memory().profile("invoice", {"vendor": "Nordlicht GmbH"})
    assert profile["fields"]["iban"]["value"] == IBAN_B and profile["fields"]["iban"]["previous"]


def test_agent_fixes_do_not_teach_the_memory(env, tmp_path):
    record = {"doc_type": "invoice", "fields": {"vendor": "X", "total_amount": 5.0}, "needs_review": False,
              "reconciliation": {"status": "ok"}, "agent": {"fixed": True}}
    memory = Memory(tmp_path / "m.json")
    extraction.learn({"name": "a.pdf"}, {"invoice_extraction": record}, memory)
    assert memory.data["vendors"] == {}  # verified by its checks, but only a person may confirm an agent's fix


def test_memory_cli(env, capsys):
    _process(env, "nordlicht_jan.pdf", IBAN_A, "INV-2026-001", dry_run=False)
    assert commands.run_memory() == 0
    assert "Nordlicht GmbH [invoice]: 1 document(s)" in capsys.readouterr().out
    commands.run_memory(forget="Nordlicht GmbH")
    assert "Forgot invoice:nordlicht gmbh" in capsys.readouterr().out
    assert Memory().data["vendors"] == {}
