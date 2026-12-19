"""Agents: Markdown definitions, the runtime's guarantees, the four agents and their pipeline wiring.

A scripted model replays exact tool calls, so every guarantee is tested without a real LLM.
"""

import json
from datetime import date

import pytest
from langchain_core.messages import AIMessage

from extractors import engine
from src.agents import pipeline as agents
from src.agents.runtime import (
    AgentContext,
    AgentError,
    ScriptedModel,
    call,
    get_agent,
    load_agents,
    parse_agent,
    run,
)
from src.cli import commands, pipeline
from src.idp_store import append_extraction


def say(text):
    return AIMessage(content=text)


def act(*calls):
    return AIMessage(content="", tool_calls=list(calls))


def tool_results(model) -> list[str]:
    """The tool results the model saw, in order."""
    return [m.content for m in model.seen[-1] if m.__class__.__name__ == "ToolMessage"]


@pytest.fixture(autouse=True)
def logs(tmp_path, monkeypatch):
    monkeypatch.setattr("src.actor.MOVES_LOG", tmp_path / "logs" / "moves.log")
    monkeypatch.setattr("src.actor.ORGANISED_ROOT", tmp_path / "Organised")
    monkeypatch.setattr("src.memory.MEMORY_FILE", tmp_path / "memory.json")
    return tmp_path / "logs"


# ── definitions ────────────────────────────────────────────────────────────────

class TestDefinitions:
    def test_four_agents_with_roles(self):
        found = load_agents()
        assert set(found) == {"repair", "schema", "corpus", "action"}
        assert all(spec.role and spec.trigger and spec.instructions for spec in found.values())
        assert found["corpus"].writes == "none" and found["action"].requires_approval

    def test_missing_front_matter(self):
        with pytest.raises(AgentError, match="front matter"):
            parse_agent("just text")

    def test_missing_role(self):
        with pytest.raises(AgentError, match="role"):
            parse_agent("---\nname: x\ntrigger: t\ntools: [show_problem]\n---\nhi")

    def test_unknown_tool(self):
        with pytest.raises(AgentError, match="unknown tools"):
            parse_agent("---\nname: x\nrole: r\ntrigger: t\ntools: [delete_everything]\n---\nhi")

    def test_tool_that_writes_more_than_allowed(self):
        with pytest.raises(AgentError, match="writes outbox"):
            parse_agent("---\nname: x\nrole: r\ntrigger: t\ntools: [draft_email]\nwrites: none\n---\nhi")

    def test_readme_is_not_an_agent(self, tmp_path):
        (tmp_path / "README.md").write_text("# docs")
        assert load_agents(tmp_path) == {}


# ── runtime guarantees ─────────────────────────────────────────────────────────

class TestRuntime:
    def test_tools_outside_the_list_are_refused(self):
        model = ScriptedModel([act(call("draft_email", to="x", subject="s", body="b")), say("ok")])
        result = run(get_agent("corpus"), "question", AgentContext(), model=model)
        assert "may not use 'draft_email'" in result.steps[0]["result"]

    def test_writes_need_approval(self, tmp_path):
        model = ScriptedModel([act(call("draft_email", to="a@b.c", subject="Hi", body="Body")), say("done")])
        ctx = AgentContext(approve=lambda tool, args: False, outbox=tmp_path / "out")
        result = run(get_agent("action"), "task", ctx, model=model)
        assert result.steps[0]["result"].startswith("declined")
        assert not (tmp_path / "out").exists()

    def test_step_limit(self):
        model = ScriptedModel([act(call("list_documents"))] * 20)
        result = run(get_agent("corpus"), "loop forever", AgentContext(), model=model)
        assert result.status == "max_steps" and len(result.steps) == get_agent("corpus").max_steps

    def test_unreachable_model(self):
        class Down:
            def bind_tools(self, tools):
                return self

            def invoke(self, messages):
                raise ConnectionError("refused")

        result = run(get_agent("corpus"), "q", AgentContext(), model=Down())
        assert result.status == "unavailable"
        with pytest.raises(agents.AgentsUnavailable):
            agents.ask("q", model=Down())

    def test_bad_arguments_are_reported_not_raised(self):
        model = ScriptedModel([act(call("get_document", nonsense=1)), say("sorry")])
        result = run(get_agent("corpus"), "q", AgentContext(), model=model)
        assert result.steps[0]["result"].startswith("error: wrong arguments")

    def test_runs_are_logged(self, logs):
        run(get_agent("corpus"), "q", AgentContext(), model=ScriptedModel([say("answer")]))
        entry = json.loads((logs / "agents.jsonl").read_text().splitlines()[-1])
        assert entry["agent"] == "corpus" and entry["status"] == "done"

    def test_no_tool_writes_memory(self):
        from src.agents.runtime import TOOLS

        assert not any("memory" in name for name in TOOLS)


# ── repair agent ───────────────────────────────────────────────────────────────

def invoice_document(total="1,428.00", tables=True):
    from src.tables import tables_from_ingest
    from tests.helpers.fake_tablerag import invoice_ingest

    tables_ = tables_from_ingest(invoice_ingest(total=total)) if tables else []
    text = ("Invoice No: INV-2026-001\nSubtotal 1,200.00\nVAT 19% 228.00\n"
            f"Total Due {total}\nVendor: Nordlicht GmbH")
    return tables_, text


def repair_case(total="1,428.00", tables=True):
    from extractors.invoice import extract_invoice_fields
    from extractors.invoice_tables import build_invoice_record

    tables_, text = invoice_document(total, tables)
    regex = {**extract_invoice_fields(""), "invoice_id": "INV-2026-001"}  # the text reader found only the number
    classification = {"invoice_extraction": build_invoice_record(regex, tables_), "invoice_fields": regex}
    return classification, tables_, text


class TestRepairAgent:
    def test_fixes_a_misread_document_with_printed_values(self):
        classification, tables, text = repair_case(tables=False)  # e.g. a borderless PDF: no tables
        assert agents.needs_repair(classification["invoice_extraction"])
        model = ScriptedModel([
            act(call("show_problem")),
            act(call("search_text", query="total")),
            act(call("try_values", values={"total_amount": "1,428.00", "net_amount": "1,200.00",
                                           "vat_amount": "228.00"})),
            act(call("propose_fix", values={"total_amount": "1,428.00", "net_amount": "1,200.00",
                                            "vat_amount": "228.00"},
                     explanation="The totals are printed as text lines, not in a table.")),
            say("Fixed: totals read from the text."),
        ])
        outcome = agents.repair_document({"name": "inv.pdf"}, classification, tables, text, model=model)
        record = classification["invoice_extraction"]
        assert outcome["fixed"] and record["needs_review"] is False
        assert record["fields"]["total_amount"] == 1428.0 and record["reconciliation"]["status"] == "ok"
        assert record["field_sources"]["total_amount"] == {"method": "agent", "agent": "repair"}
        assert classification["invoice_fields"]["total_amount"] == 1428.0
        assert '"accepted": true' in tool_results(model)[2]

    def test_rejects_values_that_are_not_printed(self):
        classification, tables, text = repair_case(tables=False)
        model = ScriptedModel([
            act(call("propose_fix", values={"total_amount": "1,500.00"}, explanation="looks right")),
            say("I could not fix it."),
        ])
        outcome = agents.repair_document({"name": "inv.pdf"}, classification, tables, text, model=model)
        assert not outcome["fixed"] and classification["invoice_extraction"]["needs_review"] is True
        assert "not printed in the document" in tool_results(model)[0]

    def test_does_not_paper_over_a_genuinely_wrong_invoice(self):
        classification, tables, text = repair_case(total="1,482.00")  # printed total is wrong
        model = ScriptedModel([
            # 1,428.00 would make the arithmetic pass, but it is not printed anywhere
            act(call("propose_fix", values={"total_amount": "1,428.00"}, explanation="sum of net and VAT")),
            say("The printed total 1,482.00 disagrees with net + VAT (1,428.00). A person should check it."),
        ])
        outcome = agents.repair_document({"name": "inv.pdf"}, classification, tables, text.replace(
            "1,428.00", "1,482.00"), model=model)
        assert not outcome["fixed"]
        assert classification["invoice_extraction"]["needs_review"] is True
        assert "1,482.00 disagrees" in classification["invoice_extraction"]["agent"]["explanation"]

    def test_unknown_fields_are_rejected(self):
        classification, tables, text = repair_case(tables=False)
        model = ScriptedModel([act(call("try_values", values={"discount": "5"})), say("no")])
        agents.repair_document({"name": "inv.pdf"}, classification, tables, text, model=model)
        assert "discount" in tool_results(model)[0]

    def test_verify_goal_requires_the_checks_to_run(self):
        classification, tables, text = repair_case(tables=False)
        record = classification["invoice_extraction"]
        record["fields"]["total_amount"] = 1428.0  # required fields present, nothing to check against
        record.update(needs_review=False, review_reasons=[])
        assert agents.repair_goal(record) == "verify"
        model = ScriptedModel([
            act(call("propose_fix", values={"vendor": "Nordlicht GmbH"}, explanation="vendor")),  # checks still idle
            act(call("propose_fix", values={"net_amount": "1,200.00", "vat_amount": "228.00"}, explanation="totals")),
            say("Verified."),
        ])
        outcome = agents.repair_document({"name": "inv.pdf"}, classification, tables, text, model=model)
        assert '"checks_did_not_run": true' in tool_results(model)[0]
        assert outcome["fixed"] and record["reconciliation"]["status"] == "ok"

    def test_documents_that_are_fine_are_left_alone(self):
        classification, tables, text = repair_case()
        assert agents.repair_document({"name": "inv.pdf"}, classification, tables, text,
                                      model=ScriptedModel([])) is None

    def test_duplicates_alone_are_not_repaired(self):
        classification, tables, text = repair_case()
        record = classification["invoice_extraction"]
        record.update(needs_review=True, review_reasons=["possible duplicate of a.pdf (identical file)"])
        assert not agents.needs_repair(record)


# ── schema agent ───────────────────────────────────────────────────────────────

DELIVERY_NOTE = """\
doc_type: delivery_note
title: Delivery note
fields:
  note_no: {type: text, required: true}
  supplier: {type: text}
label_rules:
  - {field: note_no, starts: [delivery note no, lieferschein nr]}
  - {field: supplier, starts: [supplier, lieferant]}
line_items:
  columns:
    description: {words: [article, artikel]}
    quantity: {type: money, words: [qty, menge]}
  require_any: [quantity]
  label_role: description
duplicate_keys:
  - [supplier, note_no]
"""


def delivery_tables():
    def table(table_id, headers, rows):
        return {"table_id": table_id, "title": "", "context": "", "headers": headers, "pages": [1], "source": "csv",
                "rows": [{"row_id": f"{table_id}:r{i}", "page": 1, "label": r[0], "cells": dict(zip(headers, r, strict=True))}
                         for i, r in enumerate(rows, 1)]}

    return [table("dn:t1", ["Delivery note no", "LS-77"], [["Supplier", "Nordlicht GmbH"]]),
            table("dn:t2", ["Article", "Qty"], [["Screws", "100"], ["Bolts", "40"]])]


class TestSchemaAgent:
    def test_drafts_a_tested_schema(self, tmp_path):
        model = ScriptedModel([
            act(call("list_schemas")),
            act(call("test_schema", yaml_text=DELIVERY_NOTE)),
            act(call("save_schema_draft", yaml_text=DELIVERY_NOTE)),
            say("Drafted delivery_note: finds the note number, supplier and 2 items."),
        ])
        outcome = agents.draft_schema({"name": "lieferschein.pdf"}, delivery_tables(), "", model=model,
                                      drafts_dir=tmp_path)
        assert outcome["draft"] == str(tmp_path / "delivery_note.yaml")
        tested = json.loads(tool_results(model)[1])
        assert tested["fields_found"] == {"note_no": "LS-77", "supplier": "Nordlicht GmbH"}
        assert tested["line_items"] == 2
        assert "delivery_note" not in engine.load_schemas()  # a draft is not active

    def test_rejects_unknown_checks_and_existing_types(self, tmp_path):
        bad = DELIVERY_NOTE + "checks: [transfer_money]\n"
        model = ScriptedModel([act(call("save_schema_draft", yaml_text=bad)),
                               act(call("save_schema_draft", yaml_text=DELIVERY_NOTE.replace(
                                   "delivery_note", "invoice"))), say("gave up")])
        agents.draft_schema({"name": "x.pdf"}, delivery_tables(), "", model=model, drafts_dir=tmp_path)
        results = tool_results(model)
        assert "transfer_money" in results[0] and "already has an active schema" in results[1]
        assert not list(tmp_path.glob("*.yaml"))

    def test_approval_activates_the_draft(self, tmp_path, monkeypatch):
        import shutil

        schemas = tmp_path / "schemas"
        shutil.copytree(engine.SCHEMA_DIR, schemas, ignore=shutil.ignore_patterns("drafts"))
        drafts = tmp_path / "drafts"
        drafts.mkdir()
        (drafts / "delivery_note.yaml").write_text(DELIVERY_NOTE)
        monkeypatch.setattr(engine, "SCHEMA_DIR", schemas)
        monkeypatch.setattr("src.agents.tools.SCHEMA_DRAFTS", drafts)
        monkeypatch.setattr("builtins.input", lambda prompt="": "y")
        engine.load_schemas.cache_clear()
        try:
            assert commands.approve_schema("delivery_note") == 0
            assert "delivery_note" in engine.load_schemas()
        finally:
            monkeypatch.undo()
            engine.load_schemas.cache_clear()


# ── corpus and action agents, payment matching ─────────────────────────────────

def seed_documents():
    append_extraction({"name": "nordlicht.pdf", "doc_type": "invoice", "line_items": [], "needs_review": False,
                       "fields": {"vendor": "Nordlicht GmbH", "invoice_id": "INV-1", "total_amount": 1428.0,
                                  "currency": "EUR", "due_date": "20.12.2026"}})
    append_extraction({"name": "acme.pdf", "doc_type": "invoice", "line_items": [], "needs_review": True,
                       "review_reasons": ["numbers do not add up: net + VAT = total"],
                       "fields": {"vendor": "Acme Tools AG", "invoice_id": "INV-2", "total_amount": 99.0,
                                  "currency": "EUR", "due_date": "18.12.2026"}})
    append_extraction({"name": "helix.pdf", "doc_type": "invoice", "line_items": [], "needs_review": False,
                       "fields": {"vendor": "Helix Software GmbH", "invoice_id": "INV-3", "total_amount": 50.0,
                                  "currency": "EUR", "due_date": "01.03.2027"}})
    append_extraction({"name": "kontoauszug.pdf", "doc_type": "bank_statement", "fields": {}, "line_items": [
        {"date": "05.12.2026", "description": "Ueberweisung Nordlicht GmbH INV-1", "debit": 1428.0, "credit": None},
        {"date": "06.12.2026", "description": "Kartenzahlung", "debit": 50.0, "credit": None},
        {"date": "07.12.2026", "description": "Gehalt", "debit": None, "credit": 3000.0}]})


class TestMatching:
    def test_paid_possible_unpaid(self):
        from src.matching import match_payments

        seed_documents()
        rows = {r["invoice"]: r for r in match_payments()}
        assert rows["nordlicht.pdf"]["status"] == "paid" and rows["nordlicht.pdf"]["payment_date"] == "05.12.2026"
        assert rows["helix.pdf"]["status"] == "possible"  # right amount, nothing names Helix
        assert rows["acme.pdf"]["status"] == "unpaid"

    def test_each_payment_settles_one_invoice(self):
        from src.matching import match_payments

        seed_documents()
        append_extraction({"name": "nordlicht_copy.pdf", "doc_type": "invoice", "line_items": [],
                           "fields": {"vendor": "Nordlicht GmbH", "invoice_id": "INV-9", "total_amount": 1428.0}})
        rows = {r["invoice"]: r["status"] for r in match_payments()}
        assert sorted(rows[n] for n in ("nordlicht.pdf", "nordlicht_copy.pdf")) == ["paid", "unpaid"]

    def test_payments_report(self):
        from src.reports import build_report

        seed_documents()
        assert len(build_report("payments")) == 3


class TestCorpusAgent:
    def test_answers_from_tools(self):
        seed_documents()
        model = ScriptedModel([act(call("match_payments")), say("Acme Tools AG (INV-2, 99.00 EUR) is unpaid.")])
        result = agents.ask("Which invoices are unpaid?", model=model)
        assert result.status == "done" and "unpaid" in result.answer
        assert '"status": "unpaid"' in tool_results(model)[0]

    def test_cli(self, capsys):
        seed_documents()
        assert commands.run_ask("q", model=ScriptedModel([act(call("run_report", name="payments")), say("All good.")])) == 0
        assert "All good." in capsys.readouterr().out


class TestActionAgent:
    def script(self):
        return ScriptedModel([
            act(call("list_open_invoices")),
            act(call("create_reminder", invoice="acme.pdf", due_date="18.12.2026", note="Acme Tools AG, 99.00 EUR")),
            act(call("draft_email", to="accounts@acme.example", subject="Invoice INV-2 total",
                     body="The total does not match net plus VAT. Could you check it?")),
            say("Prepared 1 reminder and 1 email draft."),
        ])

    def test_prepares_reminders_and_drafts_after_approval(self, tmp_path):
        seed_documents()
        asked = []
        model = self.script()
        result = agents.prepare_actions(lambda tool, args: asked.append(tool) or True, outbox=tmp_path,
                                        model=model, today=date(2026, 12, 15))
        assert asked == ["create_reminder", "draft_email"]
        open_invoices = json.loads(tool_results(model)[0])
        assert {r["invoice"]: r["days_until_due"] for r in open_invoices} == {"acme.pdf": 3, "helix.pdf": 76}
        ics = (tmp_path / "reminder_acme_pdf.ics").read_text()
        assert "DTSTART;VALUE=DATE:20261218" in ics
        assert (tmp_path / "email_Invoice_INV_2_total.txt").read_text().startswith("To: accounts@acme.example")
        assert len(result.data["written"]) == 2

    def test_declined_actions_write_nothing(self, tmp_path, monkeypatch, capsys):
        seed_documents()
        monkeypatch.setattr("builtins.input", lambda prompt="": "n")
        assert commands.run_actions(str(tmp_path / "out"), model=self.script()) == 0
        assert not (tmp_path / "out").exists() or not list((tmp_path / "out").iterdir())
        assert "0 file(s) written" in capsys.readouterr().out


# ── end to end: a real borderless PDF repaired inside the pipeline ─────────────

def test_pipeline_verifies_a_borderless_invoice(tmp_path, monkeypatch, capsys):
    """Without ruled tables the totals are found in the text, but the checks cannot run: the repair
    agent finds the printed net and VAT, and the invoice becomes verified."""
    pytest.importorskip("tablerag.ingest.structured", reason="table-rag is not installed")
    import random

    from benchmark.generate import make_invoice, render

    for seed in range(200):  # an English invoice whose totals table table-rag cannot see
        doc = make_invoice(random.Random(seed), 0, "en", "pdf_borderless", None)
        if doc.layout.startswith("kv/totals-in-table"):
            break
    doc.file = "borderless.pdf"
    render(doc, tmp_path)
    path = tmp_path / doc.file
    truth = doc.truth
    file_obs = {"name": path.name, "path": str(path), "extension": ".pdf", "size_bytes": path.stat().st_size}
    monkeypatch.setattr(pipeline, "observe_desktop", lambda path=None: [dict(file_obs)])
    monkeypatch.setattr("src.classifier._call_llm", lambda _: None)

    def money(value):
        return f"{value:,.2f}"

    values = {"total_amount": money(truth["total_amount"]), "net_amount": money(truth["net_amount"]),
              "vat_amount": money(truth["vat_amount"])}
    model = ScriptedModel([act(call("show_problem")), act(call("search_text", query="Total")),
                           act(call("propose_fix", values=values, explanation="Totals table has no ruling.")),
                           say("Read the totals from the text.")])
    pipeline.run_agent(dry_run=True, use_agents=True, agent_model=model)
    out = capsys.readouterr().out
    assert "Repair agent fixed it" in out
    from src.idp_store import load_extractions

    record = load_extractions()[0]
    assert record["fields"]["total_amount"] == truth["total_amount"]
    assert record["reconciliation"]["status"] == "ok" and record["agent"]["fixed"] is True
    assert record["net_amount"] == truth["net_amount"] and record["vat_amount"] == truth["vat_amount"]
