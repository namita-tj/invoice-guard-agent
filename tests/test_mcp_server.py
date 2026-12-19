"""The MCP server, driven through a real in-memory MCP client."""

import asyncio
import json

import pytest
from mcp.client import Client

from src import llm, mcp_server
from src.idp_memory import Memory
from src.idp_store import append_review
from tests.helpers import fake_tablerag
from tests.test_agents import ScriptedModel, act, call, say

IBAN = "DE89370400440532013000"


@pytest.fixture
def env(tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    docs.mkdir()
    monkeypatch.setattr("src.actor.MOVES_LOG", tmp_path / "logs" / "moves.log")
    monkeypatch.setattr("src.idp_memory.MEMORY_PATH", tmp_path / "memory.json")
    monkeypatch.setattr("src.classifier._call_llm", lambda _: {"category": "Documents", "subcategory": "invoice",
                                                               "confidence": 0.95})
    fake_tablerag.install(monkeypatch, ingest=lambda doc: fake_tablerag.invoice_ingest(doc, iban=IBAN,
                                                                                      invoice_no="INV-1"))
    llm.reset()
    return {"docs": docs, "tmp": tmp_path}


def _invoice(env, name="nordlicht.pdf"):
    path = env["docs"] / name
    path.write_bytes(b"%PDF nordlicht")
    return path


def _run(server, fn):
    async def go():
        async with Client(server) as client:
            return await fn(client)
    return asyncio.run(go())


def _data(result):
    return result.structured_content if result.structured_content is not None else json.loads(result.content[0].text)


def test_tools_and_resources_are_listed(env):
    server = mcp_server.create_server([env["docs"]])

    async def go(client):
        tools = {t.name for t in (await client.list_tools()).tools}
        resources = {str(r.uri) for r in (await client.list_resources()).resources}
        return tools, resources

    tools, resources = _run(server, go)
    assert tools == {"process_document", "list_needs_review", "ask_documents", "get_report"}
    assert resources == {"idp://vendors", "idp://audit"}


def test_process_document_is_read_only_by_default(env):
    path = _invoice(env)
    server = mcp_server.create_server([env["docs"]])
    result = _run(server, lambda c: c.call_tool("process_document", {"path": str(path)}))
    data = _data(result)
    assert data["category"] == "Documents" and data["extraction"]["fields"]["vendor"] == "Nordlicht GmbH"
    assert data["recorded"] is False and path.exists()
    assert not (env["tmp"] / "logs").exists()  # nothing was written


def test_allow_write_records_the_extraction(env):
    path = _invoice(env)
    server = mcp_server.create_server([env["docs"]], allow_write=True)
    data = _data(_run(server, lambda c: c.call_tool("process_document", {"path": str(path)})))
    assert data["recorded"] is True and path.exists()  # still never moved
    assert (env["tmp"] / "logs" / "extractions.jsonl").exists()


def test_paths_outside_the_roots_are_refused(env):
    outside = env["tmp"] / "secret.txt"
    outside.write_text("hello")
    server = mcp_server.create_server([env["docs"]])
    result = _run(server, lambda c: c.call_tool("process_document", {"path": str(outside)}))
    assert result.is_error and "outside the folders" in result.content[0].text
    traversal = str(env["docs"] / ".." / "secret.txt")
    assert _run(server, lambda c: c.call_tool("process_document", {"path": traversal})).is_error


def test_unsupported_file_type_is_refused(env):
    exe = env["docs"] / "run.exe"
    exe.write_bytes(b"x")
    result = _run(mcp_server.create_server([env["docs"]]), lambda c: c.call_tool("process_document", {"path": str(exe)}))
    assert result.is_error and "unsupported" in result.content[0].text


def test_list_needs_review_and_report(env):
    append_review({"name": "a.pdf", "path": "a.pdf", "doc_type": "invoice", "status": "pending",
                   "reasons": ["IBAN changed"]})
    server = mcp_server.create_server([env["docs"]])
    rows = _run(server, lambda c: c.call_tool("list_needs_review", {}))
    assert "IBAN changed" in json.dumps(_data(rows))
    bad = _run(server, lambda c: c.call_tool("get_report", {"name": "nope"}))
    assert bad.is_error and "unknown report" in bad.content[0].text


def test_vendor_resource_masks_the_iban(env):
    memory = Memory()
    memory.data["vendors"]["invoice:nordlicht"] = {"name": "Nordlicht GmbH", "fields": {
        "iban": {"value": IBAN, "confirmed": 2}, "currency": {"value": "EUR", "confirmed": 2}}}
    memory.save()
    text = _run(mcp_server.create_server([env["docs"]]), lambda c: c.read_resource("idp://vendors")).contents[0].text
    assert IBAN not in text and "DE89…3000" in text and "Nordlicht GmbH" in text


def test_audit_resource_returns_log_entries(env):
    log = env["tmp"] / "logs" / "moves.log"
    log.parent.mkdir()
    log.write_text(json.dumps({"action": "moved", "name": "a.pdf"}) + "\n")
    text = _run(mcp_server.create_server([env["docs"]]), lambda c: c.read_resource("idp://audit")).contents[0].text
    assert json.loads(text) == [{"action": "moved", "name": "a.pdf"}]


def test_ask_documents_is_refused_on_a_hosted_model(env, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "x")
    llm.configure("groq")
    result = _run(mcp_server.create_server([env["docs"]]), lambda c: c.call_tool("ask_documents", {"question": "q"}))
    assert result.is_error and "hosted model" in result.content[0].text
    llm.reset()


def test_ask_documents_answers(env):
    server = mcp_server.create_server([env["docs"]], model=ScriptedModel([act(call("run_report", name="review")),
                                                                         say("Nothing to review.")]))
    result = _run(server, lambda c: c.call_tool("ask_documents", {"question": "Anything to review?"}))
    assert "Nothing to review." in json.dumps(_data(result))
