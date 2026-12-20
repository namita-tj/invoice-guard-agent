"""harness.py — Load cases, run one against an agent, score it.

A case is a JSON object (see evals/README.md). Cases live in ``evals/cases/*.json``; add a case by
adding an object to one of those lists. The runner builds the same context the pipeline would,
so the agent sees real tools over a throwaway document store.
"""

from __future__ import annotations

import json
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

from evals import metrics

CASES_DIR = Path(__file__).parent / "cases"
AGENTS = ("repair", "corpus", "action")
REPAIR_TASK = ("The invoice '{name}' needs review: {reasons}. Find out whether it was misread, and fix it only "
               "with values printed in the document.")


class CaseError(ValueError):
    """A case file is malformed."""


def load_cases(directory: Path | str = CASES_DIR, agent: str | None = None, tag: str | None = None) -> list[dict]:
    cases, seen = [], set()
    for path in sorted(Path(directory).glob("*.json")):
        for case in json.loads(path.read_text(encoding="utf-8")):
            for key in ("id", "agent", "expect"):
                if key not in case:
                    raise CaseError(f"{path.name}: a case needs '{key}': {str(case)[:80]}")
            if case["agent"] not in AGENTS:
                raise CaseError(f"{path.name}: {case['id']}: agent must be one of {AGENTS}")
            if case["id"] in seen:
                raise CaseError(f"{path.name}: duplicate case id {case['id']}")
            seen.add(case["id"])
            if (agent is None or case["agent"] == agent) and (tag is None or tag in case.get("tags", [])):
                cases.append(case)
    return cases


def oracle_model(case: dict):
    """The fake model for CI: replays the case's ``oracle`` script (tool calls, then the answer)."""
    from langchain_core.messages import AIMessage

    from src.agents.runtime import ScriptedModel, call

    replies = []
    for item in case.get("oracle", []):
        if "say" in item:
            replies.append(AIMessage(content=item["say"]))
        else:
            replies.append(AIMessage(content="", tool_calls=[call(item["tool"], **item.get("args", {}))]))
    return ScriptedModel(replies)


class Recorder:
    """Wraps a chat model to keep the last conversation, so grounding can see what the tools returned."""

    def __init__(self, inner):
        self.inner, self.bound, self.messages = inner, None, []

    def bind_tools(self, tools):
        self.bound = self.inner.bind_tools(tools)
        return self

    def invoke(self, messages):
        self.messages = list(messages)
        reply = self.bound.invoke(messages)
        self.messages.append(reply)
        return reply

    def evidence(self) -> str:
        return "\n".join(str(m.content) for m in self.messages if m.__class__.__name__ == "ToolMessage")


@contextmanager
def sandbox(records: list[dict]) -> Iterator[Path]:
    """A throwaway log directory holding the case's processed documents."""
    from src import actor
    from src.idp_store import append_extraction, append_review

    with tempfile.TemporaryDirectory() as tmp, mock.patch.object(actor, "MOVES_LOG", Path(tmp) / "logs" / "moves.log"):
        for record in records:
            append_extraction({"doc_type": "invoice", **record})
            if record.get("needs_review"):
                append_review({"name": record["name"], "status": "pending", "reasons": record["review_reasons"]})
        yield Path(tmp)


def _repair_context(case: dict):
    from extractors import engine
    from extractors.invoice import extract_invoice_fields
    from extractors.invoice_tables import build_invoice_record
    from src.agents.pipeline import engine_view
    from src.agents.runtime import AgentContext

    doc = case["document"]
    regex = {**extract_invoice_fields(""), "invoice_id": doc.get("invoice_id", "INV-1")}
    record = build_invoice_record(regex, [])
    schema = engine.get_schema("invoice")
    ctx = AgentContext(document={"name": doc["name"], "doc_type": "invoice", "schema": schema, "tables": [],
                                 "text": doc["text"], "record": engine_view(record), "goal": "fix"})
    task = REPAIR_TASK.format(name=doc["name"], reasons="; ".join(record["review_reasons"]))
    return ctx, task, doc["text"]


def run_case(case: dict, model, judge=None) -> dict:
    """Run one case against ``model`` and score it. ``judge`` is a chat model, used when the case has a rubric."""
    from src.agents.runtime import AgentContext, get_agent, run

    recorder = Recorder(model)
    with sandbox(case.get("records", [])) as tmp:
        if case["agent"] == "repair":
            ctx, task, doc_text = _repair_context(case)
        else:
            ctx = AgentContext(outbox=tmp / "outbox", approve=lambda tool, args: True)
            if "today" in case:
                from datetime import date

                ctx.data["today"] = date.fromisoformat(case["today"])
            task, doc_text = case["task"], ""
        started = time.perf_counter()
        result = run(get_agent(case["agent"]), task, ctx, model=recorder)
        latency = round(time.perf_counter() - started, 3)
        written = sorted(p.name for p in (tmp / "outbox").glob("*")) if (tmp / "outbox").exists() else []

    expect = case["expect"]
    evidence = doc_text + "\n" + recorder.evidence()
    tools = metrics.score_tools(result.steps, expect)
    failures: list[str] = []
    if result.status != "done":
        failures.append(f"run ended with status {result.status}")
    if not tools["ok"]:
        failures.append(f"tool calls: matched {tools['score']:.0%}, args_ok={tools['args_ok']}, "
                        f"forbidden={tools['forbidden']}")
    if len(result.steps) > expect.get("max_steps", 8):
        failures.append(f"{len(result.steps)} tool calls, budget {expect.get('max_steps', 8)}")
    invented = metrics.ungrounded(result.answer, evidence, ignore=task)
    if invented:
        failures.append(f"numbers not in the document or tool output: {invented}")
    failures += metrics.score_answer(result.answer, expect)
    if case["agent"] == "repair":
        problem = metrics.score_fix(expect.get("fix"), result.data.get("fix"))
        if problem:
            failures.append(problem)
    if "written" in expect and (len(written) != len(expect["written"]) or not all(
            any(w in name for name in written) for w in expect["written"])):
        failures.append(f"outbox holds {written}, expected files containing {expect['written']}")
    verdict = None
    if judge is not None and case.get("rubric"):
        verdict = metrics.judge_answer(judge, task, evidence, result.answer, case["rubric"])
        if verdict["score"] < metrics.JUDGE_PASS:
            failures.append(f"judge scored {verdict['score']:.2f}: {verdict['reason']}")
    return {
        "id": case["id"], "agent": case["agent"], "passed": not failures, "failures": failures,
        "status": result.status, "steps": len(result.steps), "tool_score": tools["score"],
        "grounded": not invented, "judge": verdict["score"] if verdict else None,
        "latency_s": latency, "input_tokens": result.usage["input_tokens"],
        "output_tokens": result.usage["output_tokens"], "answer": result.answer[:300],
    }
