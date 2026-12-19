"""
runtime.py — Load agents from Markdown and run them with tools.

Each agent is one Markdown file in ``agents/``. The YAML front matter is its contract;
the body is its instructions (the system prompt)::

    ---
    name: repair
    role: Fix documents whose checks failed, using only values printed in the document
    trigger: a document needs review because its numbers do not add up or a field is missing
    tools: [show_problem, list_tables, show_table, search_text, try_values, propose_fix]
    writes: none            # none | drafts | outbox
    requires_approval: false
    max_steps: 8
    ---
    You are the repair agent ...

The runtime enforces the contract, whatever the model says: an agent can call only the
tools listed for it, a tool that writes needs the matching ``writes`` permission, a tool
that writes asks the person first when ``requires_approval`` is true, and the loop stops
after ``max_steps``. No tool lets an agent write to memory.

Every run is appended to ``logs/agents.jsonl`` (task, each tool call, result, outcome).
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

AGENTS_DIR = Path(__file__).resolve().parents[2] / "agents"
DEFAULT_MODEL = os.environ.get("IDP_AGENT_MODEL", "llama3.2")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
WRITE_LEVELS = ("none", "drafts", "outbox")


class AgentError(RuntimeError):
    """An agent definition is invalid or an agent could not run."""


# ── tools ──────────────────────────────────────────────────────────────────────

@dataclass
class Tool:
    name: str
    func: Callable[..., Any]  # func(ctx, **args)
    description: str
    writes: str = "none"  # what the tool changes: none | drafts | outbox


TOOLS: dict[str, Tool] = {}


def tool(name: str, description: str, writes: str = "none"):
    """Register a tool function ``func(ctx, **args) -> str``."""
    if writes not in WRITE_LEVELS:
        raise ValueError(f"unknown write level {writes}")

    def register(func):
        TOOLS[name] = Tool(name, func, description, writes)
        return func

    return register


# ── agent definitions ──────────────────────────────────────────────────────────

@dataclass
class AgentSpec:
    name: str
    role: str
    trigger: str
    tools: list[str]
    writes: str
    requires_approval: bool
    max_steps: int
    instructions: str
    model: str | None = None
    path: Path | None = None


_FRONT_MATTER = re.compile(r"^---\s*\n(.*?)\n---\s*\n(.*)$", re.DOTALL)


def parse_agent(text: str, path: Path | None = None) -> AgentSpec:
    import yaml

    from src.agents import tools as _register_tools  # noqa: F401  (fills TOOLS)

    match = _FRONT_MATTER.match(text)
    if not match:
        raise AgentError(f"{path or 'agent'}: missing --- front matter ---")
    meta = yaml.safe_load(match.group(1)) or {}
    for key in ("name", "role", "trigger", "tools"):
        if not meta.get(key):
            raise AgentError(f"{path or 'agent'}: front matter needs '{key}'")
    writes = meta.get("writes", "none")
    if writes not in WRITE_LEVELS:
        raise AgentError(f"{path}: writes must be one of {WRITE_LEVELS}")
    unknown = [t for t in meta["tools"] if t not in TOOLS]
    if unknown:
        raise AgentError(f"{path}: unknown tools {unknown}")
    for name in meta["tools"]:
        needed = TOOLS[name].writes
        if WRITE_LEVELS.index(needed) > WRITE_LEVELS.index(writes):
            raise AgentError(f"{path}: tool '{name}' writes {needed}, but the agent may only write {writes}")
    return AgentSpec(
        name=meta["name"],
        role=meta["role"],
        trigger=meta["trigger"],
        tools=list(meta["tools"]),
        writes=writes,
        requires_approval=bool(meta.get("requires_approval", False)),
        max_steps=int(meta.get("max_steps", 8)),
        instructions=match.group(2).strip(),
        model=meta.get("model"),
        path=path,
    )


def load_agents(directory: Path | str = AGENTS_DIR) -> dict[str, AgentSpec]:
    agents = {}
    for path in sorted(Path(directory).glob("*.md")):
        if path.name.upper() == "README.MD":
            continue
        spec = parse_agent(path.read_text(encoding="utf-8"), path)
        agents[spec.name] = spec
    return agents


def get_agent(name: str, directory: Path | str = AGENTS_DIR) -> AgentSpec:
    agents = load_agents(directory)
    if name not in agents:
        raise AgentError(f"no agent named '{name}' in {directory}")
    return agents[name]


# ── running ────────────────────────────────────────────────────────────────────

@dataclass
class AgentContext:
    """What the tools may look at, and the agent's scratch space for this one run."""

    document: dict = field(default_factory=dict)  # name, path, doc_type, schema, tables, text, record
    approve: Callable[[str, dict], bool] | None = None  # asks the person before a write
    outbox: Path | None = None
    data: dict = field(default_factory=dict)  # results the pipeline reads back (e.g. an accepted fix)


@dataclass
class AgentResult:
    agent: str
    status: str  # done | max_steps | unavailable | error
    answer: str = ""
    steps: list[dict] = field(default_factory=list)
    data: dict = field(default_factory=dict)


def _lc_tools(spec: AgentSpec, ctx: AgentContext) -> list:
    """LangChain tool objects bound to this run's context, for the model's tool schema."""
    import inspect

    from langchain_core.tools import StructuredTool

    out = []
    for name in spec.tools:
        definition = TOOLS[name]
        signature = inspect.signature(definition.func)
        params = [p for p in list(signature.parameters.values())[1:]]  # drop ctx

        def bound(*args, _f=definition.func, **kwargs):
            return _f(ctx, *args, **kwargs)

        bound.__signature__ = signature.replace(parameters=params)
        bound.__annotations__ = {p.name: p.annotation for p in params if p.annotation is not inspect._empty}
        bound.__name__ = name
        out.append(StructuredTool.from_function(bound, name=name, description=definition.description))
    return out


def default_model(spec: AgentSpec):
    from langchain_ollama import ChatOllama

    return ChatOllama(model=spec.model or DEFAULT_MODEL, base_url=OLLAMA_URL, temperature=0,
                      client_kwargs={"timeout": 120})


def _log(entry: dict) -> None:
    try:
        from src.idp_store import log_dir

        path = log_dir() / "agents.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"timestamp": datetime.now(UTC).isoformat(), **entry},
                                    ensure_ascii=False, default=str) + "\n")
    except Exception:
        pass


def run(spec: AgentSpec, task: str, ctx: AgentContext, model=None) -> AgentResult:
    """Run one agent on one task until it answers, runs out of steps, or the model is unavailable."""
    from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

    result = AgentResult(agent=spec.name, status="error")
    try:
        chat = (model or default_model(spec)).bind_tools(_lc_tools(spec, ctx))
    except Exception as exc:
        result.status, result.answer = "unavailable", f"could not prepare the model: {exc}"
        _log({"agent": spec.name, "task": task, "status": result.status, "answer": result.answer})
        return result

    system = (f"{spec.instructions}\n\nYour role: {spec.role}\n"
              f"You can use only these tools: {', '.join(spec.tools)}.")
    messages: list = [SystemMessage(system), HumanMessage(task)]
    for step in range(spec.max_steps):
        try:
            reply = chat.invoke(messages)
        except Exception as exc:
            result.status = "unavailable" if step == 0 else "error"
            result.answer = f"model call failed: {exc}"
            break
        messages.append(reply)
        calls = getattr(reply, "tool_calls", None) or []
        if not calls:
            result.status, result.answer = "done", str(reply.content or "").strip()
            break
        for call in calls:
            name, args = call.get("name"), call.get("args") or {}
            outcome = _call_tool(spec, ctx, name, args)
            result.steps.append({"tool": name, "args": args, "result": outcome[:500]})
            messages.append(ToolMessage(content=outcome[:4000], tool_call_id=call.get("id") or name))
    else:
        result.status = "max_steps"
        result.answer = f"stopped after {spec.max_steps} steps without a final answer"
    result.data = dict(ctx.data)
    _log({"agent": spec.name, "task": task, "status": result.status, "answer": result.answer,
          "steps": result.steps, "document": ctx.document.get("name")})
    return result


def _call_tool(spec: AgentSpec, ctx: AgentContext, name: str | None, args: dict) -> str:
    if name not in spec.tools:
        return f"error: the {spec.name} agent may not use '{name}'. Allowed: {', '.join(spec.tools)}"
    definition = TOOLS[name]
    if definition.writes != "none" and spec.requires_approval:
        if ctx.approve is None or not ctx.approve(name, args):
            return "declined: the person did not approve this action"
    try:
        return str(definition.func(ctx, **args))
    except TypeError as exc:
        return f"error: wrong arguments for {name}: {exc}"
    except Exception as exc:
        return f"error: {exc}"


# ── a model for tests and demos ────────────────────────────────────────────────

class ScriptedModel:
    """Replays prepared replies: each item is an AIMessage, or a function of the messages so far."""

    def __init__(self, replies: list):
        self.replies = list(replies)
        self.seen: list[list] = []

    def bind_tools(self, tools):  # noqa: ARG002 - same interface as a chat model
        return self

    def invoke(self, messages):
        from langchain_core.messages import AIMessage

        self.seen.append(list(messages))
        if not self.replies:
            return AIMessage(content="(no more scripted replies)")
        reply = self.replies.pop(0)
        return reply(messages) if callable(reply) else reply


_CALLS = iter(range(1, 1_000_000))


def call(tool_name: str, /, **args) -> dict:
    """A tool call in the shape chat models return, for scripted replies."""
    return {"name": tool_name, "args": args, "id": f"call_{tool_name}_{next(_CALLS)}", "type": "tool_call"}
