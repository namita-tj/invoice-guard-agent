"""MCP server: lets an MCP client (Claude Desktop, Claude Code, ...) use Invoice Guard Agent.

Read-only by default, with the same privacy rules as the CLI:

* ``process_document`` classifies, extracts and checks one file under an allowed root. It moves nothing, and writes
  nothing unless the server was started with ``--allow-write`` (then it also records the extraction and queues
  the document for review, exactly as a CLI run does).
* A hosted model never sees sensitive documents (bank statements, payslips, IBANs) unless the server was started
  with ``--allow-cloud-sensitive``; ``ask_documents`` reads every processed record and is refused the same way.
* IBANs in vendor profiles are masked.

Run it with ``idp-mcp`` or ``python -m src.mcp_server`` (stdio transport).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from extractors import engine
from src import actor, llm
from src.agents import pipeline as agents
from src.classifier import classify_file
from src.cli.extraction import (
    apply_memory,
    attach_document_fields,
    attach_duplicates,
    attach_invoice_fields,
)
from src.cli.pipeline import record_extraction
from src.idp_memory import Memory, mask
from src.observer import IGNORED_NAMES
from src.reports import REPORTS, build_report

SUPPORTED_SUFFIXES = {".pdf", ".docx", ".xlsx", ".csv", ".txt", ".md"}
MAX_ROWS = 200
MAX_LINE_ITEMS = 20


class McpToolError(ToolError):
    """A request the server refuses; the message is shown to the client."""


def _plain(value: Any) -> Any:
    """Make a record JSON-safe (dates, paths, ...)."""
    return json.loads(json.dumps(value, ensure_ascii=False, default=str))


@contextlib.contextmanager
def _stdout_to_stderr() -> Iterator[None]:
    """The stdio transport owns stdout; anything the pipeline prints must not corrupt it."""
    with contextlib.redirect_stdout(sys.stderr):
        yield


def resolve_document(path: str, roots: list[Path]) -> Path:
    """The file at ``path``, if it exists, is a supported document and lies under an allowed root."""
    target = Path(path).expanduser().resolve()
    if not any(target == root or root in target.parents for root in roots):
        raise McpToolError("path is outside the folders this server may read: "
                           + ", ".join(str(r) for r in roots) + " (start it with --root FOLDER)")
    if not target.is_file():
        raise McpToolError(f"no such file: {target}")
    if target.name.startswith(".") or target.name in IGNORED_NAMES or target.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise McpToolError(f"unsupported file type: {target.name} (supported: {', '.join(sorted(SUPPORTED_SUFFIXES))})")
    return target


def process(target: Path, allow_write: bool) -> dict:
    """Classify, extract and check one document; the CLI's steps without moving the file."""
    memory = Memory()
    engine.LEARNED_LABELS = memory.learned_labels()
    file_obs = {"name": target.name, "path": str(target), "extension": target.suffix.lower(),
                "size": target.stat().st_size}
    with _stdout_to_stderr():
        result = classify_file(file_obs)
        attach_invoice_fields(file_obs, result)
        attach_document_fields(file_obs, result)
        attach_duplicates(file_obs, result)
        apply_memory(result, memory)
    record = result.get("invoice_extraction") or result.get("document_extraction") or {}
    if allow_write:
        record_extraction(file_obs, result, {"action": "analysed (mcp)"})
    out = {
        "name": target.name,
        "category": result.get("category"),
        "subcategory": result.get("subcategory"),
        "confidence": result.get("confidence"),
        "method": result.get("method"),
        "is_sensitive": bool(result.get("is_sensitive")),
        "model": llm.current().label(),
        "extraction": {**record, "line_items": (record.get("line_items") or [])[:MAX_LINE_ITEMS]} if record else None,
        "needs_review": bool(record.get("needs_review")),
        "review_reasons": record.get("review_reasons", []),
        "recorded": allow_write and bool(record),
    }
    if result.get("evidence", {}).get("llm_skipped"):
        out["note"] = result["evidence"]["llm_skipped"]
    return _plain(out)


def vendor_profiles() -> dict:
    """What memory knows about each vendor, with bank details masked."""
    vendors = {}
    for key, profile in Memory().data["vendors"].items():
        fields = {name: {**info, "value": mask(info["value"]) if name == "iban" else info["value"]}
                  for name, info in (profile.get("fields") or {}).items()}
        vendors[key] = {**profile, "fields": fields}
    return _plain(vendors)


def audit_entries(limit: int = 50) -> list[dict]:
    path = Path(actor.MOVES_LOG)
    if not path.exists():
        return []
    entries = []
    for line in path.read_text(encoding="utf-8").splitlines()[-limit:]:
        with contextlib.suppress(json.JSONDecodeError):
            entries.append(json.loads(line))
    return entries


def create_server(roots: list[Path | str] | None = None, allow_write: bool = False,
                  model=None) -> MCPServer:
    """Build the server. ``model`` replaces the configured language model (tests)."""
    allowed = [Path(r).expanduser().resolve() for r in (roots or [Path.cwd()])]
    server = MCPServer("invoice-guard-agent", instructions=(
        "Document processing for invoices, receipts, bank statements and payslips. Tools are read-only unless the "
        "server was started with --allow-write. Documents are only read from: " + ", ".join(map(str, allowed))))

    @server.tool()
    def process_document(path: str) -> dict:
        """Classify one document and extract, check and duplicate-check its fields. Nothing is moved."""
        return process(resolve_document(path, allowed), allow_write)

    @server.tool()
    def list_needs_review() -> list[dict]:
        """Documents waiting for human review, with the reasons they were flagged."""
        return _plain(build_report("review")[:MAX_ROWS])

    @server.tool()
    def ask_documents(question: str) -> str:
        """Ask the corpus agent a question across all processed documents (read-only)."""
        settings = llm.current()
        if model is None and not (settings.is_local or settings.allow_cloud_sensitive):
            raise McpToolError("ask_documents reads every processed document, including bank statements and "
                               f"payslips; {settings.provider} is a hosted model. Start the server with "
                               "--allow-cloud-sensitive or use a local model.")
        try:
            with _stdout_to_stderr():
                result = agents.ask(question, model=model)
        except agents.AgentsUnavailable as exc:
            raise McpToolError(f"the corpus agent could not reach its model: {exc}") from exc
        return result.answer

    @server.tool()
    def get_report(name: str) -> list[dict]:
        """A report across processed documents: documents, invoices, spend-by-vendor, vat-summary, review or payments."""
        if name not in REPORTS:
            raise McpToolError(f"unknown report {name!r}; choose one of: {', '.join(REPORTS)}")
        return _plain(build_report(name)[:MAX_ROWS])

    @server.resource("idp://vendors", mime_type="application/json")
    def vendors() -> str:
        """Vendor profiles the agent has learned from verified documents (IBANs masked)."""
        return json.dumps(vendor_profiles(), ensure_ascii=False, indent=2)

    @server.resource("idp://audit", mime_type="application/json")
    def audit() -> str:
        """The most recent audit log entries (what was moved, where, and why)."""
        return json.dumps(audit_entries(), ensure_ascii=False, indent=2)

    return server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MCP server for Invoice Guard Agent (stdio)")
    parser.add_argument("--root", action="append", metavar="FOLDER",
                        help="Folder documents may be read from; repeatable (default: the current folder)")
    parser.add_argument("--allow-write", action="store_true",
                        help="Let process_document record extractions and queue documents for review")
    parser.add_argument("--provider", choices=llm.PROVIDERS, help="Language model provider (or $IDP_LLM_PROVIDER)")
    parser.add_argument("--model", help="Model name (or $IDP_LLM_MODEL)")
    parser.add_argument("--allow-cloud-sensitive", action="store_true",
                        help="Let a hosted provider see sensitive documents")
    args = parser.parse_args(argv)
    try:
        llm.configure(args.provider, args.model, allow_cloud_sensitive=args.allow_cloud_sensitive or None)
    except llm.LLMConfigError as exc:
        parser.error(str(exc))
    create_server(args.root, allow_write=args.allow_write).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
