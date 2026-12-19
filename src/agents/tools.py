"""
tools.py — The tools agents can call. Each is a small, deterministic function.

Tools read through the run's ``AgentContext``. None of them writes to memory, and the
only tools that write anything are marked: ``save_schema_draft`` (drafts) and
``create_reminder`` / ``draft_email`` (outbox). Proposed field values are never trusted:
``propose_fix`` accepts a fix only if every new value is printed in the document and the
document's checks then pass.
"""

from __future__ import annotations

import json
import re
from datetime import date, datetime
from pathlib import Path

from src.agents.runtime import tool

SCHEMA_DRAFTS = Path(__file__).resolve().parents[2] / "extractors" / "schemas" / "drafts"


# ── helpers ────────────────────────────────────────────────────────────────────

def _doc(ctx) -> dict:
    if not ctx.document:
        raise ValueError("this agent was started without a document")
    return ctx.document


def _norm(text) -> str:
    return re.sub(r"\s+", " ", str(text or "").casefold()).strip(" .:,;")


def printed_numbers(document: dict) -> set[float]:
    """Every amount printed anywhere in the document (table cells and text)."""
    from extractors.engine import parse_money

    values: set[float] = set()
    cells = [str(v) for t in document.get("tables", []) for v in t["headers"]]
    cells += [str(v) for t in document.get("tables", []) for r in t["rows"] for v in r["cells"].values()]
    tokens = re.findall(r"[-−]?\(?\d[\d.,' ]*\d\)?|\d", document.get("text", ""))
    for raw in cells + tokens:
        value = parse_money(raw)
        if value is not None:
            values.add(round(abs(value), 2))
    return values


def is_printed(document: dict, kind: str, value) -> bool:
    """A value counts as grounded only if the document actually shows it."""
    if value is None:
        return True
    if kind == "money":
        return round(abs(float(value)), 2) in printed_numbers(document)
    if kind == "percent":
        shown = re.findall(r"(\d{1,2}(?:[.,]\d+)?)\s*%", document.get("text", "") + " " + " ".join(
            str(v) for t in document.get("tables", []) for r in t["rows"] for v in r["cells"].values()))
        return any(abs(float(s.replace(",", ".")) / 100 - float(value)) < 1e-6 for s in shown)
    haystack = _norm(document.get("text", "")) + " " + " ".join(
        _norm(v) for t in document.get("tables", []) for r in t["rows"] for v in r["cells"].values())
    return _norm(value) in haystack


def evaluate_values(document: dict, values: dict) -> dict:
    """What the document's checks say if ``values`` replaced the current fields (nothing is saved)."""
    from extractors import engine

    schema = document["schema"]
    record = document["record"]
    fields = dict(record["fields"])
    parsed, ungrounded, unknown = {}, [], []
    for name, raw in (values or {}).items():
        if name not in schema.fields:
            unknown.append(name)
            continue
        kind = schema.fields[name].type
        value = engine.parse_value(kind, raw) if isinstance(raw, str) else raw
        if value is None:
            ungrounded.append(f"{name}: could not read {raw!r}")
            continue
        if not is_printed(document, kind, value):
            ungrounded.append(f"{name}: {raw!r} is not printed in the document")
        parsed[name] = value
        fields[name] = value
    checks = engine.run_checks(schema, fields, record.get("line_items", []))
    failing = [c["name"] for c in checks if not c["ok"]]
    missing = [name for name in schema.required if fields.get(name) is None]
    status = engine._status(checks)
    # when the goal is to verify an unchecked document, the checks must actually run and pass
    unverified = document.get("goal") == "verify" and status != "ok"
    return {"values": parsed, "status": status, "failing_checks": failing,
            "missing_required": missing, "not_grounded": ungrounded, "unknown_fields": unknown,
            "checks_did_not_run": unverified,
            "accepted": (not ungrounded and not unknown and not failing and not missing and bool(parsed)
                         and not unverified)}


# ── document tools: repair and schema agents ───────────────────────────────────

@tool("show_problem", "Show why this document needs review: its fields, failing checks and reasons.")
def show_problem(ctx) -> str:
    document = _doc(ctx)
    record = document["record"]
    return json.dumps({
        "document": document.get("name"),
        "doc_type": document.get("doc_type"),
        "fields": record.get("fields"),
        "failing_checks": [c for c in record.get("checks", []) if not c.get("ok")],
        "review_reasons": record.get("review_reasons", []),
        "line_items": len(record.get("line_items", [])),
    }, ensure_ascii=False, default=str)


@tool("list_tables", "List the document's tables with their id, headers and number of rows.")
def list_tables(ctx) -> str:
    tables = _doc(ctx).get("tables", [])
    if not tables:
        return "No tables were found in this document. Use search_text to read its text."
    return "\n".join(f"{t['table_id']}: {len(t['rows'])} rows; headers: {' | '.join(t['headers'])}" for t in tables)


@tool("show_table", "Show the rows of one table (by table_id), each with its row id and page.")
def show_table(ctx, table_id: str) -> str:
    for t in _doc(ctx).get("tables", []):
        if t["table_id"] == table_id:
            lines = [" | ".join(t["headers"])]
            for row in t["rows"][:60]:
                lines.append(f"[{row['row_id']}, p{row.get('page')}] " + " | ".join(str(v) for v in row["cells"].values()))
            return "\n".join(lines)
    return f"No table {table_id!r}. Call list_tables to see the ids."


@tool("search_text", "Find lines of the document text containing a word or phrase (case-insensitive).")
def search_text(ctx, query: str) -> str:
    text = _doc(ctx).get("text", "")
    lines = [line.strip() for line in text.splitlines() if query.casefold() in line.casefold()]
    if not lines:  # text may be on one long line
        hits = [m.start() for m in re.finditer(re.escape(query), text, re.IGNORECASE)][:10]
        lines = [text[max(0, i - 80): i + 120].strip() for i in hits]
    return "\n".join(lines[:15]) or f"{query!r} does not appear in the document."


@tool("try_values", "Check candidate field values against the document without saving anything. "
      "values maps field names to values exactly as printed, e.g. {\"total_amount\": \"1,428.00\"}.")
def try_values(ctx, values: dict) -> str:
    return json.dumps(evaluate_values(_doc(ctx), values), ensure_ascii=False, default=str)


@tool("propose_fix", "Propose the corrected field values with a short explanation. The fix is accepted only "
      "if every value is printed in the document and all checks then pass.")
def propose_fix(ctx, values: dict, explanation: str) -> str:
    result = evaluate_values(_doc(ctx), values)
    if result["accepted"]:
        ctx.data["fix"] = {"values": result["values"], "explanation": explanation}
        return "accepted: the checks pass and every value is printed in the document."
    ctx.data.setdefault("rejected", []).append(result)
    return "rejected: " + json.dumps({k: result[k] for k in ("failing_checks", "missing_required", "not_grounded",
                                                                 "unknown_fields", "checks_did_not_run")},
                                     ensure_ascii=False)


@tool("list_schemas", "List the document types that already have a schema, with their fields, and show one "
      "complete schema as an example of the format.")
def list_schemas(ctx) -> str:  # noqa: ARG001
    from extractors.engine import SCHEMA_DIR, load_schemas

    lines = [f"{name}: fields {', '.join(s.fields)}; checks {', '.join(s.checks)}" for name, s in load_schemas().items()]
    example = (SCHEMA_DIR / "receipt.yaml").read_text(encoding="utf-8")
    from extractors.engine import CHECKS, DERIVATIONS, VALIDATORS

    return ("\n".join(lines) + f"\n\nAvailable checks: {', '.join(CHECKS)}; validators: {', '.join(VALIDATORS)}; "
            f"derivations: {', '.join(DERIVATIONS)}\n\nExample (receipt.yaml):\n{example}")


def _schema_from_yaml(text: str):
    import yaml

    from extractors import engine

    if len(text) > 8000:
        raise ValueError("schema too long (8000 characters at most)")
    data = yaml.safe_load(text)
    if not isinstance(data, dict) or not data.get("doc_type") or not data.get("fields"):
        raise ValueError("a schema needs doc_type and fields")
    if not re.fullmatch(r"[a-z][a-z0-9_]{1,40}", str(data["doc_type"])):
        raise ValueError("doc_type must be lower_snake_case")
    schema = engine._schema_from_dict(data)
    unknown = [c for c in schema.checks if c not in engine.CHECKS]
    unknown += [v for v in schema.validators if v not in engine.VALIDATORS]
    unknown += [d for d in schema.derive if d not in engine.DERIVATIONS]
    unknown += [f for key in schema.duplicate_keys for f in key if f not in schema.fields]
    if unknown:
        raise ValueError(f"unknown checks/validators/derivations/fields: {unknown}")
    return schema


@tool("test_schema", "Try a draft schema (YAML text) on this document and report which fields it finds and "
      "whether its checks pass. Nothing is saved.")
def test_schema(ctx, yaml_text: str) -> str:
    from extractors import engine

    document = _doc(ctx)
    try:
        schema = _schema_from_yaml(yaml_text)
    except Exception as exc:
        return f"invalid schema: {exc}"
    record = engine.extract(schema, document.get("tables", []), text=document.get("text", ""))
    return json.dumps({"fields_found": {k: v for k, v in record["fields"].items() if v is not None},
                       "fields_missing": [k for k, v in record["fields"].items() if v is None],
                       "line_items": len(record["line_items"]), "status": record["status"],
                       "checks": record["checks"]}, ensure_ascii=False, default=str)


@tool("save_schema_draft", "Save a tested schema as a draft for a person to review. Drafts are not used until "
      "approved with --approve-schema.", writes="drafts")
def save_schema_draft(ctx, yaml_text: str) -> str:
    from extractors.engine import load_schemas

    try:
        schema = _schema_from_yaml(yaml_text)
    except Exception as exc:
        return f"invalid schema: {exc}"
    if schema.doc_type in load_schemas():
        return f"'{schema.doc_type}' already has an active schema; choose another doc_type"
    drafts = ctx.data.get("drafts_dir") or SCHEMA_DRAFTS
    Path(drafts).mkdir(parents=True, exist_ok=True)
    path = Path(drafts) / f"{schema.doc_type}.yaml"
    path.write_text(yaml_text.strip() + "\n", encoding="utf-8")
    ctx.data["draft"] = str(path)
    return f"saved draft {path.name}; a person must approve it before it is used"


# ── corpus tools: read-only questions across documents ────────────────────────

def _records() -> list[dict]:
    from src.idp_store import load_extractions

    return load_extractions()


@tool("list_documents", "List processed documents (optionally of one doc_type) with their key figure, "
      "check status and review flag.")
def list_documents(ctx, doc_type: str = "") -> str:  # noqa: ARG001
    from src.reports import document_rows

    rows = [r for r in document_rows() if not doc_type or r["doc_type"] == doc_type]
    if not rows:
        return "No documents have been processed yet."
    return "\n".join(f"{r['name']} | {r['doc_type']} | {r['key_figure']}={r['value']} {r['currency'] or ''} | "
                     f"check={r['check']} | review={r['needs_review']}" for r in rows[:80])


@tool("get_document", "Show the extracted fields, checks and review reasons of one processed document by file name.")
def get_document(ctx, name: str) -> str:  # noqa: ARG001
    for record in _records():
        if record.get("name") == name:
            keep = {k: record.get(k) for k in ("name", "doc_type", "fields", "net_amount", "vat_amount", "status",
                                               "needs_review", "review_reasons", "duplicates", "memory_alerts")}
            keep["line_items"] = (record.get("line_items") or [])[:20]
            return json.dumps(keep, ensure_ascii=False, default=str)
    return f"No processed document named {name!r}."


@tool("run_report", "Run a report: documents, invoices, spend-by-vendor, vat-summary, review or payments.")
def run_report(ctx, name: str) -> str:  # noqa: ARG001
    from src.reports import REPORTS, build_report

    if name not in REPORTS:
        return f"Unknown report. Choose one of: {', '.join(REPORTS)}"
    rows = build_report(name)
    return json.dumps(rows[:60], ensure_ascii=False, default=str) if rows else "The report is empty."


@tool("match_payments", "Match invoices to bank-statement debits: paid (amount and vendor or number match), "
      "possible (amount only) or unpaid.")
def match_payments_tool(ctx) -> str:  # noqa: ARG001
    from src.matching import match_payments

    rows = match_payments()
    return json.dumps(rows, ensure_ascii=False, default=str) if rows else "No invoices have been processed yet."


@tool("ask_tables", "Ask the table-rag index a question, optionally about one PDF (its path). Returns the answer "
      "with page/table/row sources.")
def ask_tables_tool(ctx, question: str, pdf: str = "") -> str:  # noqa: ARG001
    from src.table_rag import DEFAULT_DB, TableRagError, ask_tables

    try:
        result = ask_tables(question, pdf=pdf or None, db=ctx.data.get("db", DEFAULT_DB))
    except TableRagError as exc:
        return f"table-rag could not answer: {exc}"
    return json.dumps({k: result.get(k) for k in ("answer", "how", "source", "explanation")}, ensure_ascii=False,
                      default=str)


# ── action tools: things that leave the agent, always with approval ───────────

def _parse_date(text) -> date | None:
    for fmt in ("%d/%m/%Y", "%d.%m.%Y", "%Y-%m-%d", "%d-%m-%Y", "%d/%m/%y", "%d.%m.%y"):
        try:
            return datetime.strptime(str(text).strip(), fmt).date()
        except (TypeError, ValueError):
            continue
    return None


@tool("list_open_invoices", "List invoices without a matching payment, with due dates and days until due.")
def list_open_invoices(ctx) -> str:
    from src.matching import match_payments

    today = ctx.data.get("today") or date.today()
    rows = []
    for row in match_payments():
        if row["status"] == "paid":
            continue
        due = _parse_date(row["due_date"])
        rows.append({**row, "days_until_due": (due - today).days if due else None})
    return json.dumps(rows, ensure_ascii=False, default=str) if rows else "Every processed invoice has a payment."


@tool("list_review_items", "List documents waiting for human review, with the reasons.")
def list_review_items(ctx) -> str:  # noqa: ARG001
    from src.idp_store import pending_reviews

    items = pending_reviews()
    return json.dumps(items, ensure_ascii=False, default=str) if items else "Nothing is waiting for review."


def _outbox(ctx) -> Path:
    outbox = Path(ctx.outbox) if ctx.outbox else None
    if outbox is None:
        from src.idp_store import log_dir

        outbox = log_dir() / "outbox"
    outbox.mkdir(parents=True, exist_ok=True)
    return outbox


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")[:60] or "item"


@tool("create_reminder", "Write a calendar reminder (.ics) for an invoice's due date into the outbox. "
      "Nothing is sent.", writes="outbox")
def create_reminder(ctx, invoice: str, due_date: str, note: str = "") -> str:
    due = _parse_date(due_date)
    if due is None:
        return f"could not read the date {due_date!r}; use DD.MM.YYYY, DD/MM/YYYY or YYYY-MM-DD"
    stamp = datetime.now().strftime("%Y%m%dT%H%M%SZ")
    body = "\r\n".join([
        "BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//invoice-guard-agent//EN", "BEGIN:VEVENT",
        f"UID:{_slug(invoice)}-{due:%Y%m%d}@invoice-guard-agent", f"DTSTAMP:{stamp}",
        f"DTSTART;VALUE=DATE:{due:%Y%m%d}", f"SUMMARY:Invoice due: {invoice}",
        f"DESCRIPTION:{note.replace(chr(10), ' ')}", "END:VEVENT", "END:VCALENDAR", ""])
    path = _outbox(ctx) / f"reminder_{_slug(invoice)}.ics"
    path.write_text(body, encoding="utf-8")
    ctx.data.setdefault("written", []).append(str(path))
    return f"wrote {path.name} to the outbox"


@tool("draft_email", "Write an email draft (not sent) into the outbox, e.g. to ask a vendor about a total "
      "that does not add up.", writes="outbox")
def draft_email(ctx, to: str, subject: str, body: str) -> str:
    path = _outbox(ctx) / f"email_{_slug(subject)}.txt"
    path.write_text(f"To: {to}\nSubject: {subject}\n\n{body.strip()}\n", encoding="utf-8")
    ctx.data.setdefault("written", []).append(str(path))
    return f"wrote draft {path.name} to the outbox (not sent)"
