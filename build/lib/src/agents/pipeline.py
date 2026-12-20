"""
pipeline.py — Where the agents plug into document processing.

* ``repair_document``: a document that failed its checks or lacks a required field goes
  to the repair agent. Its fix is applied only if ``propose_fix`` verified it (every value
  printed, all checks pass); either way its explanation is kept for the human reviewer.
* ``draft_schema``: a document with tables but no known type goes to the schema agent,
  which may save an inactive draft schema.
* ``ask`` / ``prepare_actions``: the corpus and action agents, started from the CLI.

When the local model is unreachable, the agents are skipped and processing continues
unchanged.
"""

from __future__ import annotations

from src.agents.runtime import AgentContext, AgentResult, get_agent, run

REPAIRABLE = ("numbers do not add up", "missing required field")
AGENT_CONFIDENCE = 0.75


class AgentsUnavailable(RuntimeError):
    pass


def _check(result: AgentResult) -> AgentResult:
    if result.status == "unavailable":
        raise AgentsUnavailable(result.answer)
    return result


def engine_view(record: dict) -> dict:
    """The engine-shaped record (fields incl. net/VAT, checks) for invoices and other types alike."""
    if record.get("doc_type", "invoice") == "invoice" and "reconciliation" in record:
        return {"fields": {**record["fields"], "net_amount": record.get("net_amount"),
                           "vat_amount": record.get("vat_amount")},
                "line_items": record.get("line_items", []), "checks": record["reconciliation"].get("checks", []),
                "status": record["reconciliation"].get("status"), "review_reasons": record.get("review_reasons", [])}
    return record


def repair_goal(record: dict | None) -> str | None:
    """'fix' when checks failed or a required field is missing; 'verify' when the checks could not run."""
    if not record:
        return None
    if record.get("needs_review") and any(r.startswith(REPAIRABLE) for r in record.get("review_reasons", [])):
        return "fix"
    status = record.get("status") or (record.get("reconciliation") or {}).get("status")
    if status == "insufficient_data":
        from extractors import engine

        schema = engine.get_schema(record.get("doc_type", "invoice"))
        if schema and schema.checks:
            return "verify"
    return None


def needs_repair(record: dict | None) -> bool:
    return repair_goal(record) is not None


def apply_fix(record: dict, fix: dict, schema) -> None:
    """Write a verified fix into the record: new values, 'agent' evidence, re-run checks, update review."""
    from extractors import engine

    values = fix["values"]
    is_invoice = "reconciliation" in record
    for name, value in values.items():
        if is_invoice and name in ("net_amount", "vat_amount"):
            record[name] = value
        else:
            record["fields"][name] = value
        record.setdefault("field_sources", {})[name] = {"method": "agent", "agent": "repair"}
        record.setdefault("field_confidence", {})[name] = AGENT_CONFIDENCE
    view = engine_view(record)
    checks = engine.run_checks(schema, view["fields"], view["line_items"])
    status = engine._status(checks)
    if is_invoice:
        record["reconciliation"].update(checks=checks, status=status, total_amount=view["fields"].get("total_amount"),
                                        net_amount=view["fields"].get("net_amount"),
                                        vat_amount=view["fields"].get("vat_amount"))
    else:
        record.update(checks=checks, status=status)
    remaining = [r for r in record.get("review_reasons", []) if not r.startswith(REPAIRABLE)]
    record["resolved_by_agent"] = [r for r in record.get("review_reasons", []) if r.startswith(REPAIRABLE)]
    record["review_reasons"] = remaining
    record["needs_review"] = bool(remaining)
    required = [record["fields"].get(n) if n in record["fields"] else view["fields"].get(n) for n in schema.required]
    if all(v is not None for v in required):
        record["confidence"] = min(AGENT_CONFIDENCE, max(record.get("confidence") or 0, AGENT_CONFIDENCE))


def repair_document(file_obs: dict, classification: dict, tables: list[dict], text: str, model=None) -> dict | None:
    """Run the repair agent on a document that needs it; returns what happened, or None if not needed."""
    from extractors import engine

    key = "invoice_extraction" if "invoice_extraction" in classification else "document_extraction"
    record = classification.get(key)
    if not needs_repair(record):
        return None
    goal = repair_goal(record)
    schema = engine.get_schema(record.get("doc_type", "invoice"))
    spec = get_agent("repair")
    ctx = AgentContext(document={"name": file_obs["name"], "doc_type": schema.doc_type, "schema": schema,
                                 "tables": tables, "text": text, "record": engine_view(record), "goal": goal})
    if goal == "fix":
        task = (f"The {schema.title.lower()} '{file_obs['name']}' needs review: "
                f"{'; '.join(record['review_reasons'])}. Find out whether it was misread, and fix it only "
                "with values printed in the document.")
    else:
        task = (f"The {schema.title.lower()} '{file_obs['name']}' could not be verified: its arithmetic checks "
                "could not run because amounts they need were not found. Find those amounts in the document "
                "and propose them, so the checks can run. Use only printed values.")
    result = _check(run(spec, task, ctx, model=model))
    outcome = {"agent": "repair", "status": result.status, "explanation": result.answer,
               "steps": len(result.steps), "fixed": False}
    if "fix" in result.data:
        apply_fix(record, result.data["fix"], schema)
        outcome.update(fixed=True, values=result.data["fix"]["values"],
                       explanation=result.data["fix"]["explanation"] or result.answer)
        if key == "invoice_extraction":
            from extractors.invoice import InvoiceOutput

            merged = {**classification.get("invoice_fields", {}), **{k: v for k, v in record["fields"].items()}}
            try:
                classification["invoice_fields"] = InvoiceOutput.model_validate(merged).model_dump()
            except Exception:
                pass
    record["agent"] = outcome
    return outcome


def draft_schema(file_obs: dict, tables: list[dict], text: str, model=None, drafts_dir=None) -> dict:
    spec = get_agent("schema")
    ctx = AgentContext(document={"name": file_obs["name"], "tables": tables, "text": text, "record": {}})
    if drafts_dir:
        ctx.data["drafts_dir"] = drafts_dir
    task = (f"'{file_obs['name']}' has {len(tables)} table(s) but no schema matches it. "
            "Work out what kind of document it is and draft a schema for its type.")
    result = _check(run(spec, task, ctx, model=model))
    return {"agent": "schema", "status": result.status, "answer": result.answer, "draft": result.data.get("draft")}


def ask(question: str, model=None, db: str | None = None) -> AgentResult:
    ctx = AgentContext()
    if db:
        ctx.data["db"] = db
    return _check(run(get_agent("corpus"), question, ctx, model=model))


def prepare_actions(approve, outbox=None, model=None, today=None) -> AgentResult:
    ctx = AgentContext(approve=approve, outbox=outbox)
    if today:
        ctx.data["today"] = today
    task = ("Prepare follow-ups: reminders for unpaid invoices due within 14 days or overdue, and email drafts "
            "for invoices whose numbers do not add up.")
    return _check(run(get_agent("action"), task, ctx, model=model))
