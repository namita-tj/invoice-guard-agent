"""The main run: observe a folder, process each document, review, file and index it."""

from pathlib import Path
from uuid import uuid4

from extractors import engine
from src import llm, tracing
from src.actor import _build_audit_entry, _write_audit, act, summarise_actions
from src.agents import pipeline as agents
from src.classifier import classify_file
from src.cli.extraction import (
    apply_memory,
    attach_document_fields,
    attach_duplicates,
    attach_invoice_fields,
    attach_vision_fields,
    document_type,
    learn,
)
from src.cli.review import ask_for_feedback, print_document, print_invoice, review_document, review_invoice
from src.extractor import extract_full_text
from src.idp_memory import Memory
from src.idp_store import append_extraction, append_review
from src.logger import get_logger
from src.observer import observe_desktop
from src.table_rag import DEFAULT_DB, TableRagError, index_document, make_document_asker, write_table_rag_audit
from src.tables import extract_tables, table_rag_available

log = get_logger(__name__)


def _run_agents(file_obs: dict, classification: dict, model=None) -> bool:
    """Repair a document that failed its checks, or draft a schema for an unknown one.

    Returns False when the local model is unreachable, so the run continues without agents.
    """
    if not file_obs.get("path"):
        return True
    settings = llm.current()
    if model is None and not settings.may_send(bool(classification.get("is_sensitive"))):
        print(f"    🔒 Agents skipped: sensitive document, not sent to {settings.provider} "
              "(use --allow-cloud-sensitive to allow)")
        return True
    tables = extract_tables(file_obs["path"])
    try:
        if agents.needs_repair(classification.get("invoice_extraction") or classification.get("document_extraction")):
            agents.repair_document(file_obs, classification, tables, extract_full_text(file_obs), model=model)
        elif (document_type(classification) is None and tables
              and classification.get("category") in ("Documents", "Unknown")):
            classification["schema_draft"] = agents.draft_schema(file_obs, tables, extract_full_text(file_obs),
                                                                 model=model)
    except agents.AgentsUnavailable as exc:
        print(f"    🤖 Agents skipped for this run: the model is not reachable ({str(exc)[:80]})")
        return False
    return True


def _analyse(file_obs: dict, memory: Memory, run_id: str, use_agents: bool, agent_model, table_rag_db: str,
             table_rag_reader: str | None, index_sensitive: bool, use_vision: bool = False) -> tuple[dict, bool]:
    """Classify, extract and (optionally) run agents on one document: one Langfuse trace when tracing is on."""
    with tracing.document_trace(file_obs, run_id, llm.current().label()):
        with tracing.span("classify"):
            result = classify_file(file_obs)
        ask_fn = make_asker(file_obs, result, table_rag_db, table_rag_reader, index_sensitive)
        with tracing.span("extract"):
            attach_invoice_fields(file_obs, result, ask_fn=ask_fn)
            attach_document_fields(file_obs, result, ask_fn=ask_fn)
            if use_vision:
                attach_vision_fields(file_obs, result)
        attach_duplicates(file_obs, result)
        apply_memory(result, memory)
        if use_agents:
            with tracing.span("agents"):
                use_agents = _run_agents(file_obs, result, agent_model)
        tracing.annotate_document(result)
    return result, use_agents


def run_agent(
    scan_path=None,
    dry_run: bool = True,
    confidence_threshold: float = 0.6,
    collect_feedback: bool = False,
    table_rag_db: str = str(DEFAULT_DB),
    auto_index: bool = True,
    index_sensitive: bool = False,
    table_rag_reader: str | None = None,
    use_agents: bool = False,
    use_vision: bool = False,
    agent_model=None,
) -> None:

    run_id = str(uuid4())
    memory = Memory()
    engine.LEARNED_LABELS = memory.learned_labels()
    log.info("=== Invoice Guard Agent starting ===")
    log.info("Mode:      %s", "DRY RUN" if dry_run else "LIVE — files will be moved")
    log.info("Threshold: %.2f", confidence_threshold)
    log.info("Path:      %s", scan_path or "~/Desktop (default)")

    print("\n── Invoice Guard Agent ──────────────────────")
    print(f"  Mode:      {'DRY RUN' if dry_run else '⚠  LIVE — files will be moved'}")
    print(f"  Threshold: {confidence_threshold} confidence minimum")
    print(f"  Feedback:  {'on' if collect_feedback else 'off'}")
    settings = llm.current()
    print(f"  Model:     {settings.label()}" + ("" if settings.is_local else
          f" (hosted; sensitive documents {'allowed' if settings.allow_cloud_sensitive else 'stay local'})"))
    if scan_path:
        print(f"  Path:      {scan_path}")
    print("─────────────────────────────────────────\n")

    observations = observe_desktop(path=scan_path)
    if not observations:
        log.info("No files found — exiting")
        print("No files found.")
        return

    print(f"Found {len(observations)} file(s).\n")
    action_log = []
    organised_root = Path(scan_path) / "Organised" if scan_path else None

    for file_obs in observations:
        result, use_agents = _analyse(file_obs, memory, run_id, use_agents, agent_model,
                                      table_rag_db, table_rag_reader, index_sensitive, use_vision)
        category = result["category"]
        confidence = result["confidence"]
        method = result["method"]
        reasoning = result.get("reasoning", "")

        method_tag = {
            "memory": "🧠 MEMORY",
            "llm": "🤖 LLM",
            "rule-based": "📐 RULES"
        }.get(method, method.upper())

        print(f"  [{method_tag}] {file_obs['name']}")
        print(f"    Category:   {category}")
        print(f"    Confidence: {confidence}")
        if reasoning:
            print(f"    Reason:     {reasoning}")
        if result.get("subcategory"):
            print(f"    Subcategory: {result['subcategory']}")
        if result.get("suggested_filename"):
            print(f"    Suggested:  {result['suggested_filename']}")
        if result.get("is_sensitive"):
            print("    ⚠  SENSITIVE document")
        if "invoice_extraction" in result:
            print_invoice(result["invoice_extraction"])
            if result["invoice_extraction"]["needs_review"] and collect_feedback:
                review_invoice(file_obs, result, memory)
        if result.get("schema_draft", {}).get("draft"):
            print(f"    🤖 Schema agent drafted {result['schema_draft']['draft']} "
                  "— review it, then run --approve-schema to use it")
        if "document_extraction" in result:
            print_document(result["document_extraction"])
            if result["document_extraction"]["needs_review"] and collect_feedback:
                review_document(file_obs, result, memory)

        if confidence < confidence_threshold:
            log.info("Skipping %s — low confidence (%.2f)", file_obs["name"], confidence)
            print(f"    ⚠ Skipping — below threshold ({confidence_threshold})\n")
            action_log.append({"name": file_obs["name"], "action": "skipped",
                               "message": f"Low confidence: {confidence}"})
            record_extraction(file_obs, result, action_log[-1])
            learn(file_obs, result, memory)
            if collect_feedback:
                ask_for_feedback(file_obs, result)
            continue

        if category == "Unknown":
            log.info("Skipping %s — unknown category", file_obs["name"])
            print("    ⚠ Skipping — unknown category\n")
            action_log.append({"name": file_obs["name"], "action": "skipped",
                               "message": "Unknown category"})
            record_extraction(file_obs, result, action_log[-1])
            learn(file_obs, result, memory)
            if collect_feedback:
                ask_for_feedback(file_obs, result)
            continue

        held = _held_reasons(result)
        if held:
            print("    ⏸ HELD — needs a person's review, file left where it is\n")
            action_log.append({"name": file_obs["name"], "action": "held", "message": "; ".join(held)})
            if not dry_run:
                _write_audit(_build_audit_entry("held", file_obs, category, Path(file_obs["path"]), None,
                                                result, action_log[-1]["message"], run_id=run_id))
            record_extraction(file_obs, result, action_log[-1])
            learn(file_obs, result, memory)
            continue

        action_result = act(file_obs, category, dry_run=dry_run, classification=result,
                            organised_root=organised_root, run_id=run_id)
        action_log.append(action_result)
        record_extraction(file_obs, result, action_result)
        learn(file_obs, result, memory)
        if action_result.get("action") == "moved" and auto_index:
            index_after_move(Path(action_result["destination"]), result, table_rag_db, index_sensitive)

        if collect_feedback:
            ask_for_feedback(file_obs, result)

        print()

    summarise_actions(action_log)
    log.info("=== Agent finished ===")

    if not dry_run:
        print("  💡 Run 'python main.py --audit' to see the full audit trail.")
        print("  💡 Run 'python main.py --undo' to reverse this run.\n")

    if collect_feedback:
        print("  💡 Run 'python main.py --stats' to see what the agent has learned.\n")


def _held_reasons(result: dict) -> list[str]:
    """Reasons a document must stay put: it still needs review after any human decision."""
    record = result.get("invoice_extraction") or result.get("document_extraction")
    if record and record.get("needs_review"):
        return record.get("review_reasons") or ["needs review"]
    return []


def make_asker(file_obs: dict, classification: dict, db: str, reader: str | None, index_sensitive: bool):
    """table-rag fallback for missing fields: only with a reader model, which can answer free questions."""
    path = Path(file_obs.get("path", ""))
    if not reader or path.suffix.lower() != ".pdf" or document_type(classification) is None:
        return None
    if not table_rag_available() or (classification.get("is_sensitive") and not index_sensitive):
        return None
    try:
        index_document(path, db)  # the question needs the document in the index
    except TableRagError as exc:
        log.warning("Could not index %s for table-rag questions: %s", path.name, exc)
        return None
    return make_document_asker(path, db=db, reader=reader)


def record_extraction(file_obs: dict, classification: dict, action_result: dict) -> None:
    """Save the extraction record for reports, and queue it for review when needed."""
    record = classification.get("invoice_extraction") or classification.get("document_extraction")
    if not record:
        return
    moved = action_result.get("action") == "moved"
    path = action_result.get("destination") if moved else file_obs.get("path")
    append_extraction({"name": file_obs["name"], "path": path, "action": action_result.get("action"),
                       "category": classification.get("category"), "sha256": classification.get("file_sha256"),
                       **record})
    if record.get("needs_review"):
        append_review({"name": file_obs["name"], "path": path, "doc_type": record.get("doc_type", "invoice"),
                       "status": "pending", "reasons": record.get("review_reasons", [])})


def index_after_move(path: Path, classification: dict, db: str, index_sensitive: bool) -> None:
    """Keep the table-rag index in step with where the PDF now lives."""
    if path.suffix.lower() != ".pdf" or not table_rag_available():
        return
    if classification.get("is_sensitive") and not index_sensitive:
        print("    🔒 Not indexed (sensitive document; use --index-sensitive to include)")
        write_table_rag_audit({"action": "index", "status": "skipped", "reason": "sensitive",
                               "path": str(path), "db": str(db)})
        return
    try:
        result = index_document(path, db)
        print(f"    🔎 Indexed for table-rag questions ({result['tables']} table(s), {result['rows']} row(s))")
        write_table_rag_audit({"action": "index", "trigger": "auto", **result})
    except TableRagError as exc:
        print(f"    [table-rag] Could not index: {exc}")
        write_table_rag_audit({"action": "index", "trigger": "auto", "status": "error",
                               "error": str(exc), "path": str(path), "db": str(db)})

