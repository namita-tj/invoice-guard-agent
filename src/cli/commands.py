"""Commands other than the main run: undo, reports, memory, agents and table-rag."""

from pathlib import Path

from extractors import engine
from src import llm
from src.actor import undo_last_run
from src.agents import pipeline as agents
from src.idp_memory import Memory
from src.reports import build_report, export_rows, print_report
from src.table_rag import (
    DEFAULT_DB,
    TableRagError,
    ask_tables,
    index_document,
    index_pdfs,
    print_table_rag_result,
    write_table_rag_audit,
)
from src.tables import table_rag_available


def _cloud_corpus_refused(agent: str) -> bool:
    """The corpus and action agents read every processed record, bank statements and payslips included."""
    settings = llm.current()
    if settings.is_local or settings.allow_cloud_sensitive:
        return False
    print(f"  The {agent} agent reads all processed documents, including bank statements and payslips.")
    print(f"  Pass --allow-cloud-sensitive to send them to {settings.provider}, or use a local model.")
    return True


def run_undo(table_rag_db: str = str(DEFAULT_DB), auto_index: bool = True) -> None:
    restored = undo_last_run()
    if not auto_index or not table_rag_available():
        return
    for entry in restored:
        path = Path(entry["destination"])
        if path.suffix.lower() != ".pdf":
            continue
        try:
            index_document(path, table_rag_db)
            write_table_rag_audit({"action": "index", "trigger": "undo", "path": str(path), "db": table_rag_db})
        except TableRagError as exc:
            print(f"  [table-rag] Could not update index for {path.name}: {exc}")


def run_report(name: str, export_path: str | None = None) -> int:
    rows = build_report(name)
    print_report(name, rows)
    if export_path:
        try:
            written = export_rows(rows, export_path)
        except ValueError as exc:
            print(f"  ✗ {exc}")
            return 1
        print(f"  ✓ Exported {len(rows)} row(s) to {written}\n")
    return 0


def run_memory(forget: str | None = None, forget_label: str | None = None) -> int:
    memory = Memory()
    if forget:
        removed = memory.forget_vendor(forget)
        print(f"  {'Forgot ' + ', '.join(removed) if removed else 'No vendor named ' + repr(forget)}")
    if forget_label:
        print(f"  {'Forgot' if memory.forget_label(forget_label) else 'No learned label'} {forget_label!r}")
    if forget or forget_label:
        memory.save()
    print(memory.summary())
    return 0


def run_ask(question: str, db: str | None = None, model=None) -> int:
    if model is None and _cloud_corpus_refused("corpus"):
        return 1
    try:
        result = agents.ask(question, model=model, db=db)
    except agents.AgentsUnavailable as exc:
        print(f"  The corpus agent could not reach its model: {exc}")
        return 1
    print(f"\n🤖 {result.answer}\n")
    return 0 if result.status == "done" else 1


def _ask_approval(tool: str, args: dict) -> bool:
    print(f"\n  🤖 The action agent wants to {tool.replace('_', ' ')}:")
    for key, value in args.items():
        text = str(value)
        print(f"     {key}: {text if len(text) < 300 else text[:300] + '…'}")
    return input("     Allow? [y/N]: ").strip().lower() == "y"


def run_actions(outbox: str | None = None, auto_approve: bool = False, model=None) -> int:
    if model is None and _cloud_corpus_refused("action"):
        return 1
    approve = (lambda tool, args: True) if auto_approve else _ask_approval
    try:
        result = agents.prepare_actions(approve, outbox=outbox, model=model)
    except agents.AgentsUnavailable as exc:
        print(f"  The action agent could not reach its model: {exc}")
        return 1
    written = result.data.get("written", [])
    print(f"\n🤖 {result.answer}")
    print(f"  {len(written)} file(s) written to the outbox{':' if written else '.'}")
    for path in written:
        print(f"     {path}")
    return 0 if result.status == "done" else 1


def approve_schema(doc_type: str) -> int:
    import shutil

    from src.agents.tools import SCHEMA_DRAFTS

    draft = SCHEMA_DRAFTS / f"{doc_type}.yaml"
    if not draft.exists():
        print(f"  No draft named {doc_type}.yaml in {SCHEMA_DRAFTS}")
        return 1
    print(draft.read_text(encoding="utf-8"))
    if input(f"  Use this schema for '{doc_type}' documents from now on? [y/N]: ").strip().lower() != "y":
        print("  Not activated.")
        return 1
    shutil.move(str(draft), str(engine.SCHEMA_DIR / draft.name))
    engine.load_schemas.cache_clear()
    engine.load_schemas()  # fails loudly if the schema is invalid
    print(f"  ✓ '{doc_type}' is now a supported document type.")
    return 0


def run_table_rag_index(paths: list[str], db: str, embed_model: str | None = None) -> int:
    try:
        result = index_pdfs(paths, db=db, embed_model=embed_model)
        print(result["output"])
        write_table_rag_audit({"action": "index", **result})
        return 0
    except TableRagError as exc:
        print(f"  [table-rag] Error: {exc}")
        write_table_rag_audit({"action": "index", "status": "error", "error": str(exc), "paths": paths, "db": db})
        return 1


def run_table_rag_ask(
    pdf: str | None,
    question: str,
    db: str,
    retriever: str = "bm25",
    reader: str | None = None,
    rerank: str | None = None,
    k: int = 30,
) -> int:
    try:
        result = ask_tables(
            question,
            pdf=pdf,
            db=db,
            retriever=retriever,
            reader=reader,
            rerank=rerank,
            k=k,
        )
        print_table_rag_result(result)
        write_table_rag_audit({"action": "ask", **result})
        return 0
    except TableRagError as exc:
        print(f"  [table-rag] Error: {exc}")
        write_table_rag_audit({
            "action": "ask",
            "status": "error",
            "error": str(exc),
            "document": pdf,
            "scope": "document" if pdf else "corpus",
            "question": question,
            "db": db,
            "retriever": retriever,
            "reader": reader,
            "rerank": rerank,
            "k": k,
        })
        return 1

