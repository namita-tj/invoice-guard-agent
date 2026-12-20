"""Command line: ``python main.py`` or ``idp`` after ``pip install -e .``."""

import argparse

from src import llm
from src.actor import show_audit_log
from src.cli.commands import (
    approve_schema,
    run_actions,
    run_ask,
    run_memory,
    run_report,
    run_table_rag_ask,
    run_table_rag_index,
    run_undo,
)
from src.cli.pipeline import run_agent
from src.idp_store import clear_records
from src.memory import clear_memory, show_stats
from src.reports import REPORTS
from src.table_rag import DEFAULT_DB


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Local IDP agent: classify, extract, check and file documents")

    parser.add_argument("--move", action="store_true", help="Actually move files (default is dry run)")
    parser.add_argument("--feedback", action="store_true", help="Ask for corrections after each classification")
    parser.add_argument("--threshold", type=float, default=0.6,
                        help="Minimum confidence to act on (default: 0.6)")
    parser.add_argument("--path", type=str, default=None, help="Path to organise (default: ~/Desktop)")
    parser.add_argument("--stats", action="store_true", help="Show memory stats and learned patterns")
    parser.add_argument("--clear-memory", action="store_true", help="Wipe all learned patterns")
    parser.add_argument("--undo", action="store_true", help="Undo the last run")
    parser.add_argument("--audit", action="store_true", help="Show recent audit log entries")
    parser.add_argument("--audit-lines", type=int, default=20,
                        help="Number of audit log lines to show (default: 20)")

    parser.add_argument("--no-index", action="store_true",
                        help="Do not add moved PDFs to the table-rag index")
    parser.add_argument("--index-sensitive", action="store_true",
                        help="Also index documents flagged as sensitive")
    parser.add_argument("--report", choices=REPORTS,
                        help="Report across processed documents: documents, invoices, spend-by-vendor, vat-summary, review")
    parser.add_argument("--export", metavar="FILE",
                        help="With --report: write the rows to a .csv or .json file")
    parser.add_argument("--agents", action="store_true",
                        help="Let the repair and schema agents work on documents that need them (local model)")
    parser.add_argument("--vision", action="store_true",
                        help="Read photos, scanned PDFs and borderless documents with a vision model "
                        "(local: ollama pull qwen2.5vl; hosted: --vision-provider google for Gemini Flash)")
    parser.add_argument("--vision-provider", choices=llm.PROVIDERS,
                        help="Provider for --vision (default: the same as --provider). Or $IDP_VISION_PROVIDER")
    parser.add_argument("--vision-model",
                        help="Vision model (defaults: qwen2.5vl on ollama, gemini-2.5-flash on google; or $IDP_VISION_MODEL)")
    parser.add_argument("--provider", choices=llm.PROVIDERS,
                        help="Language model provider: ollama (default, local); groq, openrouter, google (free tiers); "
                        "anthropic, openai (paid). Or $IDP_LLM_PROVIDER")
    parser.add_argument("--model", help="Model name for the provider (defaults: llama3.2, openai/gpt-oss-120b on groq, "
                        "openai/gpt-oss-120b:free on openrouter, claude-opus-5-5; or $IDP_LLM_MODEL)")
    parser.add_argument("--allow-cloud-sensitive", action="store_true",
                        help="Let a hosted provider see sensitive documents (bank statements, payslips, IBANs)")
    parser.add_argument("--agent-model",
                        help="A different model for the agents than for the classifier (or $IDP_AGENT_MODEL)")
    parser.add_argument("--ask", metavar="QUESTION", help="Ask the corpus agent about your processed documents")
    parser.add_argument("--actions", action="store_true",
                        help="Let the action agent prepare reminders and email drafts (asks before each)")
    parser.add_argument("--yes", action="store_true", help="With --actions: approve every action without asking")
    parser.add_argument("--outbox", help="With --actions: folder for reminders and drafts (default: logs/outbox)")
    parser.add_argument("--approve-schema", metavar="DOC_TYPE",
                        help="Activate a schema the schema agent drafted, after showing it")
    parser.add_argument("--memory", action="store_true", help="Show what the agent remembers about vendors and labels")
    parser.add_argument("--forget", metavar="VENDOR", help="Delete a vendor's profile from memory")
    parser.add_argument("--forget-label", metavar="LABEL", help="Delete a learned label from memory")
    parser.add_argument("--review", action="store_true",
                        help="List documents waiting for human review")

    parser.add_argument("--table-rag-index", nargs="+", metavar="PATH",
                        help="Index PDF file(s) or folder with table-rag")
    parser.add_argument("--table-rag-ask", nargs=2, metavar=("PDF", "QUESTION"),
                        help="Ask one PDF a table-grounded question with table-rag")
    parser.add_argument("--table-rag-ask-corpus", metavar="QUESTION",
                        help="Ask a table-grounded question across the whole index")
    parser.add_argument("--table-rag-db", default=str(DEFAULT_DB),
                        help="table-rag SQLite index (default: table-rag-index.db)")
    parser.add_argument("--table-rag-embed-model",
                        help="Add embeddings while indexing, e.g. BAAI/bge-small-en-v1.5")
    parser.add_argument("--table-rag-retriever", choices=("bm25", "dense", "hybrid"), default="bm25",
                        help="Retrieval strategy for Table-RAG questions (default: bm25)")
    parser.add_argument("--table-rag-reader",
                        help="Optional Hugging Face reader model for flexible answers")
    parser.add_argument("--table-rag-rerank",
                        help="Optional cross-encoder model to rerank retrieved evidence")
    parser.add_argument("--table-rag-k", type=int, default=30,
                        help="Number of Table-RAG candidates to retrieve (default: 30)")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    table_rag_actions = [args.table_rag_index, args.table_rag_ask, args.table_rag_ask_corpus]
    if sum(action is not None for action in table_rag_actions) > 1:
        parser.error("choose only one Table-RAG action")
    if args.export and not args.report:
        parser.error("--export requires --report")
    if not any(action is not None for action in table_rag_actions) and (
        args.table_rag_embed_model
        or args.table_rag_rerank
        or args.table_rag_retriever != "bm25"
        or args.table_rag_k != 30
    ):
        parser.error("Table-RAG options require a Table-RAG index or ask command")
    if args.table_rag_index is not None and (
        args.table_rag_reader
        or args.table_rag_rerank
        or args.table_rag_retriever != "bm25"
        or args.table_rag_k != 30
    ):
        parser.error("retrieval and reader options require a Table-RAG ask command")
    if (args.table_rag_ask or args.table_rag_ask_corpus is not None) and args.table_rag_embed_model:
        parser.error("--table-rag-embed-model requires --table-rag-index")

    if args.table_rag_index:
        return run_table_rag_index(
            args.table_rag_index, args.table_rag_db, embed_model=args.table_rag_embed_model
        )

    if args.table_rag_ask:
        pdf, question = args.table_rag_ask
        return run_table_rag_ask(
            pdf, question, args.table_rag_db, args.table_rag_retriever,
            args.table_rag_reader, args.table_rag_rerank, args.table_rag_k,
        )

    if args.table_rag_ask_corpus is not None:
        return run_table_rag_ask(
            None, args.table_rag_ask_corpus, args.table_rag_db, args.table_rag_retriever,
            args.table_rag_reader, args.table_rag_rerank, args.table_rag_k,
        )

    try:
        settings = llm.configure(args.provider, args.model, allow_cloud_sensitive=args.allow_cloud_sensitive or None,
                                 vision_provider=args.vision_provider, vision_model=args.vision_model)
        if args.vision:
            llm.validate(settings.for_vision())
    except llm.LLMConfigError as exc:
        parser.error(str(exc))
    if args.vision and settings.for_vision().provider in llm.TRAINS_ON_FREE_TIER and \
            settings.for_vision().provider != settings.provider:
        print(f"  ⚠  {llm.TRAINS_ON_FREE_TIER[settings.for_vision().provider]} Use test documents, not real ones.\n")
    if settings.provider in llm.TRAINS_ON_FREE_TIER:
        print(f"  ⚠  {llm.TRAINS_ON_FREE_TIER[settings.provider]} Use test documents, not real ones.\n")

    if args.agent_model:
        from src.agents import runtime as agent_runtime

        agent_runtime.AGENT_MODEL = args.agent_model

    if args.memory or args.forget or args.forget_label:
        return run_memory(args.forget, args.forget_label)

    if args.ask:
        return run_ask(args.ask, args.table_rag_db)

    if args.actions:
        return run_actions(args.outbox, auto_approve=args.yes)

    if args.approve_schema:
        return approve_schema(args.approve_schema)

    if args.report:
        return run_report(args.report, args.export)

    if args.review:
        return run_report("review")

    if args.stats:
        show_stats()

    elif args.clear_memory:
        confirm = input("Clear all learned patterns? [y/N]: ")
        if confirm.lower() == "y":
            clear_memory()
            if input("Also clear extraction and review records (duplicate history)? [y/N]: ").lower() == "y":
                clear_records()
                print("Records cleared")
        else:
            print("Cancelled.")

    elif args.undo:
        run_undo(args.table_rag_db, auto_index=not args.no_index)

    elif args.audit:
        show_audit_log(last_n=args.audit_lines)

    else:
        run_agent(
            scan_path=args.path,
            dry_run=not args.move,
            confidence_threshold=args.threshold,
            collect_feedback=args.feedback,
            table_rag_db=args.table_rag_db,
            auto_index=not args.no_index,
            index_sensitive=args.index_sensitive,
            table_rag_reader=args.table_rag_reader,
            use_agents=args.agents,
            use_vision=args.vision,
        )
    return 0
