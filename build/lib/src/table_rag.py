"""Adapter between the organiser and table-rag.

Two ways in, each used where it fits:

* **In-process** (``index_document``): the organiser runs on Python 3.11+, the same as
  table-rag, so documents it has just read are written straight into the table-rag
  SQLite index, reusing the cached ingestion from ``src/tables.py``. This is what keeps
  the index in step with every move and undo.
* **Command line** (``index_pdfs``, ``ask_tables``): the ``tablerag`` CLI for the
  explicit ``--table-rag-*`` commands and for asking a document a question. It supports
  the optional embedding, reader and reranker models without loading them into the
  organiser process.
"""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

from src.idp_store import log_dir
from src.tables import ingest_pdf

DEFAULT_DB = Path("table-rag-index.db")
DEFAULT_COMMAND = os.environ.get("TABLE_RAG_COMMAND", "tablerag")


class TableRagError(RuntimeError):
    """Raised when table-rag is unavailable or returns invalid data."""


def _run(command: list[str], timeout: int = 300) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
    except FileNotFoundError as exc:
        raise TableRagError(
            "table-rag executable was not found. Install table-rag in a Python 3.11+ "
            "environment and make 'tablerag' available on PATH (or set TABLE_RAG_COMMAND)."
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise TableRagError("table-rag timed out") from exc


def index_pdfs(paths: Sequence[Path | str], db: Path | str = DEFAULT_DB,
               command: str = DEFAULT_COMMAND, embed_model: str | None = None) -> dict:
    """Index one or more PDFs/folders through table-rag."""
    db_path = Path(db)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    cli = [command, "index", *[str(Path(path)) for path in paths], "--db", str(db_path)]
    if embed_model:
        cli.extend(["--embed-model", embed_model])
    result = _run(cli)
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip() or f"exit code {result.returncode}"
        raise TableRagError(detail)

    return {
        "status": "indexed",
        "db": str(db_path),
        "paths": [str(Path(path)) for path in paths],
        "embed_model": embed_model,
        "output": result.stdout.strip(),
    }


def ask_tables(
    question: str,
    pdf: Path | str | None = None,
    db: Path | str = DEFAULT_DB,
    command: str = DEFAULT_COMMAND,
    retriever: str = "bm25",
    reader: str | None = None,
    rerank: str | None = None,
    k: int = 30,
) -> dict:
    """Ask a document- or corpus-scoped table question with source provenance."""
    if not question.strip():
        raise TableRagError("table-rag question must not be empty")
    pdf_path = Path(pdf) if pdf is not None else None
    if pdf_path is not None:
        if not pdf_path.is_file():
            raise TableRagError(f"PDF not found: {pdf_path}")
        if pdf_path.suffix.lower() != ".pdf":
            raise TableRagError(f"table-rag only accepts PDF files: {pdf_path}")
    if retriever not in {"bm25", "dense", "hybrid"}:
        raise TableRagError(f"unsupported table-rag retriever: {retriever}")
    if k < 1:
        raise TableRagError("table-rag result count must be at least 1")

    db_path = Path(db)
    cli = [
        command,
        "ask",
        question,
        "--db",
        str(db_path),
        "--retriever",
        retriever,
        "--k",
        str(k),
        "--json",
    ]
    if pdf_path is not None:
        cli.extend(["--doc", pdf_path.stem])
    if reader:
        cli.extend(["--reader", reader])
    if rerank:
        cli.extend(["--rerank", rerank])
    result = _run(cli)
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip() or f"exit code {result.returncode}"
        raise TableRagError(detail)

    try:
        parsed = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise TableRagError("table-rag returned output that was not valid JSON") from exc

    if not isinstance(parsed, dict):
        raise TableRagError("table-rag returned an unexpected JSON result")

    return {
        "question": parsed.get("question", question),
        "answer": parsed.get("answer", "NOT FOUND"),
        "how": parsed.get("how", "unknown"),
        "source": parsed.get("source", []),
        "explanation": parsed.get("explanation"),
        "document": str(pdf_path) if pdf_path is not None else None,
        "scope": "document" if pdf_path is not None else "corpus",
        "db": str(db_path),
        "retriever": retriever,
        "reader": reader,
        "rerank": rerank,
        "k": k,
    }


def index_document(path: Path | str, db: Path | str = DEFAULT_DB) -> dict:
    """Add or update one PDF in the table-rag index, recording its current location.

    table-rag skips a file whose content is already indexed, which would leave the old
    path behind after a move. Writing the cached ingestion directly replaces the stored
    document together with its path, without parsing the PDF again.
    """
    path = Path(path)
    if path.suffix.lower() != ".pdf":
        raise TableRagError(f"table-rag only indexes PDF files: {path.name}")
    try:
        from tablerag.store import Store, file_hash
    except (ImportError, ModuleNotFoundError) as exc:
        raise TableRagError("table-rag is not installed in this environment") from exc

    ingest = ingest_pdf(path)
    if ingest is None:
        raise TableRagError(f"table-rag could not read {path.name}")
    if ingest.error:
        raise TableRagError(ingest.error)

    db_path = Path(db)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with Store(db_path) as store:
            replaced = store.stored_hash(ingest.doc_id) is not None
            store.add(ingest, path.resolve(), file_hash(path))
    except Exception as exc:
        raise TableRagError(f"could not write {path.name} to {db_path}: {exc}") from exc

    return {
        "status": "replaced" if replaced else "added",
        "doc_id": ingest.doc_id,
        "path": str(path.resolve()),
        "db": str(db_path),
        "tables": len(ingest.tables),
        "rows": sum(len(table.rows) for table in ingest.tables),
    }


def make_document_asker(pdf: Path | str, db: Path | str = DEFAULT_DB, reader: str | None = None,
                        retriever: str = "bm25", command: str = DEFAULT_COMMAND) -> Callable[[str, str], dict | None]:
    """Return ``ask(field, question)`` for the invoice extractor's table-rag fallback.

    The document must already be in the index. Errors are logged and reported as no answer,
    so a missing model never stops the organiser.
    """
    def ask(field: str, question: str) -> dict | None:
        try:
            result = ask_tables(question, pdf=pdf, db=db, command=command, retriever=retriever, reader=reader)
        except TableRagError as exc:
            write_table_rag_audit({"action": "ask", "status": "error", "field": field, "question": question,
                                   "document": str(pdf), "error": str(exc)})
            return None
        write_table_rag_audit({"action": "ask", "field": field, **result})
        return result

    return ask


def ask_pdf(question: str, pdf: Path | str, db: Path | str = DEFAULT_DB,
            command: str = DEFAULT_COMMAND) -> dict:
    """Ask one document a table-grounded question and return parsed JSON provenance."""
    return ask_tables(question, pdf=pdf, db=db, command=command)


def write_table_rag_audit(entry: dict, log_path: Path | str | None = None) -> None:
    """Append one table-rag operation to a JSON Lines audit log (next to moves.log)."""
    path = Path(log_path) if log_path is not None else log_dir() / "table-rag.log"
    path.parent.mkdir(parents=True, exist_ok=True)

    record = dict(entry)
    record.setdefault("timestamp", datetime.now(UTC).isoformat())
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def print_table_rag_result(result: dict) -> None:
    """Print a table-rag answer with its provenance."""
    print("\n── table-rag ─────────────────────────────")
    print(f"  Question: {result['question']}")
    print(f"  Answer:   {result['answer']}")
    print(f"  Route:    {result.get('how', 'unknown')}")
    if result.get("explanation"):
        print(f"  Because:  {result['explanation']}")

    sources = result.get("source", [])
    if sources:
        print("  Sources:")
        for source in sources:
            if "row" in source:
                print(f"    {source.get('document')}, page {source.get('page')}, {source.get('table') or 'table'}")
                cells = source.get("cells", {})
                if cells:
                    print("      " + "; ".join(f"{key}: {value}" for key, value in cells.items() if value))
            else:
                print(f"    {source.get('document')}, pages {source.get('pages')}")
    else:
        print("  Sources:  none")
    print("─────────────────────────────────────────\n")
