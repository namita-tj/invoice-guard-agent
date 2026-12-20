# Install, commands and privacy

Part of the [Invoice Guard Agent](../README.md) documentation.

## Quickstart

Requires **Python 3.11+** (the same as table-rag, which the agent imports directly).

**1. Install the package** (Windows: in PowerShell run `py -3.12 -m venv .venv; .\.venv\Scripts\Activate.ps1` first, and install [Tesseract](https://github.com/UB-Mannheim/tesseract/wiki) for OCR)

```bash
pip install -e ".[dev]"     # or: pip install -e .   (without the test and lint tools)
```

This also installs an `idp` command: `idp --path ~/Downloads` is the same as `python main.py --path ~/Downloads`.

This includes table-rag, pinned to a tested commit. OCR also needs the [Tesseract](https://github.com/tesseract-ocr/tesseract) binary. If table-rag is missing, the agent still runs: PDFs fall back to plain text and OCR, and table-based features are skipped.

**2. Optional: Ollama for LLM classification** (without it, memory, rules and the text/table evidence decide)

```bash
# install from https://ollama.com, then:
ollama pull llama3.2
```

**Or a hosted model.** Groq, OpenRouter and Google AI Studio have **free tiers** (no card needed); Anthropic and OpenAI are paid:

```bash
pip install -e ".[free]"                 # groq + openrouter + google; or [anthropic], [openai], [hosted] for all
export GROQ_API_KEY=...                  # console.groq.com → API keys
python main.py --path ~/Downloads --provider groq                        # openai/gpt-oss-120b
python main.py --path ~/Downloads --provider openrouter                  # openai/gpt-oss-120b:free ($OPENROUTER_API_KEY)
python main.py --path ~/Downloads --provider google --model <gemini model>   # name from AI Studio ($GOOGLE_API_KEY)
python main.py --path ~/Downloads --provider anthropic                   # paid: Claude Opus 5.5 ($ANTHROPIC_API_KEY)
```

| Provider | Cost | Free-tier limits (late 2026, they change often) | Trains on your prompts? |
|---|---|---|---|
| Ollama | free, local | your machine | no, nothing leaves it |
| Groq | free tier | about 30 requests/min, 1,000/day per model | not on the free tier, per its listing |
| OpenRouter (`:free` models) | free | 50 requests/day, 1,000/day after a $10 top-up | no logging by default |
| Google AI Studio | free tier | 5 to 15 requests/min, varies by model | **yes** outside the EEA/UK; the app warns you |
| Anthropic, OpenAI | paid per token | – | no (API terms) |

The same settings can come from `IDP_LLM_PROVIDER`, `IDP_LLM_MODEL` and `IDP_ALLOW_CLOUD_SENSITIVE`. With a hosted model, **sensitive documents stay local**: they are classified by memory and rules, the repair and schema agents skip them, and the corpus and action agents (which read every record) refuse to run, unless you pass `--allow-cloud-sensitive`. Every model call is logged to `logs/llm_calls.jsonl` with tokens, latency and an estimated cost (Anthropic list prices built in; set `IDP_LLM_PRICE="<in>,<out>"` in US$ per million tokens for others).

**Agent evals.** `python -m evals.run --fake` scores the repair, corpus and action agents on 60 cases (tool calls, steps, grounding, optional LLM judge); `--models` compares providers on accuracy, cost and latency. See [evals/README.md](../evals/README.md).

**Optional: trace runs in Langfuse.** Off by default. `pip install -e ".[tracing]"`, then set `IDP_LANGFUSE=1`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_HOST`. Each document becomes one trace with classify, extract and agent spans and every model call under them. Setup (Docker or free cloud) in [docs/tracing.md](tracing.md).

**3. Preview, then process for real**

```bash
python main.py --path ~/Downloads
python main.py --path ~/Downloads --move --feedback
```

Windows PowerShell: `python main.py --path $HOME\Downloads`, then add `--move --feedback` when the dry run looks right.


## Commands

| Command | What it does |
|---|---|
| `python main.py` | Dry run on `~/Desktop`: classify, extract and check, move nothing |
| `--path ~/Downloads` | Process a different folder (`Organised/` is created inside it) |
| `--move` | Actually file the documents |
| `--feedback` | Confirm or correct each classification, and review documents that need it |
| `--threshold 0.7` | Only act on classifications at or above this confidence (default `0.6`) |
| `--review` | List documents waiting for human review |
| `--report NAME` | `documents`, `invoices`, `spend-by-vendor`, `vat-summary`, `review` or `payments` |
| `--agents` | Let the repair and schema agents work on documents that need them (needs Ollama) |
| `--provider NAME` | `ollama` (default, local), `groq`, `openrouter`, `google`, `anthropic` or `openai` |
| `--vision` | Read photos, scans and table-less documents with a vision model (`--vision-provider`, `--vision-model`) |
| `--model NAME` | Model for that provider (default `llama3.2` for Ollama, `claude-opus-5-5` for Anthropic) |
| `--allow-cloud-sensitive` | Let a hosted model see sensitive documents (bank statements, payslips, IBANs) |
| `--agent-model NAME` | A different model for the agents than for the classifier (or `$IDP_AGENT_MODEL`) |
| `--ask "QUESTION"` | Ask the corpus agent about your processed documents |
| `--actions` | Let the action agent prepare reminders and email drafts, asking before each (`--yes` to approve all, `--outbox DIR`) |
| `--approve-schema TYPE` | Activate a schema the schema agent drafted |
| `--memory` | Show vendor profiles and learned labels |
| `--forget VENDOR` / `--forget-label LABEL` | Delete them from memory |
| `--export FILE` | With `--report`: write the rows to `.csv` or `.json` |
| `--undo` | Move the files from the last run back, and update the index |
| `--audit` | Show recent audit log entries (`--audit-lines N` for more) |
| `--stats` / `--clear-memory` | Show or wipe what the agent has learned |
| `--no-index` | Don't add filed PDFs to the table-rag index |
| `--index-sensitive` | Also index documents flagged as sensitive |
| `--table-rag-ask PDF "QUESTION"` | Ask one PDF a table-grounded question |
| `--table-rag-ask-corpus "QUESTION"` | Ask across every indexed document |
| `--table-rag-index PATH [PATH ...]` | Index PDFs or folders by hand |
| `--table-rag-db PATH` | Choose the SQLite index (default: `table-rag-index.db`) |
| `--table-rag-reader MODEL` | Optional Hugging Face reader; while processing, it answers fields the tables didn't give |
| `--table-rag-retriever`, `--table-rag-rerank`, `--table-rag-k`, `--table-rag-embed-model` | Retrieval options for questions and indexing |

```bash
python main.py --review
python main.py --report spend-by-vendor --export spend.csv
python main.py --report vat-summary
python main.py --table-rag-ask-corpus "Which invoice has the highest amount?"
python main.py --table-rag-ask-corpus "Compare totals across invoices" \
  --table-rag-retriever hybrid --table-rag-reader Qwen/Qwen2.5-3B-Instruct
```

Without `--table-rag-reader`, table-rag answers lookups, counts, totals and highest/lowest values directly; other questions return the best evidence instead of an answer.


## Audit log and undo

Every filed document is appended to `logs/moves.log` as one JSON object per line, including the classification, the extracted fields and a summary of the checks:

```json
{
  "action": "moved",
  "name": "kontoauszug_maerz.csv",
  "destination": "/Users/you/Downloads/Organised/Documents/kontoauszug_maerz.csv",
  "category": "Documents",
  "subcategory": "bank_statement",
  "is_sensitive": true,
  "document_fields": {"opening_balance": 1000.0, "closing_balance": 2300.0, "currency": "EUR"},
  "document_check": {"doc_type": "bank_statement", "status": "ok", "confidence": 1.0,
                     "needs_review": false, "line_items": 7}
}
```

Invoices carry `invoice_fields` and `invoice_check` instead. The full records (line items, every check, per-field sources) are in `logs/extractions.jsonl`; review decisions in `logs/review_queue.jsonl`; table-rag activity in `logs/table-rag.log`. `--undo` moves the last run's files back and points the index at their old locations.


## Privacy

- By default, classification and agents run on your machine through Ollama, and table-rag runs locally. Nothing is sent to a cloud service.
- A hosted model is used only with `--provider`. Even then, sensitive documents are not sent to it unless you pass `--allow-cloud-sensitive`.
- Bank statements and payslips are sensitive by schema, as is any document with IBAN-, passport- or SSN-like content: flagged, and kept out of the search index unless you pass `--index-sensitive`.
- `logs/`, the index and `src/memory.json` contain file names, paths and extracted values. `logs/` is git-ignored.


## Design decisions

| Decision | Reason |
|---|---|
| Tables before text | A labelled table row ("Subtotal \| 1,200.00") is far less ambiguous than a regex over flattened text, and it has a page and row to point to |
| Arithmetic as the referee | When text and table disagree on a number, a passing check settles it; otherwise a human does |
| Schemas as configuration | A new document type should be a YAML file, not a new module |
| Confidence from evidence type | A table row is trusted more than a table-rag answer, which is trusted more than a regex; humans override everything |
| Review instead of guessing | A doubtful document goes to a person with the reasons, rather than into the books |
| Agents at the edges, defined in Markdown | Known documents stay fast and reproducible; agents handle the long tail. A role you can read and permissions the code enforces beat a prompt hidden in code |
| Verified fixes only | An agent's value must be printed in the document and make the checks pass — the arithmetic, not another model, is the judge |
| Memory written by evidence, not by agents | A document can contain instructions; only verified documents and people may teach the memory, so a PDF cannot talk its way in |
| Local LLM, memory first, rule fallback | Private, cheap, and still working when Ollama is off |
| Dry run by default, confidence threshold, undo | A wrong move is worse than no move |
| A benchmark in CI | Accuracy claims should be reproducible and regressions should fail the build |


## Testing

```bash
pytest -v                     # 351 tests
ruff check .                  # lint
mypy                          # type check (the CLI so far; widen `files` in pyproject.toml as code is annotated)
pre-commit install            # run ruff and mypy on every commit
python -m benchmark.run       # extraction benchmark (writes benchmark/results/)
python -m benchmark.chart     # redraws the README chart from the latest results
python docs/demo/make_samples.py  # writes the demo sample invoices
python diagrams/architecture.py  # redraws the architecture diagram
python tests/eval.py          # small classification check on 42 filenames
```

Unit tests use a fake `tablerag` module, so they need neither Ollama nor table-rag. Integration tests and the benchmark gate run the real table-rag on generated documents and are skipped when it is not installed. GitHub Actions runs ruff and mypy, then the tests on Python 3.11 and 3.12, then the full benchmark.
