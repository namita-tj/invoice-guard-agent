![Tests](https://github.com/namita-tj/local-idp-agent/actions/workflows/ci.yml/badge.svg)

# 🧾 Local IDP Agent

A local **intelligent document processing (IDP)** agent. Point it at a folder and it works out what each document is, pulls structured data out of its tables, checks that the numbers add up, remembers what each vendor normally looks like, sends doubtful documents to a human, and files everything into tidy folders with an audit trail you can undo.

The core is deterministic and fast. **Four agents**, each defined in a Markdown file with a role and enforced permissions, step in where judgment helps: repairing misread documents, drafting schemas for new document types, answering questions across your documents, and preparing follow-ups. Everything runs on your machine: the agents and the classifier use a **local LLM (Llama 3.2 via Ollama)** and tables are read by [table-rag](https://github.com/namita-tj/table-rag), so document contents never leave the computer.

```bash
python main.py --path ~/Downloads                 # dry run: classify, extract, check — nothing moves
python main.py --path ~/Downloads --move --feedback
python main.py --report documents --export documents.csv
python main.py --ask "Which invoices are still unpaid?"    # corpus agent
```

**Supported document types:** invoices, receipts, bank statements and payslips (English and German), from PDF, DOCX, XLSX and CSV. Each type is a short YAML schema, so adding another one is configuration rather than code.

**Measured, not claimed:** on a 110-document labelled benchmark the pipeline extracts **94.4 %** of fields correctly (**100 %** on ruled-table PDFs, DOCX, XLSX and CSV) against **43.3 %** for the same regex without table structure, catches **every** deliberately injected error, duplicate and changed bank account with **no false alarms**, and recognises every document's type with the LLM switched off. [Details below](#-evaluation).

![Demo: the agent processing a Downloads folder](docs/images/demo.gif)

*A real run, recorded by [`docs/demo/make_demo.py`](docs/demo/make_demo.py) with Ollama off: a receipt whose items don't add up, a bank statement with a misprinted balance, an invoice saved twice, and a payslip kept out of the search index because it is sensitive.*

---

## 🔁 The pipeline

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/architecture-dark.svg">
  <img alt="Architecture: a deterministic pipeline (files, tables, classify, extract, checks, file and audit) feeding search and reports; documents in doubt go to the repair agent and then to you; memory of vendor profiles, learned labels and history is written only by verified documents and by you; four Markdown-defined agents run on a local model" src="docs/images/architecture-light.svg">
</picture>

*Drawn by [`docs/diagrams/architecture.py`](docs/diagrams/architecture.py).*

| IDP stage | What happens |
|---|---|
| **Ingest** | Scans a folder; reads PDF, DOCX, XLSX, CSV, TXT and MD. Scanned PDFs fall back to OCR. |
| **Understand tables** | table-rag reads PDF tables row by row, keeping page, table and row ids. DOCX, XLSX and CSV tables are converted into the same shape. Each PDF is parsed once per run. |
| **Classify** | Learned memory → local LLM → rules, plus evidence from the document's text and table layout (*Qty / Unit price / Amount* means invoice, *Soll / Haben / Saldo* means bank statement). Works with Ollama switched off. |
| **Extract** | A schema per document type says which row labels and columns mean what. Values come from table rows first, then the text; missing fields can be asked of the document through table-rag. |
| **Validate** | Arithmetic checks per type, an IBAN checksum, schema validation, and detection of text/table disagreements. |
| **Catch duplicates** | An identical file seen elsewhere, or the same document re-sent as a different file (same vendor and invoice number, same IBAN and period, ...). A re-run or a file the agent moved is recognised as the same document, not a duplicate. |
| **Compare with memory** | Each invoice and receipt is compared with what its vendor's earlier verified documents looked like. A changed IBAN or currency goes to review; a changed VAT rate, number format or an unusual amount is shown as a note. |
| **Repair (optional)** | With `--agents`, a document whose checks failed or could not run goes to the repair agent first. Its fix counts only if every value is printed in the document and the checks then pass. |
| **Read with a vision model (optional)** | With `--vision`, photos, scanned PDFs and documents with no tables go to a vision-language model. Local: `ollama pull qwen2.5vl` (or `llama3.2-vision` via `--vision-model`). Hosted: `--vision-provider google` for Gemini Flash's free tier (`GOOGLE_API_KEY`; free-tier data may be used by Google, so use test documents). Its answer counts only if each value is also found in the document's own text (text layer or Tesseract OCR); invented values are dropped and the same arithmetic checks run. Without OCR the values are kept but marked unverified and sent to review. Sensitive documents stay local unless `--allow-cloud-sensitive`. |
| **Score & route** | Every field records its source and a confidence. Failed checks, open conflicts, rule violations, duplicates, memory alerts or missing required fields mean **needs review**. |
| **Human in the loop** | With `--feedback`, documents needing review are shown field by field to accept or correct before filing. `--review` lists what is still waiting. |
| **File** | Moves documents into category folders, with an audit log and `--undo`. |
| **Search & report** | Moved PDFs are kept in a table-rag index for table-grounded questions. Reports and CSV/JSON export across everything processed. |

### Document types

| Type | Fields | Line items | Checks | Duplicate when the same |
|---|---|---|---|---|
| **Invoice** | vendor, invoice number, total, VAT rate, due date, currency, net, VAT amount | description, qty, unit price, amount | qty × price = amount · items = net · net + VAT = total | vendor + invoice number, or vendor + total + due date |
| **Receipt** | merchant, receipt number, date, total, VAT rate and amount, payment method, currency | item, qty, price, amount | qty × price = amount · items = total | merchant + receipt number + date |
| **Bank statement** | account holder, IBAN, period, opening and closing balance, total credits and debits, currency | date, description, debit, credit (or signed amount), balance | opening + credits − debits = closing · running balance on every line · totals rows · IBAN checksum | IBAN + period, or balances + period |
| **Payslip** | employee, employer, pay period, gross, total deductions, net, currency | earnings and deductions (classified automatically) | gross − deductions = net | employee + employer + period |

Bank statements and payslips are treated as **sensitive**: flagged in the audit log and never added to the search index unless you pass `--index-sensitive`.

### Adding a document type

Write `extractors/schemas/<type>.yaml`:

```yaml
doc_type: bank_statement
fields:
  opening_balance: {type: money, required: true}
  closing_balance: {type: money, required: true}
label_rules:                       # first match wins
  - {field: opening_balance, starts: [opening balance, anfangssaldo, alter saldo]}
  - {field: closing_balance, starts: [closing balance, endsaldo, neuer saldo]}
line_items:
  columns:
    debit:  {type: money, words: [debit, soll]}
    credit: {type: money, words: [credit, haben]}
  require_any: [debit, credit]
checks: [bank_balance]             # named check functions in extractors/engine.py
validators: [iban]
duplicate_keys:                    # any one complete match flags a duplicate
  - [iban, statement_period]
```

Fields, label words and columns are pure configuration. Only a new kind of arithmetic needs a new check function in `extractors/engine.py`. Then add the type's words to `src/entities.py` (or header hints to `src/tables.py`) so it is recognised.

---

## 🤖 Agents

Each agent is a Markdown file in [`agents/`](agents/): the front matter is its contract (role, trigger, the only tools it may call, what it may write, whether it must ask, a step limit), the body is its instructions. The runtime enforces the contract whatever the model says.

| Agent | Role | Runs when | May write | Asks you |
|---|---|---|---|---|
| [**Repair**](agents/repair.md) | Fix a misread document using only values printed in it | `--agents`: checks failed, a required field is missing, or the checks could not run | nothing — the pipeline applies a fix only after verifying it | – |
| [**Schema**](agents/schema.md) | Draft a schema for a document type the pipeline doesn't know (a delivery note, a utility bill) | `--agents`: tables but no known type | an inactive draft in `extractors/schemas/drafts/` | you activate it with `--approve-schema` |
| [**Corpus**](agents/corpus.md) | Answer questions across processed documents; match invoices to bank payments | `--ask "…"` | nothing (read-only) | – |
| [**Action**](agents/action.md) | Due-date reminders (`.ics`) and email drafts to vendors | `--actions` | the outbox; nothing is sent | before every file |

```markdown
---
name: repair
role: Fix a document whose checks failed, using only values that are printed in it
trigger: a document's numbers do not add up, a required field is missing, or its checks could not run
tools: [show_problem, list_tables, show_table, search_text, try_values, propose_fix]
writes: none
requires_approval: false
max_steps: 8
---
You are the repair agent of a document-processing pipeline. …
```

**Guarantees, enforced in code** ([`src/agents/runtime.py`](src/agents/runtime.py)):

- An agent can call only the tools in its file; a tool that writes more than the file allows makes the agent fail to load.
- A repair is accepted only when every proposed value is **printed in the document** and the document's **checks pass**. A model cannot invent a total that happens to add up, and it cannot "fix" an invoice whose printed total is genuinely wrong — that stays in review, with the agent's explanation.
- Writes that leave the agent (reminders, emails) are confirmed by you one by one; emails are drafts only.
- **No tool writes to memory**, and nothing a document *says* is remembered.
- Each run stops after `max_steps` and is logged to `logs/agents.jsonl`.
- Without Ollama the agents are skipped and the pipeline works exactly as before.

It is deliberately **one pipeline with four specialised agents, not a multi-agent conversation**: agents are split by permission and scope (one document / all documents / the outside world), and the checks — not another agent — verify their work.

`python -m benchmark.run` measures the pipeline with agents off. The tests drive every agent with a scripted model (including a model that tries to cheat); the before/after effect of the repair agent with a real local model is the next number to publish (see limitations).

## 🧠 Memory

Two kinds of memory, both local, structured, inspectable (`--memory`) and deletable (`--forget VENDOR`, `--forget-label LABEL`):

| Memory | What it remembers | What it does with it |
|---|---|---|
| **Vendor profiles** | per vendor: IBAN, currency, VAT rate, invoice-number format, usual amounts, last documents | A **changed IBAN** or currency sends the invoice to review — new bank details on an otherwise normal invoice is the classic invoice-fraud pattern. A changed VAT rate or number format, or an amount over 3× the vendor's usual maximum, is shown as a note. |
| **Learned label words** | a label printed next to a value you corrected, e.g. "Zahlbetrag" → total | After **two** confirmations it is used like a schema rule, so the next document from that vendor is read correctly. |

Plus the category corrections from `--feedback` and the document history used for duplicates and payment matching.

Rules: memory learns only from a **verified** document (checks passed, nothing to review) or from **you** (accepting or correcting in review); a fix by the repair agent waits for you. The same file seen twice counts once. Memory *suggests*, checks *decide*: an alert sends a document to review, it never changes a value the document shows. Bank statements and payslips are not profiled.

```
$ python main.py --memory

── Memory ───────────────────────────────
  2 vendor profile(s)
    Acme Tools AG [invoice]: 3 document(s); iban=DE72…2157 (×3), currency=EUR (×3), vat_rate=0.19 (×2); amounts 5,161.17–11,540.95
    Nordlicht GmbH [invoice]: 2 document(s); iban=DE85…2345 (×2), currency=USD (×2), vat_rate=0.07 (×2); amounts 2,505.27–2,628.60
  0 learned label(s)
─────────────────────────────────────────
```

*Real output after processing five generated invoices. IBANs are masked in the summary.*

## 📊 Evaluation

`python -m benchmark.run` generates a labelled corpus, runs the real pipeline on it with the LLM off, and scores every field. CI runs it on every push, posts the table to the run summary, and fails if accuracy drops below the gates.

The corpus varies language (EN/DE), number format, layout (key/value tables, header-style tables, metadata only in running text, totals inside or outside the item table, renamed and extra columns) and file format. A quarter of the documents carry a planted error: a wrong total, a wrong line amount, a broken running balance, a wrong net pay, a bad IBAN or a missing invoice number. Some invoices are added twice (an identical copy, or re-sent as a newly generated PDF) and one bank statement is "downloaded" twice; genuine documents never share a duplicate key by chance, so every duplicate flag on them counts as a false alarm. Each vendor has one bank account and currency, and a few later invoices from known vendors ask for payment into a **new IBAN**: vendor memory must catch those, without alerting on anything else.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/benchmark-dark.svg">
  <img alt="Field accuracy by document type: the table-grounded pipeline reaches 91 to 96 percent, the same regex without tables 25 to 56 percent" src="docs/images/benchmark-light.svg">
</picture>

**Latest run** (110 documents, seed 7, LLM and agents off; full report in [`benchmark/results/latest.md`](benchmark/results/latest.md), chart from `python -m benchmark.chart`):

| Metric | Result |
|---|---|
| Document type recognised | 100.0 % |
| Field accuracy — pipeline | **94.4 %** |
| Field accuracy — same regex, full text, no tables | 43.3 % |
| Field precision (no invented values) | 100.0 % |
| Clean documents arithmetically verified | 87.8 % (every one outside borderless PDFs) |
| Injected errors caught | **100 %** |
| Duplicates caught / false duplicate flags | **100 % / 0** |
| Changed bank details caught / false memory alerts | **100 % / 0** |
| Review precision / recall | 97.3 % / 100 % |

| File format | Docs | Field accuracy | Errors caught |
|---|---|---|---|
| PDF with ruled tables | 89 | 100.0 % | 100.0 % |
| DOCX / XLSX / CSV | 9 | 100.0 % | 100.0 % |
| PDF with borderless tables | 12 | 48.9 % | 100.0 % |

All remaining field misses are borderless PDFs, which table-rag does not read as tables (see limitations); those documents also cannot be verified, which is exactly what the repair agent's "verify" goal is for. On three different seeds the ruled-table results stay between 99.6 % and 100 %, and duplicates and changed IBANs are caught with no false alarms on all three.

### Public dataset: CORD receipts

The synthetic set above stays as the regression test (`python -m benchmark.run`, gated in CI). To check the pipeline on documents it did not write, the benchmark can also score public, licensed datasets:

```bash
pip install -e ".[datasets]" && sudo apt install tesseract-ocr     # download + OCR for photographed receipts
python -m benchmark.datasets cord --limit 100                       # fetch, convert to PDFs, write labels.json
python -m benchmark.run --dataset cord                              # LLM off; add --with-llm for the Ollama classifier
```

[CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2) is about 1,000 Indonesian shop receipts (photos), licensed **CC BY 4.0** ([source](https://github.com/clovaai/cord)); nothing is committed to this repo, the script downloads it into the git-ignored `benchmark/data/`. CORD labels `total_amount`, the tax amount (`vat_amount`) and the item rows, so those are the scored fields; review precision and recall are not meaningful here because CORD has no review labels.

| Dataset | Documents | Model | Total correct | VAT correct | Line-item count correct | Status |
|---|---|---|---|---|---|---|
| Synthetic (regression) | 110 | none (rules only) | 94.4 % field accuracy overall | | | in CI |
| CORD v2, test split | 100 | Ollama baseline | not run yet | not run yet | not run yet | pending |

The CORD row is empty on purpose: it has to be measured on a machine with Ollama, Tesseract and access to Hugging Face, and a table of invented numbers would defeat the point of the benchmark. Run the commands above and paste the numbers from `benchmark/data/cord/results/latest.md`.

**Read these numbers honestly.** The synthetic documents come from the same project that extracts them, so they measure the pipeline's logic, not its robustness to real-world layouts; treat them as an upper bound.

**Your own documents:** put 15–20 anonymised files in `benchmark/real/` (git-ignored) and run

```bash
python -m benchmark.label benchmark/real     # drafts labels from the pipeline's own guesses
# check every value against its document, set "verified": true, save as labels.json
python -m benchmark.run --corpus benchmark/real
```

The benchmark refuses labels nobody has verified, so a draft can never quietly grade the pipeline against itself. Details in [`benchmark/README.md`](benchmark/README.md).

The benchmark has already paid for itself: its first run found that a regex read "Subtotal" as the total, German invoice numbers and due dates were missed, CSV bank exports were never filed, and table-rag dropped single-row tables such as a lone "Net pay" box. All of these are fixed; the last one in table-rag itself, with a fallback to the PDF's raw text layer for older table-rag versions.

---

## 🔌 MCP server

`idp-mcp` exposes the agent to any [MCP](https://modelcontextprotocol.io) client such as Claude Desktop or Claude Code, over stdio, built on the official Python SDK (`MCPServer`, the former FastMCP). It is **read-only by default** and follows the same privacy rules as the CLI.

| Tool | What it does |
|---|---|
| `process_document(path)` | Classifies one document and extracts, checks and duplicate-checks it. Moves nothing. |
| `list_needs_review()` | Documents waiting for a human, with reasons. |
| `ask_documents(question)` | Corpus agent question across processed documents. |
| `get_report(name)` | `documents`, `invoices`, `spend-by-vendor`, `vat-summary`, `review` or `payments`. |

Resources: `idp://vendors` (vendor profiles, IBANs masked) and `idp://audit` (recent audit log entries).

**Permissions.** Documents are read only from folders given with `--root` (default: the current folder); other paths and `..` tricks are refused. `--allow-write` additionally lets `process_document` record its extraction and queue the document for review, as a CLI run does. Files are never moved. A hosted model never sees sensitive documents, and `ask_documents` is refused on one, unless you pass `--allow-cloud-sensitive`.

```powershell
pip install -e .
idp-mcp --root C:\Users\you\Documents\invoices      # or: python -m src.mcp_server --root ...
```

**Claude Desktop (Windows).** Edit `%APPDATA%\Claude\claude_desktop_config.json` (Settings, Developer, Edit Config) and restart Claude Desktop. Use the full path to the Python of the environment where you installed the project:

```json
{
  "mcpServers": {
    "local-idp-agent": {
      "command": "C:\\Users\\you\\local-idp-agent\\.venv\\Scripts\\python.exe",
      "args": ["-m", "src.mcp_server", "--root", "C:\\Users\\you\\Documents\\invoices"],
      "cwd": "C:\\Users\\you\\local-idp-agent",
      "env": { "IDP_LLM_PROVIDER": "ollama" }
    }
  }
}
```

For a free hosted provider add `"IDP_LLM_PROVIDER": "groq"` and `"GROQ_API_KEY": "..."` to `env`, and use test documents only. On macOS the file is `~/Library/Application Support/Claude/claude_desktop_config.json`.

---

## 🎯 How a document gets its category

| Layer | When it decides | Confidence |
|---|---|---|
| **1. Memory** | A past correction matches: the same filename (`0.98`), the same extension (`0.92`), or shared filename keywords (`0.5` + `0.1` per shared word, max `0.75`). Used only if the score is at least `0.6`. | 0.6 – 0.98 |
| **2. Local LLM** | Ollama is running and returns valid JSON with a known category. An invented category is corrected to `Unknown`. | model's own, 0 – 1 |
| **3. Rules** | Fallback. Extension match `+0.6`, each filename keyword `+0.2`. A file whose content identifies a supported document type (for example a bank's CSV export) counts as Documents at `0.7`. | 0 – 1 |

The document type (invoice, receipt, bank statement, payslip) comes from the LLM's subcategory or, without the LLM, from keywords in the text and the table layout. A document is filed only if its confidence is at least `--threshold` (default `0.6`) and its category is not `Unknown`.

Default categories: Documents, Images, Code, Archives, Installers, Videos, Audio, Unknown. Add your own with `--feedback`.

---

## 🏗️ Architecture

```
 folder
   │
   ▼
 observer.py      → scans files and collects metadata
   │
   ▼
 tables.py        → table-rag (PDF) / DOCX / XLSX / CSV tables, cached per file,
   │                 header hints for the document type
   ▼
 classifier.py    → memory → local LLM → rules, with text and table evidence
   │
   ▼
 extraction       → invoice:   extractors/invoice.py (regex) + invoice_tables.py
   │                 others:    extractors/engine.py + schemas/<type>.yaml
   │                 → fields with provenance, line items, checks, validators,
   │                   confidence, needs-review decision
   │                 → (optional) table-rag reader for fields still missing
   ▼
 review           → --feedback: accept / correct before filing
   │
   ▼
 actor.py         → files into <folder>/Organised/<Category>/, writes logs/moves.log
   │
   ├─ moved PDF   → table_rag.index_document → table-rag index (new path)
   └─ extraction  → logs/extractions.jsonl (reports) + logs/review_queue.jsonl

 --table-rag-ask / --table-rag-ask-corpus → tablerag CLI → logs/table-rag.log
 --report / --review                       → src/reports.py
 python -m benchmark.run                   → benchmark/results/
```

| Module | Responsibility |
|---|---|
| `main.py`, `src/cli/app.py` | Command line: arguments and which command runs |
| `src/cli/pipeline.py` | The main run: process each document, review, file, index |
| `src/cli/extraction.py` | Per-document steps: type, fields, duplicates, vendor memory |
| `src/cli/review.py` | Printed results, field review and category feedback |
| `src/cli/commands.py` | Undo, reports, memory, agent commands, table-rag commands |
| `src/observer.py` | Scans the target folder and builds a metadata record per file |
| `src/tables.py` | Shared table layer: cached table-rag ingestion, DOCX/XLSX/CSV tables, document-type hints from headers |
| `src/extractor.py` | Text from PDF (table-rag, raw text layer, OCR), DOCX, XLSX, CSV and TXT/MD |
| `src/entities.py` | Amounts, dates, references, sensitivity and document type from text |
| `src/classifier.py` | Memory → LLM → rules, with text and table evidence in the prompt and the result |
| `extractors/engine.py` | Schema-driven extraction: label rules, line items, checks, validators, provenance, review |
| `extractors/schemas/*.yaml` | One file per document type |
| `extractors/invoice.py` | Regex invoice fields from text (OCR-tolerant, EN/DE, EU and US number formats) |
| `extractors/invoice_tables.py` | Invoices on the engine, in the record shape used by the audit log and reports |
| `src/llm.py` | Which model is used (Ollama, Anthropic, OpenAI, Google), the cloud privacy rule, token/latency/cost log |
| `src/memory.py` | Learned corrections and custom categories |
| `src/actor.py` | Files documents, handles collisions, writes the audit log, supports undo |
| `src/table_rag.py` | table-rag adapter: in-process indexing after moves, CLI for questions |
| `src/duplicates.py` | Exact-copy (SHA-256) and business-duplicate detection against everything processed before |
| `src/idp_memory.py` | Vendor profiles with change alerts, and label words learned from corrections |
| `src/matching.py` | Invoice ↔ bank-statement payment matching (paid / possible / unpaid) |
| `agents/*.md` | The four agents: role, trigger, tools, permissions, instructions |
| `src/agents/` | Agent runtime (loads the Markdown, enforces tools and permissions, logs runs), tools, pipeline hooks |
| `src/idp_store.py` | JSON Lines records for extractions and the review queue |
| `src/reports.py` | Document, invoice, spend-by-vendor, VAT and review reports with CSV/JSON export |
| `benchmark/` | Labelled corpus generator, evaluation runner, label drafting for real documents, chart, latest results |
| `docs/demo/make_demo.py` | Records the README demo GIF from a real run in a sandbox |
| `docs/diagrams/architecture.py` | Draws the architecture diagram (light and dark) |

---

## 🚀 Quickstart

Requires **Python 3.11+** (the same as table-rag, which the agent imports directly).

**1. Install the package**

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

**Agent evals.** `python -m evals.run --fake` scores the repair, corpus and action agents on 60 cases (tool calls, steps, grounding, optional LLM judge); `--models` compares providers on accuracy, cost and latency. See [evals/README.md](evals/README.md).

**Optional: trace runs in Langfuse.** Off by default. `pip install -e ".[tracing]"`, then set `IDP_LANGFUSE=1`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_HOST`. Each document becomes one trace with classify, extract and agent spans and every model call under them. Setup (Docker or free cloud) in [docs/tracing.md](docs/tracing.md).

**3. Preview, then process for real**

```bash
python main.py --path ~/Downloads
python main.py --path ~/Downloads --move --feedback
```

---

## ⚙️ Commands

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
| `--provider NAME` | `ollama` (default, local), `anthropic`, `openai` or `google` |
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

---

## 🧾 Audit log and undo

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

---

## 🔒 Privacy

- By default, classification and agents run on your machine through Ollama, and table-rag runs locally. Nothing is sent to a cloud service.
- A hosted model is used only with `--provider`. Even then, sensitive documents are not sent to it unless you pass `--allow-cloud-sensitive`.
- Bank statements and payslips are sensitive by schema, as is any document with IBAN-, passport- or SSN-like content: flagged, and kept out of the search index unless you pass `--index-sensitive`.
- `logs/`, the index and `src/memory.json` contain file names, paths and extracted values. `logs/` is git-ignored.

---

## 🧠 Design decisions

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

---

## 🧪 Testing

```bash
pytest -v                     # 351 tests
ruff check .                  # lint
mypy                          # type check (the CLI so far; widen `files` in pyproject.toml as code is annotated)
pre-commit install            # run ruff and mypy on every commit
python -m benchmark.run       # extraction benchmark (writes benchmark/results/)
python -m benchmark.chart     # redraws the README chart from the latest results
python docs/demo/make_demo.py # re-records the demo GIF (needs ffmpeg and Noto Color Emoji)
python docs/diagrams/architecture.py  # redraws the architecture diagram
python tests/eval.py          # small classification check on 42 filenames
```

Unit tests use a fake `tablerag` module, so they need neither Ollama nor table-rag. Integration tests and the benchmark gate run the real table-rag on generated documents and are skipped when it is not installed. GitHub Actions runs ruff and mypy, then the tests on Python 3.11 and 3.12, then the full benchmark.

---

## 🔭 Limitations and next steps

- **Borderless tables:** table-rag reads ruled tables. Tables without lines, scans and photos fall back to text and score about 48 % on fields. Receipt photos (JPG/PNG) are not read yet.
- **Single-row tables:** table-rag versions before pipeline version 2 drop a table with only one row (it is read as a header). The agent recovers such values from the PDF's raw text layer; newer table-rag keeps them as data.
- **Synthetic evaluation:** the benchmark is generated by this project. Real, anonymised documents are needed for an honest accuracy figure.
- **Agents not yet measured with a real model:** every agent rule is tested with a scripted model, but the repair agent's before/after effect with a real local model (`python main.py --agents` on the benchmark corpus) is not published yet. Small local models can be unreliable at tool calling; the verification rules keep that from causing wrong values, but it limits how much they fix.
- **Trust on first use:** a vendor profile starts from the first *verified* invoice. If that very first invoice already carried fraudulent bank details, the memory learns them; review the first invoice from a new vendor.
- **Duplicates by content only:** a duplicate is caught when its key fields match; a re-sent invoice with a *corrected* total and a new invoice number is a different document to the agent.
- **Not covered:** contracts and other prose documents (they need text or LLM extraction, not tables), multi-document PDFs, a watch folder, and export to accounting/ERP systems.
- table-rag identifies a document by its file name, so two different PDFs with the same name share one index entry.
- Memory matching by extension is broad: one correction for a `.xyz` file applies to every `.xyz` file at `0.92` confidence.
