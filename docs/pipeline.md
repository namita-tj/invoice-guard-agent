# Pipeline, document types and architecture

Part of the [Invoice Guard Agent](../README.md) documentation.

## The pipeline

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/architecture-dark.svg">
  <img alt="Architecture: a deterministic pipeline (files, tables, classify, extract, checks, file and audit) feeding search and reports; documents in doubt go to the repair agent and then to you; memory of vendor profiles, learned labels and history is written only by verified documents and by you; four Markdown-defined agents run on a local model" src="images/architecture-light.svg">
</picture>

*Drawn by [`diagrams/architecture.py`](diagrams/architecture.py).*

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


## How a document gets its category

| Layer | When it decides | Confidence |
|---|---|---|
| **1. Memory** | A past correction matches: the same filename (`0.98`), the same extension (`0.92`), or shared filename keywords (`0.5` + `0.1` per shared word, max `0.75`). Used only if the score is at least `0.6`. | 0.6 – 0.98 |
| **2. Local LLM** | Ollama is running and returns valid JSON with a known category. An invented category is corrected to `Unknown`. | model's own, 0 – 1 |
| **3. Rules** | Fallback. Extension match `+0.6`, each filename keyword `+0.2`. A file whose content identifies a supported document type (for example a bank's CSV export) counts as Documents at `0.7`. | 0 – 1 |

The document type (invoice, receipt, bank statement, payslip) comes from the LLM's subcategory or, without the LLM, from keywords in the text and the table layout. A document is filed only if its confidence is at least `--threshold` (default `0.6`) and its category is not `Unknown`.

Default categories: Documents, Images, Code, Archives, Installers, Videos, Audio, Unknown. Add your own with `--feedback`.


## Architecture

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
| `docs/demo/make_samples.py` | Writes the two sample invoices for the demo in `docs/demo/SCRIPT.md` |
| `diagrams/architecture.py` | Draws the architecture diagram (light and dark) |
