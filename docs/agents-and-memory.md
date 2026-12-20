# Agents and memory

Part of the [Invoice Guard Agent](../README.md) documentation.

## Agents

Each agent is a Markdown file in [`agents/`](../agents/): the front matter is its contract (role, trigger, the only tools it may call, what it may write, whether it must ask, a step limit), the body is its instructions. The runtime enforces the contract whatever the model says.

| Agent | Role | Runs when | May write | Asks you |
|---|---|---|---|---|
| [**Repair**](../agents/repair.md) | Fix a misread document using only values printed in it | `--agents`: checks failed, a required field is missing, or the checks could not run | nothing — the pipeline applies a fix only after verifying it | – |
| [**Schema**](../agents/schema.md) | Draft a schema for a document type the pipeline doesn't know (a delivery note, a utility bill) | `--agents`: tables but no known type | an inactive draft in `extractors/schemas/drafts/` | you activate it with `--approve-schema` |
| [**Corpus**](../agents/corpus.md) | Answer questions across processed documents; match invoices to bank payments | `--ask "…"` | nothing (read-only) | – |
| [**Action**](../agents/action.md) | Due-date reminders (`.ics`) and email drafts to vendors | `--actions` | the outbox; nothing is sent | before every file |

```markdown

name: repair
role: Fix a document whose checks failed, using only values that are printed in it
trigger: a document's numbers do not add up, a required field is missing, or its checks could not run
tools: [show_problem, list_tables, show_table, search_text, try_values, propose_fix]
writes: none
requires_approval: false
max_steps: 8

You are the repair agent of a document-processing pipeline. …
```

**Guarantees, enforced in code** ([`src/agents/runtime.py`](../src/agents/runtime.py)):

- An agent can call only the tools in its file; a tool that writes more than the file allows makes the agent fail to load.
- A repair is accepted only when every proposed value is **printed in the document** and the document's **checks pass**. A model cannot invent a total that happens to add up, and it cannot "fix" an invoice whose printed total is genuinely wrong — that stays in review, with the agent's explanation.
- Writes that leave the agent (reminders, emails) are confirmed by you one by one; emails are drafts only.
- **No tool writes to memory**, and nothing a document *says* is remembered.
- Each run stops after `max_steps` and is logged to `logs/agents.jsonl`.
- Without Ollama the agents are skipped and the pipeline works exactly as before.

It is deliberately **one pipeline with four specialised agents, not a multi-agent conversation**: agents are split by permission and scope (one document / all documents / the outside world), and the checks — not another agent — verify their work.

`python -m benchmark.run` measures the pipeline with agents off. The tests drive every agent with a scripted model (including a model that tries to cheat); the before/after effect of the repair agent with a real local model is the next number to publish (see limitations).

## Memory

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
