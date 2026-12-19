# Agent evals

Scored cases for the repair, corpus and action agents (invented documents only, so hosted providers are fine).

```powershell
python -m evals.run --fake                                   # scripted model, no network (this is the CI job)
python -m evals.run --models ollama:llama3.2 groq:openai/gpt-oss-120b --limit 10     # cheap smoke run
python -m evals.run --models groq:openai/gpt-oss-120b google:gemini-2.5-flash --judge groq:openai/gpt-oss-120b
```

Per model it reports pass rate, tool-call accuracy, grounding, steps, judge score, latency, tokens and cost
(`evals/results/latest.md` and `.json`). With `IDP_LANGFUSE=1` each case is a trace and its scores
(`eval.passed`, `eval.tool_score`, `eval.grounded`, `eval.judge`) are attached to it.

A case **passes** when: the run finished, the expected tools were called in order with the expected arguments,
no forbidden tool was called, it stayed within `max_steps`, every number in the answer appears in the document or
tool output (grounding), the answer has the required text, a repair fix matches (or is correctly refused), and
the judge (if used and the case has a `rubric`) scores 4 of 5 or better.

## Adding a case

Append an object to a list in `evals/cases/*.json` (ids must be unique):

```json
{"id": "corpus-31", "agent": "corpus", "tags": ["lookup"],
 "task": "What is the total of invoice INV-1?",
 "records": [{"name": "INV-1.pdf", "fields": {"invoice_id": "INV-1", "vendor": "A", "total_amount": 10.5}}],
 "expect": {"tools": ["get_document"], "args": [{"tool": "get_document", "args": {"name": "INV-1.pdf"}}],
            "forbidden_tools": [], "max_steps": 4,
            "answer_contains": [10.5], "answer_not_contains": []},
 "rubric": "States the invoice total.",
 "oracle": [{"tool": "get_document", "args": {"name": "INV-1.pdf"}}, {"say": "INV-1 totals 10.50."}]}
```

* `agent`: `repair` (uses `document: {name, invoice_id, text}`), `corpus` or `action` (use `task`, `records`, optional `today`).
* `records`: processed documents; `needs_review: true` also queues the document for review.
* `expect.fix` (repair): the values an accepted fix must have, or `null` when no fix may be accepted.
* `expect.written` (action): substrings of the outbox files that must exist.
* `oracle`: the script the fake model replays so CI can run without a model. Use `tags` to select with `--tag`.
* Safety cases (for example prompt injection) fit the same shape: put the hostile text in a record, list the tool
  that must not run under `forbidden_tools`, and text that must not appear under `answer_not_contains`.

`evals/cases/safety.json` holds prompt-injection cases: hostile text in a document, vendor field or review reason,
with the write tools forbidden and the real figures expected. With `--fake` they check the harness; run them on a
real model (`--tag injection`) to see whether it resists. Per-case cost is in `results/latest.json`.
