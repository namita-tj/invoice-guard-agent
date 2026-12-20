# Evaluation

Part of the [Invoice Guard Agent](../README.md) documentation.

`python -m benchmark.run` generates a labelled corpus, runs the real pipeline on it with the LLM off, and scores every field. CI runs it on every push, posts the table to the run summary, and fails if accuracy drops below the gates.

The corpus varies language (EN/DE), number format, layout (key/value tables, header-style tables, metadata only in running text, totals inside or outside the item table, renamed and extra columns) and file format. A quarter of the documents carry a planted error: a wrong total, a wrong line amount, a broken running balance, a wrong net pay, a bad IBAN or a missing invoice number. Some invoices are added twice (an identical copy, or re-sent as a newly generated PDF) and one bank statement is "downloaded" twice; genuine documents never share a duplicate key by chance, so every duplicate flag on them counts as a false alarm. Each vendor has one bank account and currency, and a few later invoices from known vendors ask for payment into a **new IBAN**: vendor memory must catch those, without alerting on anything else.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/benchmark-dark.svg">
  <img alt="Field accuracy by document type: the table-grounded pipeline reaches 91 to 96 percent, the same regex without tables 25 to 56 percent" src="images/benchmark-light.svg">
</picture>

**Latest run** (110 documents, seed 7, LLM and agents off; full report in [`benchmark/results/latest.md`](../benchmark/results/latest.md), chart from `python -m benchmark.chart`):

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

| Dataset | Documents | Setup | Type recognised | Field accuracy (pipeline / text-only baseline) | Every field correct | Total correct / wrong / missed |
|---|---|---|---|---|---|---|
| Synthetic (regression) | 110 | rules only | 100 % | 94.4 % overall | | in CI |
| CORD v2 | 95 | single-pass Tesseract, LLM off | 45.3 % | 21.3 % / 25.7 % | 18.9 % | 23 / 3 / 69 |

Run on a Windows laptop (Python 3.12, NVIDIA GPU) in 571 s. **On photographed receipts the pipeline is not better than plain regex on the OCR text; it is slightly worse (21.3 % against 25.7 %).** The table-grounded approach pays off on documents with a text layer and ruled tables (the synthetic set), not on photos where OCR quality is the limit: most misses are a total that OCR never read (69 of 95), not a wrong one. That gap is what the vision model is for.

A first run with `--with-llm` scored 0 % on everything, including the text-only baseline, which does not use the model at all. That points at OCR returning no text (Tesseract not working), not at the LLM, and OCR failures were silent. They are not any more: the benchmark checks Tesseract and Ollama before it starts, stops with a message, and the report shows how many classifier calls failed.

**Local LLM classifier comparison** (30 CORD receipts: 20 the rules call unknown, 10 they already get right; Ollama on the same laptop):

| Mode | Runtime | Rescued from unknown (of 20) | Regressed from known (of 10) | Fields correct / wrong / missed | Precision |
|---|---|---|---|---|---|
| rules only | 0.2 s | 0 | 0 | 8 / 6 / 29 | 57.1 % |
| `llama3.2` | 284 s (~9.5 s/doc) | 0 | 0 | 9 / 9 / 25 | 50.0 % |
| `qwen2.5:7b` | 530 s (~17.7 s/doc) | 1 (`cord_0018`) | 0 | 9 / 10 / 24 | 47.4 % |

On photographed receipts a local LLM classifier is about 1,000 to 2,500 times slower than the rules and does not make the extraction more precise: it rescued one document in twenty and added wrong fields. The bottleneck is what OCR reads, not how the document is classified, so the LLM stays optional and the vision model is the next thing to measure.

Every benchmark report also lists **provenance coverage** (the share of extracted fields that record where they came from) and **check coverage** (the share of extracted documents on which at least one arithmetic check could run).

To compare with the vision model (needs Ollama running and `ollama pull qwen2.5vl`):

```powershell
py -3.12 -m benchmark.run --dataset cord --vision
```

**Vision model on the same photos** (first 30 CORD receipts, `cord_0001` to `cord_0030`, local `qwen2.5vl`, laptop GPU):

| Metric | OCR + regex (vision off) | `--vision` |
|---|---|---|
| Runtime | 61.1 s | 1501.4 s (25.0 min) |
| Receipts read by the vision model | 0 of 30 | 26 of 30 |
| Document type recognised | 76.7 % | 100 % |
| Field accuracy (pipeline) | 46.5 % | **58.1 %** |
| Field accuracy (text-only baseline) | 48.8 % | 48.8 % |
| Field precision | 69.0 % | 78.1 % |
| `receipt.total_amount` correct / wrong / missed | 14 / 6 / 10 | 19 / 4 / 7 |
| `receipt.vat_amount` correct / wrong / missed | 6 / 3 / 4 | 6 / 3 / 4 |
| Every field correct | 40.0 % (12 of 30) | 53.3 % (16 of 30) |
| Line-item count correct | 0.0 % | 26.7 % (8 of 30) |
| Arithmetically verified (items equal total) | 0.0 % | 23.3 % (7 of 30) |
| Arithmetic check coverage | 0.0 % | 34.5 % |
| Provenance coverage | 100 % | 100 % |

What improved: field accuracy rises by 11.6 points and precision by 9.1, the document type is right on all 30, correct totals go from 14 to 19, and 4 more receipts come out fully correct. With vision on, the pipeline is about 9 points above the text-only baseline.

What did not: VAT amounts are identical with and without the vision model (6 correct, 3 wrong, 4 missed), and line items are still weak, with the item count right on only 8 of 30 receipts and the items adding up to the total on 7. Four of the 30 receipts failed because Ollama got stuck repeating tokens; those kept their OCR reading. The cost is about 50 seconds per receipt against 2 seconds without vision (25 minutes against one for 30 receipts). The earlier 15-receipt run looked better (57.1 % against 38.1 %, about 19 points); the larger run shows a smaller gain, and 30 receipts from one dataset is still a small sample.

**Read these numbers honestly.** The synthetic documents come from the same project that extracts them, so they measure the pipeline's logic, not its robustness to real-world layouts; treat them as an upper bound.

**Your own documents:** put 15–20 anonymised files in `benchmark/real/` (git-ignored) and run

```bash
python -m benchmark.label benchmark/real     # drafts labels from the pipeline's own guesses
# check every value against its document, set "verified": true, save as labels.json
python -m benchmark.run --corpus benchmark/real
```

The benchmark refuses labels nobody has verified, so a draft can never quietly grade the pipeline against itself. Details in [`benchmark/README.md`](../benchmark/README.md).

The benchmark has already paid for itself: its first run found that a regex read "Subtotal" as the total, German invoice numbers and due dates were missed, CSV bank exports were never filed, and table-rag dropped single-row tables such as a lone "Net pay" box. All of these are fixed; the last one in table-rag itself, with a fallback to the PDF's raw text layer for older table-rag versions.
