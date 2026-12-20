"""
run.py — Score the IDP pipeline against labelled documents.

For every document in a corpus (``labels.json`` + files) it runs the real pipeline —
text and table extraction, classification, schema-driven field extraction, checks and the
review decision — and compares the result with the ground truth.

Metrics
-------
* **classification**: is the document recognised as the right type?
* **fields**: per field, correct / wrong / missed / spurious; accuracy over printed values
* **line items**: is the number of line items (or transactions) right?
* **checks**: on clean documents, how often the arithmetic could be verified ("ok")
* **error detection**: on documents with an injected error, how often review was triggered
* **duplicates**: copies and re-sent documents caught, and clean documents wrongly flagged
* **vendor memory**: invoices asking for a new IBAN caught, and alerts raised on genuine documents
* **review routing**: precision and recall of ``needs_review`` against what a human would want
* **baseline**: the same fields from text-only regex, to show what the tables add

Results are broken down by document type, language, file format and layout, written to
``benchmark/results/`` as JSON and Markdown, and can gate CI with ``--min-*`` thresholds.

Usage::

    python -m benchmark.run                         # synthetic corpus, 20 documents per type
    python -m benchmark.run --n 50 --seed 3
    python -m benchmark.run --corpus ~/my_labelled_docs --with-llm
    python -m benchmark.datasets cord && python -m benchmark.run --dataset cord   # public receipts
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import re
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

from benchmark.generate import build_corpus

RESULTS_DIR = Path(__file__).parent / "results"


# ── comparing values ───────────────────────────────────────────────────────────

def _norm_text(value) -> str:
    text = re.sub(r"\s+", " ", str(value).casefold()).strip(" .:,;")
    return text.replace(" ", "") if re.fullmatch(r"[a-z]{2}\d{2}[ a-z0-9]+", text) else text  # IBANs


def same(truth, predicted) -> bool:
    if isinstance(truth, (int, float)) and not isinstance(truth, bool):
        try:
            return abs(float(truth) - float(predicted)) <= (0.0005 if abs(truth) < 1 else 0.01)
        except (TypeError, ValueError):
            return False
    return _norm_text(truth) == _norm_text(predicted)


def compare_fields(truth: dict, predicted: dict) -> dict[str, str]:
    """correct | wrong | missed | spurious | absent, per field in the ground truth."""
    out = {}
    for name, expected in truth.items():
        got = predicted.get(name)
        if expected is None:
            out[name] = "spurious" if got not in (None, "") else "absent"
        elif got in (None, ""):
            out[name] = "missed"
        else:
            out[name] = "correct" if same(expected, got) else "wrong"
    return out


# ── running the pipeline on one document ───────────────────────────────────────

def _pipeline():
    """Import the pipeline lazily so ``--help`` works without its dependencies."""
    from extractors import engine
    from extractors.invoice import extract_invoice_fields
    from src.classifier import classify_file
    from src.cli import extraction
    from src.extractor import extract_text

    return extraction, engine, extract_invoice_fields, classify_file, extract_text


LLM_STATS = {"calls": 0, "failures": 0}  # classifier calls in this run, so a dead model cannot pass silently


def process(path: Path, with_llm: bool, history: list[dict] | None = None, memory=None,
            vision: bool = False, vision_mode: str = "auto") -> dict:
    extraction, engine, _, classify_file, _ = _pipeline()
    import src.classifier as classifier

    file_obs = {"name": path.name, "path": str(path), "extension": path.suffix.lower(),
                "size_bytes": path.stat().st_size}
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        original = classifier._call_llm
        if not with_llm:
            classifier._call_llm = lambda _obs: None
        else:
            def counted(obs):
                LLM_STATS["calls"] += 1
                answer = original(obs)
                LLM_STATS["failures"] += answer is None
                return answer
            classifier._call_llm = counted
        try:
            classification = classify_file(file_obs)
        finally:
            classifier._call_llm = original
        extraction.attach_invoice_fields(file_obs, classification)
        extraction.attach_document_fields(file_obs, classification)
        if vision:
            extraction.attach_vision_fields(file_obs, classification, force=vision_mode == "always")
        extraction.attach_duplicates(file_obs, classification, history=history if history is not None else [])
        if memory is not None:
            extraction.apply_memory(classification, memory)
            extraction.learn(file_obs, classification, memory)  # only verified documents teach it

    predicted_type = extraction.document_type(classification) or "unknown"
    if "invoice_extraction" in classification:
        record = classification["invoice_extraction"]
        fields = {**record["fields"], "net_amount": record["net_amount"], "vat_amount": record["vat_amount"]}
        status = record["reconciliation"]["status"]
    elif "document_extraction" in classification:
        record = classification["document_extraction"]
        fields, status = record["fields"], record["status"]
    else:
        record, fields, status = None, {}, None
    skipped = [line.strip() for line in printed.getvalue().splitlines() if "Vision" in line]
    extracted = [k for k, v in fields.items() if v not in (None, "")]
    sources = (record or {}).get("field_sources") or {}
    checks = (record or {}).get("checks") or ((record or {}).get("reconciliation") or {}).get("checks") or []
    return {
        "vision_used": "vision" in classification,
        "vision_skipped": skipped,
        "fields_extracted": len(extracted),
        "fields_with_source": sum(1 for k in extracted if sources.get(k, {}).get("method")),
        "checks_run": len(checks),
        "predicted_type": predicted_type,
        "fields": fields,
        "line_items": len(record["line_items"]) if record else 0,
        "status": status,
        "needs_review": bool(record and record["needs_review"]),
        "review_reasons": record["review_reasons"] if record else [],
        "confidence": record["confidence"] if record else None,
        "duplicate_of": [d["name"] for d in (record or {}).get("duplicates", [])],
        "memory_alerts": [a for a in (record or {}).get("memory_alerts", []) if a["severity"] == "review"],
        "history_entry": {"name": path.name, "path": str(path), "sha256": classification.get("file_sha256"),
                          "doc_type": record.get("doc_type", "invoice") if record else None,
                          "fields": record["fields"] if record else {}},
    }


def baseline(path: Path, doc_type: str) -> dict:
    """Text-only extraction: the same regex, given every character of the document but no tables.

    It is deliberately generous: it gets the true document type and the full text, including
    the raw PDF text layer, so the gap to the pipeline measures what table structure adds.
    """
    _, engine, extract_invoice_fields, _, _ = _pipeline()
    from src.extractor import extract_full_text

    file_obs = {"name": path.name, "path": str(path), "extension": path.suffix.lower()}
    text = extract_full_text(file_obs)
    if doc_type == "invoice":
        return extract_invoice_fields(text)
    schema = engine.get_schema(doc_type)
    return engine.scan_text(schema, text) if schema else {}


# ── scoring the corpus ─────────────────────────────────────────────────────────

def _ratio(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def _field_summary(outcomes: list[str]) -> dict:
    counts = Counter(outcomes)
    present = counts["correct"] + counts["wrong"] + counts["missed"]
    predicted = counts["correct"] + counts["wrong"] + counts["spurious"]
    return {"accuracy": _ratio(counts["correct"], present), "precision": _ratio(counts["correct"], predicted),
            **{k: counts[k] for k in ("correct", "wrong", "missed", "spurious")}}


def score(rows: list[dict]) -> dict:
    field_outcomes = [o for r in rows for o in r["field_outcomes"].values()]
    base_outcomes = [o for r in rows for o in r["baseline_outcomes"].values()]
    clean = [r for r in rows if not r["injected_error"]]
    injected = [r for r in rows if r["injected_error"]]
    tp = sum(r["needs_review"] and r["expect_review"] for r in rows)
    fp = sum(r["needs_review"] and not r["expect_review"] for r in rows)
    fn = sum(not r["needs_review"] and r["expect_review"] for r in rows)
    return {
        "documents": len(rows),
        "classification_accuracy": _ratio(sum(r["predicted_type"] == r["doc_type"] for r in rows), len(rows)),
        "fields": _field_summary(field_outcomes),
        "baseline_text_only": _field_summary(base_outcomes),
        "documents_all_fields_correct": _ratio(
            sum(all(o in ("correct", "absent") for o in r["field_outcomes"].values()) for r in rows), len(rows)),
        "line_item_count_correct": _ratio(sum(r["line_items_predicted"] == r["line_items"] for r in rows), len(rows)),
        "clean_documents_verified": _ratio(sum(r["status"] == "ok" for r in clean), len(clean)),
        "duplicates_caught": _ratio(sum(bool(r["duplicate_of"]) for r in rows
                                        if str(r["injected_error"]).startswith("duplicate")),
                                    sum(str(r["injected_error"]).startswith("duplicate") for r in rows)),
        "false_duplicate_flags": sum(bool(r["duplicate_of"]) for r in rows
                                     if not str(r["injected_error"]).startswith("duplicate")),
        "bank_changes_caught": _ratio(sum(bool(r["memory_alerts"]) for r in rows if r["injected_error"] == "changed_iban"),
                                      sum(r["injected_error"] == "changed_iban" for r in rows)),
        "false_memory_alerts": sum(bool(r["memory_alerts"]) for r in rows if r["injected_error"] != "changed_iban"),
        "injected_errors_detected": _ratio(sum(r["needs_review"] for r in injected), len(injected)),
        "review_precision": _ratio(tp, tp + fp),
        "review_recall": _ratio(tp, tp + fn),
        "false_reviews": fp,
        "provenance_coverage": _ratio(sum(r["fields_with_source"] for r in rows),
                                      sum(r["fields_extracted"] for r in rows)),
        "check_coverage": _ratio(sum(r["checks_run"] > 0 for r in rows if r["extracted"]),
                                 sum(r["extracted"] for r in rows)),
    }


def evaluate(corpus: Path, with_llm: bool = False, exclude_formats: tuple[str, ...] = (),
             allow_unverified: bool = False, vision: bool = False,
             vision_mode: str = "auto", limit: int | None = None) -> dict:
    import src.memory as memory
    from src.idp_memory import Memory
    from src.tables import clear_cache

    labels_file = corpus / "labels.json"
    if not labels_file.exists():
        raise SystemExit(f"{labels_file} not found. For your own documents, run: python -m benchmark.label {corpus}")
    labels = json.loads(labels_file.read_text(encoding="utf-8"))
    unverified = [label["file"] for label in labels if label.get("verified") is False]
    if unverified and not allow_unverified:
        raise SystemExit(f"{len(unverified)} label(s) are not verified yet ({', '.join(unverified[:5])}...). "
                         "Check each against its document and set \"verified\": true, so the benchmark does not "
                         "grade the pipeline against its own guesses. (--allow-unverified overrides this.)")
    if limit:
        labels = labels[:limit]
    rows: list[dict] = []
    history: list[dict] = []  # what the agent has already seen, for duplicate detection
    started = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        original_memory, memory.MEMORY_FILE = memory.MEMORY_FILE, Path(tmp) / "memory.json"  # no learned rules
        vendor_memory = Memory(Path(tmp) / "idp_memory.json")  # starts empty, learns as documents verify
        try:
            for label in labels:
                if label["fmt"] in exclude_formats:
                    continue
                clear_cache()
                path = corpus / label["file"]
                result = process(path, with_llm, history, vendor_memory, vision, vision_mode)
                history.append(result["history_entry"])
                truth = label["truth"]
                rows.append({
                    **{k: label[k] for k in ("file", "doc_type", "lang", "fmt", "layout", "injected_error",
                                             "expect_review", "line_items")},
                    "predicted_type": result["predicted_type"],
                    "vision_used": result["vision_used"],
                    "vision_skipped": result["vision_skipped"],
                    "fields_extracted": result["fields_extracted"],
                    "fields_with_source": result["fields_with_source"],
                    "checks_run": result["checks_run"],
                    "extracted": result["predicted_type"] != "unknown" and result["fields_extracted"] > 0,
                    "status": result["status"],
                    "needs_review": result["needs_review"],
                    "review_reasons": result["review_reasons"],
                    "confidence": result["confidence"],
                    "line_items_predicted": result["line_items"],
                    "duplicate_of": result["duplicate_of"],
                    "memory_alerts": result["memory_alerts"],
                    "field_outcomes": compare_fields(truth, result["fields"]),
                    "baseline_outcomes": compare_fields(truth, baseline(path, label["doc_type"])),
                    "predicted": {k: result["fields"].get(k) for k in truth},
                    "truth": truth,
                })
        finally:
            memory.MEMORY_FILE = original_memory
    seconds = round(time.perf_counter() - started, 2)

    slices = {}
    for key in ("doc_type", "fmt", "lang", "layout"):
        groups = defaultdict(list)
        for row in rows:
            groups[f"{row['doc_type']}/{row[key]}" if key == "layout" else row[key]].append(row)
        slices[key] = {name: score(group) for name, group in sorted(groups.items())}

    per_field = defaultdict(list)
    for row in rows:
        for name, outcome in row["field_outcomes"].items():
            per_field[f"{row['doc_type']}.{name}"].append(outcome)

    return {
        "corpus": str(corpus),
        "with_llm": with_llm,
        "vision": vision,
        "vision_mode": vision_mode,
        "vision_skip_reasons": dict(Counter(line for r in rows for line in r["vision_skipped"])),
        "llm_calls": LLM_STATS["calls"],
        "llm_failures": LLM_STATS["failures"],
        "vision_documents": sum(r["vision_used"] for r in rows),
        "vision_skipped": sum(bool(r["vision_skipped"]) for r in rows),
        "seconds": seconds,
        "overall": score(rows),
        "slices": slices,
        "per_field": {name: _field_summary(outcomes) for name, outcomes in sorted(per_field.items())},
        "failures": [
            {k: r[k] for k in ("file", "doc_type", "predicted_type", "fmt", "layout", "injected_error",
                               "expect_review", "needs_review", "review_reasons")}
            | {"fields": {n: {"truth": r["truth"][n], "predicted": r["predicted"][n], "outcome": o}
                          for n, o in r["field_outcomes"].items() if o in ("wrong", "missed", "spurious")}}
            for r in rows
            if r["predicted_type"] != r["doc_type"] or r["needs_review"] != r["expect_review"]
            or any(o in ("wrong", "missed", "spurious") for o in r["field_outcomes"].values())
        ],
    }


# ── reporting ──────────────────────────────────────────────────────────────────

def _pct(value) -> str:
    return "–" if value is None else f"{value * 100:.1f}%"


def to_markdown(result: dict) -> str:
    o = result["overall"]
    lines = [
        "# Extraction benchmark",
        "",
        f"{o['documents']} documents · LLM {'on' if result['with_llm'] else 'off'}"
        f"{' · vision ' + result.get('vision_mode', 'auto') if result.get('vision') else ''} · {result['seconds']} s",
        "",
        "| Metric | Result |",
        "|---|---|",
        f"| Document type recognised | {_pct(o['classification_accuracy'])} |",
        f"| Field accuracy (table-grounded pipeline) | **{_pct(o['fields']['accuracy'])}** |",
        f"| Field accuracy (text-only regex baseline) | {_pct(o['baseline_text_only']['accuracy'])} |",
        f"| Field precision (pipeline) | {_pct(o['fields']['precision'])} |",
        f"| Documents with every field correct | {_pct(o['documents_all_fields_correct'])} |",
        f"| Line-item count correct | {_pct(o['line_item_count_correct'])} |",
        f"| Clean documents arithmetically verified | {_pct(o['clean_documents_verified'])} |",
        f"| Injected errors caught (sent to review) | {_pct(o['injected_errors_detected'])} |",
        f"| Duplicates caught / false duplicate flags | {_pct(o['duplicates_caught'])} / "
        f"{o['false_duplicate_flags']} |",
        f"| Changed bank details caught / false memory alerts | {_pct(o['bank_changes_caught'])} / "
        f"{o['false_memory_alerts']} |",
        f"| Review precision / recall | {_pct(o['review_precision'])} / {_pct(o['review_recall'])} |",
        f"| Provenance coverage (extracted fields that record their source) | {_pct(o['provenance_coverage'])} |",
        f"| Check coverage (extracted documents with at least one arithmetic check run) | "
        f"{_pct(o['check_coverage'])} |",
        "",
    ]
    if result["with_llm"]:
        lines[2:2] = [f"Classifier model calls: {result['llm_calls']}, failed: {result['llm_failures']}", ""]
    if result.get("vision"):
        lines[2:2] = [f"Vision model read {result['vision_documents']} documents; "
                      f"{result['vision_skipped']} were skipped because the model failed", ""]
        for reason, count in result.get("vision_skip_reasons", {}).items():
            lines.insert(4, f"- {count} x {reason}")
    for key, title in (("doc_type", "By document type"), ("fmt", "By file format"), ("lang", "By language")):
        lines += [f"## {title}", "",
                  "| Slice | Docs | Type ok | Fields (pipeline) | Fields (text only) | Verified | Errors caught | False reviews |",
                  "|---|---|---|---|---|---|---|---|"]
        for name, s in result["slices"][key].items():
            lines.append(f"| {name} | {s['documents']} | {_pct(s['classification_accuracy'])} | "
                         f"{_pct(s['fields']['accuracy'])} | {_pct(s['baseline_text_only']['accuracy'])} | "
                         f"{_pct(s['clean_documents_verified'])} | {_pct(s['injected_errors_detected'])} | "
                         f"{s['false_reviews']} |")
        lines.append("")
    lines += ["## Per field", "", "| Field | Accuracy | Correct | Wrong | Missed | Spurious |", "|---|---|---|---|---|---|"]
    for name, f in result["per_field"].items():
        lines.append(f"| {name} | {_pct(f['accuracy'])} | {f['correct']} | {f['wrong']} | {f['missed']} | "
                     f"{f['spurious']} |")
    lines += ["", f"{len(result['failures'])} document(s) with at least one problem are listed in the JSON result.", ""]
    return "\n".join(lines)


def preflight(with_llm: bool, vision: bool, needs_ocr: bool) -> None:
    """Stop before a long run when OCR or the model is not working: a dead dependency must not look like 0 %."""
    problems = []
    if needs_ocr or vision:
        try:
            import pytesseract

            from src.extractor import _configure_tesseract

            _configure_tesseract(pytesseract)
            pytesseract.get_tesseract_version()
        except Exception as exc:
            problems.append(f"Tesseract OCR is not usable ({str(exc)[:80]}). Photographed receipts have no text "
                            "layer, so every field would be missed. Install it and put it on PATH.")
    if with_llm or vision:
        import os
        import urllib.request

        from src import llm

        settings = llm.current()
        if settings.provider == "ollama":
            url = os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/")
            try:
                tags = json.load(urllib.request.urlopen(f"{url}/api/tags", timeout=5))
                have = {m["name"] for m in tags.get("models", [])}
                wanted = [(settings.model, "classifier")] if with_llm else []
                if vision:
                    wanted.append((settings.for_vision().model, "vision"))
                for model, role in wanted:
                    if model and not any(h == model or h.startswith(model + ":") for h in have):
                        problems.append(f"Ollama has no {role} model '{model}' (run: ollama pull {model}).")
            except Exception as exc:
                problems.append(f"Ollama is not reachable at {url} ({str(exc)[:80]}).")
    if problems:
        raise SystemExit("Benchmark not started:\n  - " + "\n  - ".join(problems))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", help="folder with documents and labels.json (default: generate one)")
    parser.add_argument("--dataset", help="a prepared public dataset, e.g. cord (see benchmark/datasets.py); "
                                          "the synthetic corpus stays the default regression test")
    parser.add_argument("--n", type=int, default=20, help="synthetic documents per type (default 20)")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--with-llm", action="store_true", help="let the classifier call Ollama")
    parser.add_argument("--vision", action="store_true",
                        help="read photos and scans with the vision model (default: local Ollama qwen2.5vl)")
    parser.add_argument("--vision-mode", choices=("auto", "always"), default="auto",
                        help="auto: only documents the router sends (images, scans); always: every document "
                             "(for a fair OCR vs VLM comparison)")
    parser.add_argument("--limit", type=int, help="score only the first N documents of the corpus")
    parser.add_argument("--vision-model", help="override the vision model, e.g. qwen2.5vl:3b")
    parser.add_argument("--exclude-format", action="append", default=[],
                        help="skip a format, e.g. pdf_borderless (repeatable)")
    parser.add_argument("--allow-unverified", action="store_true",
                        help="score against labels not yet checked by a person (not a real measurement)")
    parser.add_argument("--out", default=str(RESULTS_DIR), help="where to write latest.json / latest.md")
    parser.add_argument("--min-field-accuracy", type=float)
    parser.add_argument("--min-error-detection", type=float)
    parser.add_argument("--min-review-precision", type=float)
    args = parser.parse_args(argv)
    if args.dataset and args.corpus:
        parser.error("use either --dataset or --corpus")
    if args.dataset:
        from benchmark.datasets import dataset_path

        args.corpus = str(dataset_path(args.dataset))
    if args.vision:
        from src import llm

        llm.configure(vision_model=args.vision_model)
    preflight(with_llm=args.with_llm, vision=args.vision, needs_ocr=bool(args.dataset))

    with tempfile.TemporaryDirectory() as tmp:
        corpus = Path(args.corpus) if args.corpus else Path(tmp)
        if not args.corpus:
            build_corpus(corpus, n=args.n, seed=args.seed)
        result = evaluate(corpus, with_llm=args.with_llm, exclude_formats=tuple(args.exclude_format),
                          allow_unverified=args.allow_unverified, vision=args.vision, vision_mode=args.vision_mode, limit=args.limit)

    if args.with_llm and result["llm_calls"] and result["llm_failures"] == result["llm_calls"]:
        print(f"ERROR: all {result['llm_calls']} classifier model calls failed; this run measured the rules, "
              "not the model.", file=sys.stderr)
    elif args.with_llm and result["llm_failures"]:
        print(f"WARNING: {result['llm_failures']} of {result['llm_calls']} classifier calls failed.", file=sys.stderr)
    out = Path(args.out)
    if args.corpus and args.out == str(RESULTS_DIR):
        out = Path(args.corpus) / "results"  # keep real-document results next to the documents
    out.mkdir(parents=True, exist_ok=True)
    (out / "latest.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    markdown = to_markdown(result)
    (out / "latest.md").write_text(markdown, encoding="utf-8")
    print(markdown)

    overall, failed = result["overall"], []
    gates = ((args.min_field_accuracy, overall["fields"]["accuracy"], "field accuracy"),
             (args.min_error_detection, overall["injected_errors_detected"], "error detection"),
             (args.min_review_precision, overall["review_precision"], "review precision"))
    for minimum, actual, name in gates:
        if minimum is not None and (actual or 0) < minimum:
            failed.append(f"{name} {actual} < {minimum}")
    if failed:
        print("GATE FAILED: " + "; ".join(failed), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
