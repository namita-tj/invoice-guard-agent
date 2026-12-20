"""
label.py — Draft ground-truth labels for your own documents.

Typing every value of 20 documents by hand is slow, so this runs the pipeline once and
writes what it found as a *draft* (``labels.draft.json``). You then open each document,
correct every value against what is printed, set ``"verified": true`` and save the file
as ``labels.json``. The benchmark refuses labels that are not verified, because an
unchecked draft would only measure the pipeline against itself.

Usage::

    python -m benchmark.label benchmark/real            # writes benchmark/real/labels.draft.json
    # ... check and correct every entry, set "verified": true, save as labels.json ...
    python -m benchmark.run --corpus benchmark/real

Keep real documents out of git: ``benchmark/real/`` is ignored, and so should be anything
with names, addresses, IBANs or salaries in it. Black those out before labelling.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmark.run import process

SUPPORTED = {".pdf", ".docx", ".xlsx", ".csv"}
FORMATS = {".pdf": "pdf", ".docx": "docx", ".xlsx": "xlsx", ".csv": "csv"}


def draft(folder: Path) -> list[dict]:
    from extractors.engine import get_schema

    entries, history = [], []
    for path in sorted(p for p in folder.iterdir() if p.suffix.lower() in SUPPORTED):
        result = process(path, with_llm=False, history=history)
        history.append(result["history_entry"])
        doc_type = result["predicted_type"]
        schema = get_schema(doc_type)
        field_names = list(schema.fields) if schema else []
        entries.append({
            "file": path.name,
            "doc_type": doc_type,
            "lang": "?",
            "fmt": FORMATS[path.suffix.lower()],
            "layout": "real",
            "truth": {name: result["fields"].get(name) for name in field_names},
            "line_items": result["line_items"],
            "injected_error": None,
            "expect_review": False,
            "verified": False,
            "notes": "",
            "_pipeline_said": {
                "needs_review": result["needs_review"],
                "review_reasons": result["review_reasons"],
                "duplicate_of": result["duplicate_of"],
            },
        })
    return entries


HOW_TO = """\
Next: open each document and check its entry in {draft}
  - doc_type:      invoice | receipt | bank_statement | payslip (fix it if the pipeline guessed wrong)
  - truth:         every value exactly as printed; null where the document does not show it.
                   Amounts as numbers (1428.0), VAT rates as fractions (0.19), dates as printed.
  - line_items:    the number of item / transaction rows on the document
  - expect_review: true if a careful human would want to look at it (numbers don't add up,
                   a duplicate, something missing); false otherwise
  - lang:          en or de
  - verified:      true once you have checked the entry against the document
Then save the file as {labels} and run:  python -m benchmark.run --corpus {folder}
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", help="folder with your (anonymised) documents")
    args = parser.parse_args(argv)
    folder = Path(args.folder)
    if not folder.is_dir():
        parser.error(f"not a folder: {folder}")
    entries = draft(folder)
    if not entries:
        print(f"No PDF, DOCX, XLSX or CSV files in {folder}.")
        return 1
    target = folder / "labels.draft.json"
    target.write_text(json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote a draft for {len(entries)} document(s) to {target}\n")
    print(HOW_TO.format(draft=target, labels=folder / "labels.json", folder=folder))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
