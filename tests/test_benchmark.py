"""The extraction benchmark as a regression gate (needs the real table-rag package)."""

import json

import pytest

from benchmark.run import compare_fields, same

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")


class TestScoring:
    def test_same(self):
        assert same(1428.0, 1428.004) and not same(1428.0, 1429.0)
        assert same(0.19, 0.19) and not same(0.19, 0.07)
        assert same("Nordlicht GmbH", "nordlicht  gmbh.")
        assert same("DE89 3704 0044 0532 0130 00", "DE89370400440532013000")

    def test_compare_fields(self):
        truth = {"a": 1.0, "b": "x", "c": None, "d": 5.0, "e": None}
        got = {"a": 1.0, "b": "y", "c": "z", "d": None}
        assert compare_fields(truth, got) == {"a": "correct", "b": "wrong", "c": "spurious", "d": "missed",
                                              "e": "absent"}


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    pytest.importorskip("tablerag.ingest.structured", reason="table-rag is not installed")
    from benchmark.generate import build_corpus
    from benchmark.run import evaluate

    corpus = tmp_path_factory.mktemp("corpus")
    build_corpus(corpus, n=6, seed=11, error_rate=0.35)
    return evaluate(corpus, exclude_formats=("pdf_borderless",))


def test_every_document_type_is_recognised(result):
    assert result["overall"]["classification_accuracy"] == 1.0


def test_field_accuracy_on_ruled_tables(result):
    assert result["overall"]["fields"]["accuracy"] >= 0.97
    assert result["overall"]["fields"]["precision"] >= 0.98


def test_every_injected_error_is_caught(result):
    assert result["overall"]["injected_errors_detected"] == 1.0


def test_clean_documents_are_not_sent_to_review(result):
    assert result["overall"]["review_precision"] >= 0.9


def test_every_duplicate_is_caught_without_false_alarms(result):
    assert result["overall"]["duplicates_caught"] == 1.0
    assert result["overall"]["false_duplicate_flags"] == 0


def test_vendor_memory_catches_new_bank_details_without_false_alarms(result):
    assert result["overall"]["bank_changes_caught"] == 1.0
    assert result["overall"]["false_memory_alerts"] == 0


def test_tables_beat_text_only(result):
    overall = result["overall"]
    assert overall["fields"]["accuracy"] - overall["baseline_text_only"]["accuracy"] >= 0.3


def test_each_type_has_results(result):
    assert set(result["slices"]["doc_type"]) == {"invoice", "receipt", "bank_statement", "payslip"}


def test_cli_writes_reports_and_gates(tmp_path):
    pytest.importorskip("tablerag.ingest.structured", reason="table-rag is not installed")
    from benchmark.run import main

    out = tmp_path / "results"
    assert main(["--n", "2", "--seed", "3", "--out", str(out), "--exclude-format", "pdf_borderless"]) == 0
    assert json.loads((out / "latest.json").read_text())["overall"]["documents"] >= 8  # plus duplicates
    assert "# Extraction benchmark" in (out / "latest.md").read_text()
    assert main(["--n", "2", "--seed", "3", "--out", str(out), "--min-field-accuracy", "1.01"]) == 1


def test_real_document_flow(tmp_path):
    """Draft labels -> the benchmark refuses them unverified -> verified labels are scored."""
    pytest.importorskip("tablerag.ingest.structured", reason="table-rag is not installed")
    import shutil

    from benchmark.generate import build_corpus
    from benchmark.label import main as label_main
    from benchmark.run import main as run_main

    source = tmp_path / "source"
    truth = {e["file"]: e for e in build_corpus(source, n=2, seed=5, duplicates=False) if e["fmt"] == "pdf"}
    real = tmp_path / "real"
    real.mkdir()
    for name in truth:
        shutil.copy(source / name, real / name)

    assert label_main([str(real)]) == 0
    draft = json.loads((real / "labels.draft.json").read_text())
    assert {e["file"] for e in draft} == set(truth)
    assert all(e["verified"] is False and e["layout"] == "real" for e in draft)
    by_file = {e["file"]: e for e in draft}
    assert by_file[next(iter(truth))]["truth"]  # pre-filled from the pipeline

    (real / "labels.json").write_text(json.dumps(draft))
    with pytest.raises(SystemExit, match="not verified"):
        run_main(["--corpus", str(real)])

    for entry in draft:  # a person checks every entry against its document
        entry.update(truth=truth[entry["file"]]["truth"], expect_review=truth[entry["file"]]["expect_review"],
                     verified=True)
    (real / "labels.json").write_text(json.dumps(draft))
    assert run_main(["--corpus", str(real)]) == 0
    result = json.loads((real / "results" / "latest.json").read_text())
    assert result["overall"]["documents"] == len(truth)


def test_missing_labels_explains_what_to_do(tmp_path):
    from benchmark.run import main as run_main

    with pytest.raises(SystemExit, match="benchmark.label"):
        run_main(["--corpus", str(tmp_path)])


def test_provenance_and_check_coverage_are_reported(result):
    overall = result["overall"]
    assert overall["provenance_coverage"] == 1.0
    assert 0 < overall["check_coverage"] <= 1.0


def test_preflight_refuses_to_run_without_ocr(monkeypatch):
    import sys

    from benchmark import run

    monkeypatch.setitem(sys.modules, "pytesseract", None)  # import fails, like a machine without Tesseract
    with pytest.raises(SystemExit, match="Tesseract"):
        run.preflight(with_llm=False, vision=False, needs_ocr=True)
