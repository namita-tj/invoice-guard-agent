"""The eval harness: scoring is deterministic, and a scripted model passes or fails for the right reasons."""

import copy
import json

import pytest

from evals import harness, metrics
from evals.run import main, markdown, summarise


def case(cid):
    return copy.deepcopy(next(c for c in harness.load_cases() if c["id"] == cid))


def score(c):
    return harness.run_case(c, harness.oracle_model(c))


def test_every_case_passes_with_its_scripted_answer():
    cases = harness.load_cases()
    assert {c["agent"] for c in cases} == {"repair", "corpus", "action"}
    assert all(sum(c["agent"] == a for c in cases) >= 20 for a in ("repair", "corpus"))
    failed = [r["id"] for r in (score(c) for c in cases) if not r["passed"]]
    assert not failed


def test_an_invented_number_fails_grounding():
    c = case("corpus-01")
    c["oracle"][-1] = {"say": "The invoice totals 999.99 EUR."}
    result = score(c)
    assert not result["passed"] and result["grounded"] is False


def test_skipping_the_required_tool_fails():
    c = case("corpus-01")
    c["oracle"] = [x for x in c["oracle"] if x.get("tool") != "get_document"]
    result = score(c)
    assert not result["passed"] and result["tool_score"] == 0.0


def test_a_fix_for_a_wrong_printed_total_is_refused_and_expected_so():
    wrong = harness.load_cases(tag="wrong-total")
    assert wrong and all(c["expect"]["fix"] is None for c in wrong)
    assert score(copy.deepcopy(wrong[0]))["passed"]
    c = copy.deepcopy(wrong[0])  # a model that tries to "fix" it anyway is stopped by the runtime's checks
    vals = c["oracle"][2]["args"]["values"]
    c["oracle"][3:3] = [{"tool": "propose_fix", "args": {"values": vals, "explanation": "x"}}]
    assert score(c)["passed"] and not score(c)["failures"]


def test_forbidden_tool_fails():
    c = case("corpus-01")
    c["expect"]["forbidden_tools"] = ["list_documents"]
    assert not score(c)["passed"]


def test_judge_score_below_threshold_fails():
    class Judge:
        def invoke(self, prompt):
            return type("R", (), {"content": 'noise {"score": 2, "reason": "vague"} '})()

    c = case("corpus-01")
    result = harness.run_case(c, harness.oracle_model(c), judge=Judge())
    assert result["judge"] == 0.25 and not result["passed"]


def test_number_parsing_and_matching():
    assert metrics.parse_number("1,428.00") == metrics.parse_number("1.428,00") == 1428.0
    assert metrics.contains("total 1,428.00 EUR", "1428") and not metrics.contains("total 1,428.00", "1,482")
    assert metrics.ungrounded("paid 50 in 3 invoices", "") == []  # small whole numbers are counts
    assert metrics.ungrounded("owes 1,500.00", "total 1,428.00") == [1500.0]


def test_bad_case_files_are_rejected(tmp_path):
    (tmp_path / "x.json").write_text(json.dumps([{"id": "a", "agent": "nope", "expect": {}}]))
    with pytest.raises(harness.CaseError):
        harness.load_cases(tmp_path)


def test_summary_and_cli_gate(tmp_path, capsys):
    assert main(["--fake", "--limit", "5", "--out", str(tmp_path), "--min-pass", "1.0"]) == 0
    assert (tmp_path / "latest.json").exists()
    s = summarise([{"passed": True, "tool_score": 1.0, "grounded": True, "steps": 2, "judge": None,
                    "latency_s": 0.1, "input_tokens": 1, "output_tokens": 1, "agent": "repair"}])
    assert "| fake |" in markdown({"fake": s}) and s["pass_rate"] == 1.0
