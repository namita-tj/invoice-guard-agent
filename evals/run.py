"""run.py — Score the agents on the eval cases, for one model or several.

    python -m evals.run --fake                                  # CI: a scripted model, no network
    python -m evals.run --models ollama:llama3.2 groq:openai/gpt-oss-120b google:gemini-2.5-flash
    python -m evals.run --models groq:openai/gpt-oss-120b --agent corpus --judge groq:openai/gpt-oss-120b

Reports pass rate, tool-call accuracy, grounding, steps, judge score, latency and cost per model
(Markdown and JSON in ``evals/results/``). With ``IDP_LANGFUSE=1`` every case is a trace with its
scores attached. The cases use invented documents only, so hosted providers are fine.
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from dataclasses import replace
from pathlib import Path
from statistics import mean

from evals import harness

RESULTS_DIR = Path(__file__).parent / "results"
SCORES = ("passed", "tool_score", "grounded")


def parse_model(spec: str):
    """'provider:model' (model optional) to LLM settings."""
    from src import llm

    provider, _, model = spec.partition(":")
    settings = replace(llm.settings_from_env(), provider=provider.strip().lower(), model=model or None)
    llm.validate(settings)
    return settings


def _score_langfuse(result: dict) -> None:
    from src import tracing

    for name in ("passed", "tool_score", "grounded", "judge"):
        if result.get(name) is not None:
            tracing.score(f"eval.{name}", float(result[name]), "; ".join(result["failures"])[:300] or None)


def evaluate(cases: list[dict], settings=None, judge=None, fake: bool = False, run_id: str | None = None) -> list[dict]:
    """Run every case; ``settings`` is the model under test (ignored with ``fake``)."""
    from src import llm, tracing

    run_id = run_id or uuid.uuid4().hex[:8]
    label = "fake" if fake else settings.label()
    results = []
    for case in cases:
        model = harness.oracle_model(case) if fake else llm.chat_model(settings, temperature=0)
        with tracing.document_trace({"name": case["id"]}, f"eval-{run_id}", label):
            result = harness.run_case(case, model, judge=judge)
            if not fake and result["status"] != "unavailable":
                result["cost_usd"] = llm.cost_usd(result["input_tokens"], result["output_tokens"],
                                                  settings.model_name, settings.provider)
            _score_langfuse(result)
        results.append({**result, "model": label})
        if result["status"] == "unavailable":
            print(f"  ⚠ {label} is unavailable ({result['answer'][:100]}); skipping its remaining cases")
            break
    tracing.flush()
    return results


def summarise(results: list[dict]) -> dict:
    n = len(results)
    judged = [r["judge"] for r in results if r.get("judge") is not None]
    costs = [r["cost_usd"] for r in results if r.get("cost_usd") is not None]
    by_agent = {a: round(mean(r["passed"] for r in results if r["agent"] == a), 3)
                for a in harness.AGENTS if any(r["agent"] == a for r in results)}
    return {
        "cases": n, "pass_rate": round(mean(r["passed"] for r in results), 3) if n else 0.0,
        "tool_accuracy": round(mean(r["tool_score"] for r in results), 3) if n else 0.0,
        "grounded_rate": round(mean(r["grounded"] for r in results), 3) if n else 0.0,
        "avg_steps": round(mean(r["steps"] for r in results), 2) if n else 0.0,
        "judge": round(mean(judged), 3) if judged else None,
        "avg_latency_s": round(mean(r["latency_s"] for r in results), 2) if n else 0.0,
        "tokens": sum(r["input_tokens"] + r["output_tokens"] for r in results),
        "cost_usd": round(sum(costs), 4) if costs else None, "by_agent": by_agent,
    }


def markdown(summaries: dict[str, dict]) -> str:
    rows = ["| model | cases | pass | tools | grounded | steps | judge | latency s | tokens | cost $ |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for label, s in summaries.items():
        judge = "–" if s["judge"] is None else f"{s['judge']:.0%}"
        cost = "n/a" if s["cost_usd"] is None else f"{s['cost_usd']:.4f}"
        rows.append(f"| {label} | {s['cases']} | {s['pass_rate']:.0%} | {s['tool_accuracy']:.0%} | "
                    f"{s['grounded_rate']:.0%} | {s['avg_steps']} | {judge} | {s['avg_latency_s']} | "
                    f"{s['tokens']} | {cost} |")
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate the IDP agents")
    parser.add_argument("--fake", action="store_true", help="Replay each case's scripted answer (no model, for CI)")
    parser.add_argument("--models", nargs="+", metavar="PROVIDER:MODEL", help="Models to compare")
    parser.add_argument("--judge", metavar="PROVIDER:MODEL", help="LLM judge for answers that have a rubric")
    parser.add_argument("--agent", choices=harness.AGENTS)
    parser.add_argument("--tag", help="Only cases with this tag")
    parser.add_argument("--cases", default=str(harness.CASES_DIR), help="Folder of case files")
    parser.add_argument("--limit", type=int, help="Only the first N cases (cheap smoke run)")
    parser.add_argument("--out", default=str(RESULTS_DIR))
    parser.add_argument("--min-pass", type=float, default=None, help="Exit 1 if any model's pass rate is lower")
    args = parser.parse_args(argv)
    if not args.fake and not args.models:
        parser.error("name --models, or use --fake")

    cases = harness.load_cases(args.cases, args.agent, args.tag)[: args.limit]
    if not cases:
        parser.error("no cases match")
    from src import llm

    judge = llm.chat_model(parse_model(args.judge), temperature=0) if args.judge and not args.fake else None
    run_id = uuid.uuid4().hex[:8]
    targets = [("fake", None)] if args.fake else [(m, parse_model(m)) for m in args.models]
    all_results, summaries = [], {}
    for label, settings in targets:
        print(f"{label}: {len(cases)} cases")
        results = evaluate(cases, settings, judge, fake=args.fake, run_id=run_id)
        all_results += results
        summaries[settings.label() if settings else label] = summarise(results)
        for r in results:
            if not r["passed"]:
                print(f"  ✗ {r['id']}: {'; '.join(r['failures'])}")
    table = markdown(summaries)
    print("\n" + table)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "latest.json").write_text(json.dumps({"summary": summaries, "results": all_results}, indent=1,
                                                ensure_ascii=False), encoding="utf-8")
    (out / "latest.md").write_text(table + "\n", encoding="utf-8")
    if args.min_pass is not None and any(s["pass_rate"] < args.min_pass for s in summaries.values()):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
