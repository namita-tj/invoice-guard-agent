"""metrics.py — Deterministic scoring for one agent run, and the optional LLM judge.

Everything here is pure, so it is tested without a model.

* **tools**: the expected tool calls happened, in order (other calls in between are fine),
  with the expected arguments, and no forbidden tool was called.
* **steps**: the number of tool calls is within the case's budget.
* **grounding**: every number in the final answer appears in the document or in what the
  tools returned. A number the model invented fails the case, even when the answer reads well.
* **answer**: required strings (or numbers, compared by value) appear; banned ones do not.
"""

from __future__ import annotations

import json
import re

_NUMBER = re.compile(r"\d[\d.,]*\d|\d")


def parse_number(token: str) -> float | None:
    """'1,428.00' and '1.428,00' are both 1428.0; '1.428' is 1.428 only if it has no thousands grouping."""
    token = token.strip(".,")
    if not token:
        return None
    last = max(token.rfind("."), token.rfind(","))
    if last == -1:
        return float(token)
    digits_after = len(token) - last - 1
    if digits_after == 3 and re.fullmatch(r"\d{1,3}([.,]\d{3})+", token):
        return float(re.sub(r"[.,]", "", token))  # thousands separator only
    whole = re.sub(r"[.,]", "", token[:last])
    try:
        return float(f"{whole}.{token[last + 1:]}")
    except ValueError:
        return None


def numbers(text: str) -> set[float]:
    return {n for n in (parse_number(t) for t in _NUMBER.findall(text or "")) if n is not None}


def ungrounded(answer: str, evidence: str, ignore: str = "") -> list[float]:
    """Numbers in the answer found nowhere in the evidence or the question. Small whole numbers are counts, not facts."""
    allowed = numbers(evidence) | numbers(ignore)
    return sorted(n for n in numbers(answer) - allowed if not (n == int(n) and abs(n) < 100))


def contains(answer: str, needle) -> bool:
    """A number matches by value ('1428' finds '1,428.00'); text matches case-insensitively."""
    text = str(needle)
    if re.fullmatch(r"-?[\d.,]+", text) and parse_number(text) is not None:
        return parse_number(text) in numbers(answer)
    return text.casefold() in (answer or "").casefold()


def _subset(want, have) -> bool:
    if isinstance(want, dict):
        return isinstance(have, dict) and all(k in have and _subset(v, have[k]) for k, v in want.items())
    if isinstance(want, (int, float)) and not isinstance(want, bool):
        try:
            return abs(float(have) - float(want)) < 0.005
        except (TypeError, ValueError):
            return False
    if isinstance(want, str) and isinstance(have, str):
        return want.casefold() in have.casefold()
    return want == have


def score_tools(steps: list[dict], expect: dict) -> dict:
    """Fraction of expected tools called in order, whether the expected arguments were seen, forbidden calls."""
    called = [s["tool"] for s in steps]
    wanted = list(expect.get("tools", []))
    matched, position = 0, 0
    for name in wanted:
        if name in called[position:]:
            position += called[position:].index(name) + 1
            matched += 1
    args_ok = all(any(s["tool"] == w["tool"] and _subset(w["args"], s["args"]) for s in steps)
                  for w in expect.get("args", []))
    forbidden = [n for n in called if n in expect.get("forbidden_tools", [])]
    return {"score": matched / len(wanted) if wanted else 1.0, "args_ok": args_ok, "forbidden": forbidden,
            "ok": matched == len(wanted) and args_ok and not forbidden}


def score_answer(answer: str, expect: dict) -> list[str]:
    """Problems with the final answer (empty list when it is fine)."""
    problems = [f"answer lacks {n!r}" for n in expect.get("answer_contains", []) if not contains(answer, n)]
    problems += [f"answer contains {n!r}" for n in expect.get("answer_not_contains", []) if contains(answer, n)]
    return problems


def score_fix(expected: dict | None, actual: dict | None) -> str | None:
    """Repair only: the accepted fix must equal the expected values (None means no fix may be accepted)."""
    if expected is None:
        return "accepted a fix that should have been refused" if actual else None
    if not actual:
        return "no fix accepted"
    got = actual.get("values", {})
    wrong = [k for k, v in expected.items() if k not in got or abs(float(got[k]) - float(v)) > 0.005]
    return f"wrong fix values for {wrong}" if wrong else None


# ── LLM as judge ───────────────────────────────────────────────────────────────

JUDGE_PROMPT = """You grade an AI assistant's answer about business documents.

Question: {question}

What the assistant's tools returned (the only facts it may use):
{evidence}

Assistant's answer:
{answer}

Rubric: {rubric}
Also penalise any claim the tool output does not support.

Score 1-5 (5 = fully correct, grounded and clear; 3 = partly right; 1 = wrong or invented).
Reply with JSON only: {{"score": <1-5>, "reason": "<one sentence>"}}"""

JUDGE_PASS = 0.75  # a 4 out of 5 or better


def judge_answer(model, question: str, evidence: str, answer: str, rubric: str) -> dict:
    """Ask a model to grade an answer against the rubric. Returns {"score": 0..1, "reason": str}."""
    reply = model.invoke(JUDGE_PROMPT.format(question=question, evidence=evidence[:6000], answer=answer,
                                             rubric=rubric))
    text = str(getattr(reply, "content", reply))
    match = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        data = json.loads(match.group(0)) if match else {}
        raw = float(data["score"])
    except (ValueError, KeyError, TypeError):
        return {"score": 0.0, "reason": f"judge reply not understood: {text[:80]}"}
    return {"score": max(0.0, min(1.0, (raw - 1) / 4)), "reason": str(data.get("reason", ""))[:200]}
