"""
engine.py — Schema-driven, table-grounded extraction for any document type.

A document type is a YAML file in ``extractors/schemas/``. It names:

* **fields** with a type (money, percent, text, date, currency) and whether they are required,
* **label rules**, an ordered list saying which row labels mean which field
  ("Subtotal" -> net_amount, "Closing balance" -> closing_balance),
* **line items**: column roles and the words that identify them (Qty, Debit, Lohnart ...),
* **checks**: named arithmetic rules registered in ``CHECKS`` (net + VAT = total,
  opening + credits - debits = closing, gross - deductions = net ...),
* **validators** and **derivations**: named business rules and computed fields.

The engine reads the tables that table-rag (or the DOCX/XLSX/CSV readers) produced,
fills the fields with provenance, merges values found in the text, optionally asks
table-rag for missing fields, runs the checks and decides whether a human must review.
Adding a document type means writing a schema; only a genuinely new kind of
arithmetic needs a new check function.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from extractors.invoice import _parse_amount, extract_currency
from src.tables import provenance

SCHEMA_DIR = Path(__file__).parent / "schemas"

# How much each kind of evidence is trusted.
CONFIDENCE = {"table": 0.95, "table-rag": 0.85, "derived": 0.8, "regex": 0.7, "llm": 0.6, "human": 1.0}
REVIEW_CONFIDENCE = 0.65

AskFn = Callable[[str, str], dict | None]


# ── value parsing ──────────────────────────────────────────────────────────────

_NUMBER_TOKEN = re.compile(r"\(?[-−]?\s?\d[\d.,' ]*\d\)?|\(?[-−]?\d\)?")


def parse_money(cell: Any) -> float | None:
    """'1.428,00 €' -> 1428.0, 'EUR 1,428.00' -> 1428.0, '(50.00)' -> -50.0; None for '19%' or dates."""
    if cell is None:
        return None
    text = str(cell).strip()
    if not text or "%" in text:
        return None
    if re.fullmatch(r"\d{1,2}[./-]\d{1,2}[./-]\d{2,4}", text):
        return None
    tokens = _NUMBER_TOKEN.findall(text)
    if not tokens:
        return None
    token = tokens[-1].strip()
    negative = token.startswith(("-", "−", "(")) or text.startswith(("-", "−"))
    token = token.strip("()-− ").replace("'", "").replace(" ", "")
    value = _parse_amount(token)
    if value is None:
        return None
    return round(-value if negative else value, 2)


def parse_percent(text: Any) -> float | None:
    match = re.search(r"(\d{1,2}(?:[.,]\d+)?)\s*%", str(text or ""))
    if not match:
        return None
    return round(float(match.group(1).replace(",", ".")) / 100, 4)


def norm(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "").casefold()).strip(" :.-#")


def parse_value(kind: str, raw: Any) -> Any:
    if raw is None:
        return None
    if kind == "money":
        return parse_money(raw)
    if kind == "percent":
        return parse_percent(raw if "%" in str(raw) else f"{raw}%")
    text = str(raw).strip()
    return text or None


# ── schema ─────────────────────────────────────────────────────────────────────

@dataclass
class FieldSpec:
    name: str
    type: str = "text"
    required: bool = False
    question: str | None = None
    text_patterns: list[re.Pattern] = field(default_factory=list)
    percent_to: str | None = None  # a percentage printed in this field's label, e.g. "VAT 19%"
    from_headers: bool = False  # may be read from a header-style table: | Invoice No | Date |


@dataclass
class LabelRule:
    field: str
    pattern: re.Pattern
    mode: str = "starts"  # starts | contains


@dataclass
class LineSpec:
    roles: dict[str, tuple[str, ...]]
    types: dict[str, str]
    order: list[str]
    require_any: list[str]
    support_any: list[str]
    rightmost: set[str]
    label_role: str | None
    signed_amount: str | None = None  # a single +/- column split into credit/debit


@dataclass
class DocSchema:
    doc_type: str
    title: str
    fields: dict[str, FieldSpec]
    label_rules: list[LabelRule]
    line_items: LineSpec | None
    checks: list[str]
    validators: list[str]
    derive: list[str]
    sensitive: bool = False
    duplicate_keys: list[list[str]] = field(default_factory=list)

    @property
    def required(self) -> list[str]:
        return [name for name, spec in self.fields.items() if spec.required]


def _compile_rule(entry: dict) -> LabelRule:
    mode = "contains" if "contains" in entry else "starts"
    raw = entry.get("regex") or entry.get("contains") or entry.get("starts")
    if isinstance(raw, list):
        raw = "|".join(re.escape(norm(word)) for word in raw)
    pattern = rf"\b({raw})\b" if mode == "contains" else rf"^({raw})\b"
    return LabelRule(entry["field"], re.compile(pattern), mode)


def _schema_from_dict(data: dict) -> DocSchema:
    fields = {}
    for name, spec in (data.get("fields") or {}).items():
        spec = spec or {}
        fields[name] = FieldSpec(
            name=name,
            type=spec.get("type", "text"),
            required=bool(spec.get("required", False)),
            question=spec.get("question"),
            text_patterns=[re.compile(p, re.IGNORECASE) for p in spec.get("text_patterns", [])],
            percent_to=spec.get("percent_to"),
            from_headers=bool(spec.get("from_headers", False)),
        )
    line = None
    if data.get("line_items"):
        li = data["line_items"]
        columns = li["columns"]
        line = LineSpec(
            roles={role: tuple(norm(w) for w in spec["words"]) for role, spec in columns.items()},
            types={role: spec.get("type", "text") for role, spec in columns.items()},
            order=li.get("match_order", list(columns)),
            require_any=li["require_any"],
            support_any=li.get("support_any", []),
            rightmost=set(li.get("rightmost", [])),
            label_role=li.get("label_role"),
            signed_amount=li.get("signed_amount"),
        )
    return DocSchema(
        doc_type=data["doc_type"],
        title=data.get("title", data["doc_type"]),
        fields=fields,
        label_rules=[_compile_rule(rule) for rule in data.get("label_rules", [])],
        line_items=line,
        checks=list(data.get("checks", [])),
        validators=list(data.get("validators", [])),
        derive=list(data.get("derive", [])),
        sensitive=bool(data.get("sensitive", False)),
        duplicate_keys=[list(k) for k in data.get("duplicate_keys", [])],
    )


@lru_cache(maxsize=1)
def load_schemas() -> dict[str, DocSchema]:
    import yaml

    schemas = {}
    for path in sorted(SCHEMA_DIR.glob("*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        schema = _schema_from_dict(data)
        unknown = [name for name in schema.checks if name not in CHECKS]
        unknown += [name for name in schema.validators if name not in VALIDATORS]
        unknown += [name for name in schema.derive if name not in DERIVATIONS]
        unknown += [name for key in schema.duplicate_keys for name in key if name not in schema.fields]
        if unknown:
            raise ValueError(f"{path.name}: unknown check/validator/derivation/field {unknown}")
        schemas[schema.doc_type] = schema
    return schemas


def get_schema(doc_type: str) -> DocSchema | None:
    return load_schemas().get(str(doc_type or "").strip().casefold())


def require_schema(doc_type: str) -> DocSchema:
    """The schema of a document type that must exist (a record's own type, or a built-in one)."""
    schema = get_schema(doc_type)
    if schema is None:
        raise KeyError(f"no schema for document type {doc_type!r}")
    return schema


def supported_types() -> list[str]:
    return sorted(load_schemas())


# ── reading tables ─────────────────────────────────────────────────────────────

# Label words learned from people's corrections ({doc_type: {normalised label: field}}), set from
# memory (src/idp_memory.py) at the start of a run. They are used only when no schema rule matches.
LEARNED_LABELS: dict[str, dict[str, str]] = {}


def match_label(schema: DocSchema, label: Any) -> str | None:
    """Which field a row label is about: the schema's ordered label rules, then learned labels."""
    text = norm(label)
    if not text:
        return None
    for rule in schema.label_rules:
        if rule.pattern.search(text):
            return rule.field
    learned = LEARNED_LABELS.get(schema.doc_type, {}).get(re.sub(r"\s+", " ", text))
    return learned if learned in schema.fields else None


def _column(headers: list[str], words: tuple[str, ...], exclude: set[str], rightmost: bool) -> str | None:
    matches = [h for h in headers if h not in exclude
               and any(re.search(rf"\b{re.escape(w)}\b", norm(h)) for w in words)]
    if not matches:
        return None
    return matches[-1] if rightmost else matches[0]


def line_columns(spec: LineSpec, table: dict) -> dict[str, str | None] | None:
    headers = table["headers"]
    used: set[str] = set()
    roles: dict[str, str | None] = {}
    for role in spec.order:
        roles[role] = _column(headers, spec.roles[role], used, role in spec.rightmost)
        if roles[role]:
            used.add(roles[role])
    if not any(roles.get(r) for r in spec.require_any):
        return None
    if spec.support_any and not any(roles.get(r) for r in spec.support_any):
        return None
    if spec.label_role and not roles.get(spec.label_role):
        roles[spec.label_role] = next((h for h in headers if h not in used), headers[0])
    return roles


def _is_key_value_table(schema: DocSchema, table: dict) -> bool:
    if len(table["headers"]) != 2:
        return False
    if match_label(schema, table["headers"][1]):
        return False  # | Due Date | Vendor | over a value row: both headers are labels
    first = table["headers"][0]
    labels = [first] + [row["cells"].get(first, "") for row in table["rows"]]
    return any(match_label(schema, label) for label in labels)


def _rows(schema: DocSchema, table: dict) -> list[dict]:
    rows = list(table["rows"])
    if _is_key_value_table(schema, table):
        first, second = table["headers"]
        rows.insert(0, {"row_id": f"{table['table_id']}:header", "page": (table.get("pages") or [None])[0],
                        "label": first, "cells": {first: first, second: second}})
    return rows


def _value_from_row(spec: FieldSpec, others: list[str]) -> Any:
    if spec.type == "money":
        return next((parse_money(v) for v in reversed(others) if parse_money(v) is not None), None)
    if spec.type == "percent":
        return next((parse_percent(v) for v in others if parse_percent(v) is not None), None)
    return others[0].strip() if others else None


def scan_tables(schema: DocSchema, tables: list[dict]) -> dict:
    """Fields (with provenance) and line items found in the tables."""
    found: dict[str, tuple[Any, dict]] = {}
    items: list[dict] = []

    def keep(name: str, value: Any, table: dict, row: dict | None) -> None:
        if value is None or value == "" or name in found:
            return
        found[name] = (value, provenance(table, row, "table"))

    for table in tables:
        columns = line_columns(schema.line_items, table) if schema.line_items else None
        for row in _rows(schema, table):
            cells = row["cells"]
            values = [v for v in cells.values() if str(v).strip()]
            if not values:
                continue
            candidates = [values[0]]
            if columns and schema.line_items.label_role and columns.get(schema.line_items.label_role):
                described = cells.get(columns[schema.line_items.label_role], "")
                if described and described != values[0]:
                    candidates.append(described)
            field_name, label = None, None
            for candidate in candidates:
                field_name = match_label(schema, candidate)
                if field_name:
                    label = candidate
                    break

            if field_name:
                spec = schema.fields[field_name]
                others = [v for v in values if v is not label]
                if spec.percent_to:
                    rate = parse_percent(label) or next((parse_percent(v) for v in others if parse_percent(v)), None)
                    if rate is not None:
                        keep(spec.percent_to, rate, table, row)
                keep(field_name, _value_from_row(spec, others), table, row)
                continue

            if columns:
                item = _line_item(schema.line_items, columns, row)
                if item is not None:
                    items.append(item)

        if not _is_key_value_table(schema, table) and table["rows"]:
            first_row = table["rows"][0]
            for header in table["headers"]:
                name = match_label(schema, header)
                if name and schema.fields[name].from_headers:
                    keep(name, parse_value(schema.fields[name].type, first_row["cells"].get(header)), table,
                         first_row)

    currency = None
    if "currency" in schema.fields:
        for table in tables:
            blob = " ".join(table["headers"]) + " " + " ".join(
                str(v) for row in table["rows"] for v in row["cells"].values())
            currency = extract_currency(blob)
            if currency:
                break
    return {"found": found, "line_items": items, "currency": currency}


def _line_item(spec: LineSpec, columns: dict, row: dict) -> dict | None:
    cells = row["cells"]
    item: dict[str, Any] = {}
    for role, header in columns.items():
        if header is None:
            item[role] = None
            continue
        raw = cells.get(header)
        item[role] = parse_money(raw) if spec.types.get(role) == "money" else (str(raw).strip() or None)
    if spec.signed_amount and item.get(spec.signed_amount) is not None:
        amount = item[spec.signed_amount]
        if amount >= 0 and item.get("credit") is None:
            item["credit"] = amount
        elif amount < 0 and item.get("debit") is None:
            item["debit"] = -amount
    if "debit" in item and item.get("debit") is not None:
        item["debit"] = abs(item["debit"])
    if not any(item.get(role) is not None for role in spec.require_any):
        return None
    item["page"], item["row"] = row.get("page"), row.get("row_id")
    return item


def scan_text(schema: DocSchema, text: str) -> dict:
    """Fields printed in running text, using each field's text patterns (the regex fallback)."""
    out = {}
    for name, spec in schema.fields.items():
        for pattern in spec.text_patterns:
            match = pattern.search(text or "")
            if match:
                value = parse_value(spec.type, match.group(1))
                if value is not None:
                    out[name] = value
                    break
    if "currency" in schema.fields and "currency" not in out:
        currency = extract_currency(text or "")
        if currency:
            out["currency"] = currency
    return out


# ── checks, validators and derivations ─────────────────────────────────────────

def _check(name: str, expected: float, actual: float, tolerance: float) -> dict:
    difference = round(actual - expected, 2)
    return {"name": name, "ok": abs(difference) <= tolerance, "expected": round(expected, 2),
            "actual": round(actual, 2), "difference": difference}


def _sum(items: list[dict], role: str) -> float | None:
    values = [i[role] for i in items if i.get(role) is not None]
    return round(sum(values), 2) if values else None


def check_line_arithmetic(fields: dict, items: list[dict]) -> list[dict]:
    out = []
    for item in items:
        if None not in (item.get("quantity"), item.get("unit_price"), item.get("amount")):
            label = str(item.get("description") or "")[:40]
            out.append(_check(f"line '{label}' qty x unit price", item["quantity"] * item["unit_price"],
                              item["amount"], 0.01))
    return out


def check_invoice_totals(fields: dict, items: list[dict]) -> list[dict]:
    out = []
    items_sum = _sum(items, "amount")
    tolerance = max(0.02, 0.01 * len(items))
    net, vat, rate, total = (fields.get(k) for k in ("net_amount", "vat_amount", "vat_rate", "total_amount"))
    if items_sum is not None and net is not None:
        out.append(_check("line items = net amount", items_sum, net, tolerance))
    base = net if net is not None else items_sum
    if total is not None and base is not None:
        vat_value = vat if vat is not None else (round(base * rate, 2) if rate is not None else None)
        if vat_value is not None:
            out.append(_check("net + VAT = total", base + vat_value, total, tolerance))
        elif abs(total - base) <= tolerance:
            out.append(_check("net = total (no VAT)", base, total, tolerance))
    return out


def check_items_equal_total(fields: dict, items: list[dict]) -> list[dict]:
    items_sum, total = _sum(items, "amount"), fields.get("total_amount")
    if items_sum is None or total is None:
        return []
    return [_check("items = total", items_sum, total, max(0.02, 0.01 * len(items)))]


def check_bank_balance(fields: dict, items: list[dict]) -> list[dict]:
    out = []
    opening, closing = fields.get("opening_balance"), fields.get("closing_balance")
    credits, debits = _sum(items, "credit") or 0.0, _sum(items, "debit") or 0.0
    tolerance = max(0.02, 0.005 * len(items))
    if fields.get("total_credits") is not None and items:
        out.append(_check("transactions = total credits", credits, fields["total_credits"], tolerance))
    if fields.get("total_debits") is not None and items:
        out.append(_check("transactions = total debits", debits, fields["total_debits"], tolerance))
    if opening is not None and closing is not None and items:
        out.append(_check("opening + credits - debits = closing", opening + credits - debits, closing, tolerance))
    running = opening
    for item in items:
        if running is None or item.get("balance") is None:
            running = item.get("balance")
            continue
        expected = running + (item.get("credit") or 0.0) - (item.get("debit") or 0.0)
        label = f"{item.get('date') or ''} {str(item.get('description') or '')[:30]}".strip()
        result = _check(f"running balance after '{label}'", expected, item["balance"], 0.01)
        if not result["ok"]:
            out.append(result)  # only the breaks; a long statement would otherwise list every row
        running = item["balance"]
    return out


def check_payslip(fields: dict, items: list[dict]) -> list[dict]:
    gross, net, deductions = fields.get("gross_pay"), fields.get("net_pay"), fields.get("total_deductions")
    if deductions is None:
        deductions = _sum([i for i in items if i.get("kind") == "deduction"], "amount")
    if None in (gross, net, deductions):
        return []
    return [_check("gross - deductions = net", gross - abs(deductions), net, 0.02)]


def validate_iban(fields: dict) -> list[str]:
    iban = re.sub(r"\s+", "", str(fields.get("iban") or "")).upper()
    if not iban:
        return []
    if not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]{10,30}", iban):
        return [f"IBAN {fields['iban']!r} is not well-formed"]
    digits = "".join(str(int(ch, 36)) for ch in iban[4:] + iban[:4])
    if int(digits) % 97 != 1:
        return [f"IBAN {fields['iban']!r} fails its checksum"]
    return []


def derive_vat_rate(fields: dict, items: list[dict], sources: dict) -> None:
    net, vat = fields.get("net_amount"), fields.get("vat_amount")
    if fields.get("vat_rate") is None and net and vat is not None:
        fields["vat_rate"] = round(vat / net, 4)
        sources["vat_rate"] = {"method": "derived", "from": ["net_amount", "vat_amount"]}


def derive_total_from_items(fields: dict, items: list[dict], sources: dict) -> None:
    if fields.get("total_amount") is None and items:
        total = _sum(items, "amount")
        if total is not None:
            fields["total_amount"] = total
            sources["total_amount"] = {"method": "derived", "from": ["line_items"]}


def derive_deduction_kind(fields: dict, items: list[dict], sources: dict) -> None:
    """Payslip lines: tax and social-insurance lines are deductions, everything else earnings."""
    words = r"\b(tax|steuer|lohnsteuer|soli|solidarit|kirchensteuer|insurance|versicherung|kv|rv|av|pv|" \
            r"pension|rente|health|kranken|pflege|arbeitslosen|deduction|abzug)"
    for item in items:
        text = norm(item.get("description"))
        item["kind"] = "deduction" if re.search(words, text) else "earning"


CHECKS: dict[str, Callable[[dict, list[dict]], list[dict]]] = {
    "line_arithmetic": check_line_arithmetic,
    "invoice_totals": check_invoice_totals,
    "items_equal_total": check_items_equal_total,
    "bank_balance": check_bank_balance,
    "payslip_net": check_payslip,
}
VALIDATORS: dict[str, Callable[[dict], list[str]]] = {"iban": validate_iban}
DERIVATIONS: dict[str, Callable[[dict, list[dict], dict], None]] = {
    "vat_rate": derive_vat_rate,
    "total_from_items": derive_total_from_items,
    "deduction_kind": derive_deduction_kind,
}


# ── the extraction itself ──────────────────────────────────────────────────────

def _same(a: Any, b: Any) -> bool:
    if isinstance(a, (int, float)) or isinstance(b, (int, float)):
        try:
            return abs(float(a) - float(b)) <= 0.01
        except (TypeError, ValueError):
            return False
    return norm(a) == norm(b)


def _status(checks: list[dict]) -> str:
    if any(not c["ok"] for c in checks):
        return "mismatch"
    return "ok" if checks else "insufficient_data"


def run_checks(schema: DocSchema, fields: dict, items: list[dict]) -> list[dict]:
    checks = []
    for name in schema.checks:
        checks.extend(CHECKS[name](fields, items))
    return checks


def extract(schema: DocSchema, tables: list[dict], text: str = "", text_fields: dict | None = None,
            ask_fn: AskFn | None = None) -> dict:
    """Extract one document of ``schema``'s type from its tables and text."""
    fields: dict[str, Any] = {name: None for name in schema.fields}
    text_values = text_fields if text_fields is not None else scan_text(schema, text)
    sources: dict[str, dict] = {}
    for name, value in text_values.items():
        if name in fields and value is not None:
            fields[name] = value
            sources[name] = {"method": "regex"}

    conflicts = []
    scanned = scan_tables(schema, tables)
    for name, (value, source) in scanned["found"].items():
        current = fields.get(name)
        if current is not None and not _same(current, value):
            truncated = isinstance(current, str) and norm(current) in norm(value)
            conflicts.append({"field": name, "regex": current, "table": value, "chosen": "table",
                              "resolved": truncated})
        fields[name] = value
        sources[name] = source
    if "currency" in fields and fields["currency"] is None and scanned["currency"]:
        fields["currency"] = scanned["currency"]
        sources["currency"] = {"method": "table"}

    items = scanned["line_items"]
    for name in schema.derive:
        DERIVATIONS[name](fields, items, sources)

    if ask_fn is not None:
        for name, spec in schema.fields.items():
            if fields.get(name) is not None or not spec.question:
                continue
            try:
                result = ask_fn(name, spec.question)
            except Exception:
                result = None
            answer = (result or {}).get("answer", "")
            value = None if not answer or answer.strip().upper() == "NOT FOUND" else parse_value(spec.type, answer)
            if value is not None and (result or {}).get("source"):
                fields[name] = value
                sources[name] = {"method": "table-rag", "question": spec.question,
                                 "how": result.get("how"), "source": result.get("source")}

    checks = run_checks(schema, fields, items)
    status = _status(checks)
    rule_reasons = [reason for name in schema.validators for reason in VALIDATORS[name](fields)]
    return finalize(schema, fields, items, checks, status, sources, conflicts, rule_reasons)


def finalize(schema: DocSchema, fields: dict, items: list[dict], checks: list[dict], status: str,
             sources: dict, conflicts: list[dict], rule_reasons: list[str]) -> dict:
    field_confidence = {name: CONFIDENCE.get(src.get("method", "regex"), 0.5)
                        for name, src in sources.items() if fields.get(name) is not None}
    if status == "ok":
        # the table value of a number made the document's arithmetic add up, so the text
        # reading was the wrong one (e.g. a regex that took "Subtotal" for "Total")
        for conflict in conflicts:
            if not conflict["resolved"] and schema.fields[conflict["field"]].type in ("money", "percent"):
                conflict.update(resolved=True, resolved_by="checks")
    open_conflicts = [c for c in conflicts if not c["resolved"]]
    for conflict in open_conflicts:
        field_confidence[conflict["field"]] = min(field_confidence.get(conflict["field"], 1.0), 0.6)

    reasons: list[str] = []
    if status == "mismatch":
        reasons.append("numbers do not add up: " + "; ".join(c["name"] for c in checks if not c["ok"]))
    for conflict in open_conflicts:
        reasons.append(f"{conflict['field']}: text says {conflict['regex']!r}, table says {conflict['table']!r}")
    reasons.extend(rule_reasons)
    missing = [name for name in schema.required if fields.get(name) is None]
    if missing:
        reasons.append("missing required field(s): " + ", ".join(missing))

    required_conf = [field_confidence.get(name, 0.0) for name in schema.required]
    confidence = round(min(required_conf), 2) if required_conf else 0.0
    if status == "ok":
        confidence = round(min(1.0, confidence + 0.05), 2)
    elif status == "mismatch":
        confidence = min(confidence, 0.5)
    if rule_reasons:
        confidence = min(confidence, 0.5)
    if confidence < REVIEW_CONFIDENCE and not missing and not reasons:
        reasons.append(f"low extraction confidence ({confidence})")

    return {
        "doc_type": schema.doc_type,
        "fields": fields,
        "line_items": items,
        "checks": checks,
        "status": status,
        "field_sources": sources,
        "field_confidence": field_confidence,
        "conflicts": conflicts,
        "confidence": confidence,
        "needs_review": bool(reasons),
        "review_reasons": reasons,
    }


def apply_corrections(schema: DocSchema, record: dict, corrections: dict, reviewer: str = "human") -> dict:
    """A reviewer's answers become 'human' evidence; checks are re-run and the review closes."""
    record = dict(record)
    fields = dict(record["fields"])
    sources = dict(record.get("field_sources", {}))
    confidence = dict(record.get("field_confidence", {}))
    for name, value in corrections.items():
        spec = schema.fields.get(name)
        fields[name] = parse_value(spec.type, value) if spec and isinstance(value, str) else value
        sources[name] = {"method": reviewer}
        confidence[name] = CONFIDENCE["human"]
    checks = run_checks(schema, fields, record.get("line_items", []))
    record.update(fields=fields, field_sources=sources, field_confidence=confidence, checks=checks,
                  status=_status(checks), needs_review=False, reviewed_by=reviewer, review_reasons=[],
                  resolved_reasons=record.get("review_reasons", []))
    return record
