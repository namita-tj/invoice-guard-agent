"""
idp_memory.py — What the agent remembers between runs, and how it uses it.

Two kinds of memory, both structured, both traceable, both deletable:

* **Vendor profiles** (invoices and receipts): the IBAN, currency, VAT rate, invoice-number
  shape and usual amounts each vendor has used before. A new document is compared with its
  vendor's profile:

  - IBAN or currency changed -> **review** ("Nordlicht's IBAN changed": the classic
    invoice-fraud pattern of new bank details on an otherwise normal invoice)
  - VAT rate or invoice-number shape changed, or an unusually high amount -> a **note**

* **Learned label words**: when a person corrects a field and the document printed it next
  to a label the schema does not know (say "Endbetrag" for the total), that label is
  counted; after two confirmations it is used like a schema rule.

Who may write: only a **verified** document (checks passed, no review needed) or a
**person** (accepting or correcting in review). Agents have no memory tool, and nothing a
document merely says is remembered — a PDF cannot talk its way into the memory.

Memory suggests, checks decide: an alert sends a document to review, it never changes a
value the document shows.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

MEMORY_PATH = Path(__file__).parent / "idp_memory.json"
LABEL_CONFIRMATIONS = 2  # corrections needed before a learned label is used
OUTLIER_FACTOR = 3.0

# doc_type -> (field naming the vendor, fields to remember, amount field, number field)
PROFILED = {
    "invoice": ("vendor", ("iban", "currency", "vat_rate"), "total_amount", "invoice_id"),
    "receipt": ("merchant", ("currency",), "total_amount", None),
}
REVIEW_FIELDS = {"iban", "currency"}  # a change in these needs a person


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _norm(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").casefold()).strip(" .:,;")


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) < 1e-6
    return _norm(a).replace(" ", "") == _norm(b).replace(" ", "")


def number_shape(value: Any) -> str:
    """'INV-2026-361' -> 'AAA-9999-999': the format, without the running number."""
    return re.sub(r"[A-Za-z]", "A", re.sub(r"\d", "9", str(value or "")))


def mask(value: Any) -> str:
    text = re.sub(r"\s+", "", str(value or ""))
    return f"{text[:4]}…{text[-4:]}" if len(text) > 10 else text


class Memory:
    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path else MEMORY_PATH
        self.data: dict = {"vendors": {}, "labels": {}}
        if self.path.exists():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                self.data.update({k: loaded.get(k, {}) for k in ("vendors", "labels")})
            except (OSError, json.JSONDecodeError):
                pass  # a broken file must never stop processing; it is rewritten on the next save

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    # ── vendor profiles ────────────────────────────────────────────────────────

    @staticmethod
    def vendor_key(doc_type: str, fields: dict) -> str | None:
        if doc_type not in PROFILED:
            return None
        name = fields.get(PROFILED[doc_type][0])
        return f"{doc_type}:{_norm(name)}" if name else None

    def profile(self, doc_type: str, fields: dict) -> dict | None:
        key = self.vendor_key(doc_type, fields)
        return self.data["vendors"].get(key) if key else None

    def check(self, doc_type: str, fields: dict) -> list[dict]:
        """Compare a document with its vendor's profile. Returns alerts; never changes the document."""
        profile = self.profile(doc_type, fields)
        if not profile:
            return []
        name_field, remembered, amount_field, number_field = PROFILED[doc_type]
        vendor = profile["name"]
        alerts = []
        for name in remembered:
            known, now = profile["fields"].get(name), fields.get(name)
            if not known or now is None or _same(known["value"], now):
                continue
            seen = known["confirmed"]
            if name == "iban":
                message = (f"IBAN changed for {vendor}: {seen} earlier document(s) used {mask(known['value'])}, "
                           f"this one asks for payment to {mask(now)}")
            else:
                message = f"{name.replace('_', ' ')} changed for {vendor}: was {known['value']}, now {now}"
            alerts.append({"field": name, "remembered": known["value"], "now": now, "message": message,
                           "severity": "review" if name in REVIEW_FIELDS else "note"})
        shape = profile.get("number_shape")
        if number_field and shape and fields.get(number_field) and shape["confirmed"] >= 2:
            now_shape = number_shape(fields[number_field])
            if now_shape != shape["value"]:
                alerts.append({"field": number_field, "remembered": shape["value"], "now": now_shape,
                               "severity": "note",
                               "message": f"invoice number format differs from {vendor}'s usual {shape['value']}"})
        amounts, value = profile.get("amounts") or {}, fields.get(amount_field)
        if value is not None and amounts.get("count", 0) >= 3 and value > OUTLIER_FACTOR * amounts["max"]:
            alerts.append({"field": amount_field, "remembered": amounts["max"], "now": value, "severity": "note",
                           "message": f"{value:,.2f} is over {OUTLIER_FACTOR:g}x the highest amount seen from "
                                      f"{vendor} ({amounts['max']:,.2f})"})
        return alerts

    def learn_document(self, doc_type: str, fields: dict, document: str, sha256: str | None, source: str) -> bool:
        """Remember a verified or human-confirmed document. Returns False if it is not profiled or already known."""
        if source not in ("verified", "human"):
            raise ValueError("memory only learns from verified documents or people")
        key = self.vendor_key(doc_type, fields)
        if not key:
            return False
        name_field, remembered, amount_field, number_field = PROFILED[doc_type]
        profile = self.data["vendors"].setdefault(key, {
            "name": fields[name_field], "doc_type": doc_type, "fields": {}, "amounts": {}, "documents": [],
            "first_seen": _now()})
        seen_ids = {d.get("sha256") or d.get("name") for d in profile["documents"]}
        if (sha256 or document) in seen_ids:
            return False  # the same document again (a re-run): no extra confirmation
        for name in remembered:
            value = fields.get(name)
            if value is None:
                continue
            known = profile["fields"].get(name)
            if known and _same(known["value"], value):
                known.update(confirmed=known["confirmed"] + 1, last_seen=_now(), source=source)
            else:
                history = ([{"value": known["value"], "until": _now()}] + known.get("previous", []))[:5] if known else []
                profile["fields"][name] = {"value": value, "confirmed": 1, "first_seen": _now(), "last_seen": _now(),
                                           "source": source, "previous": history}
        if number_field and fields.get(number_field):
            shape = number_shape(fields[number_field])
            current = profile.get("number_shape")
            profile["number_shape"] = ({"value": shape, "confirmed": current["confirmed"] + 1}
                                       if current and current["value"] == shape else {"value": shape, "confirmed": 1})
        amount = fields.get(amount_field)
        if amount is not None:
            stats = profile["amounts"]
            stats.update(count=stats.get("count", 0) + 1, max=max(stats.get("max", amount), amount),
                         min=min(stats.get("min", amount), amount), sum=round(stats.get("sum", 0) + amount, 2))
        profile["documents"] = (profile["documents"] + [{"name": document, "sha256": sha256, "source": source,
                                                          "at": _now()}])[-20:]
        profile["last_seen"] = _now()
        return True

    def forget_vendor(self, name: str) -> list[str]:
        removed = [k for k, p in self.data["vendors"].items() if _norm(p["name"]) == _norm(name)]
        for key in removed:
            del self.data["vendors"][key]
        return removed

    # ── learned label words ────────────────────────────────────────────────────

    def learn_label(self, doc_type: str, label: str, field: str, document: str) -> int:
        entry = self.data["labels"].setdefault(doc_type, {}).setdefault(_norm(label), {
            "field": field, "label": label.strip(), "confirmed": 0, "documents": []})
        if entry["field"] != field:  # the same words now mean something else: start over
            entry.update(field=field, confirmed=0, documents=[])
        if document not in entry["documents"]:
            entry["confirmed"] += 1
            entry["documents"] = (entry["documents"] + [document])[-10:]
        return entry["confirmed"]

    def learned_labels(self) -> dict[str, dict[str, str]]:
        """Labels confirmed often enough to be used: {doc_type: {normalised label: field}}."""
        return {doc_type: {label: e["field"] for label, e in labels.items() if e["confirmed"] >= LABEL_CONFIRMATIONS}
                for doc_type, labels in self.data["labels"].items()}

    def forget_label(self, label: str) -> bool:
        found = False
        for labels in self.data["labels"].values():
            if labels.pop(_norm(label), None):
                found = True
        return found

    # ── showing ────────────────────────────────────────────────────────────────

    def summary(self) -> str:
        lines = ["", "── Memory ───────────────────────────────"]
        vendors = sorted(self.data["vendors"].values(), key=lambda p: p["name"].casefold())
        lines.append(f"  {len(vendors)} vendor profile(s)")
        for p in vendors:
            known = ", ".join(f"{k}={mask(v['value']) if k == 'iban' else v['value']} (×{v['confirmed']})"
                              for k, v in p["fields"].items())
            amounts = p.get("amounts") or {}
            span = f"; amounts {amounts['min']:,.2f}–{amounts['max']:,.2f}" if amounts.get("count") else ""
            lines.append(f"    {p['name']} [{p['doc_type']}]: {len(p['documents'])} document(s); {known}{span}")
        labels = [(t, e) for t, entries in self.data["labels"].items() for e in entries.values()]
        lines.append(f"  {len(labels)} learned label(s)")
        for doc_type, e in labels:
            state = "active" if e["confirmed"] >= LABEL_CONFIRMATIONS else f"{e['confirmed']}/{LABEL_CONFIRMATIONS}"
            lines.append(f"    {doc_type}: '{e['label']}' means {e['field']} ({state})")
        lines.append("─────────────────────────────────────────")
        return "\n".join(lines)


def learn_labels_from_corrections(memory: Memory, doc_type: str, tables: list[dict], corrections: dict,
                                  document: str) -> list[tuple[str, str]]:
    """For each corrected value, find the table row that prints it under a label the schema does not know."""
    from extractors import engine

    schema = engine.get_schema(doc_type)
    if not schema:
        return []
    learned = []
    for field_name, raw in corrections.items():
        spec = schema.fields.get(field_name)
        if not spec:
            continue
        value = engine.parse_value(spec.type, raw) if isinstance(raw, str) else raw
        for table in tables:
            for row in table["rows"]:
                cells = [str(v) for v in row["cells"].values() if str(v).strip()]
                if len(cells) < 2 or engine.match_label(schema, cells[0]):
                    continue
                hit = any(engine.parse_value(spec.type, c) == value if spec.type in ("money", "percent")
                          else _norm(c) == _norm(value) for c in cells[1:])
                if hit:
                    memory.learn_label(doc_type, cells[0], field_name, document)
                    learned.append((cells[0], field_name))
    return learned
