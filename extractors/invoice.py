"""
invoice.py — Extract structured invoice fields from raw document text.

Regex extraction is deterministic and offline. LangChain can optionally improve
missing fields, but the public result is always validated through Pydantic.
"""

import re
from dataclasses import replace

from pydantic import BaseModel, Field


class InvoiceOutput(BaseModel):
    """Validated structured invoice fields returned by invoice extraction."""

    vendor: str | None = None
    invoice_id: str | None = None
    total_amount: float | None = Field(default=None, ge=0)
    vat_rate: float | None = Field(default=None, ge=0, le=1)
    due_date: str | None = None
    currency: str | None = None


def _clean(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\n", " ").replace("\r", " ")
    text = re.sub(r"\s+", " ", text)

    # Normalize repeated OCR separators and common OCR substitutions in labels.
    text = re.sub(r"[:：]{2,}", ":", text)
    text = re.sub(r"INVOlCE", "Invoice", text, flags=re.IGNORECASE)
    text = re.sub(r"\bT0tal\b", "Total", text, flags=re.IGNORECASE)
    text = re.sub(r"\bn0\b", "No", text, flags=re.IGNORECASE)
    text = re.sub(r"V€ndor", "Vendor", text, flags=re.IGNORECASE)
    return text.strip()


def _first_match(patterns: list[str], text: str, flags: int = 0) -> str | None:
    for pattern in patterns:
        match = re.search(pattern, text, flags)
        if match:
            return match.group(1).strip()
    return None


def _parse_amount(value: str) -> float | None:
    if not value:
        return None

    value = value.strip().replace(" ", "")

    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+(?:,\d{1,2})?", value):
        value = value.replace(".", "").replace(",", ".")
    elif re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?", value):
        value = value.replace(",", "")
    elif re.fullmatch(r"\d+,\d{1,2}", value):
        value = value.replace(",", ".")
    else:
        value = value.replace(",", "")

    try:
        amount = float(value)
        return amount if amount >= 0 else None
    except ValueError:
        return None


def _empty_fields() -> dict:
    return InvoiceOutput().model_dump()


_VENDOR_STOP = (r"(?=\n|\s{2,}|\d|\s\||Invoice|Rechnung|Total|VAT|Due|F[äa]llig|Description|Bezeichnung|IBAN"
                r"|\bItem\b|\bPos\b|$)")


def extract_vendor(text: str) -> str | None:
    name = r"(?!(?:IBAN|BIC|Date|Datum)\b)([A-Za-zÄÖÜäöüß][\w &.,]+?)"  # a header row is not a name
    patterns = [
        r"[Vv]endor[:\-\s]+" + name + _VENDOR_STOP,
        r"[Ss]upplier[:\-\s]+" + name + _VENDOR_STOP,
        r"(?:Lieferant|Rechnungssteller)[:\-\s]+" + name + _VENDOR_STOP,
        r"[Ff]rom[:\-\s]+" + name + _VENDOR_STOP,
        r"[Bb]ill\s+[Ff]rom[:\-\s]+" + name + _VENDOR_STOP,
    ]
    result = _first_match(patterns, text, re.IGNORECASE)
    return result.strip() if result else None


_ID = r"([A-Z0-9][\w\-/]*\d[\w\-/]*)"  # an invoice number contains at least one digit


def extract_invoice_id(text: str) -> str | None:
    patterns = [
        r"\b(INV[-\s]?\d{3,}(?:[-/][A-Z0-9]+)*)\b",
        r"[Ii]nvoice\s+[Nn]o\.?(?:\s*[:\-])?\s*" + _ID,
        r"Rechnungs(?:nummer|-?nr\.?)\s*[:\-]?\s*" + _ID,
        r"Rechnung\s+Nr\.?\s*[:\-]?\s*" + _ID,
        r"[Ii]nvoice\s*#\s*" + _ID,
        r"[Ii]nvoice[:\-]\s*" + _ID,
    ]
    return _first_match(patterns, text, re.IGNORECASE)


def extract_total_amount(text: str) -> float | None:
    label_patterns = [
        r"\b(?:Total\s+Due|Grand\s+Total|Amount\s+Due|Total\s+Amount|Total)\b[:\-\s]+[€$£]?\s*([\d.,]+)",
        r"\b(?:Gesamtbetrag|Rechnungsbetrag|Endbetrag|Zu\s+zahlen)\b[:\-\s]+[€$£]?\s*([\d.,]+)",
        r"[€$£]\s*([\d.,]+)",
    ]
    raw = _first_match(label_patterns, text, re.IGNORECASE)
    if raw:
        token = re.split(r"\s+[A-Za-z]", raw)[0].strip()
        return _parse_amount(token)
    return None


def extract_vat_rate(text: str) -> float | None:
    match = re.search(r"VAT\s*[:\-]{0,2}\s*(\d{1,2})\s*%", text, re.IGNORECASE)
    if match:
        return round(float(match.group(1)) / 100, 4)
    return None


def extract_due_date(text: str) -> str | None:
    """Extract a due/payable date in a numeric date format."""
    date = r"(\d{1,2}[\/\-.]\d{1,2}[\/\-.]\d{2,4})"
    patterns = [
        r"Due\s+Date\s*[:\-]{0,3}\s*" + date,
        r"Payable\s+By\s*[:\-]{0,3}\s*" + date,
        r"Payment\s+Due\s*[:\-]{0,3}\s*" + date,
        r"F[äa]llig(?:\s+am|keitsdatum)?\s*[:\-]{0,3}\s*" + date,
        r"Zahlbar\s+bis\s*[:\-]{0,3}\s*" + date,
    ]
    return _first_match(patterns, text, re.IGNORECASE)


def extract_currency(text: str) -> str | None:
    if "€" in text:
        return "EUR"
    if "$" in text:
        return "USD"
    if "£" in text:
        return "GBP"
    if "¥" in text:
        return "JPY"

    match = re.search(r"\b(EUR|USD|GBP|CHF|JPY)\b", text, re.IGNORECASE)
    return match.group(1).upper() if match else None


INVOICE_PROMPT_TEMPLATE = """Extract invoice fields from the text below.
Use null for a field that is not clearly present. Do not invent values.

Invoice text:
{text}

{format_instructions}"""


def extract_invoice_fields_llm(text: str, model: str | None = None) -> dict:
    """LLM extraction on the configured provider with schema-enforced output (src.llm.structured_model).

    The document text is fenced as untrusted data; an unusable answer returns empty fields.
    """
    import time

    from langchain_core.prompts import PromptTemplate

    from src import guardrails, llm

    settings = llm.current()
    if model:
        settings = replace(settings, model=model)
    started = time.perf_counter()
    raw = None
    try:
        prompt = PromptTemplate(
            template=INVOICE_PROMPT_TEMPLATE.replace("{format_instructions}", guardrails.UNTRUSTED_NOTICE),
            input_variables=["text"],
        )
        result = (prompt | llm.structured_model(InvoiceOutput, settings, timeout=30)).invoke(
            {"text": guardrails.fence(_clean(text), 8000)})
        raw = result.get("raw")
        if result.get("parsing_error") or result.get("parsed") is None:
            raise ValueError(f"unusable answer: {result.get('parsing_error')}")
        llm.record_call("invoice-extract", settings, raw, started)
        return result["parsed"].model_dump()
    except Exception as exc:
        if raw is not None:
            llm.record_call("invoice-extract", settings, raw, started, ok=False, error=str(exc))
        return _empty_fields()


def extract_invoice_fields(text: str, use_llm: bool = False) -> dict:
    """Extract invoice fields and always return the validated six-field schema."""
    if not text or not text.strip():
        return _empty_fields()

    cleaned = _clean(text)
    by_line = "\n".join(re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines())
    result = {
        "vendor": extract_vendor(by_line) or extract_vendor(cleaned),
        "invoice_id": extract_invoice_id(cleaned),
        "total_amount": extract_total_amount(cleaned),
        "vat_rate": extract_vat_rate(cleaned),
        "due_date": extract_due_date(cleaned),
        "currency": extract_currency(cleaned),
    }

    if use_llm:
        llm_result = extract_invoice_fields_llm(cleaned)
        for field, value in llm_result.items():
            if result.get(field) is None and value is not None:
                result[field] = value

    try:
        return InvoiceOutput.model_validate(result).model_dump()
    except Exception:
        return _empty_fields()


if __name__ == "__main__":
    sample = """
    Invoice No INV-4521
    Due Date: 30/04/2026
    Vendor: Siemens AG
    VAT: 19%
    Total Due: €29,155.00
    """
    print(extract_invoice_fields(sample))
