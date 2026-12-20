"""Document entity extraction, reusing table-rag numeric normalization when available."""

from __future__ import annotations

import re


def extract_entities(text: str) -> dict:
    """Return the stable entity schema consumed by classification and audit code."""
    text = text or ""
    return {
        "amounts": _find_amounts(text),
        "dates": _find_dates(text),
        "references": _find_references(text),
        "document_type": _infer_document_type(text),
        "is_sensitive": _check_sensitive(text),
    }


def _find_amounts(text: str) -> list[str]:
    # Keep the existing output (printed tokens) while using table-rag's canonical number
    # parser as a validation layer when that package is installed.
    pattern = r"[€$£¥]\s?[\d,]+\.?\d*|[\d,]+\.?\d*\s?(?:EUR|USD|GBP|CHF)"
    values = re.findall(pattern, text, re.IGNORECASE)
    parser = _table_rag_parse_number()
    if parser is None:
        return values[:5]
    return [value for value in values if parser(value) is not None][:5]


def _table_rag_parse_number():
    try:
        from tablerag.normalize import parse_number
    except (ImportError, ModuleNotFoundError):
        return None
    return parse_number


def _find_dates(text: str) -> list[str]:
    pattern = r"\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b"
    return re.findall(pattern, text)[:5]


def _find_references(text: str) -> list[str]:
    pattern = r"\b(?:INV|PO|REF|NDA|CONTRACT|CASE|FILE|DOC)[-#]?\d+\b"
    return re.findall(pattern, text, re.IGNORECASE)[:5]


def _infer_document_type(text: str) -> str:
    text_lower = text.lower()
    signals = {
        "invoice": ["invoice", "bill to", "due date", "payment terms", "total due", "rechnungsnummer",
                    "rechnungsbetrag", "zwischensumme", "nettobetrag", "zahlbar bis", "gesamtbetrag"],
        "bank_statement": ["statement", "kontoauszug", "opening balance", "closing balance", "anfangssaldo",
                           "endsaldo", "account number", "iban"],
        "payslip": ["payslip", "pay slip", "lohnabrechnung", "gehaltsabrechnung", "gross pay", "net pay",
                    "brutto", "netto", "lohnsteuer"],
        "contract": ["agreement", "hereby agrees", "terms and conditions", "signed by"],
        "nda": ["non-disclosure", "confidential", "shall not disclose"],
        "report": ["executive summary", "findings", "methodology", "conclusion"],
        "receipt": ["receipt", "paid", "transaction", "thank you for your purchase", "kassenbon",
                    "vielen dank für ihren einkauf", "bon-nr",
                    "cash", "change", "tunai", "kembali", "ppn", "pb1", "pb-1", "subtotal", "subttl",
                    "total", "tax", "items"],
        "lab_result": ["specimen", "result", "reference range", "normal", "abnormal"],
    }
    for doc_type, keywords in signals.items():
        if sum(keyword in text_lower for keyword in keywords) >= 2:
            return doc_type
    # Short, noisy (OCR'd) till receipts often carry a single recognisable line: "CASH 91000",
    # "SUBTOTAL 11,000", "PB1 10%". One such line in a short text is enough, once nothing else matched.
    if len(text_lower) < 12000 and re.search(
            r"\b(?:cash|change|tunai|kembali|subtotal|subttl|pb-?\s?1|ppn)\b", text_lower):
        return "receipt"
    return "unknown"


def _check_sensitive(text: str) -> bool:
    patterns = [
        r"\b\d{3}-\d{2}-\d{4}\b",
        r"\b[A-Z]{2}\d{6}[A-Z]\b",
        r"\bIBAN\b",
        r"\bpatient\b",
        r"\bconfidential\b",
        r"\bprivileged\b",
    ]
    return any(re.search(pattern, text, re.IGNORECASE) for pattern in patterns)
