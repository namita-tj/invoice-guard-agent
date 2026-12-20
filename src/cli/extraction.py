"""Extraction steps for one document: type, fields, duplicates and vendor memory."""

from extractors import engine, vision
from extractors.invoice import InvoiceOutput, extract_invoice_fields
from extractors.invoice_tables import _invoice_shape, build_invoice_record
from src import llm
from src.duplicates import file_sha256, find_duplicates
from src.extractor import extract_full_text, extract_text, pdf_text_layer
from src.idp_memory import Memory
from src.idp_store import all_extractions
from src.tables import extract_tables


def is_invoice(classification: dict) -> bool:
    category = str(classification.get("category", "")).strip().casefold()
    subcategory = str(classification.get("subcategory", "")).strip().casefold()
    entities = classification.get("entities") or {}
    document_type = str(entities.get("document_type", "")).strip().casefold()
    return category in {"invoice", "invoices"} or "invoice" in subcategory or (
        not subcategory and document_type == "invoice"
    )


_TYPE_ALIASES = {"bank statement": "bank_statement", "statement": "bank_statement", "kontoauszug": "bank_statement",
                 "pay slip": "payslip", "salary slip": "payslip", "lohnabrechnung": "payslip",
                 "gehaltsabrechnung": "payslip", "kassenbon": "receipt"}


def document_type(classification: dict) -> str | None:
    """The schema-backed document type of a classification (invoice, bank_statement, payslip, receipt)."""
    if is_invoice(classification):
        return "invoice"
    entities = classification.get("entities") or {}
    for raw in (classification.get("subcategory"), entities.get("document_type")):
        text = str(raw or "").strip().casefold()
        if not text or text == "unknown":
            continue
        text = _TYPE_ALIASES.get(text.replace("_", " ").replace("-", " "), text)
        candidate = text.replace(" ", "_").replace("-", "_")
        if engine.get_schema(candidate):
            return candidate
    return None


def attach_document_fields(file_obs: dict, classification: dict, ask_fn=None) -> None:
    """Schema-driven extraction for every supported type other than invoices."""
    doc_type = document_type(classification)
    if doc_type in (None, "invoice"):
        return
    schema = engine.require_schema(doc_type)
    text = extract_full_text(file_obs) if file_obs.get("path") else ""
    tables = extract_tables(file_obs["path"]) if file_obs.get("path") else []
    classification["document_extraction"] = engine.extract(schema, tables, text=text, ask_fn=ask_fn)
    if schema.sensitive:
        classification["is_sensitive"] = True


def attach_duplicates(file_obs: dict, classification: dict, history: list[dict] | None = None) -> None:
    """Flag a document already processed: an identical file elsewhere, or the same invoice re-sent."""
    record = classification.get("invoice_extraction") or classification.get("document_extraction")
    if not record or not file_obs.get("path"):
        return
    sha = file_sha256(file_obs["path"])
    classification["file_sha256"] = sha
    schema = engine.get_schema(record.get("doc_type", "invoice"))
    matches = find_duplicates(record.get("doc_type", "invoice"), record["fields"], sha, file_obs["path"],
                              all_extractions() if history is None else history,
                              schema.duplicate_keys if schema else [])
    if not matches:
        return
    record["duplicates"] = matches
    record["needs_review"] = True
    for match in matches[:3]:
        record["review_reasons"].append(f"possible duplicate of {match['name']} ({match['reason']})")


def record_of(classification: dict) -> dict | None:
    return classification.get("invoice_extraction") or classification.get("document_extraction")


def apply_memory(classification: dict, memory: Memory) -> None:
    """Compare the document with what is remembered about its vendor; a changed IBAN means review."""
    record = record_of(classification)
    if not record:
        return
    alerts = memory.check(record.get("doc_type", "invoice"), record["fields"])
    if not alerts:
        return
    record["memory_alerts"] = alerts
    for alert in alerts:
        if alert["severity"] == "review":
            record["review_reasons"].append(f"vendor memory: {alert['message']}")
            record["needs_review"] = True


def learn(file_obs: dict, classification: dict, memory: Memory) -> None:
    """Only a verified document or a person teaches the memory; agent fixes wait for a person."""
    record = record_of(classification)
    if not record:
        return
    status = record.get("status") or (record.get("reconciliation") or {}).get("status")
    human = record.get("reviewed_by") == "human"
    verified = not record.get("needs_review") and status == "ok" and not (record.get("agent") or {}).get("fixed")
    if human or verified:
        if memory.learn_document(record.get("doc_type", "invoice"), record["fields"], file_obs["name"],
                                 classification.get("file_sha256"), "human" if human else "verified"):
            memory.save()


def merge_invoice_fields(regex_fields: dict, record_fields: dict) -> dict:
    """The six public invoice fields, improved by table evidence and still schema-validated."""
    changed = {k: v for k, v in record_fields.items() if v is not None and regex_fields.get(k) != v}
    if not changed:
        return regex_fields
    merged = {**InvoiceOutput().model_dump(), **regex_fields, **changed}
    try:
        return InvoiceOutput.model_validate(merged).model_dump()
    except Exception:
        return regex_fields


def attach_invoice_fields(file_obs: dict, classification: dict, ask_fn=None) -> None:
    """Regex fields first, then table evidence, reconciliation and (optionally) table-rag answers.

    ``invoice_fields`` keeps the six-field schema used by the audit log; the full record
    (line items, reconciliation, provenance, review decision) is ``invoice_extraction``.
    """
    if not is_invoice(classification):
        return
    invoice_text = extract_text(file_obs, max_chars=20000, ascii_only=False)
    if str(file_obs.get("path", "")).lower().endswith(".pdf"):
        invoice_text = extract_full_text(file_obs)
    regex_fields = extract_invoice_fields(invoice_text)
    classification["invoice_fields"] = regex_fields

    # schema text patterns cover fields the invoice regex does not have (e.g. the IBAN)
    extra = {k: v for k, v in engine.scan_text(engine.require_schema("invoice"), invoice_text).items()
             if k not in InvoiceOutput.model_fields}
    tables = extract_tables(file_obs["path"]) if file_obs.get("path") else []
    record = build_invoice_record({**regex_fields, **extra}, tables, ask_fn=ask_fn)
    classification["invoice_extraction"] = record
    classification["invoice_fields"] = merge_invoice_fields(regex_fields, record["fields"])



def _can_improve(record: dict) -> bool:
    """A record the vision model may replace: it needs review or its checks did not pass.

    Invoice records keep their status under ``reconciliation``, other types at the top level.
    """
    status = record.get("status") or (record.get("reconciliation") or {}).get("status")
    return bool(record.get("needs_review")) or status != "ok"


def attach_vision_fields(file_obs: dict, classification: dict, model=None) -> None:
    """Read a photo, scan or borderless document with the vision model, then ground and check it.

    Runs only for documents ``vision.route`` sends here. The result replaces an existing
    record only when that record needs review and the vision record is at least as confident.
    """
    path = file_obs.get("path")
    if not path:
        return
    existing = record_of(classification)
    is_pdf = str(path).lower().endswith(".pdf")
    embedded_text = pdf_text_layer(path) if is_pdf else extract_full_text(file_obs)
    reason = vision.route(file_obs, embedded_text, extract_tables(path), existing)
    if not reason:
        return
    settings = llm.current().for_vision()
    if model is None and not settings.may_send(bool(classification.get("is_sensitive"))):
        print(f"    🔒 Vision skipped: sensitive document, not sent to {settings.provider} "
              "(use --allow-cloud-sensitive to allow)")
        return
    doc_type = document_type(classification)
    ocr_cached = extract_full_text(file_obs) if is_pdf and len(embedded_text.strip()) < vision.MIN_TEXT_CHARS else ""
    try:
        result = vision.read_document(path, doc_type, grounding_text=embedded_text, ocr_fallback=ocr_cached,
                                      model=model, settings=settings, document=file_obs.get("name"))
    except vision.VisionError as exc:
        print(f"    👁  Vision model skipped ({str(exc)[:100]})")
        return
    classification["vision"] = {"reason": reason, "model": settings.label(), "doc_type": result.doc_type}
    schema = engine.get_schema(result.doc_type) if result.doc_type else None
    if schema is None:
        return
    record = vision.build_record(schema, result)
    if existing and not (_can_improve(existing) and record["confidence"] >= existing.get("confidence", 0)):
        return
    for key in ("invoice_extraction", "document_extraction"):
        classification.pop(key, None)
    if schema.doc_type == "invoice":
        classification["invoice_extraction"] = _invoice_shape(record)
        classification["invoice_fields"] = merge_invoice_fields(extract_invoice_fields(""), record["fields"])
    else:
        classification["document_extraction"] = record
    if schema.sensitive:
        classification["is_sensitive"] = True
    if classification.get("category") in ("Images", "Unknown", None) or not classification.get("subcategory"):
        classification.update(category="Documents", subcategory=schema.doc_type,
                              confidence=max(classification.get("confidence", 0), record["confidence"]),
                              reasoning=f"read by vision model ({reason})")
