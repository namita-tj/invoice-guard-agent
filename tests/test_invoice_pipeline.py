import json
from unittest.mock import Mock

from src.cli import extraction, pipeline

INVOICE_TEXT = """\
Invoice No INV-42
Vendor: Acme Corp
Total Due: $250.00
VAT: 10%
Due Date: 30/12/2026
"""


def test_run_agent_extracts_invoice_fields_into_audit(tmp_path, monkeypatch):
    source = tmp_path / "acme_invoice.txt"
    source.write_text(INVOICE_TEXT, encoding="utf-8")
    file_obs = {
        "name": source.name,
        "path": str(source),
        "extension": source.suffix,
        "size_bytes": source.stat().st_size,
    }
    audit_log = tmp_path / "moves.log"

    monkeypatch.setattr("src.actor.ORGANISED_ROOT", tmp_path / "Organised")
    monkeypatch.setattr("src.actor.MOVES_LOG", audit_log)
    monkeypatch.setattr("src.memory.MEMORY_FILE", tmp_path / "memory.json")
    monkeypatch.setattr(pipeline, "observe_desktop", lambda path=None: [file_obs])
    monkeypatch.setattr(
        "src.classifier._call_llm",
        lambda _: {
            "category": "Documents",
            "subcategory": "invoice",
            "confidence": 0.95,
            "reasoning": "Invoice document",
        },
    )

    pipeline.run_agent(dry_run=False, confidence_threshold=0.6)

    entry = json.loads(audit_log.read_text(encoding="utf-8"))
    assert entry["invoice_fields"] == {
        "vendor": "Acme Corp",
        "invoice_id": "INV-42",
        "total_amount": 250.0,
        "vat_rate": 0.1,
        "due_date": "30/12/2026",
        "currency": "USD",
    }


def test_entity_detected_invoice_is_enriched_without_subcategory(monkeypatch):
    extracted_fields = {"invoice_id": "INV-42"}
    extractor = Mock(return_value=extracted_fields)
    monkeypatch.setattr(extraction, "extract_text", lambda file_obs, max_chars, **kwargs: INVOICE_TEXT)
    monkeypatch.setattr(extraction, "extract_invoice_fields", extractor)
    classification = {
        "category": "Documents",
        "entities": {"document_type": "invoice"},
    }

    extraction.attach_invoice_fields({"name": "invoice.txt"}, classification)

    extractor.assert_called_once_with(INVOICE_TEXT)
    assert classification["invoice_fields"] == extracted_fields


def test_non_invoice_classification_skips_invoice_extraction(monkeypatch):
    extractor = Mock()
    monkeypatch.setattr(extraction, "extract_invoice_fields", extractor)
    classification = {
        "category": "Documents",
        "subcategory": "report",
        "entities": {"document_type": "report"},
    }

    extraction.attach_invoice_fields({"name": "report.txt"}, classification)

    extractor.assert_not_called()
    assert "invoice_fields" not in classification
