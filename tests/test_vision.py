"""Vision path: routing, VLM prompt/parse, grounding against the document's own text, and the checks.

No test calls a real model: a scripted model returns the JSON a VLM would.
"""

import json

import pytest
from langchain_core.messages import AIMessage
from PIL import Image

from extractors import engine, vision
from src import actor, llm
from src.agents.runtime import ScriptedModel
from src.cli.extraction import attach_vision_fields

OCR = "Corner Bakery Receipt Date 2026-01-05 Bread 3.50 Coffee 4.00 Total 7.50 Paid by card"


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(actor, "MOVES_LOG", str(tmp_path / "logs" / "moves.log"))
    llm.reset()
    yield
    llm.reset()


@pytest.fixture
def photo(tmp_path):
    path = tmp_path / "receipt.png"
    Image.new("RGB", (200, 300), "white").save(path)
    return path


def reply(data: dict | str) -> AIMessage:
    return AIMessage(content=data if isinstance(data, str) else json.dumps(data))


GOOD = {"doc_type": "receipt",
        "fields": {"merchant": "Corner Bakery", "date": "2026-01-05", "total_amount": "7.50",
                   "payment_method": "card", "currency": "EUR"},
        "line_items": [{"description": "Bread", "quantity": 1, "unit_price": 3.5, "amount": 3.5},
                       {"description": "Coffee", "quantity": 1, "unit_price": 4.0, "amount": 4.0}]}


def read(photo, data, ocr=OCR, doc_type="receipt", monkeypatch=None):
    monkeypatch.setattr(vision, "ocr_text", lambda pages: ocr)
    return vision.read_document(photo, doc_type, model=ScriptedModel([reply(data)]),
                                settings=llm.LLMSettings().for_vision())


# ── routing ────────────────────────────────────────────────────────────────────

def test_routing():
    assert vision.route({"path": "a.jpg", "extension": ".jpg"}, "", []) == "image input"
    assert "scanned" in vision.route({"path": "a.pdf", "extension": ".pdf"}, "  ", [])
    assert vision.route({"path": "a.pdf", "extension": ".pdf"}, "x" * 200, [{"t": 1}]) is None
    missing = {"review_reasons": ["missing required field(s): total_amount"]}
    assert "no tables" in vision.route({"path": "a.pdf", "extension": ".pdf"}, "x" * 200, [], missing)
    assert vision.route({"path": "a.pdf", "extension": ".pdf"}, "x" * 200, [], {"review_reasons": []}) is None
    assert vision.route({"path": "a.docx", "extension": ".docx"}, "", []) is None


# ── settings ───────────────────────────────────────────────────────────────────

def test_vision_defaults_per_provider(monkeypatch):
    assert llm.LLMSettings().for_vision().model_name == "qwen2.5vl"
    assert llm.LLMSettings(provider="google").for_vision().model_name == "gemini-2.5-flash"
    # text on local Ollama, vision on Gemini Flash
    mixed = llm.LLMSettings(vision_provider="google").for_vision()
    assert (mixed.provider, mixed.model_name) == ("google", "gemini-2.5-flash")
    assert llm.LLMSettings(vision_model="llama3.2-vision").for_vision().model_name == "llama3.2-vision"


def test_vision_settings_from_environment(monkeypatch):
    monkeypatch.setenv("IDP_VISION_PROVIDER", "google")
    monkeypatch.setenv("IDP_VISION_MODEL", "gemini-x")
    vs = llm.settings_from_env().for_vision()
    assert (vs.provider, vs.model_name) == ("google", "gemini-x")


def test_image_message_has_the_page(photo):
    message = vision._image_message("read it", vision.render_pages(photo))
    assert message.content[0]["text"] == "read it"
    assert message.content[1]["image_url"]["url"].startswith("data:image/png;base64,")


# ── parsing ────────────────────────────────────────────────────────────────────

def test_parse_reply_handles_code_fences():
    assert vision.parse_reply('```json\n{"a": 1}\n```') == {"a": 1}
    with pytest.raises(vision.VisionError):
        vision.parse_reply("no json here")
    with pytest.raises(vision.VisionError):
        vision.parse_reply("{broken")


def test_prompt_lists_schema_fields():
    prompt = vision.build_prompt(engine.require_schema("receipt"))
    assert "total_amount" in prompt and "never calculate" in prompt
    assert "invoice" in vision.build_prompt(None)


# ── grounding ──────────────────────────────────────────────────────────────────

def test_grounded_reading_is_accepted(photo, monkeypatch):
    result = read(photo, GOOD, monkeypatch=monkeypatch)
    record = vision.build_record(engine.require_schema("receipt"), result)
    assert result.dropped == [] and result.grounded_against == "ocr"
    assert record["fields"]["total_amount"] == 7.5
    assert record["status"] == "ok" and not record["needs_review"]
    assert record["field_sources"]["total_amount"]["method"] == "vlm"


def test_invented_value_is_dropped_and_flagged(photo, monkeypatch):
    bad = {**GOOD, "fields": {**GOOD["fields"], "total_amount": "99.99", "merchant": "Fake Shop Ltd"}}
    result = read(photo, bad, monkeypatch=monkeypatch)
    record = vision.build_record(engine.require_schema("receipt"), result)
    assert set(result.dropped) >= {"total_amount", "merchant"}
    assert record["fields"]["total_amount"] is None and record["fields"]["merchant"] is None
    assert record["needs_review"]
    assert any("not found in the document text" in r for r in record["review_reasons"])


def test_reformatted_date_counts_as_grounded(photo, monkeypatch):
    data = {**GOOD, "fields": {**GOOD["fields"], "date": "05.01.2026"}}
    assert "date" not in read(photo, data, monkeypatch=monkeypatch).dropped


def test_without_ocr_values_are_unverified_and_need_review(photo, monkeypatch):
    result = read(photo, GOOD, ocr="", monkeypatch=monkeypatch)
    record = vision.build_record(engine.require_schema("receipt"), result)
    assert result.grounded_against == "none"
    assert record["field_sources"]["total_amount"]["method"] == "vlm-unverified"
    assert record["needs_review"] and record["confidence"] < engine.REVIEW_CONFIDENCE + 0.2
    assert any("no OCR" in r for r in record["review_reasons"])


def test_arithmetic_mismatch_sends_to_review(photo, monkeypatch):
    ocr = OCR + " Tea 2.00"
    data = {**GOOD, "line_items": GOOD["line_items"] + [{"description": "Tea", "amount": 2.0}]}
    record = vision.build_record(engine.require_schema("receipt"), read(photo, data, ocr=ocr, monkeypatch=monkeypatch))
    assert record["status"] == "mismatch" and record["needs_review"]


def test_unknown_type_returns_nothing(photo, monkeypatch):
    monkeypatch.setattr(vision, "ocr_text", lambda pages: OCR)
    result = vision.read_document(photo, None, model=ScriptedModel([reply({"doc_type": "unknown", "fields": {}})]),
                                  settings=llm.LLMSettings().for_vision())
    assert result.doc_type is None


def test_model_failure_is_a_vision_error(photo):
    class Boom:
        def invoke(self, messages):
            raise RuntimeError("connection refused")

    with pytest.raises(vision.VisionError, match="connection refused"):
        vision.read_document(photo, "receipt", model=Boom(), settings=llm.LLMSettings().for_vision())


# ── pipeline step ──────────────────────────────────────────────────────────────

def file_obs(path):
    return {"path": str(path), "name": path.name, "extension": path.suffix}


def test_image_becomes_a_receipt_record(photo, monkeypatch):
    monkeypatch.setattr(vision, "ocr_text", lambda pages: OCR)
    classification = {"category": "Images", "confidence": 0.6, "method": "rule-based"}
    attach_vision_fields(file_obs(photo), classification, model=ScriptedModel([reply(GOOD)]))
    assert classification["category"] == "Documents" and classification["subcategory"] == "receipt"
    assert classification["document_extraction"]["fields"]["merchant"] == "Corner Bakery"
    assert classification["vision"]["reason"] == "image input"


def test_image_invoice_gets_the_invoice_shape(photo, monkeypatch):
    monkeypatch.setattr(vision, "ocr_text", lambda pages: "Nordlicht GmbH Invoice INV-7 Total 119.00 EUR")
    data = {"doc_type": "invoice", "fields": {"vendor": "Nordlicht GmbH", "invoice_id": "INV-7",
                                              "total_amount": "119.00", "currency": "EUR"}}
    classification = {"category": "Images", "confidence": 0.6}
    attach_vision_fields(file_obs(photo), classification, model=ScriptedModel([reply(data)]))
    assert classification["invoice_extraction"]["fields"]["invoice_id"] == "INV-7"
    assert classification["invoice_fields"]["vendor"] == "Nordlicht GmbH"


def test_hosted_vision_skips_sensitive_documents(photo, monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "k")
    llm.configure("ollama", vision_provider="google")
    classification = {"category": "Images", "is_sensitive": True}
    attach_vision_fields(file_obs(photo), classification)
    assert "vision" not in classification and "document_extraction" not in classification


def test_text_pdf_with_tables_is_not_routed(tmp_path):
    from tests.helpers.pdfs import make_invoice_pdf

    pdf = make_invoice_pdf(tmp_path / "inv.pdf")
    classification = {"category": "Documents"}
    attach_vision_fields(file_obs(pdf), classification, model=ScriptedModel([]))
    assert "vision" not in classification


def test_call_is_logged(photo, monkeypatch, tmp_path):
    monkeypatch.setattr("src.idp_store.log_dir", lambda: tmp_path / "logs")
    read(photo, GOOD, monkeypatch=monkeypatch)
    entries = [json.loads(x) for x in (tmp_path / "logs" / "llm_calls.jsonl").read_text().splitlines()]
    assert entries[0]["purpose"] == "vision" and entries[0]["model"] == "qwen2.5vl"


# ── scanned-PDF handling ───────────────────────────────────────────────────────

def _pdf(tmp_path, text=None, size=(300, 600)):
    import pymupdf

    path = tmp_path / "doc.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=size[0], height=size[1])
    if text:
        page.insert_text((20, 40), text)
    doc.save(path)
    doc.close()
    return path


def test_pdf_text_layer_is_empty_for_a_scan_and_never_ocrs(tmp_path, monkeypatch):
    from src.extractor import pdf_text_layer

    monkeypatch.setattr("src.extractor._ocr_page", lambda page: pytest.fail("OCR must not run"))
    assert pdf_text_layer(_pdf(tmp_path)) == ""
    assert "Total 7.50" in pdf_text_layer(_pdf(tmp_path, "Total 7.50"))
    assert pdf_text_layer(tmp_path / "missing.pdf") == ""


def test_large_pages_are_scaled_down(tmp_path):
    from io import BytesIO

    big = _pdf(tmp_path, size=(800, 1200))  # points: at 150 dpi this would be 1667 x 2500 px
    (png,) = vision.render_pages(big)
    assert max(Image.open(BytesIO(png)).size) <= 1520
    small = _pdf(tmp_path, size=(300, 400))  # small pages keep the default dpi
    assert max(Image.open(BytesIO(vision.render_pages(small)[0])).size) > 800


def test_ocr_fallback_grounds_a_scan_without_running_ocr(photo, monkeypatch):
    monkeypatch.setattr(vision, "ocr_text", lambda pages: pytest.fail("fallback text should be used"))
    result = vision.read_document(photo, "receipt", ocr_fallback=OCR, model=ScriptedModel([reply(GOOD)]))
    assert result.grounded_against == "ocr" and not result.dropped


def test_unreadable_ocr_leaves_values_unverified(photo, monkeypatch):
    result = vision.read_document(photo, "receipt", ocr_fallback="~ ; ' a b", model=ScriptedModel([reply(GOOD)]))
    assert result.grounded_against == "none"


def test_vision_may_replace_a_failed_invoice_but_not_a_clean_one():
    from src.cli.extraction import _can_improve

    assert _can_improve({"reconciliation": {"status": "mismatch"}, "needs_review": False})
    assert not _can_improve({"reconciliation": {"status": "ok"}, "needs_review": False})
    assert _can_improve({"status": "ok", "needs_review": True})
    assert not _can_improve({"status": "ok", "needs_review": False})
