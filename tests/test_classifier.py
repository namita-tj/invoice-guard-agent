"""Tests for classifier.py."""

from unittest.mock import patch

import pytest

from src.classifier import VALID_CATEGORIES, _rule_based_classify, classify_file
from src.memory import save_correction


@pytest.fixture(autouse=True)
def isolate_memory(tmp_path, monkeypatch):
    """Fresh memory file for every test - prevents cross-test contamination."""
    fake_memory = tmp_path / "memory.json"
    monkeypatch.setattr("src.memory.MEMORY_FILE", fake_memory)


PDF_FILE = {"name": "resume.pdf", "extension": ".pdf", "size_bytes": 204800}
PY_FILE = {"name": "app.py", "extension": ".py", "size_bytes": 8192}
PNG_FILE = {"name": "photo.png", "extension": ".png", "size_bytes": 512000}
ZIP_FILE = {"name": "backup.zip", "extension": ".zip", "size_bytes": 1048576}
EXE_FILE = {"name": "setup.exe", "extension": ".exe", "size_bytes": 5242880}
BLOB_FILE = {"name": "random.blob", "extension": ".blob", "size_bytes": 1024}
KEYWORD_FILE = {"name": "resume.blob", "extension": ".blob", "size_bytes": 1024}


class TestRuleBased:
    def test_pdf_classified_as_documents(self):
        result = _rule_based_classify(PDF_FILE)
        assert result["category"] == "Documents"
        assert result["confidence"] >= 0.6
        assert result["method"] == "rule-based"

    def test_py_classified_as_code(self):
        result = _rule_based_classify(PY_FILE)
        assert result["category"] == "Code"
        assert result["confidence"] >= 0.6

    def test_png_classified_as_images(self):
        result = _rule_based_classify(PNG_FILE)
        assert result["category"] == "Images"
        assert result["confidence"] >= 0.6

    def test_zip_classified_as_archives(self):
        result = _rule_based_classify(ZIP_FILE)
        assert result["category"] == "Archives"
        assert result["confidence"] >= 0.6

    def test_exe_classified_as_installers(self):
        result = _rule_based_classify(EXE_FILE)
        assert result["category"] == "Installers"
        assert result["confidence"] >= 0.6

    def test_unknown_extension_returns_unknown(self):
        result = _rule_based_classify(BLOB_FILE)
        assert result["category"] == "Unknown"
        assert result["confidence"] == 0.0

    def test_keyword_match_boosts_confidence(self):
        result = _rule_based_classify(KEYWORD_FILE)
        assert result["category"] == "Documents"
        assert result["confidence"] >= 0.2


class TestLLMPipeline:
    def test_uses_llm_result_when_ollama_responds(self):
        fake_response = {
            "category": "Documents",
            "confidence": 0.95,
            "reasoning": "PDF is a document format",
        }
        with patch("src.classifier._call_llm", return_value=fake_response):
            result = classify_file(PDF_FILE)
        assert result["category"] == "Documents"
        assert result["confidence"] == 0.95
        assert result["method"] == "llm"

    def test_falls_back_to_rules_when_ollama_returns_none(self):
        with patch("src.classifier._call_llm", return_value=None):
            result = classify_file(PY_FILE)
        assert result["method"] == "rule-based"
        assert result["category"] == "Code"

    def test_falls_back_gracefully_for_unknown_extension(self):
        with patch("src.classifier._call_llm", return_value=None):
            result = classify_file(BLOB_FILE)
        assert result["method"] == "rule-based"
        assert result["category"] == "Unknown"

    def test_invalid_category_from_ollama_is_corrected(self):
        fake_response = {
            "category": "MadeUpCategory",
            "confidence": 0.9,
            "reasoning": "some reasoning",
        }
        with patch("src.classifier._call_llm", return_value=fake_response):
            result = classify_file(BLOB_FILE)
        assert result["category"] in VALID_CATEGORIES

    def test_result_has_all_required_keys(self):
        fake_response = {
            "category": "Code",
            "confidence": 0.9,
            "reasoning": "Python file",
        }
        with patch("src.classifier._call_llm", return_value=fake_response):
            result = classify_file(PY_FILE)
        assert "name" in result
        assert "category" in result
        assert "confidence" in result
        assert "method" in result

    def test_confidence_is_float(self):
        fake_response = {
            "category": "Code",
            "confidence": 0.9,
            "reasoning": "Python file",
        }
        with patch("src.classifier._call_llm", return_value=fake_response):
            result = classify_file(PY_FILE)
        assert isinstance(result["confidence"], float)


class TestMemoryPriority:
    def test_memory_hit_skips_llm_entirely(self):
        save_correction(PDF_FILE, "Documents")
        with patch("src.classifier._call_llm") as mock_llm:
            result = classify_file(PDF_FILE)
        assert result["method"] == "memory"
        mock_llm.assert_not_called()

    def test_memory_result_used_over_llm(self):
        save_correction(PDF_FILE, "Uni")
        fake_llm_response = {
            "category": "Documents",
            "confidence": 0.99,
            "reasoning": "PDF is a document",
        }
        with patch("src.classifier._call_llm", return_value=fake_llm_response):
            result = classify_file(PDF_FILE)
        assert result["category"] == "Uni"
        assert result["method"] == "memory"

    def test_llm_called_when_no_memory_match(self):
        with patch("src.classifier._call_llm") as mock_llm:
            mock_llm.return_value = {
                "category": "Code",
                "confidence": 0.9,
                "reasoning": "Python file",
            }
            result = classify_file(PY_FILE)
        mock_llm.assert_called_once()
        assert result["method"] == "llm"

    def test_pipeline_order_memory_llm_rules(self):
        with patch("src.classifier._call_llm", return_value=None):
            result = classify_file(PY_FILE)
        assert result["method"] == "rule-based"
        assert result["category"] == "Code"
