"""Tests for memory.py."""


import pytest

from src.memory import (
    DEFAULT_CATEGORIES,
    _load,
    add_custom_category,
    clear_memory,
    get_all_categories,
    lookup,
    save_correction,
)


@pytest.fixture(autouse=True)
def isolate_memory(tmp_path, monkeypatch):
    """Redirect MEMORY_FILE to a temporary location for every test."""
    fake_memory = tmp_path / "memory.json"
    monkeypatch.setattr("src.memory.MEMORY_FILE", fake_memory)
    return fake_memory


LNK_FILE = {"name": "arcade_adventure.lnk", "extension": ".lnk", "size_bytes": 100}
PY_FILE = {"name": "data_pipeline.py", "extension": ".py", "size_bytes": 8192}
PDF_FILE = {"name": "resume_final.pdf", "extension": ".pdf", "size_bytes": 204800}


def test_lookup_returns_none_when_memory_empty():
    assert lookup(LNK_FILE) is None


def test_save_and_lookup_exact_filename():
    save_correction(LNK_FILE, "App")
    result = lookup(LNK_FILE)

    assert result is not None
    assert result["category"] == "App"
    assert result["confidence"] == 0.98
    assert result["method"] == "memory"


def test_extension_match_gives_lower_confidence():
    save_correction(LNK_FILE, "App")

    different_lnk = {"name": "docker_desktop.lnk", "extension": ".lnk", "size_bytes": 100}
    result = lookup(different_lnk)

    assert result is not None
    assert result["category"] == "App"
    assert result["confidence"] == 0.92


def test_no_match_returns_none():
    save_correction(LNK_FILE, "App")

    unknown_file = {"name": "random_xyz.blob", "extension": ".blob", "size_bytes": 100}
    assert lookup(unknown_file) is None


def test_keyword_overlap_match():
    save_correction(LNK_FILE, "App")

    similar_file = {"name": "arcade_game.exe", "extension": ".exe", "size_bytes": 100}
    result = lookup(similar_file)

    assert result is not None
    assert 0.5 <= result["confidence"] <= 0.75
    assert result["category"] == "App"


def test_correction_updates_existing_pattern():
    save_correction(LNK_FILE, "App")
    save_correction(LNK_FILE, "Shortcuts")

    memory = _load()

    assert len(memory["patterns"]) == 1
    assert memory["patterns"][0]["correct_category"] == "Shortcuts"


def test_correction_count_increments_on_update():
    save_correction(LNK_FILE, "App")
    save_correction(LNK_FILE, "Shortcuts")

    memory = _load()
    assert memory["patterns"][0]["correction_count"] == 2


def test_custom_category_created_and_persists():
    add_custom_category("Uni")

    all_cats = get_all_categories()
    assert "Uni" in all_cats


def test_default_categories_always_present():
    all_cats = get_all_categories()

    for cat in DEFAULT_CATEGORIES:
        assert cat in all_cats


def test_duplicate_category_not_added():
    add_custom_category("Uni")
    add_custom_category("Uni")

    memory = _load()
    assert memory["custom_categories"].count("Uni") == 1


def test_save_correction_auto_creates_new_category():
    save_correction(LNK_FILE, "NewCategory")

    all_cats = get_all_categories()
    assert "Newcategory" in all_cats or "NewCategory" in all_cats

    result = lookup(LNK_FILE)
    assert result["category"] in ("Newcategory", "NewCategory")


def test_clear_memory_wipes_everything():
    save_correction(LNK_FILE, "App")
    add_custom_category("Uni")
    clear_memory()

    memory = _load()
    assert memory["patterns"] == []
    assert memory.get("custom_categories", []) == []


def test_total_corrections_increments():
    save_correction(LNK_FILE, "App")
    save_correction(PY_FILE, "Code")

    memory = _load()
    assert memory["stats"]["total_corrections"] == 2


def test_total_lookups_increments():
    lookup(LNK_FILE)
    lookup(LNK_FILE)
    lookup(LNK_FILE)

    memory = _load()
    assert memory["stats"]["total_lookups"] == 3


def test_corrupted_json_handled_gracefully(tmp_path, monkeypatch):
    fake_memory = tmp_path / "bad_memory.json"
    fake_memory.write_text("{ this is not valid json !!!}", encoding="utf-8")
    monkeypatch.setattr("src.memory.MEMORY_FILE", fake_memory)

    memory = _load()

    assert memory["patterns"] == []
    assert memory["stats"]["total_corrections"] == 0


def test_lookup_result_has_correct_shape():
    save_correction(LNK_FILE, "App")
    result = lookup(LNK_FILE)

    assert "name" in result
    assert "category" in result
    assert "confidence" in result
    assert "reasoning" in result
    assert "method" in result
    assert result["method"] == "memory"


def test_multiple_patterns_returns_best_match():
    other_lnk = {"name": "other_app.lnk", "extension": ".lnk", "size_bytes": 100}
    save_correction(other_lnk, "Shortcuts")
    save_correction(LNK_FILE, "App")

    result = lookup(LNK_FILE)

    assert result["category"] == "App"
    assert result["confidence"] == 0.98
