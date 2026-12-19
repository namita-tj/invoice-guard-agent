import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))


@pytest.fixture(autouse=True)
def _fresh_table_cache():
    """Every test starts with an empty table-rag ingestion cache."""
    from src.tables import clear_cache

    clear_cache()
    yield
    clear_cache()


@pytest.fixture(autouse=True)
def _isolated_idp_memory(tmp_path, monkeypatch):
    """Tests never read or write the real vendor/label memory."""
    import src.idp_memory
    from extractors import engine

    monkeypatch.setattr(src.idp_memory, "MEMORY_PATH", tmp_path / "idp_memory.json")
    monkeypatch.setattr(engine, "LEARNED_LABELS", {})


@pytest.fixture(autouse=True)
def _local_model_settings(monkeypatch):
    """Tests run with the default local provider, whatever the developer's environment says."""
    from src import llm

    for var in ("IDP_LLM_PROVIDER", "IDP_LLM_MODEL", "IDP_ALLOW_CLOUD_SENSITIVE", "IDP_LLM_PRICE", "IDP_AGENT_MODEL"):
        monkeypatch.delenv(var, raising=False)
    llm.reset()
    yield
    llm.reset()
