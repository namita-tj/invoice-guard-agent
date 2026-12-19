from src import llm, tracing


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("IDP_LANGFUSE", raising=False)
    assert not tracing.enabled()
    assert tracing.callbacks() == []
    with tracing.span("x"):
        pass
    with tracing.document_trace({"name": "a.pdf"}, "run", "ollama:m"):
        pass


def test_needs_keys(monkeypatch):
    monkeypatch.setenv("IDP_LANGFUSE", "1")
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    assert not tracing.enabled()


def test_record_call_untraced(monkeypatch, tmp_path):
    monkeypatch.delenv("IDP_LANGFUSE", raising=False)
    entry = llm.record_call("classify", llm.LLMSettings(), None, 0.0)
    assert entry["purpose"] == "classify"
