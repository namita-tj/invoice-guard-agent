"""The model layer: provider settings, the privacy guard, usage logging, and how callers use them.

No test calls a real model: hosted providers are built with dummy keys, and calls go to fakes.
"""

import json

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from src import actor, classifier, llm
from src.agents import runtime
from src.agents.runtime import AgentContext, ScriptedModel, get_agent, run
from src.cli import app, commands, pipeline


@pytest.fixture
def logs(tmp_path, monkeypatch):
    monkeypatch.setattr(actor, "MOVES_LOG", str(tmp_path / "logs" / "moves.log"))
    return tmp_path / "logs"


def read_calls(logs):
    path = logs / "llm_calls.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def hosted(monkeypatch, provider="anthropic", model=None, allow=False):
    monkeypatch.setenv(llm.API_KEY_VARS[provider], "test-key")
    return llm.configure(provider, model, allow_cloud_sensitive=allow or None)


# ── settings ───────────────────────────────────────────────────────────────────

def test_default_is_local_ollama():
    settings = llm.current()
    assert (settings.provider, settings.model_name, settings.is_local) == ("ollama", "llama3.2", True)
    assert settings.may_send(sensitive=True)


def test_environment_chooses_provider_and_model(monkeypatch):
    monkeypatch.setenv("IDP_LLM_PROVIDER", "Anthropic")
    monkeypatch.setenv("IDP_LLM_MODEL", "claude-haiku-5-5")
    assert llm.current().label() == "anthropic:claude-haiku-5-5"


def test_anthropic_has_a_default_model(monkeypatch):
    assert hosted(monkeypatch).model_name == "claude-opus-5-5"


def test_free_providers_have_default_models(monkeypatch):
    assert hosted(monkeypatch, "groq").label() == "groq:openai/gpt-oss-120b"
    assert hosted(monkeypatch, "openrouter").label() == "openrouter:openai/gpt-oss-120b:free"


def test_openai_and_google_need_a_model_name(monkeypatch):
    for provider in ("openai", "google"):
        monkeypatch.setenv(llm.API_KEY_VARS[provider], "test-key")
        with pytest.raises(llm.LLMConfigError, match="name a model"):
            llm.configure(provider)


def test_hosted_provider_needs_its_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(llm.LLMConfigError, match="ANTHROPIC_API_KEY"):
        llm.configure("anthropic")


def test_unknown_provider_is_refused():
    with pytest.raises(llm.LLMConfigError, match="unknown provider"):
        llm.configure("mystery")


def test_cli_reports_bad_settings(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    with pytest.raises(SystemExit) as exit_info:
        app.main(["--provider", "openai", "--review"])
    assert exit_info.value.code == 2


# ── privacy guard ──────────────────────────────────────────────────────────────

def test_hosted_model_gets_sensitive_documents_only_when_allowed(monkeypatch):
    assert hosted(monkeypatch).may_send(sensitive=False)
    assert not llm.current().may_send(sensitive=True)
    assert hosted(monkeypatch, allow=True).may_send(sensitive=True)


def test_allow_flag_can_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("IDP_ALLOW_CLOUD_SENSITIVE", "1")
    assert hosted(monkeypatch).allow_cloud_sensitive


def test_classifier_keeps_sensitive_documents_local(monkeypatch, tmp_path):
    hosted(monkeypatch)
    monkeypatch.setattr(classifier, "_call_llm", lambda _: pytest.fail("sensitive text must not reach a hosted model"))
    statement = tmp_path / "statement.txt"
    statement.write_text("Kontoauszug\nIBAN DE89 3704 0044 0532 0130 00\nAlter Saldo 100,00\n")
    result = classifier.classify_file({"name": statement.name, "path": str(statement), "extension": ".txt",
                                       "size_bytes": statement.stat().st_size})
    assert result["method"] == "rule-based"
    assert "sensitive" in result["evidence"]["llm_skipped"]


def test_classifier_still_asks_local_model_about_sensitive_documents(monkeypatch, tmp_path):
    asked = []
    monkeypatch.setattr(classifier, "_call_llm", lambda obs: asked.append(obs["name"]))
    statement = tmp_path / "statement.txt"
    statement.write_text("IBAN DE89 3704 0044 0532 0130 00\n")
    classifier.classify_file({"name": statement.name, "path": str(statement), "extension": ".txt",
                              "size_bytes": statement.stat().st_size})
    assert asked == ["statement.txt"]


def test_repair_agent_skips_sensitive_documents_on_hosted_model(monkeypatch, capsys):
    hosted(monkeypatch)
    monkeypatch.setattr(pipeline, "extract_tables", lambda path: pytest.fail("agents must not run"))
    assert pipeline._run_agents({"name": "payslip.pdf", "path": "/x/payslip.pdf"}, {"is_sensitive": True})
    assert "not sent to anthropic" in capsys.readouterr().out


def test_corpus_and_action_agents_need_permission_on_hosted_model(monkeypatch, capsys):
    hosted(monkeypatch)
    assert commands.run_ask("Which invoices are unpaid?") == 1
    assert commands.run_actions() == 1
    assert "--allow-cloud-sensitive" in capsys.readouterr().out


# ── building models ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("provider, model, module, cls", [
    ("groq", None, "langchain_groq", "ChatGroq"),
    ("openrouter", None, "langchain_openai", "ChatOpenAI"),
    ("anthropic", None, "langchain_anthropic", "ChatAnthropic"),
    ("openai", "some-openai-model", "langchain_openai", "ChatOpenAI"),
    ("google", "some-gemini-model", "langchain_google_genai", "ChatGoogleGenerativeAI"),
])
def test_chat_model_builds_the_providers_class(monkeypatch, provider, model, module, cls):
    pytest.importorskip(module)
    settings = hosted(monkeypatch, provider, model)
    chat = llm.chat_model(settings)
    assert type(chat).__name__ == cls
    if provider in ("anthropic", "openai", "google"):
        assert getattr(chat, "temperature", None) in (None, 0.7)  # these keep their own default
    llm.structured_model(classifier.ClassificationOutput, settings)  # native JSON-schema mode is available


def test_openrouter_goes_to_openrouter(monkeypatch):
    pytest.importorskip("langchain_openai")
    chat = llm.chat_model(hosted(monkeypatch, "openrouter"))
    assert chat.openai_api_base == "https://openrouter.ai/api/v1"


def test_open_model_hosts_use_tool_calling_for_structured_output(monkeypatch):
    pytest.importorskip("langchain_groq")
    seen = {}

    class Recorder:
        def with_structured_output(self, schema, method, include_raw):
            seen["method"] = method

    monkeypatch.setattr(llm, "chat_model", lambda *a, **k: Recorder())
    llm.structured_model(classifier.ClassificationOutput, hosted(monkeypatch, "groq"))
    assert seen["method"] == "function_calling"
    llm.structured_model(classifier.ClassificationOutput, hosted(monkeypatch, "anthropic"))
    assert seen["method"] == "json_schema"


def test_free_tier_that_trains_on_data_prints_a_warning(monkeypatch, capsys):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.setattr(app, "run_report", lambda *a, **k: 0)
    assert app.main(["--provider", "google", "--model", "gemini-x", "--review"]) == 0
    assert "improve Google's products" in capsys.readouterr().out


def test_chat_model_for_ollama():
    chat = llm.chat_model(llm.current(), json_mode=True)
    assert (type(chat).__name__, chat.model, chat.format) == ("ChatOllama", "llama3.2", "json")


# ── usage and cost ─────────────────────────────────────────────────────────────

def usage_message(content="", tool_calls=None, tokens_in=1000, tokens_out=200):
    return AIMessage(content=content, tool_calls=tool_calls or [],
                     usage_metadata={"input_tokens": tokens_in, "output_tokens": tokens_out,
                                     "total_tokens": tokens_in + tokens_out})


def test_cost_from_list_prices(monkeypatch):
    assert llm.cost_usd(1_000_000, 100_000, "claude-opus-5-5", "anthropic") == 6.0
    assert llm.cost_usd(5000, 500, "llama3.2", "ollama") == 0.0
    assert llm.cost_usd(5000, 500, "unknown-model", "openai") is None
    assert llm.cost_usd(5000, 500, "openai/gpt-oss-120b:free", "openrouter") == 0.0
    monkeypatch.setenv("IDP_LLM_PRICE", "1.5,6")
    assert llm.cost_usd(1_000_000, 1_000_000, "unknown-model", "openai") == 7.5


def test_classifier_logs_tokens_latency_and_cost(monkeypatch, logs):
    settings = hosted(monkeypatch)
    answer = classifier.ClassificationOutput(category="Documents", subcategory="invoice", confidence=0.9)
    fake = RunnableLambda(lambda _: {"raw": usage_message(), "parsed": answer, "parsing_error": None})
    monkeypatch.setattr(llm, "structured_model", lambda schema, s=None, timeout=0: fake)
    parsed = classifier._call_llm({"name": "inv.pdf", "extension": ".pdf", "size_bytes": 2048})
    assert parsed["category"] == "Documents"
    [entry] = read_calls(logs)
    assert entry["purpose"] == "classify" and entry["model"] == settings.model_name
    assert (entry["input_tokens"], entry["output_tokens"], entry["cost_usd"]) == (1000, 200, 0.008)
    assert entry["ok"] and entry["latency_s"] >= 0


def test_unusable_classifier_answer_falls_back_and_is_logged(monkeypatch, logs):
    hosted(monkeypatch)
    fake = RunnableLambda(lambda _: {"raw": usage_message(), "parsed": None, "parsing_error": "bad json"})
    monkeypatch.setattr(llm, "structured_model", lambda schema, s=None, timeout=0: fake)
    assert classifier._call_llm({"name": "x.pdf", "extension": ".pdf"}) is None
    [entry] = read_calls(logs)
    assert not entry["ok"] and "bad json" in entry["error"]


def test_agent_run_adds_up_usage_and_logs_real_model_calls(monkeypatch, logs):
    hosted(monkeypatch)
    replies = [usage_message(tool_calls=[{"name": "list_review_items", "args": {}, "id": "c1", "type": "tool_call"}]),
               usage_message("Nothing waits for review.", tokens_in=1500, tokens_out=50)]
    model = ScriptedModel(replies)
    monkeypatch.setattr(runtime, "default_model", lambda spec: model)
    monkeypatch.setattr(runtime, "_call_tool", lambda spec, ctx, name, args: "no items")
    result = run(get_agent("corpus"), "Anything to review?", AgentContext())
    assert result.status == "done"
    assert result.usage == {"input_tokens": 2500, "output_tokens": 250, "cost_usd": 0.015}
    calls = read_calls(logs)
    assert [c["purpose"] for c in calls] == ["agent:corpus", "agent:corpus"]


def test_scripted_models_are_not_logged_as_model_calls(logs):
    result = run(get_agent("corpus"), "hi", AgentContext(), model=ScriptedModel([usage_message("hello")]))
    assert result.usage["input_tokens"] == 1000
    assert read_calls(logs) == []


# ── agent model choice ─────────────────────────────────────────────────────────

def test_agent_file_model_applies_to_local_provider_only(monkeypatch):
    spec = get_agent("repair")
    monkeypatch.setattr(spec, "model", "qwen2.5:7b")
    assert runtime.model_settings(spec).model_name == "qwen2.5:7b"
    hosted(monkeypatch)
    assert runtime.model_settings(spec).model_name == "claude-opus-5-5"


def test_agent_model_override(monkeypatch):
    hosted(monkeypatch)
    monkeypatch.setattr(runtime, "AGENT_MODEL", "claude-haiku-5-5")
    assert runtime.model_settings(get_agent("repair")).label() == "anthropic:claude-haiku-5-5"
