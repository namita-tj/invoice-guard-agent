"""
llm.py — One place that decides which language model the classifier and the agents use.

Local by default: Ollama on this machine, so document contents never leave it. A hosted
provider (Anthropic, OpenAI or Google) is used only when you ask for one::

    python main.py --path ~/Downloads --provider anthropic            # Claude Opus 5.5
    python main.py --path ~/Downloads --provider openai --model <name>
    IDP_LLM_PROVIDER=anthropic IDP_LLM_MODEL=claude-haiku-5-5 python main.py ...

Privacy rule, enforced by the callers: with a hosted provider, documents flagged as
sensitive (bank statements, payslips, IBAN/passport/SSN-like content) are not sent to it
unless you pass ``--allow-cloud-sensitive``.

Every call is logged to ``logs/llm_calls.jsonl`` with tokens, latency and an estimated
cost, so models can be compared on the same documents.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any

PROVIDERS = ("ollama", "anthropic", "openai", "google")
LOCAL_PROVIDERS = ("ollama",)

# Used when no model is named. Hosted providers without an entry need --model.
DEFAULT_MODELS = {
    "ollama": "llama3.2",
    "anthropic": "claude-opus-5-5",
}

# Where each provider reads its key from (the provider's own SDK convention).
API_KEY_VARS = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "google": "GOOGLE_API_KEY",
}

# US$ per million input / output tokens, for the cost estimate in the call log.
# Anthropic list prices as of 2026-11; add your own with IDP_LLM_PRICE="<in>,<out>".
PRICES_PER_MTOK = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}

REQUEST_TIMEOUT_S = 120
MAX_RETRIES = 2


class LLMConfigError(ValueError):
    """The provider or model settings cannot work (unknown provider, missing model or key)."""


@dataclass(frozen=True)
class LLMSettings:
    provider: str = "ollama"
    model: str | None = None
    ollama_url: str = "http://localhost:11434"
    allow_cloud_sensitive: bool = False

    @property
    def is_local(self) -> bool:
        return self.provider in LOCAL_PROVIDERS

    @property
    def model_name(self) -> str:
        """The model to use: the one named, else the provider's default."""
        if self.model:
            return self.model
        if self.provider in DEFAULT_MODELS:
            return DEFAULT_MODELS[self.provider]
        raise LLMConfigError(f"name a model for {self.provider}: --model NAME or IDP_LLM_MODEL")

    def may_send(self, sensitive: bool) -> bool:
        """Whether a document may go to this model: always locally, sensitive ones to the cloud only if allowed."""
        return self.is_local or not sensitive or self.allow_cloud_sensitive

    def label(self) -> str:
        return f"{self.provider}:{self.model_name}"


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes"}


def settings_from_env() -> LLMSettings:
    """Settings from IDP_LLM_PROVIDER, IDP_LLM_MODEL, OLLAMA_URL and IDP_ALLOW_CLOUD_SENSITIVE."""
    provider = os.environ.get("IDP_LLM_PROVIDER", "ollama").strip().lower() or "ollama"
    return LLMSettings(
        provider=provider,
        model=os.environ.get("IDP_LLM_MODEL") or None,
        ollama_url=os.environ.get("OLLAMA_URL", "http://localhost:11434"),
        allow_cloud_sensitive=_env_flag("IDP_ALLOW_CLOUD_SENSITIVE"),
    )


_settings: LLMSettings | None = None


def current() -> LLMSettings:
    """The settings for this run: what configure() set, else the environment."""
    return _settings if _settings is not None else settings_from_env()


def configure(provider: str | None = None, model: str | None = None,
              allow_cloud_sensitive: bool | None = None) -> LLMSettings:
    """Set this run's provider and model (from the command line); unset values keep the environment's."""
    global _settings
    base = settings_from_env()
    settings = replace(
        base,
        provider=(provider or base.provider).strip().lower(),
        model=model if model is not None else base.model,
        allow_cloud_sensitive=base.allow_cloud_sensitive if allow_cloud_sensitive is None else allow_cloud_sensitive,
    )
    validate(settings)
    _settings = settings
    return settings


def reset() -> None:
    """Forget configure(); used by tests."""
    global _settings
    _settings = None


def validate(settings: LLMSettings) -> None:
    if settings.provider not in PROVIDERS:
        raise LLMConfigError(f"unknown provider {settings.provider!r}; choose one of {', '.join(PROVIDERS)}")
    settings.model_name  # noqa: B018  (raises when a hosted provider has no model)
    key_var = API_KEY_VARS.get(settings.provider)
    if key_var and not os.environ.get(key_var):
        raise LLMConfigError(f"{settings.provider} needs an API key in ${key_var}")


def chat_model(settings: LLMSettings | None = None, *, json_mode: bool = False, temperature: float = 0.0,
               timeout: float = REQUEST_TIMEOUT_S):
    """A LangChain chat model for these settings. Provider packages are imported only when used."""
    settings = settings or current()
    name = settings.model_name
    if settings.provider == "ollama":
        from langchain_ollama import ChatOllama

        kwargs: dict[str, Any] = {"format": "json"} if json_mode else {}
        return ChatOllama(model=name, base_url=settings.ollama_url, temperature=temperature,
                          client_kwargs={"timeout": timeout}, **kwargs)
    validate(settings)
    # Hosted models get no temperature: current Claude models reject it, and the pipeline's
    # checks, not sampling settings, decide whether an answer is accepted.
    if settings.provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        options: dict[str, Any] = {"model": name, "timeout": timeout, "max_retries": MAX_RETRIES, "max_tokens": 4096}
        return ChatAnthropic(**options)  # a dict: the class declares these fields under other names
    if settings.provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=name, timeout=timeout, max_retries=MAX_RETRIES)
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(model=name, timeout=timeout, max_retries=MAX_RETRIES)


def structured_model(schema: type, settings: LLMSettings | None = None, timeout: float = REQUEST_TIMEOUT_S):
    """A runnable that returns ``{"raw": AIMessage, "parsed": schema instance, "parsing_error": ...}``.

    Hosted providers use their native JSON-schema mode (no forced tool call, which current
    Claude models refuse); Ollama uses its JSON format with the same schema.
    """
    settings = settings or current()
    model = chat_model(settings, json_mode=False, temperature=0.1, timeout=timeout)
    return model.with_structured_output(schema, method="json_schema", include_raw=True)


# ── usage log ──────────────────────────────────────────────────────────────────

def price_per_mtok(model: str, provider: str) -> tuple[float, float] | None:
    if provider in LOCAL_PROVIDERS:
        return (0.0, 0.0)
    custom = os.environ.get("IDP_LLM_PRICE")
    if custom:
        try:
            inp, out = (float(part) for part in custom.split(","))
            return (inp, out)
        except ValueError:
            pass
    return PRICES_PER_MTOK.get(model)


def usage_of(message: Any) -> tuple[int, int]:
    """Input and output tokens reported on a LangChain AIMessage (0, 0 when the provider reports none)."""
    usage = getattr(message, "usage_metadata", None) or {}
    return int(usage.get("input_tokens") or 0), int(usage.get("output_tokens") or 0)


def cost_usd(input_tokens: int, output_tokens: int, model: str, provider: str) -> float | None:
    price = price_per_mtok(model, provider)
    if price is None:
        return None
    return round((input_tokens * price[0] + output_tokens * price[1]) / 1_000_000, 6)


def record_call(purpose: str, settings: LLMSettings, message: Any, started: float,
                document: str | None = None, ok: bool = True, error: str | None = None) -> dict:
    """Append one model call to logs/llm_calls.jsonl and return the entry."""
    input_tokens, output_tokens = usage_of(message)
    model = settings.model_name
    entry = {
        "timestamp": datetime.now(UTC).isoformat(),
        "purpose": purpose,
        "provider": settings.provider,
        "model": model,
        "document": document,
        "ok": ok,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "latency_s": round(time.perf_counter() - started, 3),
        "cost_usd": cost_usd(input_tokens, output_tokens, model, settings.provider),
    }
    if error:
        entry["error"] = error[:300]
    try:
        from src.idp_store import log_dir

        path = log_dir() / "llm_calls.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError:
        pass
    return entry
