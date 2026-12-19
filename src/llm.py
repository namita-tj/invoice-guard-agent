"""
llm.py — One place that decides which language model the classifier and the agents use.

Local by default: Ollama on this machine, so document contents never leave it. A hosted
provider is used only when you ask for one. Groq, OpenRouter (``:free`` models) and Google
AI Studio have free tiers; Anthropic and OpenAI are paid::

    python main.py --path ~/Downloads --provider groq                 # free tier, gpt-oss-120b
    python main.py --path ~/Downloads --provider openrouter           # a free model
    python main.py --path ~/Downloads --provider google --model <gemini model>
    python main.py --path ~/Downloads --provider anthropic            # paid, Claude Opus 5.5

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

from src import tracing

PROVIDERS = ("ollama", "groq", "openrouter", "google", "anthropic", "openai")
LOCAL_PROVIDERS = ("ollama",)

# Used when no model is named. Hosted providers without an entry need --model.
# Free-tier models change often; check the provider's model list if one disappears.
DEFAULT_MODELS = {
    "ollama": "llama3.2",
    "groq": "openai/gpt-oss-120b",
    "openrouter": "openai/gpt-oss-120b:free",
    "anthropic": "claude-opus-5-5",
}

# Vision-language models for scanned or photographed documents (--vision). Local default is
# qwen2.5vl on Ollama (`ollama pull qwen2.5vl`; llama3.2-vision also works). Gemini Flash has
# a free tier. Names change often: pass --vision-model if one disappears.
DEFAULT_VISION_MODELS = {
    "ollama": "qwen2.5vl",
    "google": "gemini-2.5-flash",
    "groq": "meta-llama/llama-4-scout-17b-16e-instruct",
    "openrouter": "google/gemma-3-27b-it:free",
    "anthropic": "claude-haiku-5-5",
    "openai": "gpt-4.1-mini",
}

# Where each provider reads its key from (the provider's own SDK convention).
API_KEY_VARS = {
    "groq": "GROQ_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "google": "GOOGLE_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
}

OPENROUTER_URL = "https://openrouter.ai/api/v1"

# Free tiers whose terms let the provider use prompts to improve its products. A warning is
# printed when they are used; keep real documents away from them (synthetic data is fine).
TRAINS_ON_FREE_TIER = {
    "google": "Google AI Studio's free tier may use prompts and responses to improve Google's products "
              "(not in the EEA, Switzerland or the UK); human reviewers may read them.",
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
    vision_provider: str | None = None  # default: the same provider as the text model
    vision_model: str | None = None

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

    def for_vision(self) -> LLMSettings:
        """Settings for the vision model: its own provider/model if set, else the provider's default VLM."""
        provider = self.vision_provider or self.provider
        model = self.vision_model or DEFAULT_VISION_MODELS.get(provider)
        return replace(self, provider=provider, model=model, vision_provider=None, vision_model=None)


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
        vision_provider=(os.environ.get("IDP_VISION_PROVIDER") or "").strip().lower() or None,
        vision_model=os.environ.get("IDP_VISION_MODEL") or None,
    )


_settings: LLMSettings | None = None


def current() -> LLMSettings:
    """The settings for this run: what configure() set, else the environment."""
    return _settings if _settings is not None else settings_from_env()


def configure(provider: str | None = None, model: str | None = None,
              allow_cloud_sensitive: bool | None = None, vision_provider: str | None = None,
              vision_model: str | None = None) -> LLMSettings:
    """Set this run's provider and model (from the command line); unset values keep the environment's."""
    global _settings
    base = settings_from_env()
    settings = replace(
        base,
        provider=(provider or base.provider).strip().lower(),
        model=model if model is not None else base.model,
        allow_cloud_sensitive=base.allow_cloud_sensitive if allow_cloud_sensitive is None else allow_cloud_sensitive,
        vision_provider=vision_provider.strip().lower() if vision_provider else base.vision_provider,
        vision_model=vision_model or base.vision_model,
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
    model = _build_chat_model(settings, json_mode, temperature, timeout)
    handlers = tracing.callbacks()  # empty unless IDP_LANGFUSE=1
    return model.with_config(callbacks=handlers) if handlers else model


def _build_chat_model(settings: LLMSettings, json_mode: bool, temperature: float, timeout: float):
    name = settings.model_name
    if settings.provider == "ollama":
        from langchain_ollama import ChatOllama

        kwargs: dict[str, Any] = {"format": "json"} if json_mode else {}
        return ChatOllama(model=name, base_url=settings.ollama_url, temperature=temperature,
                          client_kwargs={"timeout": timeout}, **kwargs)
    validate(settings)
    # Claude, OpenAI and Gemini models keep their own temperature (current Claude models reject
    # one); the pipeline's checks, not sampling settings, decide whether an answer is accepted.
    if settings.provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        options: dict[str, Any] = {"model": name, "timeout": timeout, "max_retries": MAX_RETRIES, "max_tokens": 4096}
        return ChatAnthropic(**options)  # a dict: the class declares these fields under other names
    if settings.provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=name, timeout=timeout, max_retries=MAX_RETRIES)
    if settings.provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(model=name, timeout=timeout, max_retries=MAX_RETRIES, temperature=temperature)
    if settings.provider == "openrouter":
        from langchain_openai import ChatOpenAI
        from pydantic import SecretStr

        return ChatOpenAI(model=name, base_url=OPENROUTER_URL, api_key=SecretStr(os.environ["OPENROUTER_API_KEY"]),
                          timeout=timeout, max_retries=MAX_RETRIES, temperature=temperature)
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(model=name, timeout=timeout, max_retries=MAX_RETRIES)


def structured_model(schema: type, settings: LLMSettings | None = None, timeout: float = REQUEST_TIMEOUT_S):
    """A runnable that returns ``{"raw": AIMessage, "parsed": schema instance, "parsing_error": ...}``.

    Anthropic, OpenAI, Google and Ollama use their native JSON-schema mode (no forced tool
    call, which current Claude models refuse). Groq and OpenRouter serve many open models,
    not all with JSON-schema support, so they use tool calling, which these models share.
    """
    settings = settings or current()
    model = chat_model(settings, json_mode=False, temperature=0.1, timeout=timeout)
    method = "function_calling" if settings.provider in ("groq", "openrouter") else "json_schema"
    return model.with_structured_output(schema, method=method, include_raw=True)


# ── usage log ──────────────────────────────────────────────────────────────────

def price_per_mtok(model: str, provider: str) -> tuple[float, float] | None:
    if provider in LOCAL_PROVIDERS or (provider == "openrouter" and model.endswith(":free")):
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
    tracing.annotate_call(entry)
    try:
        from src.idp_store import log_dir

        path = log_dir() / "llm_calls.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError:
        pass
    return entry


def cost_by_document(path=None) -> dict[str, dict]:
    """Calls, tokens and estimated US$ per document, summed from the call log (for eval results)."""
    totals: dict[str, dict] = {}
    try:
        if path is None:
            from src.idp_store import log_dir

            path = log_dir() / "llm_calls.jsonl"
        lines = open(path, encoding="utf-8").read().splitlines()
    except OSError:
        return totals
    for line in lines:
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        row = totals.setdefault(entry.get("document") or "(none)",
                                {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0})
        row["calls"] += 1
        row["input_tokens"] += entry.get("input_tokens", 0)
        row["output_tokens"] += entry.get("output_tokens", 0)
        row["cost_usd"] = round(row["cost_usd"] + (entry.get("cost_usd") or 0.0), 6)
    return totals
