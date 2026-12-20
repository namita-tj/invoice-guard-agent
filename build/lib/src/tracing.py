"""
tracing.py — Optional Langfuse tracing. Off unless ``IDP_LANGFUSE=1``.

One trace per document, with spans for classify, extract and the agents; every model call
becomes a generation under the span that made it (via LangChain's callback handler), with
provider, model, tokens, latency and cost attached. Nothing is imported or sent unless
tracing is switched on, and a tracing failure never stops a run.

Setup (self-hosted in Docker, or the free cloud tier): see docs/tracing.md. Keys come from
``LANGFUSE_PUBLIC_KEY``, ``LANGFUSE_SECRET_KEY`` and ``LANGFUSE_HOST``.

Privacy: a trace holds prompts, which include document text. Use a self-hosted Langfuse
(nothing leaves your machine) for real documents; the cloud tier is for public datasets.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from typing import Any

_failed = False


def enabled() -> bool:
    """Whether tracing is on: the flag is set, both keys exist and Langfuse started."""
    if _failed or os.environ.get("IDP_LANGFUSE", "").strip().lower() not in {"1", "true", "yes"}:
        return False
    return bool(os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"))


def _client():
    global _failed
    try:
        from langfuse import get_client

        return get_client()
    except Exception as exc:  # missing package, bad config: run untraced
        _failed = True
        print(f"  ⚠ Langfuse tracing disabled: {str(exc)[:100]} (pip install 'invoice-guard-agent[tracing]')")
        return None


def callbacks() -> list:
    """LangChain callbacks for a model, empty when tracing is off."""
    if not enabled():
        return []
    try:
        from langfuse.langchain import CallbackHandler

        return [CallbackHandler()]
    except Exception:
        return []


@contextmanager
def span(name: str, **fields: Any) -> Iterator[None]:
    """A span (nested under the current one) for a step; a no-op when tracing is off."""
    client = _client() if enabled() else None
    if client is None:
        yield
        return
    with client.start_as_current_span(name=name, **fields):
        yield


def document_trace(file_obs: dict, run_id: str, settings_label: str):
    """The root span for one document: one trace per document, grouped by run in the session."""
    client = _client() if enabled() else None
    if client is None:
        return nullcontext()
    ctx = client.start_as_current_span(name="document", metadata={"file": file_obs.get("name"), "model": settings_label})
    return _TraceContext(client, ctx, run_id)


class _TraceContext:
    def __init__(self, client, ctx, run_id: str):
        self.client, self.ctx, self.run_id = client, ctx, run_id

    def __enter__(self):
        self.ctx.__enter__()
        try:
            self.client.update_current_trace(session_id=self.run_id, tags=["invoice-guard-agent"])
        except Exception:
            pass
        return self

    def __exit__(self, *exc):
        return self.ctx.__exit__(*exc)


def annotate_call(entry: dict) -> None:
    """Attach a model call's provider, model, tokens, latency and cost to the current span."""
    if not enabled():
        return
    try:
        _client().update_current_span(metadata={k: entry.get(k) for k in (
            "purpose", "provider", "model", "input_tokens", "output_tokens", "latency_s", "cost_usd", "ok")})
    except Exception:
        pass


def annotate_document(classification: dict) -> None:
    """Record the outcome (category, method, confidence) on the current span."""
    if not enabled():
        return
    meta = {"category": classification.get("category"), "method": classification.get("method"),
            "confidence": classification.get("confidence"), "sensitive": bool(classification.get("is_sensitive"))}
    try:
        _client().update_current_span(metadata=meta)
    except Exception:
        pass


def score(name: str, value: float, comment: str | None = None) -> None:
    """Attach a numeric score (an eval metric) to the current trace."""
    if not enabled():
        return
    try:
        _client().score_current_trace(name=name, value=float(value), comment=comment)
    except Exception:
        pass


def flush() -> None:
    if enabled():
        try:
            _client().flush()
        except Exception:
            pass
