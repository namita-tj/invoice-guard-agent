"""Structured JSON logs for the API, in the shape Cloud Logging understands.

One JSON object per line on stdout. Cloud Run's agent reads ``severity`` and ``message`` and keeps every other key
as a searchable field under ``jsonPayload`` (for example ``jsonPayload.doc_id``). Only identifiers, status codes and
timings are logged here, never file text, filenames, extracted fields or API keys.
"""

from __future__ import annotations

import json
import logging
import sys
from contextvars import ContextVar

request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)
doc_id_var: ContextVar[str | None] = ContextVar("doc_id", default=None)

# Extra fields a log call may attach with ``logger.info("...", extra={"status": 200})``.
_EXTRA = ("method", "path", "status", "duration_ms")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, object] = {"severity": record.levelname, "message": record.getMessage(), "logger": record.name}
        for key, value in (("request_id", request_id_var.get()), ("doc_id", doc_id_var.get())):
            if value:
                entry[key] = value
        entry.update({k: getattr(record, k) for k in _EXTRA if hasattr(record, k)})
        if record.exc_info:
            entry["error_type"] = record.exc_info[0].__name__ if record.exc_info[0] else None  # no traceback text
        return json.dumps(entry, ensure_ascii=False)


def configure() -> None:
    """Send all logs, including the pipeline's ``desktop_organiser`` logger, to stdout as JSON. Safe to call twice."""
    root = logging.getLogger()
    if any(getattr(h, "_idp_json", False) for h in root.handlers):
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    handler._idp_json = True  # type: ignore[attr-defined]
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    pipeline = logging.getLogger("desktop_organiser")  # its own plain-text console handler would duplicate lines
    for h in list(pipeline.handlers):
        if type(h) is logging.StreamHandler:
            pipeline.removeHandler(h)
    pipeline.propagate = True
    pipeline.setLevel(logging.INFO)
