"""Structured API logs: JSON lines with severity and ids, and never file text or keys."""

import io
import json
import logging

import pytest

from src import api_logging
from tests.test_api import KEY, PDF, _upload, client  # noqa: F401  (client is a fixture)


@pytest.fixture
def lines():
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(api_logging.JsonFormatter())
    root = logging.getLogger()
    root.addHandler(handler)
    yield lambda: [json.loads(x) for x in stream.getvalue().splitlines()]
    root.removeHandler(handler)


def test_request_line_has_fields_and_request_id_header(client, lines):  # noqa: F811
    response = client.get("/healthz")
    entry = [e for e in lines() if e["message"] == "request"][-1]
    assert entry["severity"] == "INFO" and entry["method"] == "GET" and entry["path"] == "/healthz"
    assert entry["status"] == 200 and entry["duration_ms"] >= 0
    assert entry["request_id"] == response.headers["X-Request-ID"]


def test_upload_logs_doc_id_and_leaks_nothing(client, lines):  # noqa: F811
    body = _upload(client, name="secret-name.pdf").json()
    out = json.dumps(lines())
    done = [e for e in lines() if e["message"] == "document processed"][0]
    assert done["doc_id"] == body["id"] and done["request_id"]
    assert KEY not in out and "secret-name" not in out


def test_unhandled_error_is_logged_as_error_without_text(client, lines, monkeypatch):  # noqa: F811
    from src import api

    def boom(*_):
        raise RuntimeError("secret invoice text")

    monkeypatch.setattr(api, "_run", boom)
    assert _upload(client).status_code == 500
    errors = [e for e in lines() if e["severity"] == "ERROR"]
    assert errors and "secret invoice text" not in json.dumps(lines())
    assert PDF  # imported fixture data is used by _upload
