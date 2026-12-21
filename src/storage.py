"""Where the API keeps uploads and results: a local folder (default) or a Google Cloud Storage bucket.

Set ``IDP_GCS_BUCKET`` to use a bucket (needs the ``gcs`` extra; on Cloud Run the service account's
credentials are picked up automatically). Objects are named ``<doc_id>/<filename>`` and
``<doc_id>/result.json``, the same layout as the local folder.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Protocol

RESULT_NAME = "result.json"


class Storage(Protocol):
    def save_upload(self, doc_id: str, filename: str, data: bytes) -> None: ...
    def save_result(self, doc_id: str, result_json: str) -> None: ...
    def load_result(self, doc_id: str) -> str | None: ...


def local_root() -> Path:
    root = Path(os.environ.get("IDP_API_DIR") or Path(tempfile.gettempdir()) / "invoice-guard-api")
    root.mkdir(parents=True, exist_ok=True)
    return root


class LocalStorage:
    def __init__(self, root: Path | None = None) -> None:
        self.root = root or local_root()

    def save_upload(self, doc_id: str, filename: str, data: bytes) -> None:
        folder = self.root / doc_id
        folder.mkdir(parents=True, exist_ok=True)
        (folder / filename).write_bytes(data)

    def save_result(self, doc_id: str, result_json: str) -> None:
        folder = self.root / doc_id
        folder.mkdir(parents=True, exist_ok=True)
        (folder / RESULT_NAME).write_text(result_json, encoding="utf-8")

    def load_result(self, doc_id: str) -> str | None:
        path = self.root / Path(doc_id).name / RESULT_NAME
        return path.read_text(encoding="utf-8") if path.is_file() else None


class GcsStorage:
    def __init__(self, bucket: str, client: Any = None) -> None:
        if client is None:
            from google.cloud import storage  # imported here so the local default needs no extra

            client = storage.Client()
        self.bucket = client.bucket(bucket)

    def save_upload(self, doc_id: str, filename: str, data: bytes) -> None:
        self.bucket.blob(f"{doc_id}/{filename}").upload_from_string(data)

    def save_result(self, doc_id: str, result_json: str) -> None:
        self.bucket.blob(f"{doc_id}/{RESULT_NAME}").upload_from_string(result_json, content_type="application/json")

    def load_result(self, doc_id: str) -> str | None:
        blob = self.bucket.blob(f"{doc_id}/{RESULT_NAME}")
        return blob.download_as_text(encoding="utf-8") if blob.exists() else None


def get_storage() -> Storage:
    bucket = os.environ.get("IDP_GCS_BUCKET")
    return GcsStorage(bucket) if bucket else LocalStorage()
