"""
duplicates.py — Catch documents that were already processed.

Two kinds of duplicate, both sent to human review with the reason:

* **Exact copy**: the same file content (SHA-256) exists at another path that still
  exists, e.g. ``invoice.pdf`` in Downloads and ``invoice (1).pdf`` on the Desktop.
* **Business duplicate**: a different file describing the same document, e.g. an
  invoice re-sent as a new PDF with the same vendor and invoice number. Each document
  type names its keys in its schema (``duplicate_keys``); any one complete key matching
  is enough.

The same file seen again is *not* a duplicate: a re-run at the same path, or a file
whose earlier path no longer exists because the agent moved it.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any


def file_sha256(path: Path | str) -> str | None:
    try:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        return digest.hexdigest()
    except OSError:
        return None


def _norm(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return round(float(value), 2)
    text = re.sub(r"\s+", " ", str(value).casefold()).strip(" .:,;")
    return text.replace(" ", "") if re.fullmatch(r"[a-z]{2}\d{2}[ a-z0-9]+", text) else text


def _same_place(a: str | None, b: str | None) -> bool:
    if not a or not b:
        return False
    try:
        return Path(a).resolve() == Path(b).resolve()
    except OSError:
        return a == b


def find_duplicates(doc_type: str, fields: dict, sha256: str | None, path: str | None, history: list[dict],
                    duplicate_keys: list[list[str]]) -> list[dict]:
    """Earlier documents this one duplicates, each with the reason."""
    matches: list[dict] = []
    seen: set[str] = set()
    for earlier in history:
        earlier_path = earlier.get("path")
        if _same_place(earlier_path, path):
            continue  # this very file again (a re-run)
        same_content = sha256 is not None and earlier.get("sha256") == sha256
        if same_content and not (earlier_path and Path(earlier_path).exists()):
            continue  # the same file, moved since it was recorded
        reason = None
        if same_content:
            reason = "identical file"
        elif earlier.get("doc_type", "invoice") == doc_type:
            other = earlier.get("fields") or {}
            for key in duplicate_keys:
                mine = [_norm(fields.get(name)) for name in key]
                if None in mine or "" in mine:
                    continue
                if mine == [_norm(other.get(name)) for name in key]:
                    reason = "same " + ", ".join(name.replace("_", " ") for name in key)
                    break
        identity = f"{earlier.get('name')}|{earlier_path}"
        if reason and identity not in seen:
            seen.add(identity)
            matches.append({"name": earlier.get("name"), "path": earlier_path, "reason": reason})
    return matches
