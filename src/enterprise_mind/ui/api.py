"""Thin client for the FastAPI backend."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from typing import Any

import httpx
import streamlit as st

from .i18n import progress_text, t

API_URL = os.environ.get("EM_API_URL", "http://127.0.0.1:8000")

STATUS_LABEL = {
    "queued": ("⏳", "Queued"),
    "parsing": ("📄", "Parsing"),
    "ocr": ("🔍", "OCR"),
    "describing": ("🖼️", "Describing figures"),
    "embedding": ("🧮", "Embedding"),
    "ready": ("✅", "Ready"),
    "failed": ("❌", "Failed"),
}
ACTION_LABEL = {
    "created": ("✅", "Added"),
    "updated": ("🔄", "Updated to new version"),
    "duplicate": ("⏭️", "Duplicate, skipped"),
    "requeued": ("🔁", "Re-processing"),
    "rejected": ("⛔", "Rejected"),
}
PROCESSING = {"queued", "parsing", "ocr", "describing", "embedding"}


def _label(table: dict, key: str) -> str:
    icon, text = table.get(key, ("", key))
    return f"{icon} {t(text)}".strip()


def action_text(action: str) -> str:
    return _label(ACTION_LABEL, action)


def status_text(doc: dict) -> str:
    """Status plus detail, e.g. "🔍 OCR (page 3/12)"."""
    label = _label(STATUS_LABEL, doc["status"])
    return f"{label} ({progress_text(doc['progress'])})" if doc.get("progress") else label


class ApiError(RuntimeError):
    pass


@st.cache_resource
def _client() -> httpx.Client:
    # trust_env=False: never route the local API through a system proxy
    return httpx.Client(base_url=API_URL, timeout=httpx.Timeout(30, read=600), trust_env=False)


def _check(resp: httpx.Response) -> Any:
    if resp.status_code >= 400:
        try:
            detail = resp.json().get("detail", resp.text)
        except ValueError:
            detail = resp.text
        raise ApiError(f"{resp.status_code}: {detail}")
    return None if resp.status_code == 204 else resp.json()


def get(path: str, **params) -> Any:
    try:
        return _check(
            _client().get(path, params={k: v for k, v in params.items() if v is not None})
        )
    except httpx.HTTPError as exc:
        raise ApiError(f"Cannot reach the backend at {API_URL}: {exc}") from exc


def post(path: str, json_body: Any = None, **kwargs) -> Any:
    try:
        return _check(_client().post(path, json=json_body, **kwargs))
    except httpx.HTTPError as exc:
        raise ApiError(f"Cannot reach the backend at {API_URL}: {exc}") from exc


def delete(path: str) -> Any:
    try:
        return _check(_client().delete(path))
    except httpx.HTTPError as exc:
        raise ApiError(f"Cannot reach the backend at {API_URL}: {exc}") from exc


def put(path: str, json_body: Any = None) -> Any:
    try:
        return _check(_client().put(path, json=json_body))
    except httpx.HTTPError as exc:
        raise ApiError(f"Cannot reach the backend at {API_URL}: {exc}") from exc


def health() -> dict | None:
    try:
        return _check(_client().get("/health", timeout=5))
    except (httpx.HTTPError, ApiError):
        return None


def list_kbs() -> list[dict]:
    return get("/knowledge-bases")


def upload(kb_id: str, files: list, uploaded_by: str) -> list[dict]:
    payload = [
        ("files", (f.name, f.getvalue(), f.type or "application/octet-stream")) for f in files
    ]
    return post(
        f"/knowledge-bases/{kb_id}/documents", files=payload, data={"uploaded_by": uploaded_by}
    )


def chat_stream(body: dict) -> Iterator[dict]:
    try:
        with _client().stream("POST", "/chat/stream", json=body) as resp:
            if resp.status_code >= 400:
                resp.read()
                _check(resp)
            for line in resp.iter_lines():
                if line.strip():
                    yield json.loads(line)
    except httpx.HTTPError as exc:
        raise ApiError(f"Cannot reach the backend at {API_URL}: {exc}") from exc


def settings() -> dict | None:
    """Current runtime settings, or None when the backend is offline."""
    try:
        return _check(_client().get("/settings", timeout=5))
    except (httpx.HTTPError, ApiError):
        return None
