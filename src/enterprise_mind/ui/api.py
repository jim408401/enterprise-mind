"""前端呼叫後端 FastAPI 的薄客戶端。"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from typing import Any

import httpx
import streamlit as st

API_URL = os.environ.get("EM_API_URL", "http://127.0.0.1:8000")

STATUS_LABEL = {
    "queued": "⏳ 排隊中",
    "parsing": "📄 解析中",
    "ocr": "🔍 OCR 中",
    "describing": "🖼️ 描述圖表中",
    "embedding": "🧮 向量化中",
    "ready": "✅ 完成",
    "failed": "❌ 失敗",
}
ACTION_LABEL = {
    "created": "✅ 已加入",
    "updated": "🔄 已更新為新版本",
    "duplicate": "⏭️ 重複，已略過",
    "requeued": "🔁 重新處理",
    "rejected": "⛔ 拒絕",
}
PROCESSING = {"queued", "parsing", "ocr", "describing", "embedding"}


def status_text(doc: dict) -> str:
    """狀態＋細節進度，例如「🔍 OCR 中（第 3/12 頁）」。"""
    label = STATUS_LABEL.get(doc["status"], doc["status"])
    return f"{label}（{doc['progress']}）" if doc.get("progress") else label


class ApiError(RuntimeError):
    pass


@st.cache_resource
def _client() -> httpx.Client:
    # trust_env=False：本機 API 不走系統代理
    return httpx.Client(base_url=API_URL, timeout=httpx.Timeout(30, read=600), trust_env=False)


def _check(resp: httpx.Response) -> Any:
    if resp.status_code >= 400:
        try:
            detail = resp.json().get("detail", resp.text)
        except ValueError:
            detail = resp.text
        raise ApiError(f"{resp.status_code}：{detail}")
    return None if resp.status_code == 204 else resp.json()


def get(path: str, **params) -> Any:
    try:
        return _check(
            _client().get(path, params={k: v for k, v in params.items() if v is not None})
        )
    except httpx.HTTPError as exc:
        raise ApiError(f"無法連線後端 {API_URL}：{exc}") from exc


def post(path: str, json_body: Any = None, **kwargs) -> Any:
    try:
        return _check(_client().post(path, json=json_body, **kwargs))
    except httpx.HTTPError as exc:
        raise ApiError(f"無法連線後端 {API_URL}：{exc}") from exc


def delete(path: str) -> Any:
    try:
        return _check(_client().delete(path))
    except httpx.HTTPError as exc:
        raise ApiError(f"無法連線後端 {API_URL}：{exc}") from exc


def put(path: str, json_body: Any = None) -> Any:
    try:
        return _check(_client().put(path, json=json_body))
    except httpx.HTTPError as exc:
        raise ApiError(f"無法連線後端 {API_URL}：{exc}") from exc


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
        raise ApiError(f"無法連線後端 {API_URL}：{exc}") from exc
