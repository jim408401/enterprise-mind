"""Runtime settings, model listing, stale-index detection and UI translations."""

import pytest

from enterprise_mind.config import get_settings, reset_overrides, save_overrides
from enterprise_mind.db import Document, session_scope
from enterprise_mind.ingest import index_config, needs_reindex
from enterprise_mind.ollama import guess_capabilities, model_installed
from enterprise_mind.reranker import _pick_device

from .fixtures import make_docx
from .test_api import _kb, _upload


@pytest.fixture(autouse=True)
def _clean_overrides():
    reset_overrides()
    yield
    reset_overrides()


def test_settings_roundtrip(client):
    body = client.get("/settings").json()
    assert body["values"]["chunk_strategy"] == "structure"
    assert "embed_model" in body["reindex_keys"]
    assert "cpu" in body["system"]["devices"]

    r = client.put("/settings", json={"chunk_size": 600, "rerank_enabled": False})
    assert r.status_code == 200, r.text
    assert r.json()["values"]["chunk_size"] == 600
    s = get_settings()
    assert s.chunk_size == 600 and s.rerank_enabled is False

    assert client.put("/settings", json={"chunk_strategy": "nope"}).status_code == 422
    assert client.put("/settings", json={"qdrant_url": "x"}).status_code == 422  # not editable
    assert get_settings().chunk_size == 600  # rejected changes leave settings untouched

    assert client.delete("/settings").json()["values"]["chunk_size"] == 800
    assert get_settings().chunk_size == 800


def test_models_endpoint(client):
    models = client.get("/models").json()
    by = {m["name"]: m for m in models}
    assert "vision" in by["gemma4:e4b"]["capabilities"]
    assert by["bge-m3:latest"]["capabilities"] == ["embedding"]


def test_stale_documents_and_reindex(client, services, tmp_path):
    kb = _kb(client, "stale")
    _upload(client, kb["id"], make_docx(tmp_path / "a.docx"))
    docs = client.get(f"/knowledge-bases/{kb['id']}/documents").json()
    assert docs[0]["status"] == "ready" and docs[0]["stale"] is False
    assert client.get("/settings").json()["stale_documents"] == 0

    services.settings = save_overrides({"chunk_size": 500})  # the app rebuilds services itself
    docs = client.get(f"/knowledge-bases/{kb['id']}/documents").json()
    assert docs[0]["stale"] is True
    assert client.get("/settings").json()["stale_documents"] == 1

    r = client.post("/reindex-stale")
    assert r.json() == {"queued": 1}
    with session_scope(services.settings.db_path) as s:
        doc = s.get(Document, docs[0]["id"])
        assert doc.index_config["chunk_size"] == 500
    assert client.get("/settings").json()["stale_documents"] == 0


def test_needs_reindex_rules():
    s = get_settings()
    assert needs_reindex(index_config(s), s) is False
    assert needs_reindex(None, s) is False  # legacy documents were bge-m3 + structure
    other = s.model_copy(update={"embed_model": "nomic-embed-text"})
    assert needs_reindex(None, other) is True
    assert needs_reindex(index_config(s), other) is True


def test_collection_per_embedding_model():
    s = get_settings()
    a = s.model_copy(update={"embed_model": "bge-m3"}).collection_name
    b = s.model_copy(update={"embed_model": "nomic-embed-text:v1.5"}).collection_name
    assert a != b and b.endswith("__nomic-embed-text-v1-5")


def test_model_helpers():
    assert model_installed("bge-m3", ["bge-m3:latest"])
    assert not model_installed("gemma4:e4b", ["gemma4:e2b"])
    assert guess_capabilities("nomic-embed-text") == ["embedding"]
    assert "vision" in guess_capabilities("llava:7b")
    assert _pick_device("cpu") == "cpu"
    assert _pick_device("auto") in ("cpu", "cuda", "mps")


def test_ui_translations(monkeypatch):
    import streamlit as st

    from enterprise_mind.ui import i18n

    monkeypatch.setattr(st, "session_state", {"lang": "zh-TW"})
    assert i18n.t("Settings") == "設定"
    assert i18n.t("Upload {n} files", n=3) == "上傳 3 個檔案"
    assert i18n.progress_text("page 3/12") == "第 3/12 頁"
    assert i18n.progress_text("[Fixed size + overlap] Retrieval test 2/9") == (
        "［固定長度＋重疊］檢索評測 2/9"
    ) or "檢索評測 2/9" in i18n.progress_text("[Fixed size + overlap] Retrieval test 2/9")
    monkeypatch.setattr(st, "session_state", {"lang": "en"})
    assert i18n.t("Settings") == "Settings"
    assert i18n.progress_text("page 3/12") == "page 3/12"
    assert i18n.resolve_language("zh-TW") == "zh-TW"


def test_services_follow_settings(services):
    from enterprise_mind import services as svc_mod

    svc_mod.set_services(None)
    try:
        first = svc_mod.get_services()
        assert svc_mod.get_services() is first
        save_overrides({"context_top_k": 3, "rerank_enabled": False})
        second = svc_mod.get_services()
        assert second is not first and second.settings.context_top_k == 3
        assert second.vectors is first.vectors  # same embedding model: store reused
    finally:
        svc_mod.set_services(services)
