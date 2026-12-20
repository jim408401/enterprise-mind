from pathlib import Path

from enterprise_mind.db import Document, session_scope

from .fixtures import make_docx, make_png, make_xlsx


def _kb(client, name="人資"):
    r = client.post("/knowledge-bases", json={"name": name, "created_by": "jim"})
    assert r.status_code == 201, r.text
    return r.json()


def _upload(client, kb_id, *paths, uploaded_by="jim"):
    files = [("files", (Path(p).name, Path(p).read_bytes())) for p in paths]
    r = client.post(
        f"/knowledge-bases/{kb_id}/documents", files=files, data={"uploaded_by": uploaded_by}
    )
    assert r.status_code == 200, r.text
    return r.json()


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["ollama"]["vlm_model"] and body["qdrant"]["ok"]


def test_knowledge_base_crud(client):
    kb = _kb(client)
    assert kb["created_by"] == "jim" and kb["document_count"] == 0
    assert client.post("/knowledge-bases", json={"name": "人資"}).status_code == 409
    assert [k["name"] for k in client.get("/knowledge-bases").json()] == ["人資"]
    assert client.get("/knowledge-bases/nope").status_code == 404


def test_upload_multiple_files_and_ingest(client, services, tmp_path):
    kb = _kb(client)
    res = _upload(
        client,
        kb["id"],
        make_docx(tmp_path / "rules.docx"),
        make_xlsx(tmp_path / "assets.xlsx"),
        make_png(tmp_path / "notice.png"),
    )
    assert [r["action"] for r in res] == ["created"] * 3
    for r in res:
        doc = r["document"]
        assert doc["status"] == "ready", doc
        assert doc["num_chunks"] > 0 and doc["uploaded_by"] == "jim"

    png = next(r["document"] for r in res if r["filename"] == "notice.png")
    assert png["ocr_pages"] == 1

    docx_id = res[0]["document"]["id"]
    chunks = client.get(f"/documents/{docx_id}/chunks").json()
    assert any(c["section"] == "人事規章 > 第一章 請假 > 1.1 病假" for c in chunks)
    assert services.vectors.count(kb_id=kb["id"]) == sum(r["document"]["num_chunks"] for r in res)

    listed = client.get(f"/knowledge-bases/{kb['id']}/documents").json()
    assert len(listed) == 3
    assert len(client.get(f"/knowledge-bases/{kb['id']}/documents?status=ready").json()) == 3


def test_duplicate_upload_skipped(client, services, tmp_path):
    kb = _kb(client)
    path = make_docx(tmp_path / "rules.docx")
    _upload(client, kb["id"], path)
    calls = services.ollama.embed_calls

    copy = tmp_path / "rules-copy.docx"
    copy.write_bytes(path.read_bytes())
    [res] = _upload(client, kb["id"], copy)
    assert res["action"] == "duplicate" and "rules.docx" in res["message"]
    assert services.ollama.embed_calls == calls  # 沒有重新 embedding
    assert len(client.get(f"/knowledge-bases/{kb['id']}/documents").json()) == 1


def test_same_file_in_different_kbs_is_allowed(client, tmp_path):
    a, b = _kb(client, "人資"), _kb(client, "IT")
    path = make_docx(tmp_path / "rules.docx")
    assert _upload(client, a["id"], path)[0]["action"] == "created"
    assert _upload(client, b["id"], path)[0]["action"] == "created"


def test_same_filename_new_content_updates(client, services, settings, tmp_path):
    kb = _kb(client)
    (tmp_path / "v1").mkdir()
    (tmp_path / "v2").mkdir()
    [first] = _upload(client, kb["id"], make_docx(tmp_path / "v1" / "rules.docx"))
    with session_scope(settings.db_path) as s:
        old_file = Path(s.get(Document, first["document"]["id"]).stored_path)
    v2 = make_docx(tmp_path / "v2" / "rules.docx", extra="（2026 年修訂版）")
    [second] = _upload(client, kb["id"], v2)

    assert second["action"] == "updated"
    assert second["document"]["id"] == first["document"]["id"]
    assert second["document"]["content_hash"] != first["document"]["content_hash"]
    assert not old_file.exists()  # 舊版檔案已清除
    chunks = client.get(f"/documents/{first['document']['id']}/chunks").json()
    assert any("2026 年修訂版" in c["text"] for c in chunks)
    assert services.vectors.count(document_id=first["document"]["id"]) == len(chunks)


def test_rejects_unsupported_and_empty(client, tmp_path):
    kb = _kb(client)
    (tmp_path / "a.pptx").write_bytes(b"x")
    (tmp_path / "empty.pdf").write_bytes(b"")
    res = _upload(client, kb["id"], tmp_path / "a.pptx", tmp_path / "empty.pdf")
    assert [r["action"] for r in res] == ["rejected", "rejected"]


def test_upload_to_missing_kb(client, tmp_path):
    files = [("files", ("a.docx", make_docx(tmp_path / "a.docx").read_bytes()))]
    assert client.post("/knowledge-bases/nope/documents", files=files).status_code == 404


def test_delete_document_removes_vectors_and_file(client, services, settings, tmp_path):
    kb = _kb(client)
    [res] = _upload(client, kb["id"], make_docx(tmp_path / "rules.docx"))
    doc_id = res["document"]["id"]
    with session_scope(settings.db_path) as s:
        stored = Path(s.get(Document, doc_id).stored_path)
    assert stored.exists() and services.vectors.count(document_id=doc_id) > 0

    assert client.delete(f"/documents/{doc_id}").status_code == 204
    assert client.get(f"/documents/{doc_id}").status_code == 404
    assert services.vectors.count(document_id=doc_id) == 0
    assert not stored.exists()


def test_reindex(client, services, tmp_path):
    kb = _kb(client)
    [res] = _upload(client, kb["id"], make_docx(tmp_path / "rules.docx"))
    doc_id = res["document"]["id"]
    before = services.vectors.count(document_id=doc_id)
    r = client.post(f"/documents/{doc_id}/reindex")
    assert r.status_code == 202 and r.json()["status"] == "ready"
    assert services.vectors.count(document_id=doc_id) == before  # 不會重複累加


def test_failed_ingest_records_error_and_retry(client, services, tmp_path):
    kb = _kb(client)
    services.ollama.fail_embed = True
    path = make_docx(tmp_path / "rules.docx")
    [res] = _upload(client, kb["id"], path)
    assert res["document"]["status"] == "failed"
    assert "Ollama" in res["document"]["error"]

    services.ollama.fail_embed = False
    [again] = _upload(client, kb["id"], path)
    assert again["action"] == "requeued" and again["document"]["status"] == "ready"


def test_delete_knowledge_base_cascades(client, services, tmp_path):
    kb = _kb(client)
    [res] = _upload(client, kb["id"], make_docx(tmp_path / "rules.docx"))
    assert client.delete(f"/knowledge-bases/{kb['id']}").status_code == 204
    assert client.get(f"/documents/{res['document']['id']}").status_code == 404
    assert services.vectors.count(kb_id=kb["id"]) == 0


def test_search_filters_by_kb(client, tmp_path):
    hr, it = _kb(client, "人資"), _kb(client, "IT")
    _upload(client, hr["id"], make_docx(tmp_path / "rules.docx"))
    _upload(client, it["id"], make_xlsx(tmp_path / "assets.xlsx"))

    hits = client.post("/search", json={"query": "病假診斷證明", "kb_ids": [hr["id"]]}).json()
    assert hits and all(h["kb_id"] == hr["id"] for h in hits)
    assert "診斷證明" in hits[0]["text"]
    hits = client.post("/search", json={"query": "筆電", "kb_ids": [it["id"]]}).json()
    assert hits and all(h["filename"] == "assets.xlsx" for h in hits)


def test_old_database_gets_new_columns(tmp_path):
    """舊版資料庫（沒有 progress 欄位）啟動時自動補欄位。"""
    import sqlite3

    from enterprise_mind.db import get_engine

    db = tmp_path / "old.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE documents (id VARCHAR(32) PRIMARY KEY, kb_id VARCHAR(32))")
    con.commit()
    con.close()
    get_engine(db)
    cols = {r[1] for r in sqlite3.connect(db).execute("PRAGMA table_info(documents)")}
    assert "progress" in cols


def test_recover_interrupted_documents(client, services, settings, tmp_path):
    from enterprise_mind.db import DocumentStatus
    from enterprise_mind.ingest import recover_interrupted

    kb = _kb(client)
    [res] = _upload(client, kb["id"], make_docx(tmp_path / "rules.docx"))
    doc_id = res["document"]["id"]
    with session_scope(settings.db_path) as s:
        d = s.get(Document, doc_id)
        d.status, d.progress = DocumentStatus.DESCRIBING, "3/12 pictures"
    assert recover_interrupted(services) == [doc_id]
    assert client.get(f"/documents/{doc_id}").json()["status"] == "queued"
