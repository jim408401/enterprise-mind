import json
from pathlib import Path

from enterprise_mind.rag import (
    NO_ANSWER,
    NOT_FOUND_MESSAGES,
    ChatTurn,
    RagEngine,
    Source,
    extract_citations,
    not_found_message,
)
from enterprise_mind.sparse import document_sparse, query_sparse, tokenize

from .fixtures import make_docx, make_xlsx


def _kb(client, name):
    return client.post("/knowledge-bases", json={"name": name}).json()["id"]


def _upload(client, kb_id, path):
    files = [("files", (Path(path).name, Path(path).read_bytes()))]
    r = client.post(f"/knowledge-bases/{kb_id}/documents", files=files)
    assert r.status_code == 200 and r.json()[0]["document"]["status"] == "ready", r.text


def _seed(client, tmp_path):
    hr, it = _kb(client, "人資"), _kb(client, "IT")
    _upload(client, hr, make_docx(tmp_path / "rules.docx"))
    _upload(client, it, make_xlsx(tmp_path / "assets.xlsx"))
    return hr, it


# ---------- 斷詞與稀疏向量 ----------


def test_tokenize_traditional_chinese():
    toks = tokenize("請問病假要附什麼證明？")
    assert "病假" in toks and "证明" in toks
    assert "什么" not in toks and "请问" not in toks  # 停用詞


def test_sparse_query_matches_document_terms():
    doc = document_sparse("病假超過三天需附醫院診斷證明。")
    q = query_sparse("病假證明")
    assert set(q.indices) <= set(doc.indices)
    assert all(v > 0 for v in doc.values)


def test_extract_citations():
    assert extract_citations("A [1]。B [2][1]，C [3, 4]，D [9]", 4) == [1, 2, 3, 4]


def test_source_label():
    s = Source(1, "d", "k", "手冊.pdf", "t", page_start=3, page_end=4, section="第一章")
    assert s.label == "手冊.pdf (p. 3–4, 第一章)"
    x = Source(1, "d", "k", "表.xlsx", "t", page_start=1, sheet="設備清單")
    assert x.label == "表.xlsx (sheet 設備清單)"


# ---------- 檢索 ----------


def test_bm25_finds_exact_keyword(client, services, tmp_path):
    hr, _ = _seed(client, tmp_path)
    hits = services.vectors.search_sparse(query_sparse("診斷證明"), kb_ids=[hr])
    assert hits and "診斷證明" in hits[0].payload["text"]


def test_hybrid_retrieve_with_rerank_and_kb_filter(client, services, tmp_path):
    hr, it = _seed(client, tmp_path)
    engine = RagEngine(services)
    sources = engine.retrieve("病假需要附診斷證明嗎", kb_ids=[hr])
    assert sources and all(s.kb_id == hr for s in sources)
    assert "診斷證明" in sources[0].text
    assert [s.n for s in sources] == list(range(1, len(sources) + 1))
    assert sources[0].rerank_score >= sources[-1].rerank_score
    assert services.reranker.calls == 1

    assert all(s.kb_id == it for s in engine.retrieve("筆電價格", kb_ids=[it]))


def test_irrelevant_question_returns_nothing(client, services, tmp_path):
    _seed(client, tmp_path)
    assert RagEngine(services).retrieve("量子力學薛丁格方程式") == []


def test_reranker_unavailable_falls_back_to_rrf(client, services, tmp_path):
    hr, _ = _seed(client, tmp_path)
    services.reranker.score = lambda q, p: None
    sources = RagEngine(services).retrieve("病假診斷證明", kb_ids=[hr])
    assert sources and sources[0].rerank_score is None


# ---------- 回答 ----------


def test_answer_with_citations(client, services, tmp_path):
    hr, _ = _seed(client, tmp_path)
    ans = RagEngine(services).answer("病假要附什麼證明？", kb_ids=[hr])
    assert ans.found and ans.cited == [1]
    assert "診斷證明" in ans.answer
    prompt = services.ollama.last_messages
    assert prompt[0]["role"] == "system" and "Use only" in prompt[0]["content"]
    assert "[1] Source: rules.docx" in prompt[-1]["content"]


def test_answer_not_found_skips_llm(client, services, tmp_path):
    _seed(client, tmp_path)
    ans = RagEngine(services).answer("量子力學薛丁格方程式")
    assert not ans.found and ans.answer == NOT_FOUND_MESSAGES["zh"] and ans.sources == []
    assert services.ollama.last_messages is None  # 沒有呼叫 LLM


def test_llm_says_not_found(client, services, tmp_path):
    hr, _ = _seed(client, tmp_path)
    services.ollama.answer_reply = NO_ANSWER
    ans = RagEngine(services).answer("病假證明", kb_ids=[hr])
    assert not ans.found and ans.cited == []
    assert ans.answer == NOT_FOUND_MESSAGES["zh"]  # the marker is never shown


def test_not_found_message_follows_question_language():
    assert not_found_message("What is the sick leave policy?") == NOT_FOUND_MESSAGES["en"]
    assert not_found_message("病假規定？") == NOT_FOUND_MESSAGES["zh"]


def test_marker_is_not_streamed(client, services, tmp_path):
    hr, _ = _seed(client, tmp_path)
    services.ollama.answer_reply = NO_ANSWER
    tokens = [
        e["text"]
        for e in RagEngine(services).stream("病假證明", kb_ids=[hr])
        if e["type"] == "token"
    ]
    assert "".join(tokens) == NOT_FOUND_MESSAGES["zh"]


def test_followup_question_is_condensed(client, services, tmp_path):
    hr, _ = _seed(client, tmp_path)
    services.ollama.chat_reply = "病假超過三天需要附什麼證明？"
    history = [ChatTurn("user", "病假怎麼請？"), ChatTurn("assistant", "需於系統申請 [1]。")]
    ans = RagEngine(services).answer("那要附什麼？", history, kb_ids=[hr])
    assert ans.standalone_query == "病假超過三天需要附什麼證明？"
    assert "病假怎麼請" in services.ollama.chat_prompts[-1]
    roles = [m["role"] for m in services.ollama.last_messages]
    assert roles == ["system", "user", "assistant", "user"]


# ---------- API ----------


def test_chat_api_multi_turn(client, services, tmp_path):
    hr, _ = _seed(client, tmp_path)
    r = client.post("/chat", json={"question": "病假要附什麼證明？", "kb_ids": [hr], "user": "jim"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["found"] and body["cited"] == [1]
    assert body["sources"][0]["filename"] == "rules.docx"
    assert body["sources"][0]["label"].startswith("rules.docx")
    conv_id = body["conversation_id"]

    services.ollama.chat_reply = "病假超過三天的證明"
    r2 = client.post("/chat", json={"question": "超過三天呢？", "conversation_id": conv_id})
    assert r2.status_code == 200 and r2.json()["standalone_query"] == "病假超過三天的證明"

    detail = client.get(f"/conversations/{conv_id}").json()
    assert detail["kb_ids"] == [hr] and detail["title"] == "病假要附什麼證明？"
    assert [m["role"] for m in detail["messages"]] == ["user", "assistant", "user", "assistant"]
    assert detail["messages"][1]["sources"][0]["n"] == 1

    assert [c["id"] for c in client.get("/conversations?user=jim").json()] == [conv_id]
    assert client.delete(f"/conversations/{conv_id}").status_code == 204
    assert client.get(f"/conversations/{conv_id}").status_code == 404


def test_chat_stream_ndjson(client, services, tmp_path):
    hr, _ = _seed(client, tmp_path)
    with client.stream("POST", "/chat/stream", json={"question": "病假證明", "kb_ids": [hr]}) as r:
        events = [json.loads(line) for line in r.iter_lines() if line]
    types = [e["type"] for e in events]
    assert types[0] == "meta" and types[1] == "query" and types[2] == "sources"
    assert types[-1] == "done" and "token" in types
    text = "".join(e["text"] for e in events if e["type"] == "token")
    assert text == events[-1]["answer"] and events[-1]["cited"] == [1]
    conv = client.get(f"/conversations/{events[0]['conversation_id']}").json()
    assert conv["messages"][-1]["id"] == events[-1]["message_id"]


def test_chat_unknown_kb_404(client):
    assert client.post("/chat", json={"question": "x", "kb_ids": ["nope"]}).status_code == 404


def test_search_endpoint_returns_sources(client, tmp_path):
    hr, _ = _seed(client, tmp_path)
    hits = client.post("/search", json={"query": "病假診斷證明", "kb_ids": [hr]}).json()
    assert hits and hits[0]["n"] == 1 and "診斷證明" in hits[0]["text"]


def test_reindex_knowledge_base(client, services, tmp_path):
    hr, _ = _seed(client, tmp_path)
    before = services.vectors.count(kb_id=hr)
    docs = client.post(f"/knowledge-bases/{hr}/reindex").json()
    assert all(d["status"] == "ready" for d in docs)
    assert services.vectors.count(kb_id=hr) == before


def test_answer_continues_after_client_disconnects(client, services, tmp_path):
    """前端切換頁面（斷線）後，回答仍在背景完成並存進對話。"""
    import time

    hr, _ = _seed(client, tmp_path)
    with client.stream("POST", "/chat/stream", json={"question": "病假證明", "kb_ids": [hr]}) as r:
        meta = json.loads(next(r.iter_lines()))  # 只讀第一行就斷線
    conv_id, msg_id = meta["conversation_id"], meta["message_id"]

    for _ in range(50):
        msgs = client.get(f"/conversations/{conv_id}").json()["messages"]
        if msgs[-1]["status"] == "done":
            break
        time.sleep(0.1)
    last = msgs[-1]
    assert last["id"] == msg_id and last["status"] == "done"
    assert last["content"] == services.ollama.answer_reply and last["cited"] == [1]


def test_feedback(client, tmp_path):
    hr, _ = _seed(client, tmp_path)
    body = client.post("/chat", json={"question": "病假證明", "kb_ids": [hr]}).json()
    msg_id, conv_id = body["message_id"], body["conversation_id"]
    assert client.put(f"/messages/{msg_id}/feedback", json={"rating": 0}).status_code == 204
    msgs = client.get(f"/conversations/{conv_id}").json()["messages"]
    assert msgs[-1]["feedback"] == 0
    assert client.put("/messages/nope/feedback", json={"rating": 1}).status_code == 404
    assert client.put(f"/messages/{msg_id}/feedback", json={"rating": 5}).status_code == 422
