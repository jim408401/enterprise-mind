from pathlib import Path

import pytest

from enterprise_mind.chunking import STRATEGIES, make_chunks
from enterprise_mind.evaluation.answers import evaluate_answers
from enterprise_mind.evaluation.matching import coverage, is_relevant
from enterprise_mind.evaluation.report import to_markdown
from enterprise_mind.evaluation.testset import TestItem, load_testset, save_testset
from enterprise_mind.parsing.base import Block, BlockKind

SECTIONS = [
    (
        "第一章 請假規定",
        "員工請特休需提前三天於系統申請，經直屬主管核准後生效。"
        "特休未休完的天數可遞延至次年六月底，逾期未休者依日薪折算工資發給。"
        "病假超過三天需附醫院診斷證明，一年內病假合計不得超過三十日。",
    ),
    (
        "第二章 出差旅費",
        "國內出差日支費為每日八百元，住宿費實報實銷但每晚上限兩千五百元。"
        "搭乘高鐵須選擇標準車廂，計程車僅限深夜或攜帶大量器材時使用，並需檢附收據。"
        "出差返回後七個工作天內須完成報帳，逾期需經部門主管專案簽核。",
    ),
    (
        "第三章 資訊安全",
        "公司筆電必須啟用全磁碟加密，密碼長度至少十二碼並每九十天更換。"
        "禁止將客戶資料上傳至未經核准的雲端服務，違者依情節輕重記過處分。"
        "遺失公務設備需於二十四小時內通報資訊部門，以便遠端鎖定與抹除資料。",
    ),
    (
        "第四章 教育訓練",
        "新進同仁須於到職三十日內完成線上資安課程與職業安全衛生訓練。"
        "每位員工每年享有一萬元外部進修補助，課程需與職務相關並於結訓後繳交心得報告。"
        "內部講師授課每小時可領取講師費一千二百元。",
    ),
]


def make_policy_docx(path: Path) -> Path:
    import docx

    d = docx.Document()
    d.add_heading("員工手冊", 0)
    for title, body in SECTIONS:
        d.add_heading(title, 1)
        for sent in body.split("。"):
            if sent:
                d.add_paragraph(sent + "。")
    d.save(str(path))
    return path


def _blocks() -> list[Block]:
    out = []
    for page, (title, body) in enumerate(SECTIONS, start=1):
        out.append(Block(BlockKind.HEADING, title, page, [], 0))
        out.append(Block(BlockKind.TEXT, body, page, [title]))
    return out


# ---------- Chunking 策略 ----------


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_chunk_strategies_cover_text_and_keep_pages(strategy):
    chunks = make_chunks(_blocks(), strategy, chunk_size=60, overlap=10)
    assert len(chunks) > 4
    assert [c.index for c in chunks] == list(range(len(chunks)))
    joined = "".join(c.text for c in chunks)
    for _, body in SECTIONS:
        assert body[:15] in joined
    assert all(c.page_start and c.page_end >= c.page_start for c in chunks)
    if strategy != "structure":  # structure 會把標題併進第一塊，可能略超過
        assert all(len(c.text) <= 60 for c in chunks)


def test_fixed_chunks_overlap_and_unknown_strategy():
    chunks = make_chunks(_blocks(), "fixed", chunk_size=100, overlap=30)
    assert chunks[0].text[-30:].strip()[:10] in chunks[1].text
    with pytest.raises(ValueError):
        make_chunks(_blocks(), "magic")


def test_structure_strategy_never_crosses_sections():
    for c in make_chunks(_blocks(), "structure", chunk_size=120, overlap=20):
        assert c.page_start == c.page_end


# ---------- 命中判斷 ----------


def test_evidence_matching_tolerates_split_and_punctuation():
    ev = "國內出差日支費為每日八百元，住宿費實報實銷"
    assert coverage(ev, "## 第二章\n國內出差日支費為每日八百元 住宿費實報實銷但每晚上限") == 1.0
    assert coverage(ev, "……國內出差日支費為每日八百元，") > 0.6  # 被切成兩半仍算命中
    item = TestItem("q", evidence=ev, document_id="d1")
    assert is_relevant(item, {"text": ev, "document_id": "d1"})
    assert not is_relevant(item, {"text": ev, "document_id": "other"})
    assert not is_relevant(item, {"text": "完全無關的內容", "document_id": "d1"})


def test_testset_roundtrip(settings):
    items = [TestItem("問題一", "答案", "出處"), TestItem("無解題", answerable=False)]
    save_testset(settings.eval_dir, "roundtrip", items)
    loaded = load_testset(settings.eval_dir, "roundtrip")
    assert [i.question for i in loaded] == ["問題一", "無解題"]
    assert loaded[1].answerable is False
    with pytest.raises(ValueError):
        save_testset(settings.eval_dir, "../evil", items)


# ---------- 端到端：出題 → 評測 ----------


def _seed(client, tmp_path):
    kb = client.post("/knowledge-bases", json={"name": "手冊"}).json()["id"]
    p = make_policy_docx(tmp_path / "handbook.docx")
    r = client.post(f"/knowledge-bases/{kb}/documents", files=[("files", (p.name, p.read_bytes()))])
    assert r.json()[0]["document"]["status"] == "ready"
    return kb, r.json()[0]["document"]["id"]


def test_parsed_cache_saved_and_removed(client, services, settings, tmp_path):
    _, doc_id = _seed(client, tmp_path)
    cache = settings.parsed_dir / f"{doc_id}.json"
    assert cache.exists()
    client.delete(f"/documents/{doc_id}")
    assert not cache.exists()


def test_generate_and_evaluate_end_to_end(client, services, settings, tmp_path):
    kb, _ = _seed(client, tmp_path)

    r = client.post(
        "/eval/runs",
        json={"kind": "generate", "testset": "hb", "kb_ids": [kb], "options": {"n": 3}},
    )
    assert r.status_code == 202, r.text
    run = client.get(f"/eval/runs/{r.json()['id']}").json()
    assert run["status"] == "done", run["error"]
    items = client.get("/eval/testsets/hb").json()
    gen = [i for i in items if i["source"] == "generated"]
    assert gen and all(i["evidence"] and i["kb_id"] == kb for i in gen)
    assert any(not i["answerable"] for i in items)

    # 手動加一題再存回去
    items.append({"question": "特休可以遞延到什麼時候？", "reference": "次年六月底"})
    assert client.put("/eval/testsets/hb", json=items).json()["items"] == len(items)

    r = client.post(
        "/eval/runs",
        json={
            "kind": "evaluate",
            "testset": "hb",
            "options": {"chunking": True, "ragas": False},
        },
    )
    run = client.get(f"/eval/runs/{r.json()['id']}").json()
    assert run["status"] == "done", run["error"]
    rep = run["report"]

    modes = {m["mode"]: m for m in rep["retrieval"]["modes"]}
    assert set(modes) == {"dense", "bm25", "hybrid", "hybrid_rerank"}
    assert rep["retrieval"]["n"] == len(gen)  # 只評有原文出處的題目
    assert modes["hybrid_rerank"]["hit@10"] == 1.0  # 題目出自原文，十名內一定找得到

    assert [s["strategy"] for s in rep["chunking"]["strategies"]] == list(STRATEGIES)
    assert all(s["chunks"] > 0 for s in rep["chunking"]["strategies"])
    # 暫存 collection 用完要刪掉
    names = {c.name for c in services.vectors.client.get_collections().collections}
    assert not [n for n in names if "__eval_" in n]

    s = rep["answers"]["summary"]
    assert s["answerable"] == len(items) - 2 and s["unanswerable"] == 2
    assert s["citation_rate"] == 1.0
    assert "ragas" not in s
    assert run["summary"]["hit@5"] is not None
    assert "Hybrid + rerank" in run["markdown"] and "Chunking strategies" in run["markdown"]
    zh = client.get(f"/eval/runs/{run['id']}", params={"lang": "zh-TW"}).json()["markdown"]
    assert "混合檢索＋Rerank" in zh and "Chunking 策略比較" in zh

    assert client.get("/eval/runs").json()[0]["id"] == run["id"]
    assert client.delete(f"/eval/runs/{run['id']}").status_code == 204


def test_evaluate_missing_testset_and_generate_without_kb(client, services):
    assert (
        client.post("/eval/runs", json={"kind": "evaluate", "testset": "nope"}).status_code == 404
    )
    assert client.post("/eval/runs", json={"kind": "generate", "testset": "x"}).status_code == 400


def test_add_rated_answers_to_testset(client, services, tmp_path):
    kb, _ = _seed(client, tmp_path)
    good = client.post("/chat", json={"question": "出差日支費多少？", "kb_ids": [kb]}).json()
    bad = client.post("/chat", json={"question": "筆電密碼要幾碼？", "kb_ids": [kb]}).json()
    client.put(f"/messages/{good['message_id']}/feedback", json={"rating": 1})
    client.put(f"/messages/{bad['message_id']}/feedback", json={"rating": 0})

    r = client.post("/eval/testsets/fb/from-feedback").json()
    assert r["added"] == 2
    items = {i["question"]: i for i in client.get("/eval/testsets/fb").json()}
    assert items["出差日支費多少？"]["reference"]  # 按讚的回答當標準答案
    assert items["筆電密碼要幾碼？"]["reference"] == ""
    assert all(i["kb_id"] == kb for i in items.values())
    # 再加一次不會重複
    assert client.post("/eval/testsets/fb/from-feedback").json()["added"] == 0


class _Result:
    def __init__(self, v):
        self.value = v


class _Metric:
    def __init__(self, v):
        self.v = v
        self.calls = []

    async def ascore(self, **kw):
        self.calls.append(kw)
        return _Result(self.v)


def test_answers_with_ragas_metrics(client, services, tmp_path):
    kb, _ = _seed(client, tmp_path)
    items = [
        TestItem(
            "病假超過三天要附什麼？",
            reference="醫院診斷證明",
            evidence="病假超過三天需附醫院診斷證明",
        ),
        TestItem("出差住宿上限？"),  # 沒有標準答案：context 指標略過
    ]
    metrics = {
        "faithfulness": _Metric(0.9),
        "answer_relevancy": _Metric(0.8),
        "context_precision": _Metric(0.7),
        "context_recall": _Metric(1.0),
    }
    out = evaluate_answers(services, items, [kb], ragas_metrics=metrics)
    s = out["summary"]
    assert s["ragas"]["faithfulness"] == pytest.approx(0.9)
    assert s["ragas"]["context_recall"] == pytest.approx(1.0)
    assert len(metrics["context_recall"].calls) == 1  # 只有附標準答案的題目
    assert len(metrics["faithfulness"].calls) == 2
    assert s["context_hit_rate"] == 1.0
    md = to_markdown({"testset": "t", "items": 2, "config": {}, "answers": out})
    assert "Faithfulness" in md and "0.900" in md
