"""評測集：資料格式、讀寫，以及從知識庫自動出題。

每一題是一筆 JSON（存成 JSONL）：
- question：問題
- reference：標準答案（RAGAS 的 context recall／precision 會用到）
- evidence：原文中能回答問題的一段話；用來判斷檢索結果是否命中，
  跟切塊方式無關，所以能拿來比較不同的 Chunking 策略
- answerable：false 表示知識庫裡沒有答案，系統應該回答「找不到」
"""

from __future__ import annotations

import json
import logging
import random
import re
import uuid
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, fields
from datetime import UTC, datetime
from pathlib import Path

from ..services import Services
from .matching import evidence_in_text

log = logging.getLogger(__name__)

Progress = Callable[[str], None]

_NAME_RE = re.compile(r"^[\w\-\u4e00-\u9fff]{1,60}$")


@dataclass
class TestItem:
    __test__ = False  # 名稱以 Test 開頭，避免被 pytest 當成測試類別

    question: str
    reference: str = ""
    evidence: str = ""
    answerable: bool = True
    document_id: str = ""
    filename: str = ""
    page: int | None = None
    kb_id: str = ""
    source: str = "manual"  # generated | negative | feedback | manual
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])

    @classmethod
    def from_dict(cls, d: dict) -> TestItem:
        names = {f.name for f in fields(cls)}
        clean = {k: v for k, v in d.items() if k in names and v is not None}
        if "page" in clean:
            try:
                clean["page"] = int(clean["page"]) if clean["page"] != "" else None
            except (TypeError, ValueError):
                clean["page"] = None
        if "answerable" in clean and isinstance(clean["answerable"], str):
            clean["answerable"] = clean["answerable"].lower() not in ("false", "0", "no", "否")
        for k in ("question", "reference", "evidence", "filename", "kb_id", "document_id"):
            if k in clean:
                clean[k] = str(clean[k]).strip()
        return cls(**clean)

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------- 讀寫 ----------------


def valid_name(name: str) -> bool:
    return bool(_NAME_RE.match(name))


def testset_path(eval_dir: Path, name: str) -> Path:
    if not valid_name(name):
        raise ValueError("評測集名稱只能包含中英文、數字、底線與連字號")
    return eval_dir / "testsets" / f"{name}.jsonl"


def save_testset(eval_dir: Path, name: str, items: Sequence[TestItem]) -> Path:
    path = testset_path(eval_dir, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for it in items:
            if it.question.strip():
                f.write(json.dumps(it.to_dict(), ensure_ascii=False) + "\n")
    tmp.replace(path)
    return path


def load_testset(eval_dir: Path, name: str) -> list[TestItem]:
    path = testset_path(eval_dir, name)
    if not path.exists():
        raise FileNotFoundError(f"找不到評測集「{name}」")
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            items.append(TestItem.from_dict(json.loads(line)))
    return items


def list_testsets(eval_dir: Path) -> list[dict]:
    folder = eval_dir / "testsets"
    if not folder.exists():
        return []
    out = []
    for p in sorted(folder.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True):
        items = load_testset(eval_dir, p.stem)
        out.append(
            {
                "name": p.stem,
                "items": len(items),
                "answerable": sum(1 for i in items if i.answerable),
                "with_evidence": sum(1 for i in items if i.evidence),
                "updated_at": datetime.fromtimestamp(p.stat().st_mtime, UTC).isoformat(),
            }
        )
    return out


# ---------------- 自動出題 ----------------

QUESTION_PROMPT = """你是企業知識庫的評測出題員。請根據下方「文件片段」出一道題目，用來測試問答系統能不能找到並正確回答。

要求：
1. 問題要像同仁實際會問的問題，必須能只靠這段內容回答，而且答案要具體（例如規定、數字、流程、名稱、條件）。
2. 問題要能獨立看懂：不要出現「本段」、「上文」、「這份文件」、「根據以上」之類的字眼；需要的話直接點出主題。
3. answer：用一到三句話寫出標準答案。
4. evidence：從片段中「逐字複製」最能支持答案的一句或一段話（20～150 字），不可改寫。
5. 如果片段只有目錄、頁首頁尾、參考文獻或沒有實質內容，question 填空字串。
6. 使用繁體中文。

文件：{filename}
文件片段：
\"\"\"
{text}
\"\"\"

請只輸出 JSON：{{"question": "...", "answer": "...", "evidence": "..."}}"""

QUESTION_SCHEMA = {
    "type": "object",
    "properties": {
        "question": {"type": "string"},
        "answer": {"type": "string"},
        "evidence": {"type": "string"},
    },
    "required": ["question", "answer", "evidence"],
}

NEGATIVE_PROMPT = """以下是某家公司知識庫裡的文件名稱：
{filenames}

請出 {n} 個「這些文件一定回答不了」的問題，用來測試問答系統在知識庫沒有答案時，會不會老實說找不到。
- 問題要像同仁可能會問的問題（例如其他部門的規定、外部時事、沒有提到的數字），但主題要跟上面這些文件無關
- 使用繁體中文

請只輸出 JSON：{{"questions": ["...", "..."]}}"""

NEGATIVE_SCHEMA = {
    "type": "object",
    "properties": {"questions": {"type": "array", "items": {"type": "string"}}},
    "required": ["questions"],
}

_BAD_QUESTION = re.compile(r"本段|上文|以上|這份文件|此文件|本文件|該段|片段")


def _sample_chunks(services: Services, kb_ids: Sequence[str], n: int, seed: int) -> list[dict]:
    """從知識庫均勻抽 chunk：每份文件輪流抽，避免題目都集中在大文件。"""
    from qdrant_client import models

    vs = services.vectors
    vs.ensure_collection()
    flt = models.Filter(
        must=[models.FieldCondition(key="kb_id", match=models.MatchAny(any=list(kb_ids)))]
    )
    by_doc: dict[str, list[dict]] = {}
    offset = None
    while True:
        points, offset = vs.client.scroll(
            vs.collection, scroll_filter=flt, limit=256, offset=offset, with_payload=True
        )
        for p in points:
            pl = p.payload or {}
            text = pl.get("text", "")
            # 太短或幾乎沒有中英文字（純表格符號、頁碼）的片段不適合出題
            if len(text) < 60 or len(re.findall(r"[\w\u4e00-\u9fff]", text)) < 30:
                continue
            by_doc.setdefault(pl.get("document_id", ""), []).append(pl)
        if offset is None:
            break
    rng = random.Random(seed)
    for chunks in by_doc.values():
        rng.shuffle(chunks)
    picked: list[dict] = []
    docs = list(by_doc.values())
    rng.shuffle(docs)
    while len(picked) < n and any(docs):
        for chunks in docs:
            if chunks and len(picked) < n:
                picked.append(chunks.pop())
    return picked


def generate_items(
    services: Services,
    kb_ids: Sequence[str],
    n: int = 20,
    n_negative: int = 3,
    seed: int = 42,
    on_progress: Progress | None = None,
) -> list[TestItem]:
    """用 LLM 從知識庫的 chunk 出題；每題附原文 evidence，並驗證 evidence 真的出自原文。"""
    progress = on_progress or (lambda _m: None)
    # 多抽一些，出題失敗（目錄頁、evidence 對不上）時用備用的補
    pool = _sample_chunks(services, kb_ids, int(n * 1.6) + 2, seed)
    if not pool:
        raise ValueError("知識庫裡沒有可出題的內容，請先上傳並處理完文件")

    items: list[TestItem] = []
    seen: set[str] = set()
    for i, chunk in enumerate(pool):
        if len(items) >= n:
            break
        progress(f"出題中（{len(items)}/{n}，已讀 {i + 1} 段）")
        text = chunk.get("text", "")[:2400]
        prompt = QUESTION_PROMPT.format(filename=chunk.get("filename", ""), text=text)
        try:
            out = services.ollama.chat_json([{"role": "user", "content": prompt}], QUESTION_SCHEMA)
        except Exception as exc:  # noqa: BLE001 - 單題失敗就換下一段
            log.warning("出題失敗：%s", exc)
            continue
        q = str(out.get("question", "")).strip()
        ans = str(out.get("answer", "")).strip()
        ev = str(out.get("evidence", "")).strip()
        if not q or not ans or len(q) < 6 or _BAD_QUESTION.search(q) or q in seen:
            continue
        if not ev or not evidence_in_text(ev, text):
            log.info("evidence 對不上原文，略過：%s", q)
            continue
        seen.add(q)
        items.append(
            TestItem(
                question=q,
                reference=ans,
                evidence=ev,
                document_id=chunk.get("document_id", ""),
                filename=chunk.get("filename", ""),
                page=chunk.get("page_start"),
                kb_id=chunk.get("kb_id", ""),
                source="generated",
            )
        )

    if n_negative > 0:
        progress("產生知識庫中沒有答案的題目")
        names = sorted({c.get("filename", "") for c in pool if c.get("filename")})
        prompt = NEGATIVE_PROMPT.format(filenames="\n".join(f"- {x}" for x in names), n=n_negative)
        try:
            out = services.ollama.chat_json([{"role": "user", "content": prompt}], NEGATIVE_SCHEMA)
            for q in [str(x).strip() for x in out.get("questions", [])][:n_negative]:
                if q and q not in seen:
                    seen.add(q)
                    items.append(TestItem(question=q, answerable=False, source="negative"))
        except Exception as exc:  # noqa: BLE001
            log.warning("產生無解題目失敗：%s", exc)
    return items
