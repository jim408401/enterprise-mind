"""問答管線：改寫問題 → 混合檢索（dense＋BM25，RRF）→ Rerank → 帶引用的回答。"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, field

from .services import Services
from .sparse import query_sparse

log = logging.getLogger(__name__)

NOT_FOUND = "抱歉，我在知識庫中找不到能回答這個問題的資料。"

SYSTEM_PROMPT = f"""你是企業內部知識庫助理，負責根據公司文件回答同仁的問題。

規則：
1. 只能根據「參考資料」回答，不可以用你自己的知識補充、推測或編造。
2. 每一句引用到參考資料的陳述，都要在句尾標註來源編號，例如「特休需提前三天申請 [1]。」；同時引用多個來源寫成 [1][3]。
3. 如果參考資料無法回答問題，只回覆這一句：「{NOT_FOUND}」
4. 參考資料只能部分回答時，先回答能確定的部分，再說明哪些資訊在知識庫中找不到。
5. 一律使用繁體中文，回答精簡、條理清楚；需要時可用條列或 Markdown 表格整理。
6. 不要在回答中重複列出參考資料清單，系統會另外顯示來源。"""

CONDENSE_PROMPT = """以下是使用者與知識庫助理的對話紀錄，以及使用者的最新問題。
請把最新問題改寫成一個「不需要看對話紀錄也能理解」的完整問題，用於搜尋文件。
- 補上代名詞（它、這個、那邊）實際指的對象，以及先前提到的主題、條件
- 如果最新問題本身已經完整，就原樣輸出
- 不要回答問題，只輸出改寫後的問題，不要加任何說明

對話紀錄：
{history}

最新問題：{question}

改寫後的問題："""


@dataclass
class Source:
    n: int  # 回答中的引用編號 [n]
    document_id: str
    kb_id: str
    filename: str
    text: str
    page_start: int | None = None
    page_end: int | None = None
    section: str = ""
    sheet: str | None = None
    rerank_score: float | None = None
    retrieval_score: float = 0.0

    @property
    def location(self) -> str:
        parts = []
        if self.sheet:
            parts.append(f"工作表「{self.sheet}」")
        elif self.page_start:
            if self.page_end and self.page_end != self.page_start:
                parts.append(f"第 {self.page_start}–{self.page_end} 頁")
            else:
                parts.append(f"第 {self.page_start} 頁")
        if self.section and not self.sheet:
            parts.append(self.section)
        return "，".join(parts)

    @property
    def label(self) -> str:
        loc = self.location
        return f"{self.filename}（{loc}）" if loc else self.filename

    def to_dict(self) -> dict:
        d = asdict(self)
        d["location"] = self.location
        d["label"] = self.label
        return d


@dataclass
class ChatTurn:
    role: str  # user | assistant
    content: str


@dataclass
class Answer:
    answer: str
    sources: list[Source]
    cited: list[int] = field(default_factory=list)
    found: bool = True
    standalone_query: str = ""


def extract_citations(answer: str, n_sources: int) -> list[int]:
    seen: list[int] = []
    for m in re.finditer(r"\[(\d+(?:\s*[,，、]\s*\d+)*)\]", answer):
        for num in re.split(r"\s*[,，、]\s*", m.group(1)):
            n = int(num)
            if 1 <= n <= n_sources and n not in seen:
                seen.append(n)
    return seen


def is_not_found(answer: str) -> bool:
    return NOT_FOUND[:12] in answer or answer.strip().startswith("抱歉，我在知識庫中找不到")


class RagEngine:
    def __init__(self, services: Services):
        self.services = services
        self.settings = services.settings

    # ---------- 檢索 ----------

    def condense_question(self, question: str, history: Sequence[ChatTurn]) -> str:
        """多輪對話：把追問改寫成獨立問題再檢索。沒有歷史就不改寫。"""
        if not history:
            return question
        lines = []
        for t in history[-self.settings.history_turns :]:
            who = "使用者" if t.role == "user" else "助理"
            content = t.content if len(t.content) <= 400 else t.content[:400] + "…"
            lines.append(f"{who}：{content}")
        prompt = CONDENSE_PROMPT.format(history="\n".join(lines), question=question)
        try:
            rewritten = self.services.ollama.chat([{"role": "user", "content": prompt}]).strip()
        except Exception as exc:  # noqa: BLE001 - 改寫失敗就用原問題
            log.warning("問題改寫失敗，使用原問題：%s", exc)
            return question
        rewritten = rewritten.strip().strip("「」\"'").splitlines()[0].strip() if rewritten else ""
        return rewritten or question

    def retrieve(self, query: str, kb_ids: Sequence[str] | None = None) -> list[Source]:
        s = self.settings
        [dense] = self.services.ollama.embed([query])
        hits = self.services.vectors.hybrid_search(
            dense,
            query_sparse(query),
            kb_ids=kb_ids,
            limit=s.retrieval_candidates,
            prefetch_limit=s.retrieval_prefetch,
        )
        candidates = [self._to_source(h) for h in hits]
        if not candidates:
            return []

        scores = self.services.reranker.score(query, [c.text for c in candidates])
        if scores is not None:
            for c, sc in zip(candidates, scores, strict=True):
                c.rerank_score = sc
            candidates.sort(key=lambda c: c.rerank_score or 0.0, reverse=True)
            candidates = [c for c in candidates if (c.rerank_score or 0.0) >= s.relevance_threshold]

        top = candidates[: s.context_top_k]
        for i, c in enumerate(top, start=1):
            c.n = i
        return top

    @staticmethod
    def _to_source(hit) -> Source:
        p = hit.payload or {}
        return Source(
            n=0,
            document_id=p.get("document_id", ""),
            kb_id=p.get("kb_id", ""),
            filename=p.get("filename", ""),
            text=p.get("text", ""),
            page_start=p.get("page_start"),
            page_end=p.get("page_end"),
            section=p.get("section", ""),
            sheet=p.get("sheet"),
            retrieval_score=float(hit.score),
        )

    # ---------- 生成 ----------

    def build_messages(
        self, question: str, history: Sequence[ChatTurn], sources: Sequence[Source]
    ) -> list[dict]:
        context = "\n\n".join(f"[{src.n}] 來源：{src.label}\n{src.text}" for src in sources)
        messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
        for t in history[-self.settings.history_turns :]:
            messages.append({"role": t.role, "content": t.content})
        messages.append(
            {
                "role": "user",
                "content": f"參考資料：\n\n{context}\n\n---\n\n問題：{question}",
            }
        )
        return messages

    def answer(
        self, question: str, history: Sequence[ChatTurn] = (), kb_ids: Sequence[str] | None = None
    ) -> Answer:
        events = list(self.stream(question, history, kb_ids))
        done = events[-1]
        return done["answer"]

    def stream(
        self, question: str, history: Sequence[ChatTurn] = (), kb_ids: Sequence[str] | None = None
    ) -> Iterator[dict]:
        """產出事件：query → sources → token… → done（含完整 Answer）。"""
        query = self.condense_question(question, history)
        yield {"type": "query", "standalone_query": query}

        sources = self.retrieve(query, kb_ids)
        yield {"type": "sources", "sources": [s.to_dict() for s in sources]}

        if not sources:
            yield {"type": "token", "text": NOT_FOUND}
            yield {
                "type": "done",
                "answer": Answer(NOT_FOUND, [], [], found=False, standalone_query=query),
            }
            return

        messages = self.build_messages(question, history, sources)
        parts: list[str] = []
        for piece in self.services.ollama.chat_stream(messages):
            parts.append(piece)
            yield {"type": "token", "text": piece}

        text = "".join(parts).strip()
        found = bool(text) and not is_not_found(text)
        cited = extract_citations(text, len(sources)) if found else []
        yield {
            "type": "done",
            "answer": Answer(
                text or NOT_FOUND, sources, cited, found=found, standalone_query=query
            ),
        }
