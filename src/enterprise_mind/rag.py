"""Question answering: condense follow-ups -> hybrid search (dense + BM25, RRF) -> rerank ->
answer with citations. Answers are written in the language of the question."""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, field

from .services import Services
from .sparse import query_sparse

log = logging.getLogger(__name__)

# The model writes this exact marker when the sources cannot answer the question;
# it is replaced with a message in the user's language and never shown as-is.
NO_ANSWER = "[NO_ANSWER]"

NOT_FOUND_MESSAGES = {
    "zh": "抱歉，我在知識庫中找不到能回答這個問題的資料。",
    "ja": "申し訳ありませんが、ナレッジベースにこの質問に答える情報が見つかりませんでした。",
    "ko": "죄송합니다. 지식 베이스에서 이 질문에 답할 수 있는 정보를 찾지 못했습니다.",
    "en": "Sorry, I couldn't find anything in the knowledge base that answers this question.",
}
NOT_FOUND = NOT_FOUND_MESSAGES["en"]

SYSTEM_PROMPT = f"""You are an assistant for a company's internal knowledge base. Answer questions using the company's documents.

Rules:
1. Use only the "Sources" provided. Never add facts from your own knowledge, guess or make things up.
2. End every statement that uses a source with its number, e.g. "Leave must be requested three days ahead [1]." Use [1][3] for several sources.
3. If the sources cannot answer the question, reply with exactly {NO_ANSWER} and nothing else.
4. If the sources answer only part of the question, answer that part and say what the knowledge base does not cover.
5. Always reply in the same language as the user's question, even when the sources are in another language. Use the same script (for example Traditional or Simplified Chinese) as the question.
6. Be concise and well organised; use lists or Markdown tables when helpful.
7. Do not list the sources at the end; the system shows them separately."""

CONDENSE_PROMPT = """Below is a conversation between a user and a knowledge base assistant, followed by the user's latest question.
Rewrite the latest question as a standalone question that can be understood without the conversation, for searching documents.
- Replace pronouns and references (it, this, that one) with what they refer to, and include earlier topics and conditions
- If the latest question is already standalone, output it unchanged
- Keep the language of the latest question
- Do not answer it. Output only the rewritten question, with no explanation

Conversation:
{history}

Latest question: {question}

Standalone question:"""


def detect_language(text: str) -> str:
    if re.search(r"[\u3040-\u30ff]", text):
        return "ja"
    if re.search(r"[\uac00-\ud7af]", text):
        return "ko"
    if re.search(r"[\u4e00-\u9fff]", text):
        return "zh"
    return "en"


def not_found_message(question: str) -> str:
    return NOT_FOUND_MESSAGES[detect_language(question)]


@dataclass
class Source:
    n: int  # citation number [n] in the answer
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
            parts.append(f"sheet {self.sheet}")
        elif self.page_start:
            if self.page_end and self.page_end != self.page_start:
                parts.append(f"p. {self.page_start}–{self.page_end}")
            else:
                parts.append(f"p. {self.page_start}")
        if self.section and not self.sheet:
            parts.append(self.section)
        return ", ".join(parts)

    @property
    def label(self) -> str:
        loc = self.location
        return f"{self.filename} ({loc})" if loc else self.filename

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
    text = answer.strip()
    return (
        NO_ANSWER in text
        or "NO_ANSWER" in text
        or any(text.startswith(m[:12]) for m in NOT_FOUND_MESSAGES.values())
    )


class RagEngine:
    def __init__(self, services: Services):
        self.services = services
        self.settings = services.settings

    # ---------- Retrieval ----------

    def condense_question(self, question: str, history: Sequence[ChatTurn]) -> str:
        """Rewrite a follow-up as a standalone question before searching."""
        if not history:
            return question
        lines = []
        for t in history[-self.settings.history_turns :]:
            who = "User" if t.role == "user" else "Assistant"
            content = t.content if len(t.content) <= 400 else t.content[:400] + "…"
            lines.append(f"{who}: {content}")
        prompt = CONDENSE_PROMPT.format(history="\n".join(lines), question=question)
        try:
            rewritten = self.services.ollama.chat([{"role": "user", "content": prompt}]).strip()
        except Exception as exc:  # noqa: BLE001 - fall back to the original question
            log.warning("Could not rewrite the question: %s", exc)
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

    # ---------- Generation ----------

    def build_messages(
        self, question: str, history: Sequence[ChatTurn], sources: Sequence[Source]
    ) -> list[dict]:
        context = "\n\n".join(f"[{src.n}] Source: {src.label}\n{src.text}" for src in sources)
        messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
        for t in history[-self.settings.history_turns :]:
            messages.append({"role": t.role, "content": t.content})
        messages.append(
            {"role": "user", "content": f"Sources:\n\n{context}\n\n---\n\nQuestion: {question}"}
        )
        return messages

    def answer(
        self, question: str, history: Sequence[ChatTurn] = (), kb_ids: Sequence[str] | None = None
    ) -> Answer:
        events = list(self.stream(question, history, kb_ids))
        return events[-1]["answer"]

    def stream(
        self, question: str, history: Sequence[ChatTurn] = (), kb_ids: Sequence[str] | None = None
    ) -> Iterator[dict]:
        """Events: query -> sources -> token... -> done (with the full Answer)."""
        query = self.condense_question(question, history)
        yield {"type": "query", "standalone_query": query}

        sources = self.retrieve(query, kb_ids)
        yield {"type": "sources", "sources": [s.to_dict() for s in sources]}

        missing = not_found_message(question)
        if not sources:
            yield {"type": "token", "text": missing}
            yield {
                "type": "done",
                "answer": Answer(missing, [], [], found=False, standalone_query=query),
            }
            return

        messages = self.build_messages(question, history, sources)
        parts: list[str] = []
        held = ""  # text held back while it may still turn out to be the NO_ANSWER marker
        for piece in self.services.ollama.chat_stream(messages):
            parts.append(piece)
            held += piece
            if NO_ANSWER.startswith(held.lstrip()):
                continue
            yield {"type": "token", "text": held}
            held = ""

        text = "".join(parts).strip()
        if not text or is_not_found(text):
            if held or not parts:
                yield {"type": "token", "text": missing}
            yield {
                "type": "done",
                "answer": Answer(missing, sources, [], found=False, standalone_query=query),
            }
            return
        if held:
            yield {"type": "token", "text": held}
        cited = extract_citations(text, len(sources))
        yield {
            "type": "done",
            "answer": Answer(text, sources, cited, found=True, standalone_query=query),
        }
