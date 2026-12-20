"""Chat API: plain and streaming (NDJSON) answers, conversation history."""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
from collections.abc import Iterator
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import Settings, get_settings
from ..db import Conversation, KnowledgeBase, Message, session_scope
from ..ollama import OllamaError
from ..rag import Answer, ChatTurn, RagEngine
from ..services import Services, get_services
from .schemas import (
    ChatRequest,
    ChatResponse,
    ConversationDetail,
    ConversationOut,
    FeedbackIn,
    SearchRequest,
    SourceOut,
)

log = logging.getLogger(__name__)
router = APIRouter(tags=["chat"])

Svc = Annotated[Services, Depends(get_services)]
Cfg = Annotated[Settings, Depends(get_settings)]


def _title(question: str) -> str:
    q = " ".join(question.split())
    return q if len(q) <= 30 else q[:30] + "…"


def _prepare(req: ChatRequest, cfg: Settings) -> tuple[str, list[str], list[ChatTurn]]:
    """Create or load a conversation and store the user message.

    Returns (conversation id, knowledge-base scope, history)."""
    with session_scope(cfg.db_path) as db:
        if req.kb_ids:
            found = set(
                db.scalars(select(KnowledgeBase.id).where(KnowledgeBase.id.in_(req.kb_ids)))
            )
            missing = [k for k in req.kb_ids if k not in found]
            if missing:
                raise HTTPException(
                    status.HTTP_404_NOT_FOUND, f"Knowledge base not found: {', '.join(missing)}"
                )

        if req.conversation_id:
            conv = db.get(Conversation, req.conversation_id)
            if conv is None:
                raise HTTPException(status.HTTP_404_NOT_FOUND, "Conversation not found")
            if req.kb_ids is not None:
                conv.kb_ids = list(req.kb_ids)
        else:
            conv = Conversation(
                title=_title(req.question), kb_ids=list(req.kb_ids or []), created_by=req.user
            )
            db.add(conv)
            db.flush()

        # Answers still generating or failed are left out of the history
        history = [
            ChatTurn(m.role, m.content)
            for m in conv.messages
            if m.role == "user" or (m.status or "done") == "done"
        ]
        db.add(Message(conversation_id=conv.id, role="user", content=req.question))
        conv.updated_at = conv.updated_at  # trigger onupdate
        return conv.id, list(conv.kb_ids or []), history


def _save_answer(cfg: Settings, conversation_id: str, ans: Answer) -> str:
    with session_scope(cfg.db_path) as db:
        msg = Message(
            conversation_id=conversation_id,
            role="assistant",
            content=ans.answer,
            sources=[s.to_dict() for s in ans.sources],
            cited=ans.cited,
            found=ans.found,
            standalone_query=ans.standalone_query,
        )
        db.add(msg)
        conv = db.get(Conversation, conversation_id)
        if conv is not None:
            conv.title = conv.title  # trigger updated_at
        db.flush()
        return msg.id


@router.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, svc: Svc, cfg: Cfg) -> ChatResponse:
    conv_id, kb_ids, history = _prepare(req, cfg)
    try:
        ans = RagEngine(svc).answer(req.question, history, kb_ids or None)
    except OllamaError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc
    msg_id = _save_answer(cfg, conv_id, ans)
    return ChatResponse(
        conversation_id=conv_id,
        message_id=msg_id,
        answer=ans.answer,
        found=ans.found,
        cited=ans.cited,
        sources=[SourceOut(**s.to_dict()) for s in ans.sources],
        standalone_query=ans.standalone_query,
    )


@router.post("/chat/stream")
def chat_stream(req: ChatRequest, svc: Svc, cfg: Cfg) -> StreamingResponse:
    """NDJSON stream, one event per line:
    meta → query → sources → token (repeated) → done; error on failure.

    The answer is generated in a background thread and written to the database as it
    grows. A client disconnect (e.g. switching pages) does not stop it; GET
    /conversations/{id} shows the progress and the final result.
    """
    conv_id, kb_ids, history = _prepare(req, cfg)
    msg_id = _create_placeholder(cfg, conv_id)
    events: queue.Queue = queue.Queue()
    threading.Thread(
        target=_generate,
        args=(svc, cfg, msg_id, req.question, history, kb_ids, events),
        name=f"answer-{msg_id}",
        daemon=True,
    ).start()

    def gen() -> Iterator[str]:
        yield _line({"type": "meta", "conversation_id": conv_id, "message_id": msg_id})
        while True:
            ev = events.get()
            if ev is None:
                return
            yield _line(ev)

    return StreamingResponse(gen(), media_type="application/x-ndjson")


def _line(obj: dict) -> str:
    return json.dumps(obj, ensure_ascii=False) + "\n"


def _create_placeholder(cfg: Settings, conversation_id: str) -> str:
    with session_scope(cfg.db_path) as db:
        msg = Message(
            conversation_id=conversation_id, role="assistant", content="", status="generating"
        )
        db.add(msg)
        db.flush()
        return msg.id


def _update_message(cfg: Settings, msg_id: str, **fields) -> None:
    with session_scope(cfg.db_path) as db:
        msg = db.get(Message, msg_id)
        if msg is None:  # conversation was deleted
            return
        for k, v in fields.items():
            setattr(msg, k, v)
        conv = db.get(Conversation, msg.conversation_id)
        if conv is not None:
            conv.title = conv.title  # trigger updated_at


_FLUSH_EVERY = 0.5  # seconds between database writes while generating


def _generate(
    svc: Services,
    cfg: Settings,
    msg_id: str,
    question: str,
    history: list[ChatTurn],
    kb_ids: list[str],
    events: queue.Queue,
) -> None:
    """Background thread: generate the answer, forward events to the stream (if the client
    is still connected) and keep the database up to date."""
    parts: list[str] = []
    last_flush = time.monotonic()
    try:
        for ev in RagEngine(svc).stream(question, history, kb_ids or None):
            t = ev["type"]
            if t == "query":
                _update_message(cfg, msg_id, standalone_query=ev["standalone_query"])
            elif t == "sources":
                _update_message(cfg, msg_id, sources=ev["sources"])
            elif t == "token":
                parts.append(ev["text"])
                if time.monotonic() - last_flush >= _FLUSH_EVERY:
                    _update_message(cfg, msg_id, content="".join(parts))
                    last_flush = time.monotonic()
            elif t == "done":
                ans: Answer = ev["answer"]
                _update_message(
                    cfg,
                    msg_id,
                    content=ans.answer,
                    sources=[s.to_dict() for s in ans.sources],
                    cited=ans.cited,
                    found=ans.found,
                    standalone_query=ans.standalone_query,
                    status="done",
                )
                ev = {
                    "type": "done",
                    "message_id": msg_id,
                    "answer": ans.answer,
                    "found": ans.found,
                    "cited": ans.cited,
                }
            events.put(ev)
    except Exception as exc:  # noqa: BLE001 - background thread: surface the error in the message
        log.exception("Answer generation failed")
        _update_message(
            cfg,
            msg_id,
            content="".join(parts) or f"⚠️ Error while generating the answer: {exc}",
            status="error",
        )
        events.put({"type": "error", "message": str(exc)})
    finally:
        events.put(None)


@router.post("/search", response_model=list[SourceOut])
def search(body: SearchRequest, svc: Svc) -> list[SourceOut]:
    """Retrieval only (hybrid search + rerank), no generation; for debugging and evaluation."""
    try:
        sources = RagEngine(svc).retrieve(body.query, body.kb_ids)
    except OllamaError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc
    return [SourceOut(**s.to_dict()) for s in sources[: body.limit]]


# ---------------- Conversations ----------------


def _db(cfg: Cfg) -> Iterator[Session]:
    with session_scope(cfg.db_path) as s:
        yield s


DB = Annotated[Session, Depends(_db)]


@router.get("/conversations", response_model=list[ConversationOut])
def list_conversations(db: DB, user: str | None = None, limit: int = 50) -> list[Conversation]:
    q = select(Conversation).order_by(Conversation.updated_at.desc()).limit(limit)
    if user:
        q = q.where(Conversation.created_by == user)
    return list(db.scalars(q).all())


@router.get("/conversations/{conv_id}", response_model=ConversationDetail)
def get_conversation(conv_id: str, db: DB) -> Conversation:
    conv = db.get(Conversation, conv_id)
    if conv is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Conversation not found")
    return conv


@router.delete("/conversations/{conv_id}", status_code=204)
def delete_conversation(conv_id: str, db: DB) -> None:
    conv = db.get(Conversation, conv_id)
    if conv is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Conversation not found")
    db.delete(conv)


@router.put("/messages/{msg_id}/feedback", status_code=204)
def set_feedback(msg_id: str, body: FeedbackIn, db: DB) -> None:
    """Thumbs up / down on an answer; feeds evaluation and tuning later."""
    msg = db.get(Message, msg_id)
    if msg is None or msg.role != "assistant":
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Answer not found")
    msg.feedback = body.rating
