"""問答 API：一般回應與串流（NDJSON）、對話紀錄。"""

from __future__ import annotations

import json
import logging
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
    SearchRequest,
    SourceOut,
)

log = logging.getLogger(__name__)
router = APIRouter(tags=["問答"])

Svc = Annotated[Services, Depends(get_services)]
Cfg = Annotated[Settings, Depends(get_settings)]


def _title(question: str) -> str:
    q = " ".join(question.split())
    return q if len(q) <= 30 else q[:30] + "…"


def _prepare(req: ChatRequest, cfg: Settings) -> tuple[str, list[str], list[ChatTurn]]:
    """建立或讀取對話、存入使用者訊息，回傳（對話 id、知識庫範圍、歷史）。"""
    with session_scope(cfg.db_path) as db:
        if req.kb_ids:
            found = set(
                db.scalars(select(KnowledgeBase.id).where(KnowledgeBase.id.in_(req.kb_ids)))
            )
            missing = [k for k in req.kb_ids if k not in found]
            if missing:
                raise HTTPException(
                    status.HTTP_404_NOT_FOUND, f"找不到知識庫：{', '.join(missing)}"
                )

        if req.conversation_id:
            conv = db.get(Conversation, req.conversation_id)
            if conv is None:
                raise HTTPException(status.HTTP_404_NOT_FOUND, "找不到對話")
            if req.kb_ids is not None:
                conv.kb_ids = list(req.kb_ids)
        else:
            conv = Conversation(
                title=_title(req.question), kb_ids=list(req.kb_ids or []), created_by=req.user
            )
            db.add(conv)
            db.flush()

        history = [ChatTurn(m.role, m.content) for m in conv.messages]
        db.add(Message(conversation_id=conv.id, role="user", content=req.question))
        conv.updated_at = conv.updated_at  # 觸發 onupdate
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
            conv.title = conv.title  # 觸發 updated_at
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
    """NDJSON 串流，每行一個事件：
    meta → query → sources → token（多次）→ done；發生錯誤時送 error。
    """
    conv_id, kb_ids, history = _prepare(req, cfg)

    def gen() -> Iterator[str]:
        def line(obj: dict) -> str:
            return json.dumps(obj, ensure_ascii=False) + "\n"

        yield line({"type": "meta", "conversation_id": conv_id})
        try:
            for ev in RagEngine(svc).stream(req.question, history, kb_ids or None):
                if ev["type"] == "done":
                    ans: Answer = ev["answer"]
                    msg_id = _save_answer(cfg, conv_id, ans)
                    yield line(
                        {
                            "type": "done",
                            "message_id": msg_id,
                            "answer": ans.answer,
                            "found": ans.found,
                            "cited": ans.cited,
                        }
                    )
                else:
                    yield line(ev)
        except Exception as exc:  # noqa: BLE001 - 串流中途無法改 HTTP 狀態碼，改送 error 事件
            log.exception("問答失敗")
            yield line({"type": "error", "message": str(exc)})

    return StreamingResponse(gen(), media_type="application/x-ndjson")


@router.post("/search", response_model=list[SourceOut])
def search(body: SearchRequest, svc: Svc) -> list[SourceOut]:
    """只做檢索（混合檢索＋Rerank），不生成回答；除錯與評測用。"""
    try:
        sources = RagEngine(svc).retrieve(body.query, body.kb_ids)
    except OllamaError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc
    return [SourceOut(**s.to_dict()) for s in sources[: body.limit]]


# ---------------- 對話紀錄 ----------------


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
        raise HTTPException(status.HTTP_404_NOT_FOUND, "找不到對話")
    return conv


@router.delete("/conversations/{conv_id}", status_code=204)
def delete_conversation(conv_id: str, db: DB) -> None:
    conv = db.get(Conversation, conv_id)
    if conv is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "找不到對話")
    db.delete(conv)
