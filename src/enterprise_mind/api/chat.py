"""問答 API：一般回應與串流（NDJSON）、對話紀錄。"""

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

        # 產生中或失敗的回答不放進歷史
        history = [
            ChatTurn(m.role, m.content)
            for m in conv.messages
            if m.role == "user" or (m.status or "done") == "done"
        ]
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

    回答在背景執行緒產生，並且邊產生邊寫進資料庫。前端斷線（例如切換頁面）
    不會中斷產生；回到頁面後用 GET /conversations/{id} 就能看到進度與最終結果。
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
        if msg is None:  # 對話已被刪除
            return
        for k, v in fields.items():
            setattr(msg, k, v)
        conv = db.get(Conversation, msg.conversation_id)
        if conv is not None:
            conv.title = conv.title  # 觸發 updated_at


_FLUSH_EVERY = 0.5  # 秒；產生中的內容寫回資料庫的間隔


def _generate(
    svc: Services,
    cfg: Settings,
    msg_id: str,
    question: str,
    history: list[ChatTurn],
    kb_ids: list[str],
    events: queue.Queue,
) -> None:
    """背景執行緒：產生回答、轉送事件給串流（若前端還在），並持續寫入資料庫。"""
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
    except Exception as exc:  # noqa: BLE001 - 背景執行緒，錯誤要寫進訊息讓前端看到
        log.exception("問答失敗")
        _update_message(
            cfg, msg_id, content="".join(parts) or f"⚠️ 產生回答時發生錯誤：{exc}", status="error"
        )
        events.put({"type": "error", "message": str(exc)})
    finally:
        events.put(None)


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


@router.put("/messages/{msg_id}/feedback", status_code=204)
def set_feedback(msg_id: str, body: FeedbackIn, db: DB) -> None:
    """對回答按讚／倒讚，可作為之後評測與調參的資料。"""
    msg = db.get(Message, msg_id)
    if msg is None or msg.role != "assistant":
        raise HTTPException(status.HTTP_404_NOT_FOUND, "找不到回答")
    msg.feedback = body.rating
