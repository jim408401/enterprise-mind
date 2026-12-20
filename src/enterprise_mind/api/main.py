"""FastAPI：知識庫、文件上傳／狀態／刪除／重新索引。"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile, status
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .. import __version__
from ..config import Settings, get_settings
from ..db import Document, DocumentStatus, KnowledgeBase, session_scope
from ..ingest import remove_parsed
from ..ollama import OllamaError
from ..services import Services, get_services
from ..storage import FileTooLarge, place_file, remove_file, save_stream
from ..tasks import enqueue_ingest
from .chat import router as chat_router
from .evaluation import router as eval_router
from .schemas import (
    ChunkOut,
    DocumentOut,
    KnowledgeBaseCreate,
    KnowledgeBaseOut,
    UploadResult,
)

log = logging.getLogger(__name__)

app = FastAPI(title="enterprise-mind", version=__version__)

_BUSY = (
    DocumentStatus.PARSING,
    DocumentStatus.OCR,
    DocumentStatus.DESCRIBING,
    DocumentStatus.EMBEDDING,
)


def get_db(settings: Annotated[Settings, Depends(get_settings)]) -> Iterator[Session]:
    with session_scope(settings.db_path) as s:
        yield s


DB = Annotated[Session, Depends(get_db)]
Svc = Annotated[Services, Depends(get_services)]
Cfg = Annotated[Settings, Depends(get_settings)]


def _kb_or_404(db: Session, kb_id: str) -> KnowledgeBase:
    kb = db.get(KnowledgeBase, kb_id)
    if kb is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "找不到知識庫")
    return kb


def _doc_or_404(db: Session, doc_id: str) -> Document:
    doc = db.get(Document, doc_id)
    if doc is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "找不到文件")
    return doc


def _remove_file_if_unused(db: Session, path: str, exclude_id: str | None = None) -> None:
    q = select(func.count()).select_from(Document).where(Document.stored_path == path)
    if exclude_id:
        q = q.where(Document.id != exclude_id)
    if db.scalar(q) == 0:
        remove_file(path)


# ---------------- 系統 ----------------


@app.get("/health")
def health(svc: Svc) -> dict:
    result: dict = {"status": "ok", "version": __version__}
    try:
        models = svc.ollama.ping()
        result["ollama"] = {
            "ok": True,
            "vlm_model": any(m.startswith(svc.settings.vlm_model) for m in models),
            "embed_model": any(m.startswith(svc.settings.embed_model) for m in models),
        }
    except OllamaError as exc:
        result["ollama"] = {"ok": False, "error": str(exc)}
        result["status"] = "degraded"
    try:
        svc.vectors.ensure_collection()
        result["qdrant"] = {"ok": True}
    except Exception as exc:  # noqa: BLE001
        result["qdrant"] = {"ok": False, "error": str(exc)}
        result["status"] = "degraded"
    return result


# ---------------- 知識庫 ----------------


def _kb_out(db: Session, kb: KnowledgeBase) -> KnowledgeBaseOut:
    count = db.scalar(select(func.count()).select_from(Document).where(Document.kb_id == kb.id))
    return KnowledgeBaseOut.model_validate(kb).model_copy(update={"document_count": count or 0})


@app.post("/knowledge-bases", response_model=KnowledgeBaseOut, status_code=201)
def create_kb(body: KnowledgeBaseCreate, db: DB) -> KnowledgeBaseOut:
    kb = KnowledgeBase(
        name=body.name.strip(), description=body.description, created_by=body.created_by
    )
    db.add(kb)
    try:
        db.flush()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(status.HTTP_409_CONFLICT, f"知識庫名稱「{body.name}」已存在") from exc
    return _kb_out(db, kb)


@app.get("/knowledge-bases", response_model=list[KnowledgeBaseOut])
def list_kbs(db: DB) -> list[KnowledgeBaseOut]:
    kbs = db.scalars(select(KnowledgeBase).order_by(KnowledgeBase.created_at)).all()
    return [_kb_out(db, kb) for kb in kbs]


@app.get("/knowledge-bases/{kb_id}", response_model=KnowledgeBaseOut)
def get_kb(kb_id: str, db: DB) -> KnowledgeBaseOut:
    return _kb_out(db, _kb_or_404(db, kb_id))


@app.delete("/knowledge-bases/{kb_id}", status_code=204)
def delete_kb(kb_id: str, db: DB, svc: Svc) -> None:
    kb = _kb_or_404(db, kb_id)
    paths = [d.stored_path for d in kb.documents]
    doc_ids = [d.id for d in kb.documents]
    svc.vectors.delete_kb(kb_id)
    db.delete(kb)
    db.flush()
    for p in paths:
        remove_file(p)
    for d in doc_ids:
        remove_parsed(svc.settings, d)


# ---------------- 文件 ----------------


@app.post("/knowledge-bases/{kb_id}/documents", response_model=list[UploadResult])
def upload_documents(
    kb_id: str,
    db: DB,
    cfg: Cfg,
    files: Annotated[list[UploadFile], File(description="可多檔")],
    uploaded_by: Annotated[str, Form()] = "anonymous",
) -> list[UploadResult]:
    _kb_or_404(db, kb_id)
    results: list[UploadResult] = []
    to_enqueue: list[str] = []

    for f in files:
        filename = Path(f.filename or "unnamed").name
        suffix = Path(filename).suffix.lower()
        if suffix not in cfg.allowed_extensions:
            results.append(
                UploadResult(
                    filename=filename,
                    action="rejected",
                    message=f"不支援的格式 {suffix or '(無副檔名)'}，支援：{', '.join(cfg.allowed_extensions)}",
                )
            )
            continue
        try:
            tmp, digest, size = save_stream(
                f.file, cfg.upload_dir / ".tmp", cfg.max_upload_mb * 1024 * 1024
            )
        except FileTooLarge as exc:
            results.append(UploadResult(filename=filename, action="rejected", message=str(exc)))
            continue
        if size == 0:
            tmp.unlink(missing_ok=True)
            results.append(UploadResult(filename=filename, action="rejected", message="空白檔案"))
            continue

        # 1) 同知識庫已有相同內容 → 略過（若上次失敗則重新排入佇列）
        same = db.scalar(
            select(Document).where(Document.kb_id == kb_id, Document.content_hash == digest)
        )
        if same is not None:
            tmp.unlink(missing_ok=True)
            if same.status == DocumentStatus.FAILED:
                same.status, same.error = DocumentStatus.QUEUED, None
                to_enqueue.append(same.id)
                results.append(
                    UploadResult(
                        filename=filename,
                        action="requeued",
                        message="上次處理失敗，已重新排入佇列",
                        document=DocumentOut.model_validate(same),
                    )
                )
            else:
                results.append(
                    UploadResult(
                        filename=filename,
                        action="duplicate",
                        message=f"內容與「{same.filename}」相同，已略過",
                        document=DocumentOut.model_validate(same),
                    )
                )
            continue

        dest = place_file(tmp, cfg.upload_dir, kb_id, digest, suffix)

        # 2) 同檔名、不同內容 → 視為新版本，更新原紀錄並重新索引
        old = db.scalar(
            select(Document).where(Document.kb_id == kb_id, Document.filename == filename)
        )
        if old is not None:
            old_path = old.stored_path
            old.content_hash, old.size_bytes, old.stored_path = digest, size, str(dest)
            old.status, old.error = DocumentStatus.QUEUED, None
            old.num_chunks = old.num_pages = old.ocr_pages = None
            old.uploaded_by = uploaded_by
            db.flush()
            _remove_file_if_unused(db, old_path)
            to_enqueue.append(old.id)
            results.append(
                UploadResult(
                    filename=filename,
                    action="updated",
                    message="同名檔案已更新為新版本",
                    document=DocumentOut.model_validate(old),
                )
            )
            continue

        # 3) 新文件
        doc = Document(
            kb_id=kb_id,
            filename=filename,
            content_hash=digest,
            size_bytes=size,
            stored_path=str(dest),
            uploaded_by=uploaded_by,
        )
        db.add(doc)
        db.flush()
        to_enqueue.append(doc.id)
        results.append(
            UploadResult(
                filename=filename, action="created", document=DocumentOut.model_validate(doc)
            )
        )

    # 先提交，背景任務才讀得到資料
    db.commit()
    for doc_id in to_enqueue:
        enqueue_ingest(doc_id)
    # 立即模式（測試）下任務已跑完，回傳最新狀態
    for r in results:
        if r.document is not None:
            db.expire_all()
            fresh = db.get(Document, r.document.id)
            if fresh is not None:
                r.document = DocumentOut.model_validate(fresh)
    return results


@app.get("/knowledge-bases/{kb_id}/documents", response_model=list[DocumentOut])
def list_documents(
    kb_id: str,
    db: DB,
    status_filter: Annotated[DocumentStatus | None, Query(alias="status")] = None,
) -> list[Document]:
    _kb_or_404(db, kb_id)
    q = select(Document).where(Document.kb_id == kb_id).order_by(Document.created_at.desc())
    if status_filter is not None:
        q = q.where(Document.status == status_filter)
    return list(db.scalars(q).all())


@app.get("/documents/{doc_id}", response_model=DocumentOut)
def get_document(doc_id: str, db: DB) -> Document:
    return _doc_or_404(db, doc_id)


@app.get("/documents/{doc_id}/chunks", response_model=list[ChunkOut])
def get_document_chunks(doc_id: str, db: DB, svc: Svc) -> list[dict]:
    _doc_or_404(db, doc_id)
    return svc.vectors.get_chunks(doc_id)


@app.delete("/documents/{doc_id}", status_code=204)
def delete_document(doc_id: str, db: DB, svc: Svc) -> None:
    doc = _doc_or_404(db, doc_id)
    path = doc.stored_path
    svc.vectors.delete_document(doc_id)
    db.delete(doc)
    db.flush()
    _remove_file_if_unused(db, path)
    remove_parsed(svc.settings, doc_id)


@app.post("/documents/{doc_id}/reindex", response_model=DocumentOut, status_code=202)
def reindex_document(doc_id: str, db: DB) -> Document:
    doc = _doc_or_404(db, doc_id)
    if doc.status in _BUSY:
        raise HTTPException(status.HTTP_409_CONFLICT, "文件處理中，請稍後再試")
    doc.status, doc.error = DocumentStatus.QUEUED, None
    db.commit()
    enqueue_ingest(doc_id)
    db.expire_all()
    return _doc_or_404(db, doc_id)


@app.post("/knowledge-bases/{kb_id}/reindex", response_model=list[DocumentOut], status_code=202)
def reindex_knowledge_base(kb_id: str, db: DB) -> list[Document]:
    """整個知識庫重新索引（例如調整切塊參數、或升級後補齊 BM25 索引）。"""
    _kb_or_404(db, kb_id)
    docs = [
        d
        for d in db.scalars(select(Document).where(Document.kb_id == kb_id))
        if d.status not in _BUSY
    ]
    for d in docs:
        d.status, d.error = DocumentStatus.QUEUED, None
    db.commit()
    for d in docs:
        enqueue_ingest(d.id)
    db.expire_all()
    return list(db.scalars(select(Document).where(Document.kb_id == kb_id)).all())


app.include_router(chat_router)
app.include_router(eval_router)
