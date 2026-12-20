"""FastAPI app: knowledge bases and documents (upload, status, delete, re-index)."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile, status
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .. import __version__
from ..config import Settings, get_settings
from ..db import Document, DocumentStatus, KnowledgeBase, session_scope
from ..ingest import BUSY, remove_parsed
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
from .system import router as system_router

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    embedded = settings.qdrant_local and not settings.huey_immediate
    if embedded:
        from ..worker import start_embedded

        start_embedded()
    yield
    if embedded:
        from ..worker import stop_embedded

        stop_embedded()


app = FastAPI(title="enterprise-mind", version=__version__, lifespan=lifespan)

_BUSY = BUSY


def get_db(settings: Annotated[Settings, Depends(get_settings)]) -> Iterator[Session]:
    with session_scope(settings.db_path) as s:
        yield s


DB = Annotated[Session, Depends(get_db)]
Svc = Annotated[Services, Depends(get_services)]
Cfg = Annotated[Settings, Depends(get_settings)]


def _kb_or_404(db: Session, kb_id: str) -> KnowledgeBase:
    kb = db.get(KnowledgeBase, kb_id)
    if kb is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Knowledge base not found")
    return kb


def _doc_or_404(db: Session, doc_id: str) -> Document:
    doc = db.get(Document, doc_id)
    if doc is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found")
    return doc


def _remove_file_if_unused(db: Session, path: str, exclude_id: str | None = None) -> None:
    q = select(func.count()).select_from(Document).where(Document.stored_path == path)
    if exclude_id:
        q = q.where(Document.id != exclude_id)
    if db.scalar(q) == 0:
        remove_file(path)


# ---------------- Knowledge bases ----------------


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
        raise HTTPException(
            status.HTTP_409_CONFLICT, f"A knowledge base named '{body.name}' already exists"
        ) from exc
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
    svc.vectors.delete_everywhere(kb_id=kb_id)
    db.delete(kb)
    db.flush()
    for p in paths:
        remove_file(p)
    for d in doc_ids:
        remove_parsed(svc.settings, d)


# ---------------- Documents ----------------


@app.post("/knowledge-bases/{kb_id}/documents", response_model=list[UploadResult])
def upload_documents(
    kb_id: str,
    db: DB,
    cfg: Cfg,
    files: Annotated[list[UploadFile], File(description="One or more files")],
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
                    message=f"Unsupported file type {suffix or '(none)'}; allowed: {', '.join(cfg.allowed_extensions)}",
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
            results.append(UploadResult(filename=filename, action="rejected", message="Empty file"))
            continue

        # 1) Same content already in this knowledge base: skip (retry if it failed last time)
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
                        message="Failed last time; queued again",
                        document=DocumentOut.model_validate(same),
                    )
                )
            else:
                results.append(
                    UploadResult(
                        filename=filename,
                        action="duplicate",
                        message=f"Same content as {same.filename}; skipped",
                        document=DocumentOut.model_validate(same),
                    )
                )
            continue

        dest = place_file(tmp, cfg.upload_dir, kb_id, digest, suffix)

        # 2) Same name, new content: a new version, so update the record and re-index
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
                    message="Replaced the earlier version",
                    document=DocumentOut.model_validate(old),
                )
            )
            continue

        # 3) New document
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

    # Commit first so the background job can see the rows
    db.commit()
    for doc_id in to_enqueue:
        enqueue_ingest(doc_id)
    # In immediate mode (tests) jobs already ran: return the fresh status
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
    svc.vectors.delete_everywhere(document_id=doc_id)
    db.delete(doc)
    db.flush()
    _remove_file_if_unused(db, path)
    remove_parsed(svc.settings, doc_id)


@app.post("/documents/{doc_id}/reindex", response_model=DocumentOut, status_code=202)
def reindex_document(doc_id: str, db: DB) -> Document:
    doc = _doc_or_404(db, doc_id)
    if doc.status in _BUSY:
        raise HTTPException(status.HTTP_409_CONFLICT, "The document is being processed")
    doc.status, doc.error = DocumentStatus.QUEUED, None
    db.commit()
    enqueue_ingest(doc_id)
    db.expire_all()
    return _doc_or_404(db, doc_id)


@app.post("/knowledge-bases/{kb_id}/reindex", response_model=list[DocumentOut], status_code=202)
def reindex_knowledge_base(kb_id: str, db: DB) -> list[Document]:
    """Re-index every document of a knowledge base."""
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


app.include_router(system_router)
app.include_router(chat_router)
app.include_router(eval_router)
