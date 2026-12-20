"""Ingestion: parse -> chunk -> embed -> write to Qdrant, updating the document status."""

from __future__ import annotations

import logging
import time
from pathlib import Path

from .chunking import make_chunks
from .config import REPARSE_KEYS, Settings
from .db import Document, DocumentStatus, session_scope
from .parsing import parse_file
from .parsing.base import load_parsed, save_parsed
from .services import Services
from .sparse import document_sparse
from .vectorstore import LEGACY_MODEL, DocMeta

log = logging.getLogger(__name__)

BUSY = (
    DocumentStatus.PARSING,
    DocumentStatus.OCR,
    DocumentStatus.DESCRIBING,
    DocumentStatus.EMBEDDING,
)


def parsed_path(settings: Settings, doc_id: str) -> Path:
    return settings.parsed_dir / f"{doc_id}.json"


def remove_parsed(settings: Settings, doc_id: str) -> None:
    parsed_path(settings, doc_id).unlink(missing_ok=True)


def parse_signature(settings: Settings, content_hash: str) -> dict:
    """Settings that change the parse result; a cached parse is reused only if they match."""
    return {"content_hash": content_hash, **{k: getattr(settings, k) for k in REPARSE_KEYS}}


def index_config(settings: Settings) -> dict:
    return {
        "embed_model": settings.embed_model,
        "chunk_strategy": settings.chunk_strategy,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
    }


def needs_reindex(doc_config: dict | None, settings: Settings) -> bool:
    """True when a ready document was indexed with other settings than the current ones."""
    if doc_config is None:  # indexed by an older version: bge-m3 with structure chunking
        return settings.embed_model.split(":")[0] != LEGACY_MODEL
    return doc_config != index_config(settings)


def _set_status(services: Services, doc_id: str, status: DocumentStatus, **fields) -> bool:
    """Update the status; returns False if the document was deleted meanwhile."""
    with session_scope(services.settings.db_path) as s:
        doc = s.get(Document, doc_id)
        if doc is None:
            return False
        doc.status = status
        for k, v in fields.items():
            setattr(doc, k, v)
        return True


def ingest_document(doc_id: str, services: Services) -> int:
    """Process one document and return the number of chunks written."""
    settings = services.settings
    with session_scope(settings.db_path) as s:
        doc = s.get(Document, doc_id)
        if doc is None:
            log.warning("Document %s no longer exists, skipping", doc_id)
            return 0
        meta = DocMeta(
            document_id=doc.id,
            kb_id=doc.kb_id,
            filename=doc.filename,
            content_hash=doc.content_hash,
            uploaded_by=doc.uploaded_by,
        )
        path = Path(doc.stored_path)
        suffix = Path(doc.filename).suffix

    t0 = time.monotonic()
    try:
        _set_status(services, doc_id, DocumentStatus.PARSING, error=None, progress=None)

        def on_stage(stage: str, detail: str | None = None) -> None:
            _set_status(services, doc_id, DocumentStatus(stage), progress=detail)

        signature = parse_signature(settings, meta.content_hash)
        cache = parsed_path(settings, doc_id)
        parsed = load_parsed(cache, signature)
        if parsed is None:
            parsed = parse_file(path, settings, services.ocr, on_stage=on_stage, suffix=suffix)
            try:
                save_parsed(parsed, cache, signature)
            except OSError as exc:  # caching is optional
                log.warning("Could not cache the parse result: %s", exc)
        else:
            log.info("%s: reusing the cached parse result", meta.filename)

        chunks = make_chunks(
            parsed.blocks, settings.chunk_strategy, settings.chunk_size, settings.chunk_overlap
        )
        if not chunks:
            raise ValueError("No text found in the document")

        _set_status(services, doc_id, DocumentStatus.EMBEDDING, progress=f"{len(chunks)} chunks")
        texts = [c.embedding_text(meta.filename) for c in chunks]
        vectors = services.ollama.embed(texts)
        sparse = [document_sparse(t) for t in texts]

        # Remove old vectors first so a re-index leaves no stale chunks
        services.vectors.delete_document(doc_id)
        n = services.vectors.upsert_chunks(meta, chunks, vectors, sparse)

        still_exists = _set_status(
            services,
            doc_id,
            DocumentStatus.READY,
            progress=None,
            num_chunks=n,
            num_pages=parsed.num_pages,
            ocr_pages=parsed.ocr_pages,
            index_config=index_config(settings),
        )
        if not still_exists:  # deleted while processing
            services.vectors.delete_everywhere(document_id=doc_id)
            remove_parsed(settings, doc_id)
            return 0
        log.info("%s indexed: %d chunks in %.1fs", meta.filename, n, time.monotonic() - t0)
        return n
    except Exception as exc:
        log.exception("Indexing %s failed", meta.filename)
        _set_status(
            services,
            doc_id,
            DocumentStatus.FAILED,
            error=f"{type(exc).__name__}: {exc}",
            progress=None,
        )
        return 0


def recover_interrupted(services: Services) -> list[str]:
    """Documents left half-processed by a stopped worker go back to the queue."""
    from sqlalchemy import select

    with session_scope(services.settings.db_path) as s:
        docs = list(s.scalars(select(Document).where(Document.status.in_(BUSY))))
        for d in docs:
            d.status, d.progress = DocumentStatus.QUEUED, None
        return [d.id for d in docs]
