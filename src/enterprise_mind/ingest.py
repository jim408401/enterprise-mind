"""入庫管線：解析 → 切塊 → embedding → 寫入 Qdrant，並沿途更新文件狀態。"""

from __future__ import annotations

import logging
import time
from pathlib import Path

from .chunking import make_chunks
from .db import Document, DocumentStatus, session_scope
from .parsing import parse_file
from .parsing.base import save_parsed
from .services import Services
from .sparse import document_sparse
from .vectorstore import DocMeta

log = logging.getLogger(__name__)


def parsed_path(settings, doc_id: str) -> Path:
    return settings.parsed_dir / f"{doc_id}.json"


def remove_parsed(settings, doc_id: str) -> None:
    parsed_path(settings, doc_id).unlink(missing_ok=True)


def _set_status(services: Services, doc_id: str, status: DocumentStatus, **fields) -> bool:
    """更新狀態；文件已被刪除時回傳 False。"""
    with session_scope(services.settings.db_path) as s:
        doc = s.get(Document, doc_id)
        if doc is None:
            return False
        doc.status = status
        for k, v in fields.items():
            setattr(doc, k, v)
        return True


def ingest_document(doc_id: str, services: Services) -> int:
    """處理一份文件，回傳寫入的 chunk 數。失敗時狀態設為 failed 並記錄錯誤。"""
    settings = services.settings
    with session_scope(settings.db_path) as s:
        doc = s.get(Document, doc_id)
        if doc is None:
            log.warning("文件 %s 已不存在，略過", doc_id)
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

        parsed = parse_file(path, settings, services.ocr, on_stage=on_stage, suffix=suffix)
        try:
            save_parsed(parsed, parsed_path(settings, doc_id))
        except OSError as exc:  # 快取失敗不影響入庫
            log.warning("解析結果快取寫入失敗：%s", exc)
        chunks = make_chunks(
            parsed.blocks, settings.chunk_strategy, settings.chunk_size, settings.chunk_overlap
        )
        if not chunks:
            raise ValueError("文件解析後沒有任何文字內容")

        _set_status(services, doc_id, DocumentStatus.EMBEDDING, progress=f"{len(chunks)} 塊")
        texts = [c.embedding_text(meta.filename) for c in chunks]
        vectors = services.ollama.embed(texts)
        sparse = [document_sparse(t) for t in texts]  # BM25 關鍵字檢索用

        # 先刪舊向量再寫入，重新索引時不會留下殘塊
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
        )
        if not still_exists:  # 處理期間文件被刪除：清掉剛寫入的向量
            services.vectors.delete_document(doc_id)
            remove_parsed(settings, doc_id)
            return 0
        log.info("%s 入庫完成：%d chunks，%.1fs", meta.filename, n, time.monotonic() - t0)
        return n
    except Exception as exc:
        log.exception("%s 入庫失敗", meta.filename)
        _set_status(
            services,
            doc_id,
            DocumentStatus.FAILED,
            error=f"{type(exc).__name__}: {exc}",
            progress=None,
        )
        return 0


def recover_interrupted(services: Services) -> list[str]:
    """worker 被中斷（例如 Ctrl+C）時，處理到一半的文件會卡在處理中狀態。
    worker 啟動時把它們改回 queued，回傳需要重新排入佇列的文件 id。"""
    from sqlalchemy import select

    busy = (
        DocumentStatus.PARSING,
        DocumentStatus.OCR,
        DocumentStatus.DESCRIBING,
        DocumentStatus.EMBEDDING,
    )
    with session_scope(services.settings.db_path) as s:
        docs = list(s.scalars(select(Document).where(Document.status.in_(busy))))
        for d in docs:
            d.status, d.progress = DocumentStatus.QUEUED, None
        return [d.id for d in docs]
