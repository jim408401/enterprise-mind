"""Chunking comparison: chunk the same documents with each strategy into a temporary
collection, then compare retrieval on the same test set.

Parsed documents come from the ingest cache (data/parsed), so nothing is re-parsed or
re-OCRed; documents without a cache are parsed once and cached.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from statistics import mean

from sqlalchemy import select

from ..chunking import STRATEGIES, make_chunks
from ..db import Document, DocumentStatus, session_scope
from ..ingest import parsed_path
from ..labels import strategy_label
from ..parsing import parse_file
from ..parsing.base import ParsedDocument, load_parsed, save_parsed
from ..services import Services
from ..sparse import document_sparse
from ..vectorstore import DocMeta, VectorStore
from .retrieval import evaluate_retrieval
from .testset import TestItem

log = logging.getLogger(__name__)


def _load_or_parse(services: Services, doc: dict, progress) -> ParsedDocument:
    path = parsed_path(services.settings, doc["id"])
    parsed = load_parsed(path)
    if parsed is not None:
        return parsed
    progress(f"Re-parsing {doc['filename']} (no parse cache yet; one-time)")
    parsed = parse_file(
        Path(doc["stored_path"]),
        services.settings,
        services.ocr,
        suffix=Path(doc["filename"]).suffix,
    )
    save_parsed(parsed, path)
    return parsed


def compare_chunking(
    services: Services,
    items: Sequence[TestItem],
    kb_ids: Sequence[str],
    strategies: Sequence[str] = STRATEGIES,
    chunk_size: int | None = None,
    overlap: int | None = None,
    on_progress: Callable[[str], None] | None = None,
    keep_collections: bool = False,
) -> dict:
    s = services.settings
    progress = on_progress or (lambda _m: None)
    size = chunk_size or s.chunk_size
    ov = s.chunk_overlap if overlap is None else overlap

    with session_scope(s.db_path) as db:
        docs = [
            {
                "id": d.id,
                "kb_id": d.kb_id,
                "filename": d.filename,
                "stored_path": d.stored_path,
                "content_hash": d.content_hash,
                "uploaded_by": d.uploaded_by,
            }
            for d in db.scalars(
                select(Document).where(
                    Document.kb_id.in_(list(kb_ids)), Document.status == DocumentStatus.READY
                )
            )
        ]
    if not docs:
        raise ValueError("The selected knowledge bases have no processed documents")

    parsed = {d["id"]: _load_or_parse(services, d, progress) for d in docs}

    results = []
    for strategy in strategies:
        label = strategy_label(strategy)
        vs = VectorStore(
            s,
            client=services.vectors.client,
            dim_provider=services.vectors._dim,
            collection=f"{s.qdrant_collection}__eval_{strategy}",
        )
        if vs.client.collection_exists(vs.collection):
            vs.client.delete_collection(vs.collection)
        vs.ensure_collection()
        lengths: list[int] = []
        try:
            for i, d in enumerate(docs, start=1):
                progress(f"[{label}] Chunking and embedding {i}/{len(docs)}: {d['filename']}")
                chunks = make_chunks(parsed[d["id"]].blocks, strategy, size, ov)
                if not chunks:
                    continue
                texts = [c.embedding_text(d["filename"]) for c in chunks]
                vectors = services.ollama.embed(texts)
                sparse = [document_sparse(t) for t in texts]
                meta = DocMeta(
                    d["id"], d["kb_id"], d["filename"], d["content_hash"], d["uploaded_by"]
                )
                vs.upsert_chunks(meta, chunks, vectors, sparse)
                lengths.extend(len(c.text) for c in chunks)
            ret = evaluate_retrieval(
                services,
                items,
                kb_ids,
                modes=("hybrid", "hybrid_rerank"),
                vectors=vs,
                on_progress=progress,
                label=f"[{label}] ",
            )
        finally:
            if not keep_collections:
                vs.client.delete_collection(vs.collection)
        results.append(
            {
                "strategy": strategy,
                "label": label,
                "chunks": len(lengths),
                "avg_chars": round(mean(lengths), 1) if lengths else 0,
                "retrieval": ret,
            }
        )
    return {"chunk_size": size, "overlap": ov, "documents": len(docs), "strategies": results}
