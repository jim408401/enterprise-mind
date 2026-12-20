"""Qdrant 向量庫。

- 所有知識庫共用一個 collection，以 payload 的 kb_id 過濾（之後加權限也是同一套過濾）
- 具名向量：dense（bge-m3，1024 維，cosine）＋ sparse（預留給里程碑 2 的混合檢索）
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from qdrant_client import QdrantClient, models

from .chunking import Chunk
from .config import Settings

DENSE = "dense"
SPARSE = "sparse"
_NS = uuid.UUID("6f1c3c3e-8d0b-4d8e-9b8a-2f4e7f5d9a10")


@dataclass
class DocMeta:
    document_id: str
    kb_id: str
    filename: str
    content_hash: str
    uploaded_by: str


def point_id(document_id: str, index: int) -> str:
    return str(uuid.uuid5(_NS, f"{document_id}:{index}"))


def make_client(settings: Settings) -> QdrantClient:
    if settings.qdrant_url == ":memory:":
        return QdrantClient(location=":memory:")
    return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key, timeout=60)


class VectorStore:
    def __init__(self, settings: Settings, client: QdrantClient | None = None):
        self.settings = settings
        self.client = client or make_client(settings)
        self.collection = settings.qdrant_collection
        self._ready = False

    def ensure_collection(self) -> None:
        if self._ready:
            return
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config={
                    DENSE: models.VectorParams(
                        size=self.settings.embed_dim, distance=models.Distance.COSINE
                    )
                },
                sparse_vectors_config={
                    SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)
                },
            )
            # 記憶體模式不支援 payload index（也不需要）
            fields = () if self.settings.qdrant_url == ":memory:" else ("kb_id", "document_id")
            for field in fields:
                self.client.create_payload_index(
                    self.collection, field_name=field, field_schema=models.PayloadSchemaType.KEYWORD
                )
        self._ready = True

    def upsert_chunks(
        self,
        meta: DocMeta,
        chunks: Sequence[Chunk],
        vectors: Sequence[Sequence[float]],
        sparse: Sequence[models.SparseVector] | None = None,
    ) -> int:
        if len(chunks) != len(vectors) or (sparse is not None and len(sparse) != len(chunks)):
            raise ValueError("chunks 與 vectors 數量不一致")
        self.ensure_collection()
        points = []
        for i, (c, v) in enumerate(zip(chunks, vectors, strict=True)):
            vec: dict[str, Any] = {DENSE: list(v)}
            if sparse is not None and sparse[i].indices:
                vec[SPARSE] = sparse[i]
            points.append(
                models.PointStruct(
                    id=point_id(meta.document_id, c.index),
                    vector=vec,
                    payload=self._payload(meta, c),
                )
            )
        for i in range(0, len(points), 256):
            self.client.upsert(self.collection, points=points[i : i + 256], wait=True)
        return len(points)

    @staticmethod
    def _payload(meta: DocMeta, c: Chunk) -> dict[str, Any]:
        return {
            "text": c.text,
            "document_id": meta.document_id,
            "kb_id": meta.kb_id,
            "filename": meta.filename,
            "content_hash": meta.content_hash,
            "uploaded_by": meta.uploaded_by,
            "chunk_index": c.index,
            "page_start": c.page_start,
            "page_end": c.page_end,
            "section": c.section,
            "headings": c.headings,
            "sheet": c.sheet,
            "kinds": c.kinds,
            "ocr": c.ocr,
        }

    def _filter(self, **match: str) -> models.Filter:
        return models.Filter(
            must=[
                models.FieldCondition(key=k, match=models.MatchValue(value=v))
                for k, v in match.items()
            ]
        )

    def delete_document(self, document_id: str) -> None:
        self.ensure_collection()
        self.client.delete(
            self.collection,
            points_selector=models.FilterSelector(filter=self._filter(document_id=document_id)),
            wait=True,
        )

    def delete_kb(self, kb_id: str) -> None:
        self.ensure_collection()
        self.client.delete(
            self.collection,
            points_selector=models.FilterSelector(filter=self._filter(kb_id=kb_id)),
            wait=True,
        )

    def count(self, **match: str) -> int:
        self.ensure_collection()
        return self.client.count(
            self.collection, count_filter=self._filter(**match), exact=True
        ).count

    def get_chunks(self, document_id: str, limit: int = 1000) -> list[dict[str, Any]]:
        self.ensure_collection()
        points, _ = self.client.scroll(
            self.collection,
            scroll_filter=self._filter(document_id=document_id),
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )
        return sorted((p.payload or {} for p in points), key=lambda p: p.get("chunk_index", 0))

    def _kb_filter(self, kb_ids: Sequence[str] | None) -> models.Filter | None:
        if not kb_ids:
            return None
        return models.Filter(
            must=[models.FieldCondition(key="kb_id", match=models.MatchAny(any=list(kb_ids)))]
        )

    def search(
        self, vector: Sequence[float], kb_ids: Sequence[str] | None = None, limit: int = 10
    ) -> list[models.ScoredPoint]:
        """純 dense 檢索。"""
        self.ensure_collection()
        return self.client.query_points(
            self.collection,
            query=list(vector),
            using=DENSE,
            query_filter=self._kb_filter(kb_ids),
            limit=limit,
            with_payload=True,
        ).points

    def search_sparse(
        self, sparse: models.SparseVector, kb_ids: Sequence[str] | None = None, limit: int = 10
    ) -> list[models.ScoredPoint]:
        """純 BM25（sparse）檢索。"""
        self.ensure_collection()
        if not sparse.indices:
            return []
        return self.client.query_points(
            self.collection,
            query=sparse,
            using=SPARSE,
            query_filter=self._kb_filter(kb_ids),
            limit=limit,
            with_payload=True,
        ).points

    def hybrid_search(
        self,
        vector: Sequence[float],
        sparse: models.SparseVector,
        kb_ids: Sequence[str] | None = None,
        limit: int = 30,
        prefetch_limit: int = 40,
    ) -> list[models.ScoredPoint]:
        """dense＋BM25 各取 prefetch_limit 筆，在 Qdrant 端用 RRF 融合。"""
        self.ensure_collection()
        flt = self._kb_filter(kb_ids)
        prefetch = [
            models.Prefetch(query=list(vector), using=DENSE, filter=flt, limit=prefetch_limit)
        ]
        if sparse.indices:
            prefetch.append(
                models.Prefetch(query=sparse, using=SPARSE, filter=flt, limit=prefetch_limit)
            )
        return self.client.query_points(
            self.collection,
            prefetch=prefetch,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
        ).points
