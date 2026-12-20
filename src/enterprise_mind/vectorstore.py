"""Qdrant vector store.

- One collection per embedding model; every knowledge base shares it and is
  separated by the `kb_id` payload filter
- Named vectors: `dense` (embedding model, cosine) and `sparse` (BM25, IDF in Qdrant)
- Works with a Qdrant server, embedded local storage (no Docker) or in-memory mode
"""

from __future__ import annotations

import threading
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from qdrant_client import QdrantClient, models

from .chunking import Chunk
from .config import Settings

DENSE = "dense"
SPARSE = "sparse"
LEGACY_MODEL = "bge-m3"  # collections created before per-model names used this model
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


_clients: dict[tuple, QdrantClient] = {}
_clients_lock = threading.Lock()


def make_client(settings: Settings) -> QdrantClient:
    """One client per process and location: embedded storage allows a single opener."""
    if settings.qdrant_url == ":memory:":
        return QdrantClient(location=":memory:")
    key = (settings.qdrant_url, str(settings.qdrant_local_path), settings.qdrant_api_key)
    with _clients_lock:
        if key not in _clients:
            if settings.qdrant_local:
                settings.qdrant_local_path.mkdir(parents=True, exist_ok=True)
                _clients[key] = QdrantClient(path=str(settings.qdrant_local_path))
            else:
                _clients[key] = QdrantClient(
                    url=settings.qdrant_url, api_key=settings.qdrant_api_key, timeout=60
                )
        return _clients[key]


class VectorStore:
    def __init__(
        self,
        settings: Settings,
        client: QdrantClient | None = None,
        dim_provider: Callable[[], int] | None = None,
        collection: str | None = None,
    ):
        self.settings = settings
        self.client = client or make_client(settings)
        self._dim_provider = dim_provider
        self.collection = collection or self._resolve_collection()
        self._ready = False

    def _resolve_collection(self) -> str:
        name = self.settings.collection_name
        legacy = self.settings.qdrant_collection
        # Data indexed before collections were named per model keeps working
        if (
            self.settings.embed_model.split(":")[0] == LEGACY_MODEL
            and not self.client.collection_exists(name)
            and self.client.collection_exists(legacy)
        ):
            return legacy
        return name

    def _dim(self) -> int:
        if self.settings.embed_dim:
            return self.settings.embed_dim
        if self._dim_provider is None:
            raise RuntimeError("Embedding dimension unknown: set EM_EMBED_DIM")
        return self._dim_provider()

    def ensure_collection(self) -> None:
        if self._ready:
            return
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config={
                    DENSE: models.VectorParams(size=self._dim(), distance=models.Distance.COSINE)
                },
                sparse_vectors_config={
                    SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)
                },
            )
            # payload indexes only exist on a server
            if self.settings.qdrant_url not in (":memory:", "local"):
                for field in ("kb_id", "document_id"):
                    self.client.create_payload_index(
                        self.collection,
                        field_name=field,
                        field_schema=models.PayloadSchemaType.KEYWORD,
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
            raise ValueError("chunks and vectors differ in length")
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

    def delete_everywhere(self, **match: str) -> None:
        """Delete matching points from every embedding model's collection, so switching
        back to an earlier model never brings deleted documents back."""
        prefix = self.settings.qdrant_collection
        for c in self.client.get_collections().collections:
            if (c.name == prefix or c.name.startswith(prefix + "__")) and "__eval_" not in c.name:
                self.client.delete(
                    c.name,
                    points_selector=models.FilterSelector(filter=self._filter(**match)),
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
        """Dense search only."""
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
        """BM25 (sparse) search only."""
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
        """Dense and BM25 each fetch prefetch_limit candidates, fused with RRF in Qdrant."""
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
