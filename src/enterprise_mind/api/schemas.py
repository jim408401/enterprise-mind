from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ..db import DocumentStatus


class KnowledgeBaseCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    description: str = ""
    created_by: str = "anonymous"


class KnowledgeBaseOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    description: str
    created_by: str
    created_at: datetime
    document_count: int = 0


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    kb_id: str
    filename: str
    content_hash: str
    size_bytes: int
    status: DocumentStatus
    error: str | None
    num_pages: int | None
    num_chunks: int | None
    ocr_pages: int | None
    uploaded_by: str
    created_at: datetime
    updated_at: datetime


class UploadResult(BaseModel):
    filename: str
    action: Literal["created", "updated", "duplicate", "requeued", "rejected"]
    message: str = ""
    document: DocumentOut | None = None


class ChunkOut(BaseModel):
    chunk_index: int
    text: str
    page_start: int | None = None
    page_end: int | None = None
    section: str = ""
    sheet: str | None = None
    kinds: list[str] = []
    ocr: bool = False


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    kb_ids: list[str] | None = None
    limit: int = Field(default=5, ge=1, le=50)


class SearchHit(ChunkOut):
    score: float
    document_id: str
    filename: str
    kb_id: str
