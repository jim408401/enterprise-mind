from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field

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
    progress: str | None = None
    num_pages: int | None
    num_chunks: int | None
    ocr_pages: int | None
    uploaded_by: str
    created_at: datetime
    updated_at: datetime
    index_config: dict | None = Field(default=None, exclude=True)

    @computed_field
    @property
    def stale(self) -> bool:
        """Indexed with another embedding model or chunking setting than the current one."""
        from ..config import get_settings
        from ..ingest import needs_reindex

        return self.status == DocumentStatus.READY and needs_reindex(
            self.index_config, get_settings()
        )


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


# ---------------- Chat ----------------


class SourceOut(BaseModel):
    n: int
    document_id: str
    kb_id: str
    filename: str
    text: str
    page_start: int | None = None
    page_end: int | None = None
    section: str = ""
    sheet: str | None = None
    location: str = ""
    label: str = ""
    rerank_score: float | None = None
    retrieval_score: float = 0.0


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    conversation_id: str | None = None
    # None: keep the conversation's previous scope (new chat = all); []: all knowledge bases
    kb_ids: list[str] | None = None
    user: str = "anonymous"


class ChatResponse(BaseModel):
    conversation_id: str
    message_id: str
    answer: str
    found: bool
    cited: list[int]
    sources: list[SourceOut]
    standalone_query: str


class MessageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    role: str
    content: str
    sources: list[SourceOut] = []
    cited: list[int] = []
    found: bool = True
    standalone_query: str | None = None
    status: str | None = "done"
    feedback: int | None = None
    created_at: datetime


class FeedbackIn(BaseModel):
    rating: int | None = Field(default=None, ge=0, le=1)  # 1 helpful, 0 not helpful, None clears


class ConversationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    title: str
    kb_ids: list[str]
    created_by: str
    created_at: datetime
    updated_at: datetime


class ConversationDetail(ConversationOut):
    messages: list[MessageOut] = []
