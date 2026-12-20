"""Settings.

Values come from three layers, later ones win:
1. defaults below
2. `EM_*` environment variables or `.env`
3. `data/settings.json`, written by the Settings page / `PUT /settings`

Layer 3 is re-read whenever the file changes, so the API and the background
worker pick up changes from the Settings page without a restart.
"""

from __future__ import annotations

import json
import re
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="EM_", env_file=".env", extra="ignore")

    # --- Paths ---
    data_dir: Path = Path("data")

    # --- Ollama (LLM / vision / embedding) ---
    ollama_base_url: str = "http://localhost:11434"
    ollama_timeout: float = 300.0
    llm_model: str = "gemma4:e4b"  # answers questions
    vlm_model: str = "gemma4:e4b"  # OCR and picture descriptions; needs vision support
    embed_model: str = "bge-m3"
    embed_batch_size: int = 16
    llm_temperature: float = 0.1
    llm_num_ctx: int = 8192
    # Thinking mode for models that support it; None leaves the model default
    llm_think: bool | None = None

    # --- Retrieval and rerank ---
    retrieval_prefetch: int = 40  # candidates fetched by dense and by BM25
    retrieval_candidates: int = 30  # kept after RRF fusion, sent to the reranker
    context_top_k: int = 6  # chunks put into the prompt
    rerank_enabled: bool = True
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_device: Literal["auto", "cuda", "mps", "cpu"] = "auto"
    reranker_max_length: int = 512
    # Chunks whose rerank score (0-1) is below this are dropped; if none is left,
    # the answer is "not found" and the LLM is not called
    relevance_threshold: float = 0.02
    history_turns: int = 6  # previous messages sent with a follow-up question

    # --- Evaluation (RAGAS judge; defaults to the answering LLM) ---
    eval_judge_model: str | None = None
    eval_judge_mode: Literal["json_schema", "json", "md_json"] = "json_schema"

    # --- Qdrant ---
    # "local": embedded storage under data/qdrant-local (no Docker needed)
    # "http://host:6333": a Qdrant server, e.g. `docker compose up -d`
    # ":memory:": in-memory, for tests
    qdrant_url: str = "local"
    qdrant_api_key: str | None = None
    qdrant_collection: str = "enterprise_mind_chunks"
    embed_dim: int = 0  # 0 = detect from the embedding model

    # --- Parsing and OCR ---
    # auto: vision model first, then the built-in engine (Apple Vision on macOS, RapidOCR elsewhere)
    ocr_engine: Literal["auto", "vlm", "rapidocr", "ocrmac"] = "auto"
    scanned_page_min_chars: int = 20  # PDF pages with less text are treated as scanned
    ocr_render_scale: float = 2.0
    ocr_max_image_side: int = 1600
    describe_pictures: bool = (
        True  # describe charts/pictures in text documents with the vision model
    )
    picture_min_side: int = 160  # skip smaller pictures (logos, icons)
    docling_artifacts_path: Path | None = None  # offline Docling models

    # --- Chunking ---
    chunk_strategy: Literal["structure", "recursive", "fixed"] = "structure"
    chunk_size: int = 800  # characters
    chunk_overlap: int = 120
    table_rows_per_chunk: int = 30

    # --- Upload ---
    max_upload_mb: int = 200
    allowed_extensions: list[str] = Field(
        default_factory=lambda: [".pdf", ".docx", ".xlsx", ".png", ".jpg", ".jpeg"]
    )

    # --- Interface ---
    ui_language: Literal["auto", "en", "zh-TW"] = "auto"

    # --- Background jobs ---
    huey_immediate: bool = False  # tests: run jobs inline

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "enterprise_mind.db"

    @property
    def huey_db_path(self) -> Path:
        return self.data_dir / "huey.db"

    @property
    def parsed_dir(self) -> Path:
        """Cached parse results, so re-chunking and evaluation skip parsing and OCR."""
        return self.data_dir / "parsed"

    @property
    def eval_dir(self) -> Path:
        return self.data_dir / "eval"

    @property
    def settings_file(self) -> Path:
        return self.data_dir / "settings.json"

    @property
    def docling_models_dir(self) -> Path | None:
        """Offline Docling models: the configured folder, else data/docling-models if present."""
        if self.docling_artifacts_path:
            return self.docling_artifacts_path
        default = self.data_dir / "docling-models"
        return default if default.is_dir() else None

    @property
    def qdrant_local(self) -> bool:
        return self.qdrant_url == "local"

    @property
    def qdrant_local_path(self) -> Path:
        return self.data_dir / "qdrant-local"

    @property
    def collection_name(self) -> str:
        """One collection per embedding model, so switching models never mixes vectors."""
        slug = re.sub(r"[^a-zA-Z0-9]+", "-", self.embed_model).strip("-").lower()
        return f"{self.qdrant_collection}__{slug}"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)


# Settings that can be changed at runtime from the Settings page.
EDITABLE: tuple[str, ...] = (
    "llm_model",
    "vlm_model",
    "embed_model",
    "llm_temperature",
    "llm_num_ctx",
    "llm_think",
    "retrieval_prefetch",
    "retrieval_candidates",
    "context_top_k",
    "rerank_enabled",
    "reranker_model",
    "reranker_device",
    "relevance_threshold",
    "history_turns",
    "eval_judge_model",
    "ocr_engine",
    "describe_pictures",
    "picture_min_side",
    "scanned_page_min_chars",
    "chunk_strategy",
    "chunk_size",
    "chunk_overlap",
    "ui_language",
)

# Changing these needs documents to be processed again.
REINDEX_KEYS = ("embed_model", "chunk_strategy", "chunk_size", "chunk_overlap")
REPARSE_KEYS = (
    "vlm_model",
    "ocr_engine",
    "describe_pictures",
    "picture_min_side",
    "scanned_page_min_chars",
)


@lru_cache
def _env_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings


@lru_cache(maxsize=4)
def _merged(path: str, mtime_ns: int, size: int) -> Settings:
    overrides = read_overrides(Path(path))
    settings = Settings(**overrides) if overrides else _env_settings()
    settings.ensure_dirs()
    return settings


def read_overrides(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}
    return {k: v for k, v in data.items() if k in EDITABLE} if isinstance(data, dict) else {}


def get_settings() -> Settings:
    base = _env_settings()
    path = base.settings_file
    try:
        st = path.stat()
    except FileNotFoundError:
        return base
    return _merged(str(path), st.st_mtime_ns, st.st_size)


_write_lock = threading.Lock()


def save_overrides(changes: dict[str, Any]) -> Settings:
    """Validate and store changed settings; returns the new effective settings."""
    unknown = set(changes) - set(EDITABLE)
    if unknown:
        raise ValueError(f"Not editable: {', '.join(sorted(unknown))}")
    base = _env_settings()
    with _write_lock:
        current = read_overrides(base.settings_file)
        merged = {**current, **changes}
        Settings(**merged)  # raises ValidationError on bad values
        tmp = base.settings_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(base.settings_file)
    return get_settings()


def reset_overrides() -> Settings:
    _env_settings().settings_file.unlink(missing_ok=True)
    return get_settings()
