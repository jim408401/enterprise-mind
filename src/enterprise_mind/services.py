"""External services shared inside one process (Ollama, OCR, Qdrant, reranker).

Services are rebuilt when the settings change (for example from the Settings page);
parts whose configuration did not change are reused, so the reranker model and
the Qdrant client are not reloaded needlessly. Tests can swap in fakes with set_services().
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

from .config import Settings, get_settings
from .ollama import OllamaClient
from .parsing.ocr import OcrEngine, build_ocr_engine
from .reranker import Reranker, build_reranker
from .vectorstore import VectorStore

_dims: dict[tuple[str, str], int] = {}


def embedding_dim(ollama: OllamaClient, settings: Settings) -> int:
    """Ask the embedding model once for its vector size."""
    key = (settings.ollama_base_url, settings.embed_model)
    if key not in _dims:
        [vec] = ollama.embed(["dimension probe"])
        _dims[key] = len(vec)
    return _dims[key]


@dataclass
class Services:
    settings: Settings
    ollama: OllamaClient
    ocr: OcrEngine
    vectors: VectorStore
    reranker: Reranker


def _reranker_key(s: Settings) -> tuple:
    return (s.rerank_enabled, s.reranker_model, s.reranker_device, s.reranker_max_length)


def _vectors_key(s: Settings) -> tuple:
    return (s.qdrant_url, s.qdrant_api_key, s.collection_name, s.embed_dim)


def build_services(settings: Settings, previous: Services | None = None) -> Services:
    ollama = OllamaClient(settings)
    reranker = (
        previous.reranker
        if previous and _reranker_key(previous.settings) == _reranker_key(settings)
        else build_reranker(settings)
    )
    if previous and _vectors_key(previous.settings) == _vectors_key(settings):
        vectors = previous.vectors
        vectors.settings = settings
    else:
        vectors = VectorStore(settings, dim_provider=lambda: embedding_dim(ollama, settings))
    return Services(
        settings=settings,
        ollama=ollama,
        ocr=build_ocr_engine(settings, ollama),
        vectors=vectors,
        reranker=reranker,
    )


_services: Services | None = None
_override: Services | None = None
_lock = threading.Lock()


def get_services() -> Services:
    global _services
    if _override is not None:
        return _override
    settings = get_settings()
    with _lock:
        if _services is None or _services.settings is not settings:
            _services = build_services(settings, _services)
        return _services


def set_services(services: Services | None) -> None:
    global _override
    _override = services
