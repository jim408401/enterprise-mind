"""Reranking with a cross-encoder (sentence-transformers). Uses CUDA, Apple MPS or CPU."""

from __future__ import annotations

import logging
import threading
from collections.abc import Sequence
from typing import Protocol

from .config import Settings

log = logging.getLogger(__name__)


class Reranker(Protocol):
    def score(self, query: str, passages: Sequence[str]) -> list[float] | None:
        """Relevance score (0-1) per passage, or None when scoring is unavailable
        (callers then keep the original order)."""
        ...


class NoopReranker:
    def score(self, query: str, passages: Sequence[str]) -> list[float] | None:
        return None


def _pick_device(pref: str) -> str:
    if pref != "auto":
        return pref
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
    except Exception:  # noqa: BLE001
        pass
    return "cpu"


class CrossEncoderReranker:
    """Loads the model lazily on first use (about 2.2 GB, 1.1 GB in fp16)."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._model = None
        self._failed = False
        self._lock = threading.Lock()

    def _load(self):
        if self._model is not None or self._failed:
            return self._model
        with self._lock:
            if self._model is not None or self._failed:
                return self._model
            try:
                from sentence_transformers import CrossEncoder

                device = _pick_device(self.settings.reranker_device)
                model_kwargs = {"dtype": "float16"} if device in ("mps", "cuda") else {}
                self._model = CrossEncoder(
                    self.settings.reranker_model,
                    device=device,
                    max_length=self.settings.reranker_max_length,
                    model_kwargs=model_kwargs,
                )
                log.info("Reranker %s loaded (%s)", self.settings.reranker_model, device)
            except Exception as exc:  # noqa: BLE001 - model missing or not downloaded
                self._failed = True
                log.error(
                    "Could not load reranker %s; reranking is skipped: %s "
                    "(run `enterprise-mind download-models` first)",
                    self.settings.reranker_model,
                    exc,
                )
        return self._model

    def score(self, query: str, passages: Sequence[str]) -> list[float] | None:
        if not passages:
            return []
        model = self._load()
        if model is None:
            return None
        with self._lock:  # inference is not guaranteed to be thread-safe
            scores = model.predict([(query, p) for p in passages], batch_size=16)
        return [float(s) for s in scores]


def build_reranker(settings: Settings) -> Reranker:
    return CrossEncoderReranker(settings) if settings.rerank_enabled else NoopReranker()
