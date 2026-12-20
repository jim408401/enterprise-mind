"""Rerank：bge-reranker-v2-m3（sentence-transformers CrossEncoder，Apple Silicon 用 MPS 加速）。"""

from __future__ import annotations

import logging
import threading
from collections.abc import Sequence
from typing import Protocol

from .config import Settings

log = logging.getLogger(__name__)


class Reranker(Protocol):
    def score(self, query: str, passages: Sequence[str]) -> list[float] | None:
        """回傳每段文字的相關分數（0~1）；無法評分時回傳 None，呼叫端改用原本排序。"""
        ...


class NoopReranker:
    def score(self, query: str, passages: Sequence[str]) -> list[float] | None:
        return None


def _pick_device(pref: str) -> str:
    if pref != "auto":
        return pref
    try:
        import torch

        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except Exception:  # noqa: BLE001
        pass
    return "cpu"


class CrossEncoderReranker:
    """第一次使用時才載入模型（約 2.2GB，fp16 後約 1.1GB）。"""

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
                log.info("Reranker %s 已載入（%s）", self.settings.reranker_model, device)
            except Exception as exc:  # noqa: BLE001 - 模型不存在或離線未下載
                self._failed = True
                log.error(
                    "無法載入 Reranker %s，將略過 Rerank：%s（請先執行 enterprise-mind download-models）",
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
        with self._lock:  # MPS 推論不保證執行緒安全
            scores = model.predict([(query, p) for p in passages], batch_size=16)
        return [float(s) for s in scores]


def build_reranker(settings: Settings) -> Reranker:
    return CrossEncoderReranker(settings) if settings.rerank_enabled else NoopReranker()
