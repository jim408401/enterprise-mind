"""檢索方式的名稱（不依賴其他模組，前端也能直接匯入）。"""

from __future__ import annotations

from collections.abc import Sequence

MODES: dict[str, str] = {
    "dense": "Dense（bge-m3 向量）",
    "bm25": "BM25（關鍵字）",
    "hybrid": "混合檢索（RRF）",
    "hybrid_rerank": "混合檢索＋Rerank",
}


def best_mode(modes: Sequence[dict]) -> dict:
    """報告摘要用：有 Rerank 取混合＋Rerank，否則取混合檢索。"""
    by = {m["mode"]: m for m in modes}
    return by.get("hybrid_rerank") or by.get("hybrid") or next(iter(by.values()))
