"""Retrieval mode names (dependency-free so the UI can import them)."""

from __future__ import annotations

from collections.abc import Sequence

from ..labels import MODE_LABELS

MODES: dict[str, str] = dict(MODE_LABELS["en"])


def best_mode(modes: Sequence[dict]) -> dict:
    """Headline mode for summaries: hybrid + rerank when available, else hybrid."""
    by = {m["mode"]: m for m in modes}
    return by.get("hybrid_rerank") or by.get("hybrid") or next(iter(by.values()))
