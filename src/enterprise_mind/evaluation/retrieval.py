"""Retrieval evaluation: Hit@k and MRR across dense / BM25 / hybrid / hybrid + rerank."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from ..services import Services
from ..sparse import query_sparse
from ..vectorstore import VectorStore
from .matching import is_relevant
from .modes import MODES, best_mode  # noqa: F401 - re-exported
from .testset import TestItem

KS = (1, 3, 5, 10)


def available_modes(services: Services, modes: Sequence[str] | None = None) -> list[str]:
    """Skip hybrid + rerank when reranking is off (it would duplicate hybrid)."""
    modes = list(modes or MODES)
    if not services.settings.rerank_enabled:
        modes = [m for m in modes if m != "hybrid_rerank"]
    return modes


@dataclass
class ModeResult:
    mode: str
    n: int = 0
    hits: dict[int, int] = field(default_factory=lambda: {k: 0 for k in KS})
    rr_sum: float = 0.0
    latency_ms: float = 0.0
    ranks: list[int | None] = field(default_factory=list)  # rank of the first hit per item

    def add(self, rank: int | None, ms: float) -> None:
        self.n += 1
        self.ranks.append(rank)
        self.latency_ms += ms
        if rank is not None:
            for k in KS:
                if rank <= k:
                    self.hits[k] += 1
            if rank <= 10:
                self.rr_sum += 1.0 / rank

    def summary(self) -> dict:
        n = self.n or 1
        return {
            "mode": self.mode,
            "label": MODES.get(self.mode, self.mode),
            "n": self.n,
            **{f"hit@{k}": self.hits[k] / n for k in KS},
            "mrr@10": self.rr_sum / n,
            "latency_ms": self.latency_ms / n,
        }


def _rank_lists(
    services: Services, vectors: VectorStore, query: str, kb_ids: Sequence[str] | None, modes
) -> dict[str, tuple[list[dict], float]]:
    """Ranked payloads and latency (ms) per mode."""
    s = services.settings
    out: dict[str, tuple[list[dict], float]] = {}
    t0 = time.perf_counter()
    [dense] = services.ollama.embed([query])
    sparse = query_sparse(query)
    embed_ms = (time.perf_counter() - t0) * 1000

    if "dense" in modes:
        t = time.perf_counter()
        hits = vectors.search(dense, kb_ids, limit=10)
        out["dense"] = (
            [h.payload or {} for h in hits],
            embed_ms + (time.perf_counter() - t) * 1000,
        )
    if "bm25" in modes:
        t = time.perf_counter()
        hits = vectors.search_sparse(sparse, kb_ids, limit=10)
        out["bm25"] = ([h.payload or {} for h in hits], (time.perf_counter() - t) * 1000)
    if "hybrid" in modes or "hybrid_rerank" in modes:
        t = time.perf_counter()
        hits = vectors.hybrid_search(
            dense, sparse, kb_ids, limit=s.retrieval_candidates, prefetch_limit=s.retrieval_prefetch
        )
        cands = [h.payload or {} for h in hits]
        hybrid_ms = embed_ms + (time.perf_counter() - t) * 1000
        out["hybrid"] = (cands[:10], hybrid_ms)
        if "hybrid_rerank" in modes:
            t = time.perf_counter()
            scores = (
                services.reranker.score(query, [c.get("text", "") for c in cands]) if cands else []
            )
            if scores:
                order = sorted(range(len(cands)), key=lambda i: scores[i], reverse=True)
                ranked = [{**cands[i], "_rerank": scores[i]} for i in order]
            else:
                ranked = cands
            out["hybrid_rerank"] = (ranked[:10], hybrid_ms + (time.perf_counter() - t) * 1000)
    return out


def evaluate_retrieval(
    services: Services,
    items: Sequence[TestItem],
    kb_ids: Sequence[str] | None,
    modes: Sequence[str] | None = None,
    vectors: VectorStore | None = None,
    on_progress: Callable[[str], None] | None = None,
    label: str = "",
) -> dict:
    """Only items with evidence count (unanswerable items and items without evidence are skipped)."""
    vectors = vectors or services.vectors
    modes = available_modes(services, modes)
    progress = on_progress or (lambda _m: None)
    usable = [it for it in items if it.answerable and it.evidence]
    results = {m: ModeResult(m) for m in modes}
    per_item: list[dict] = []
    for i, it in enumerate(usable, start=1):
        progress(f"{label}Retrieval test {i}/{len(usable)}")
        lists = _rank_lists(services, vectors, it.question, kb_ids, modes)
        row: dict = {"id": it.id, "question": it.question}
        for mode, (payloads, ms) in lists.items():
            rank = next((r for r, p in enumerate(payloads, start=1) if is_relevant(it, p)), None)
            results[mode].add(rank, ms)
            row[mode] = rank
        per_item.append(row)
    return {
        "n": len(usable),
        "skipped": len(items) - len(usable),
        "modes": [results[m].summary() for m in modes],
        "per_item": per_item,
    }
