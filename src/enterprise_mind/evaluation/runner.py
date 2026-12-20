"""Run evaluation jobs in the background worker; progress is written to the database for the UI."""

from __future__ import annotations

import logging
from datetime import UTC, datetime

from ..chunking import STRATEGIES
from ..db import EvalRun, session_scope
from ..services import Services
from .answers import evaluate_answers
from .chunking_compare import compare_chunking
from .modes import best_mode
from .report import save_report
from .retrieval import evaluate_retrieval
from .testset import TestItem, generate_items, load_testset, save_testset, testset_path

log = logging.getLogger(__name__)


def _update(services: Services, run_id: str, **fields) -> None:
    with session_scope(services.settings.db_path) as s:
        run = s.get(EvalRun, run_id)
        if run is not None:
            for k, v in fields.items():
                setattr(run, k, v)


def _config(services: Services) -> dict:
    s = services.settings
    return {
        "llm_model": s.llm_model,
        "embed_model": s.embed_model,
        "reranker_model": s.reranker_model if s.rerank_enabled else None,
        "chunk_strategy": s.chunk_strategy,
        "chunk_size": s.chunk_size,
        "chunk_overlap": s.chunk_overlap,
        "relevance_threshold": s.relevance_threshold,
        "context_top_k": s.context_top_k,
    }


def _summary(report: dict) -> dict:
    """Headline numbers shown in the run list."""
    out: dict = {}
    ret = report.get("retrieval")
    if ret:
        m = best_mode(ret["modes"])
        out["hit@5"] = m["hit@5"]
        out["mrr@10"] = m["mrr@10"]
    ch = report.get("chunking")
    if ch:
        best = max(
            ch["strategies"],
            key=lambda st: best_mode(st["retrieval"]["modes"])["mrr@10"],
        )
        out["best_chunking"] = best["strategy"]
    ans = report.get("answers")
    if ans:
        s = ans["summary"]
        out["answer_rate"] = s.get("answer_rate")
        out["refusal_accuracy"] = s.get("refusal_accuracy")
        if s.get("ragas"):
            out["faithfulness"] = s["ragas"].get("faithfulness")
    return out


def run_job(run_id: str, services: Services) -> None:
    with session_scope(services.settings.db_path) as s:
        run = s.get(EvalRun, run_id)
        if run is None:
            return
        kind, name, kb_ids, opts = run.kind, run.testset, list(run.kb_ids or []), dict(run.options)

    def progress(msg: str) -> None:
        _update(services, run_id, progress=msg)

    _update(services, run_id, status="running", progress="Preparing", error=None)
    eval_dir = services.settings.eval_dir
    try:
        if kind == "generate":
            items = generate_items(
                services,
                kb_ids,
                n=int(opts.get("n", 20)),
                n_negative=int(opts.get("n_negative", 3)),
                seed=int(opts.get("seed", 42)),
                on_progress=progress,
            )
            if not items:
                raise ValueError(
                    "No questions were generated; check the documents or try another model"
                )
            existing: list[TestItem] = []
            if opts.get("append") and testset_path(eval_dir, name).exists():
                existing = load_testset(eval_dir, name)
            save_testset(eval_dir, name, [*existing, *items])
            summary = {"generated": len(items), "total": len(existing) + len(items)}
        else:
            items = load_testset(eval_dir, name)
            if not items:
                raise ValueError("The test set is empty")
            if not kb_ids:
                kb_ids = sorted({i.kb_id for i in items if i.kb_id})
            scope = kb_ids or None
            report: dict = {
                "run_id": run_id,
                "testset": name,
                "items": len(items),
                "kb_ids": kb_ids,
                "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "config": _config(services),
            }
            if opts.get("retrieval", True):
                report["retrieval"] = evaluate_retrieval(
                    services, items, scope, on_progress=progress
                )
            if opts.get("chunking"):
                if not kb_ids:
                    raise ValueError("Comparing chunking strategies requires a knowledge base")
                report["chunking"] = compare_chunking(
                    services,
                    items,
                    kb_ids,
                    strategies=opts.get("strategies") or STRATEGIES,
                    on_progress=progress,
                )
            if opts.get("answers", True):
                report["answers"] = evaluate_answers(
                    services,
                    items,
                    scope,
                    use_ragas=bool(opts.get("ragas", True)),
                    on_progress=progress,
                )
            save_report(eval_dir, run_id, report)
            summary = _summary(report)
        _update(
            services,
            run_id,
            status="done",
            progress=None,
            summary=summary,
            finished_at=datetime.now(UTC),
        )
    except Exception as exc:
        log.exception("Evaluation run failed")
        _update(
            services,
            run_id,
            status="failed",
            progress=None,
            error=f"{type(exc).__name__}: {exc}",
            finished_at=datetime.now(UTC),
        )


def recover_interrupted_runs(services: Services) -> list[str]:
    """Re-queue runs that were interrupted when the worker stopped."""
    from sqlalchemy import select

    with session_scope(services.settings.db_path) as s:
        runs = list(s.scalars(select(EvalRun).where(EvalRun.status == "running")))
        for r in runs:
            r.status, r.progress = "queued", None
        return [r.id for r in runs]
