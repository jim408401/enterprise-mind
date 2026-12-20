"""Evaluation API: test sets (generate, edit, import from feedback) and evaluation runs."""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import select

from ..config import Settings, get_settings
from ..db import Conversation, EvalRun, KnowledgeBase, Message, session_scope
from ..evaluation.report import load_report, to_markdown
from ..evaluation.testset import (
    TestItem,
    list_testsets,
    load_testset,
    save_testset,
    testset_path,
    valid_name,
)

router = APIRouter(prefix="/eval", tags=["evaluation"])
Cfg = Annotated[Settings, Depends(get_settings)]


class RunCreate(BaseModel):
    kind: Literal["generate", "evaluate"]
    testset: str = Field(min_length=1, max_length=60)
    kb_ids: list[str] = Field(default_factory=list)
    options: dict = Field(default_factory=dict)
    created_by: str = "anonymous"


def _name_or_400(name: str) -> str:
    if not valid_name(name):
        raise HTTPException(
            400, "Test set names may only contain letters, digits, underscores and hyphens"
        )
    return name


def _run_out(r: EvalRun) -> dict:
    return {
        "id": r.id,
        "kind": r.kind,
        "testset": r.testset,
        "kb_ids": r.kb_ids,
        "options": r.options,
        "status": r.status,
        "progress": r.progress,
        "error": r.error,
        "summary": r.summary,
        "created_by": r.created_by,
        "created_at": r.created_at,
        "finished_at": r.finished_at,
    }


# ---------------- Test sets ----------------


@router.get("/testsets")
def get_testsets(cfg: Cfg) -> list[dict]:
    return list_testsets(cfg.eval_dir)


@router.get("/testsets/{name}")
def get_testset(name: str, cfg: Cfg) -> list[dict]:
    try:
        return [i.to_dict() for i in load_testset(cfg.eval_dir, _name_or_400(name))]
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc


@router.put("/testsets/{name}")
def put_testset(name: str, items: list[dict], cfg: Cfg) -> dict:
    parsed = [TestItem.from_dict(d) for d in items if str(d.get("question") or "").strip()]
    save_testset(cfg.eval_dir, _name_or_400(name), parsed)
    return {"name": name, "items": len(parsed)}


@router.delete("/testsets/{name}", status_code=204)
def delete_testset(name: str, cfg: Cfg) -> None:
    testset_path(cfg.eval_dir, _name_or_400(name)).unlink(missing_ok=True)


@router.post("/testsets/{name}/from-feedback")
def add_from_feedback(name: str, cfg: Cfg) -> dict:
    """Add rated chat questions to a test set.

    Thumbs-up answers become the reference answer; thumbs-down ones add only the
    question and leave the reference for a person to fill in."""
    _name_or_400(name)
    path = testset_path(cfg.eval_dir, name)
    items = load_testset(cfg.eval_dir, name) if path.exists() else []
    have = {i.question for i in items}
    added = 0
    with session_scope(cfg.db_path) as db:
        rated = db.scalars(
            select(Message).where(Message.role == "assistant", Message.feedback.is_not(None))
        ).all()
        for m in rated:
            conv: Conversation = m.conversation
            msgs = conv.messages
            idx = next((i for i, x in enumerate(msgs) if x.id == m.id), 0)
            question = next(
                (x.content for x in reversed(msgs[:idx]) if x.role == "user"), ""
            ).strip()
            if not question or question in have:
                continue
            have.add(question)
            items.append(
                TestItem(
                    question=question,
                    reference=m.content if m.feedback == 1 and m.found else "",
                    kb_id=(conv.kb_ids or [""])[0] if len(conv.kb_ids or []) == 1 else "",
                    source="feedback",
                )
            )
            added += 1
    save_testset(cfg.eval_dir, name, items)
    return {"name": name, "added": added, "items": len(items)}


# ---------------- Runs ----------------


@router.post("/runs", status_code=202)
def create_run(req: RunCreate, cfg: Cfg) -> dict:
    from ..tasks import enqueue_eval

    _name_or_400(req.testset)
    if req.kind == "evaluate" and not testset_path(cfg.eval_dir, req.testset).exists():
        raise HTTPException(404, f"Test set not found: {req.testset}")
    if req.kind == "generate" and not req.kb_ids:
        raise HTTPException(400, "Generating questions requires at least one knowledge base")
    with session_scope(cfg.db_path) as db:
        if req.kb_ids:
            found = set(
                db.scalars(select(KnowledgeBase.id).where(KnowledgeBase.id.in_(req.kb_ids)))
            )
            if missing := set(req.kb_ids) - found:
                raise HTTPException(404, f"Knowledge base not found: {', '.join(sorted(missing))}")
        busy = db.scalars(select(EvalRun).where(EvalRun.status.in_(("queued", "running")))).first()
        if busy is not None:
            raise HTTPException(
                status.HTTP_409_CONFLICT,
                "Another evaluation run is in progress; wait for it to finish",
            )
        run = EvalRun(
            kind=req.kind,
            testset=req.testset,
            kb_ids=req.kb_ids,
            options=req.options,
            created_by=req.created_by or "anonymous",
        )
        db.add(run)
        db.flush()
        run_id = run.id
    enqueue_eval(run_id)
    with session_scope(cfg.db_path) as db:
        return _run_out(db.get(EvalRun, run_id))


@router.get("/runs")
def list_runs(cfg: Cfg, limit: int = 50) -> list[dict]:
    with session_scope(cfg.db_path) as db:
        runs = db.scalars(select(EvalRun).order_by(EvalRun.created_at.desc()).limit(limit))
        return [_run_out(r) for r in runs]


@router.get("/runs/{run_id}")
def get_run(run_id: str, cfg: Cfg, lang: str = "en") -> dict:
    with session_scope(cfg.db_path) as db:
        run = db.get(EvalRun, run_id)
        if run is None:
            raise HTTPException(404, "Evaluation run not found")
        out = _run_out(run)
    report = load_report(cfg.eval_dir, run_id)
    out["report"] = report
    out["markdown"] = to_markdown(report, lang) if report else None
    return out


@router.delete("/runs/{run_id}", status_code=204)
def delete_run(run_id: str, cfg: Cfg) -> None:
    with session_scope(cfg.db_path) as db:
        run = db.get(EvalRun, run_id)
        if run is None:
            raise HTTPException(404, "Evaluation run not found")
        if run.status == "running":
            raise HTTPException(409, "The run is still in progress and cannot be deleted")
        db.delete(run)
    for ext in ("json", "md"):
        (cfg.eval_dir / "reports" / f"{run_id}.{ext}").unlink(missing_ok=True)
