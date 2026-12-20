"""System endpoints: health, Ollama models, runtime settings and index status."""

from __future__ import annotations

import platform
import sys
import threading
import time
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ValidationError
from sqlalchemy import select

from .. import __version__
from ..config import EDITABLE, REINDEX_KEYS, REPARSE_KEYS, Settings, get_settings, reset_overrides
from ..config import save_overrides as _save
from ..db import Document, DocumentStatus, session_scope
from ..ingest import needs_reindex
from ..ollama import OllamaError, model_installed
from ..services import Services, get_services
from ..tasks import enqueue_ingest

router = APIRouter(tags=["System"])
Svc = Annotated[Services, Depends(get_services)]
Cfg = Annotated[Settings, Depends(get_settings)]


@router.get("/health")
def health(svc: Svc) -> dict:
    s = svc.settings
    result: dict = {"status": "ok", "version": __version__}
    try:
        installed = svc.ollama.ping()
        result["ollama"] = {
            "ok": True,
            "llm_model": model_installed(s.llm_model, installed),
            "vlm_model": model_installed(s.vlm_model, installed),
            "embed_model": model_installed(s.embed_model, installed),
        }
        if not all(result["ollama"][k] for k in ("llm_model", "vlm_model", "embed_model")):
            result["status"] = "degraded"
    except OllamaError as exc:
        result["ollama"] = {"ok": False, "error": str(exc)}
        result["status"] = "degraded"
    try:
        svc.vectors.client.get_collections()
        result["qdrant"] = {"ok": True, "mode": "local" if s.qdrant_local else s.qdrant_url}
    except Exception as exc:  # noqa: BLE001
        result["qdrant"] = {"ok": False, "error": str(exc)}
        result["status"] = "degraded"
    return result


# ---------------- Models ----------------


@router.get("/models")
def list_models(svc: Svc) -> list[dict]:
    try:
        return svc.ollama.list_models()
    except OllamaError as exc:
        raise HTTPException(503, f"Cannot reach Ollama: {exc}") from exc


class PullRequest(BaseModel):
    name: str


_pulls: dict[str, dict] = {}
_pulls_lock = threading.Lock()


def _run_pull(svc: Services, name: str) -> None:
    state = _pulls[name]
    try:
        for ev in svc.ollama.pull(name):
            total, done = ev.get("total"), ev.get("completed")
            with _pulls_lock:
                state["status"] = ev.get("status", state["status"])
                if total:
                    state["progress"] = (done or 0) / total
        with _pulls_lock:
            state.update(state="done", progress=1.0, finished=time.time())
    except OllamaError as exc:
        with _pulls_lock:
            state.update(state="failed", error=str(exc), finished=time.time())


@router.post("/models/pull", status_code=202)
def pull_model(req: PullRequest, svc: Svc) -> dict:
    name = req.name.strip()
    if not name:
        raise HTTPException(400, "Model name is required")
    with _pulls_lock:
        cur = _pulls.get(name)
        if cur and cur["state"] == "running":
            return cur
        _pulls[name] = {"name": name, "state": "running", "status": "starting", "progress": 0.0}
    threading.Thread(target=_run_pull, args=(svc, name), daemon=True).start()
    return _pulls[name]


@router.get("/models/pull")
def pull_status() -> list[dict]:
    now = time.time()
    with _pulls_lock:
        # finished downloads stay visible for 10 minutes
        for k in [k for k, v in _pulls.items() if v.get("finished", now) < now - 600]:
            del _pulls[k]
        return list(_pulls.values())


# ---------------- Settings ----------------


def _available_devices() -> list[str]:
    devices = ["auto", "cpu"]
    try:
        import torch

        if torch.cuda.is_available():
            devices.append("cuda")
        if torch.backends.mps.is_available():
            devices.append("mps")
    except Exception:  # noqa: BLE001
        pass
    return devices


def _stale_ids(cfg: Settings) -> list[str]:
    with session_scope(cfg.db_path) as db:
        docs = db.scalars(select(Document).where(Document.status == DocumentStatus.READY))
        return [d.id for d in docs if needs_reindex(d.index_config, cfg)]


def _settings_out(cfg: Settings) -> dict:
    return {
        "values": {k: getattr(cfg, k) for k in EDITABLE},
        "reindex_keys": list(REINDEX_KEYS),
        "reparse_keys": list(REPARSE_KEYS),
        "system": {
            "platform": f"{platform.system()} {platform.machine()}",
            "is_macos": sys.platform == "darwin",
            "devices": _available_devices(),
            "qdrant": "local" if cfg.qdrant_local else cfg.qdrant_url,
            "ollama_base_url": cfg.ollama_base_url,
            "data_dir": str(cfg.data_dir.resolve()),
        },
        "stale_documents": len(_stale_ids(cfg)),
    }


@router.get("/settings")
def read_settings(cfg: Cfg) -> dict:
    return _settings_out(cfg)


@router.put("/settings")
def update_settings(changes: dict[str, Any]) -> dict:
    try:
        cfg = _save(changes)
    except ValueError as exc:  # includes pydantic ValidationError
        msg = (
            "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
            if isinstance(exc, ValidationError)
            else str(exc)
        )
        raise HTTPException(422, msg) from exc
    return _settings_out(cfg)


@router.delete("/settings")
def reset_settings() -> dict:
    return _settings_out(reset_overrides())


@router.post("/reindex-stale", status_code=202)
def reindex_stale(cfg: Cfg) -> dict:
    """Re-index documents indexed with another embedding model or chunking."""
    ids = _stale_ids(cfg)
    with session_scope(cfg.db_path) as db:
        for d in db.scalars(select(Document).where(Document.id.in_(ids))):
            d.status, d.error = DocumentStatus.QUEUED, None
    for i in ids:
        enqueue_ingest(i)
    return {"queued": len(ids)}
