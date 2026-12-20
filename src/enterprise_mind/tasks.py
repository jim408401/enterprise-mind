"""Huey 背景任務（SQLite 佇列，不需額外服務）。

啟動 worker：uv run huey_consumer enterprise_mind.tasks.huey -w 1
"""

from __future__ import annotations

import logging

from huey import SqliteHuey

from .config import get_settings
from .ingest import ingest_document
from .services import get_services

_settings = get_settings()

huey = SqliteHuey(
    name="enterprise-mind",
    filename=str(_settings.huey_db_path),
    immediate=_settings.huey_immediate,
)

log = logging.getLogger(__name__)


@huey.task()
def ingest_task(doc_id: str) -> int:
    return ingest_document(doc_id, get_services())


def enqueue_ingest(doc_id: str) -> None:
    ingest_task(doc_id)


@huey.task()
def eval_task(run_id: str) -> None:
    from .evaluation.runner import run_job

    run_job(run_id, get_services())


def enqueue_eval(run_id: str) -> None:
    eval_task(run_id)
