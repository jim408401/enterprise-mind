"""Background job runner.

With a Qdrant server the worker runs as its own process (`enterprise-mind worker`).
With embedded Qdrant storage only one process may open the storage, so the API
process runs the worker in a thread instead.
"""

from __future__ import annotations

import logging

from huey.consumer import Consumer

log = logging.getLogger(__name__)


class _ThreadConsumer(Consumer):
    def _set_signal_handlers(self) -> None:  # signals can only be set from the main thread
        pass


_consumer: _ThreadConsumer | None = None


def requeue_interrupted() -> None:
    """Jobs that were running when the worker stopped are queued again."""
    from .evaluation.runner import recover_interrupted_runs
    from .ingest import recover_interrupted
    from .services import get_services
    from .tasks import enqueue_eval, enqueue_ingest

    svc = get_services()
    for doc_id in recover_interrupted(svc):
        log.info("Re-queued interrupted document %s", doc_id)
        enqueue_ingest(doc_id)
    for run_id in recover_interrupted_runs(svc):
        log.info("Re-queued interrupted evaluation %s", run_id)
        enqueue_eval(run_id)


def start_embedded(workers: int = 1) -> None:
    global _consumer
    if _consumer is not None:
        return
    from .tasks import huey

    requeue_interrupted()
    _consumer = _ThreadConsumer(huey, workers=workers, worker_type="thread")
    _consumer.start()
    log.info("Background worker started inside the API process")


def stop_embedded() -> None:
    global _consumer
    if _consumer is not None:
        _consumer.stop(graceful=True)
        _consumer = None
