"""Score answer quality with RAGAS; the judge model also runs on local Ollama (OpenAI-compatible /v1), no external API.

Requires the optional extra: uv sync --extra eval
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from ..config import Settings
from ..labels import METRIC_LABELS

log = logging.getLogger(__name__)

METRICS: dict[str, str] = dict(METRIC_LABELS["en"])


class RagasUnavailable(RuntimeError):
    pass


@dataclass
class RagasSample:
    question: str
    response: str
    contexts: list[str]
    reference: str = ""


def _build(settings: Settings):
    os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")  # disable RAGAS telemetry; stay offline
    try:
        import instructor
        from openai import AsyncOpenAI
        from ragas.embeddings import OpenAIEmbeddings
        from ragas.llms import llm_factory
        from ragas.metrics.collections import (
            AnswerRelevancy,
            ContextPrecisionWithReference,
            ContextRecall,
            Faithfulness,
        )
    except ImportError as exc:  # pragma: no cover - depends on installed extras
        raise RagasUnavailable("RAGAS is not installed; run `uv sync --extra eval`") from exc

    base_url = settings.ollama_base_url.rstrip("/") + "/v1"
    client = AsyncOpenAI(base_url=base_url, api_key="ollama", timeout=settings.ollama_timeout)
    mode = getattr(instructor.Mode, settings.eval_judge_mode.upper())
    llm = llm_factory(
        settings.eval_judge_model or settings.llm_model,
        client=client,
        mode=mode,
        temperature=0.0,
        max_tokens=2048,
    )
    emb = OpenAIEmbeddings(client=client, model=settings.embed_model)
    return {
        "faithfulness": Faithfulness(llm=llm),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=emb, strictness=1),
        "context_precision": ContextPrecisionWithReference(llm=llm),
        "context_recall": ContextRecall(llm=llm),
    }


async def _score_one(metrics: dict, s: RagasSample) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for name, metric in metrics.items():
        try:
            if name == "faithfulness":
                r = await metric.ascore(
                    user_input=s.question, response=s.response, retrieved_contexts=s.contexts
                )
            elif name == "answer_relevancy":
                r = await metric.ascore(user_input=s.question, response=s.response)
            elif not s.reference:
                out[name] = None
                continue
            elif name == "context_precision":
                r = await metric.ascore(
                    user_input=s.question, reference=s.reference, retrieved_contexts=s.contexts
                )
            else:
                r = await metric.ascore(
                    user_input=s.question, retrieved_contexts=s.contexts, reference=s.reference
                )
            v = r.value
            out[name] = float(v) if v is not None else None
        except Exception as exc:  # noqa: BLE001 - one failed metric does not affect the rest
            log.warning("RAGAS %s failed: %s", name, exc)
            out[name] = None
    return out


def score_samples(
    settings: Settings,
    samples: Sequence[RagasSample],
    on_progress: Callable[[str], None] | None = None,
    metrics: dict | None = None,
) -> list[dict[str, float | None]]:
    """Score one item at a time (keeps memory use low with local models)."""
    progress = on_progress or (lambda _m: None)
    metrics = metrics if metrics is not None else _build(settings)

    async def run() -> list[dict[str, float | None]]:
        results = []
        for i, s in enumerate(samples, start=1):
            progress(f"RAGAS scoring {i}/{len(samples)}")
            results.append(await _score_one(metrics, s))
        return results

    return asyncio.run(run())
