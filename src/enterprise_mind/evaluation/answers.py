"""回答評測：實際跑完整問答管線，計算拒答正確率、引用率，再交給 RAGAS 評分。"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from statistics import mean

from ..rag import RagEngine
from ..services import Services
from .matching import is_relevant
from .ragas_eval import METRICS, RagasSample, RagasUnavailable, score_samples
from .testset import TestItem

log = logging.getLogger(__name__)


def _avg(values) -> float | None:
    vals = [v for v in values if v is not None]
    return mean(vals) if vals else None


def evaluate_answers(
    services: Services,
    items: Sequence[TestItem],
    kb_ids: Sequence[str] | None,
    use_ragas: bool = True,
    on_progress: Callable[[str], None] | None = None,
    ragas_metrics: dict | None = None,
) -> dict:
    progress = on_progress or (lambda _m: None)
    engine = RagEngine(services)
    rows: list[dict] = []
    for i, it in enumerate(items, start=1):
        progress(f"產生回答 {i}/{len(items)}")
        t0 = time.perf_counter()
        try:
            ans = engine.answer(it.question, kb_ids=kb_ids)
        except Exception as exc:  # noqa: BLE001 - 單題失敗照樣記錄
            log.warning("回答失敗：%s", exc)
            rows.append({"id": it.id, "question": it.question, "error": str(exc)})
            continue
        rows.append(
            {
                "id": it.id,
                "question": it.question,
                "answerable": it.answerable,
                "reference": it.reference,
                "answer": ans.answer,
                "found": ans.found,
                "cited": ans.cited,
                "contexts": [s.text for s in ans.sources],
                "sources": [s.label for s in ans.sources],
                "evidence_retrieved": (
                    any(
                        is_relevant(it, {"text": s.text, "document_id": s.document_id})
                        for s in ans.sources
                    )
                    if it.evidence
                    else None
                ),
                "latency_s": round(time.perf_counter() - t0, 2),
            }
        )

    ok = [r for r in rows if "error" not in r]
    pos = [r for r in ok if r["answerable"]]
    neg = [r for r in ok if not r["answerable"]]
    answered = [r for r in pos if r["found"]]

    summary: dict = {
        "n": len(items),
        "errors": len(rows) - len(ok),
        "answerable": len(pos),
        "unanswerable": len(neg),
        # 有答案的題目，系統有作答（沒有誤答「找不到」）的比例
        "answer_rate": len(answered) / len(pos) if pos else None,
        # 沒答案的題目，系統正確回答「找不到」的比例
        "refusal_accuracy": sum(1 for r in neg if not r["found"]) / len(neg) if neg else None,
        # 有作答的回答中，至少附一個引用的比例
        "citation_rate": (
            sum(1 for r in answered if r["cited"]) / len(answered) if answered else None
        ),
        # 標準答案的原文出處，有出現在最後送進 LLM 的資料裡的比例
        "context_hit_rate": _avg(
            [
                1.0 if r["evidence_retrieved"] else 0.0
                for r in pos
                if r["evidence_retrieved"] is not None
            ]
        ),
        "avg_latency_s": _avg([r["latency_s"] for r in ok]),
    }

    ragas_note = None
    if use_ragas and answered:
        samples = [
            RagasSample(r["question"], r["answer"], r["contexts"], r["reference"]) for r in answered
        ]
        try:
            scores = score_samples(services.settings, samples, progress, ragas_metrics)
            for r, sc in zip(answered, scores, strict=True):
                r["ragas"] = sc
            summary["ragas"] = {m: _avg(r["ragas"].get(m) for r in answered) for m in METRICS}
        except RagasUnavailable as exc:
            ragas_note = str(exc)
        except Exception as exc:  # noqa: BLE001
            log.exception("RAGAS 評分失敗")
            ragas_note = f"RAGAS 評分失敗：{exc}"
    elif use_ragas:
        ragas_note = "沒有可評分的回答（所有題目都回答找不到）"
    if ragas_note:
        summary["ragas_note"] = ragas_note
    return {"summary": summary, "rows": rows}
