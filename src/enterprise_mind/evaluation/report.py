"""Evaluation reports: JSON (for code and the UI) and Markdown (for people, in English or Chinese)."""

from __future__ import annotations

import json
from pathlib import Path

from ..labels import metric_label, mode_label, norm_lang, strategy_label
from .modes import best_mode
from .ragas_eval import METRICS

_T = {
    "en": {
        "title": "Evaluation report: {name}",
        "time": "Time",
        "items": "Questions",
        "chunking_cfg": "Chunking: {strategy}, {size} chars, overlap {overlap}",
        "off": "off",
        "mode": "Retrieval mode",
        "latency": "Avg latency",
        "retrieval": "Retrieval ({n} questions)",
        "vs_dense": "Compared with dense retrieval alone, {label} moves Hit@5 from {d5} to {h5} "
        "and MRR from {dm} to {hm}.",
        "chunking": "Chunking strategies ({docs} documents, {size}-char chunks)",
        "strategy_cols": "| Strategy | Chunks | Avg chars | Hit@1 | Hit@5 | MRR@10 |",
        "same_mode": "All rows use {mode}; only the chunking strategy changes.",
        "answers": "Answers ({n} questions: {pos} answerable, {neg} unanswerable)",
        "metric": "Metric",
        "value": "Value",
        "answer_rate": "Answer rate (answerable questions not wrongly declined)",
        "refusal": "Refusal accuracy (unanswerable questions declined)",
        "citation": "Citation rate (answers with sources)",
        "context_hit": "Evidence in context (reference evidence reached the LLM)",
        "avg_time": "Avg answer time",
        "seconds": "s",
        "errors": "{n} questions failed with an error.",
    },
    "zh-TW": {
        "title": "評測報告：{name}",
        "time": "時間",
        "items": "題數",
        "chunking_cfg": "切塊：{strategy}，{size} 字，重疊 {overlap}",
        "off": "未啟用",
        "mode": "檢索方式",
        "latency": "平均耗時",
        "retrieval": "檢索評測（{n} 題）",
        "vs_dense": "與只用向量檢索相比，{label}的 Hit@5 從 {d5} 變為 {h5}，MRR 從 {dm} 變為 {hm}。",
        "chunking": "Chunking 策略比較（{docs} 份文件，chunk {size} 字）",
        "strategy_cols": "| 策略 | 塊數 | 平均字數 | Hit@1 | Hit@5 | MRR@10 |",
        "same_mode": "檢索方式皆為{mode}，只改變切塊策略。",
        "answers": "回答評測（{n} 題：有答案 {pos}、無答案 {neg}）",
        "metric": "指標",
        "value": "數值",
        "answer_rate": "作答率（有答案的題目沒有誤答找不到）",
        "refusal": "拒答正確率（無答案的題目回答找不到）",
        "citation": "引用率（作答時附上來源）",
        "context_hit": "原文出處命中率（送進 LLM 的資料含標準答案出處）",
        "avg_time": "平均回答時間",
        "seconds": " 秒",
        "errors": "有 {n} 題回答時發生錯誤。",
    },
}


def _pct(v) -> str:
    return "—" if v is None else f"{v * 100:.1f}%"


def _num(v, digits: int = 3) -> str:
    return "—" if v is None else f"{v:.{digits}f}"


def _retrieval_table(modes: list[dict], lang: str) -> list[str]:
    t = _T[lang]
    lines = [
        f"| {t['mode']} | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 | {t['latency']} |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for m in modes:
        lines.append(
            f"| {mode_label(m['mode'], lang)} | {_pct(m['hit@1'])} | {_pct(m['hit@3'])} | "
            f"{_pct(m['hit@5'])} | {_pct(m['hit@10'])} | {_num(m['mrr@10'])} | "
            f"{m['latency_ms']:.0f} ms |"
        )
    return lines


def to_markdown(report: dict, lang: str = "en") -> str:
    lang = norm_lang(lang)
    t = _T[lang]
    cfg = report.get("config", {})
    out = [
        f"# {t['title'].format(name=report.get('testset', ''))}",
        "",
        f"- {t['time']}: {report.get('created_at', '')}",
        f"- {t['items']}: {report.get('items', 0)}",
        f"- LLM: {cfg.get('llm_model')} · Embedding: {cfg.get('embed_model')} · "
        f"Reranker: {cfg.get('reranker_model') or t['off']}",
        "- "
        + t["chunking_cfg"].format(
            strategy=strategy_label(cfg.get("chunk_strategy") or "", lang),
            size=cfg.get("chunk_size"),
            overlap=cfg.get("chunk_overlap"),
        ),
        "",
    ]

    ret = report.get("retrieval")
    if ret:
        out += [
            f"## {t['retrieval'].format(n=ret['n'])}",
            "",
            *_retrieval_table(ret["modes"], lang),
        ]
        out.append("")
        by = {m["mode"]: m for m in ret["modes"]}
        h = best_mode(ret["modes"])
        if "dense" in by and h["mode"] != "dense":
            d = by["dense"]
            out.append(
                "> "
                + t["vs_dense"].format(
                    label=mode_label(h["mode"], lang),
                    d5=_pct(d["hit@5"]),
                    h5=_pct(h["hit@5"]),
                    dm=_num(d["mrr@10"]),
                    hm=_num(h["mrr@10"]),
                )
            )
            out.append("")

    ch = report.get("chunking")
    if ch:
        out += [
            f"## {t['chunking'].format(docs=ch['documents'], size=ch['chunk_size'])}",
            "",
            t["strategy_cols"],
            "| --- | --- | --- | --- | --- | --- |",
        ]
        used = ""
        for st in ch["strategies"]:
            m = best_mode(st["retrieval"]["modes"])
            used = mode_label(m["mode"], lang)
            out.append(
                f"| {strategy_label(st['strategy'], lang)} | {st['chunks']} | {st['avg_chars']} | "
                f"{_pct(m['hit@1'])} | {_pct(m['hit@5'])} | {_num(m['mrr@10'])} |"
            )
        out += ["", f"> {t['same_mode'].format(mode=used)}", ""]

    ans = report.get("answers")
    if ans:
        s = ans["summary"]
        out += [
            f"## {t['answers'].format(n=s['n'], pos=s['answerable'], neg=s['unanswerable'])}",
            "",
            f"| {t['metric']} | {t['value']} |",
            "| --- | --- |",
            f"| {t['answer_rate']} | {_pct(s.get('answer_rate'))} |",
            f"| {t['refusal']} | {_pct(s.get('refusal_accuracy'))} |",
            f"| {t['citation']} | {_pct(s.get('citation_rate'))} |",
            f"| {t['context_hit']} | {_pct(s.get('context_hit_rate'))} |",
            f"| {t['avg_time']} | {_num(s.get('avg_latency_s'), 1)}{t['seconds']} |",
        ]
        if s.get("ragas") is not None:
            for key in METRICS:
                out.append(f"| RAGAS {metric_label(key, lang)} | {_num(s['ragas'].get(key))} |")
        out.append("")
        if s.get("ragas_note"):
            out += [f"> {s['ragas_note']}", ""]
        if s.get("errors"):
            out += [f"> {t['errors'].format(n=s['errors'])}", ""]
    return "\n".join(out)


def save_report(eval_dir: Path, run_id: str, report: dict) -> Path:
    folder = eval_dir / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{run_id}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (folder / f"{run_id}.md").write_text(to_markdown(report), encoding="utf-8")
    return path


def load_report(eval_dir: Path, run_id: str) -> dict | None:
    path = eval_dir / "reports" / f"{run_id}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
