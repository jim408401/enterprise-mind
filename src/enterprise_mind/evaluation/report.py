"""評測報告：存成 JSON（給程式與前端）與 Markdown（給人看、可貼進履歷或簡報）。"""

from __future__ import annotations

import json
from pathlib import Path

from .modes import best_mode
from .ragas_eval import METRICS


def _pct(v) -> str:
    return "—" if v is None else f"{v * 100:.1f}%"


def _num(v, digits: int = 3) -> str:
    return "—" if v is None else f"{v:.{digits}f}"


def _retrieval_table(modes: list[dict]) -> list[str]:
    lines = [
        "| 檢索方式 | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 | 平均耗時 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for m in modes:
        lines.append(
            f"| {m['label']} | {_pct(m['hit@1'])} | {_pct(m['hit@3'])} | {_pct(m['hit@5'])} | "
            f"{_pct(m['hit@10'])} | {_num(m['mrr@10'])} | {m['latency_ms']:.0f} ms |"
        )
    return lines


def to_markdown(report: dict) -> str:
    cfg = report.get("config", {})
    out = [
        f"# 評測報告：{report.get('testset', '')}",
        "",
        f"- 時間：{report.get('created_at', '')}",
        f"- 題數：{report.get('items', 0)}",
        f"- LLM：{cfg.get('llm_model')}　Embedding：{cfg.get('embed_model')}　"
        f"Reranker：{cfg.get('reranker_model') or '未啟用'}",
        f"- 切塊：{cfg.get('chunk_strategy')}，{cfg.get('chunk_size')} 字，重疊 {cfg.get('chunk_overlap')}",
        "",
    ]

    ret = report.get("retrieval")
    if ret:
        out += [f"## 檢索評測（{ret['n']} 題）", "", *_retrieval_table(ret["modes"]), ""]
        by = {m["mode"]: m for m in ret["modes"]}
        h = best_mode(ret["modes"])
        if "dense" in by and h["mode"] != "dense":
            d = by["dense"]
            out.append(
                f"> 與只用向量檢索相比，{h['label']}的 Hit@5 從 {_pct(d['hit@5'])} "
                f"變為 {_pct(h['hit@5'])}，MRR 從 {_num(d['mrr@10'])} 變為 {_num(h['mrr@10'])}。"
            )
            out.append("")

    ch = report.get("chunking")
    if ch:
        out += [
            f"## Chunking 策略比較（{ch['documents']} 份文件，chunk {ch['chunk_size']} 字）",
            "",
            "| 策略 | 塊數 | 平均字數 | Hit@1 | Hit@5 | MRR@10 |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        mode_label = ""
        for st in ch["strategies"]:
            m = best_mode(st["retrieval"]["modes"])
            mode_label = m["label"]
            out.append(
                f"| {st['label']} | {st['chunks']} | {st['avg_chars']} | {_pct(m['hit@1'])} | "
                f"{_pct(m['hit@5'])} | {_num(m['mrr@10'])} |"
            )
        out += ["", f"> 檢索方式皆為{mode_label}，只改變切塊策略。", ""]

    ans = report.get("answers")
    if ans:
        s = ans["summary"]
        out += [
            f"## 回答評測（{s['n']} 題：有答案 {s['answerable']}、無答案 {s['unanswerable']}）",
            "",
            "| 指標 | 數值 |",
            "| --- | --- |",
            f"| 作答率（有答案的題目沒有誤答找不到） | {_pct(s.get('answer_rate'))} |",
            f"| 拒答正確率（無答案的題目回答找不到） | {_pct(s.get('refusal_accuracy'))} |",
            f"| 引用率（作答時附上來源） | {_pct(s.get('citation_rate'))} |",
            f"| 原文出處命中率（送進 LLM 的資料含標準答案出處） | {_pct(s.get('context_hit_rate'))} |",
            f"| 平均回答時間 | {_num(s.get('avg_latency_s'), 1)} 秒 |",
        ]
        for key, label in METRICS.items():
            v = (s.get("ragas") or {}).get(key)
            if s.get("ragas") is not None:
                out.append(f"| RAGAS {label} | {_num(v)} |")
        out.append("")
        if s.get("ragas_note"):
            out += [f"> {s['ragas_note']}", ""]
        if s.get("errors"):
            out += [f"> 有 {s['errors']} 題回答時發生錯誤。", ""]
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
