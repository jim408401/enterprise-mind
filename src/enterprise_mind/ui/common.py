from __future__ import annotations

import re
from datetime import datetime, timedelta

import streamlit as st

from . import api


def current_user() -> str:
    return st.session_state.get("user") or "anonymous"


def fmt_time(iso: str) -> str:
    try:
        return datetime.fromisoformat(iso).astimezone().strftime("%Y-%m-%d %H:%M")
    except (TypeError, ValueError):
        return iso or ""


def day_group(iso: str) -> str:
    """對話紀錄分組：今天／昨天／過去 7 天／更早。"""
    try:
        d = datetime.fromisoformat(iso).astimezone().date()
    except (TypeError, ValueError):
        return "更早"
    today = datetime.now().astimezone().date()
    if d == today:
        return "今天"
    if d == today - timedelta(days=1):
        return "昨天"
    if d > today - timedelta(days=7):
        return "過去 7 天"
    return "更早"


def fmt_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def kb_selector(label: str = "知識庫", key: str = "kb", *, label_visibility: str = "visible"):
    """知識庫下拉選單；記住上次選擇。沒有知識庫時回傳 None。"""
    try:
        kbs = api.list_kbs()
    except api.ApiError as exc:
        st.error(str(exc))
        return None
    if not kbs:
        return None
    by_id = {k["id"]: k for k in kbs}
    ids = list(by_id)
    remembered = st.session_state.get("selected_kb_id")
    kb_id = st.selectbox(
        label,
        ids,
        index=ids.index(remembered) if remembered in ids else 0,
        format_func=lambda i: f"{by_id[i]['name']}（{by_id[i]['document_count']} 份文件）",
        key=key,
        label_visibility=label_visibility,
    )
    st.session_state["selected_kb_id"] = kb_id
    return by_id[kb_id]


def badge_citations(text: str) -> str:
    """把回答中的 [1]、[2] 換成小徽章，比較容易對照下方來源。"""
    return re.sub(r"\[(\d{1,2})\]", r" :blue-badge[\1]", text)


def _snippet(text: str, limit: int = 500) -> str:
    text = text if len(text) <= limit else text[:limit] + "…"
    # 片段裡的 Markdown 標題改成粗體，避免在來源區塊裡變成大標題
    return re.sub(r"(?m)^#{1,6}\s+(.+)$", r"**\1**", text)


def render_sources(sources: list[dict], cited: list[int], key: str) -> None:
    if not sources:
        return
    cited_set = set(cited)
    used = [s for s in sources if s["n"] in cited_set]
    others = [s for s in sources if s["n"] not in cited_set]
    title = f"引用來源（{len(used)}）" if used else f"檢索到的資料（{len(sources)}）"
    with st.expander(title, icon=":material/menu_book:"):
        for s in used or others:
            _source_item(s)
        show_more = (
            used and others and st.toggle(f"顯示其他 {len(others)} 筆檢索結果", key=f"more_{key}")
        )
        for s in others if show_more else []:
            _source_item(s, muted=True)


def _source_item(s: dict, muted: bool = False) -> None:
    score = s.get("rerank_score")
    score_txt = f" · 相關度 {score:.2f}" if score is not None else ""
    head = f":blue-badge[{s['n']}] **{s['filename']}**"
    loc = s.get("location") or ""
    st.markdown(
        f"{head}　:gray[{loc}{score_txt}]" if not muted else f":gray[{head} {loc}{score_txt}]"
    )
    st.caption(_snippet(s["text"]))
