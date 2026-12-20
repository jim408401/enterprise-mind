from __future__ import annotations

import re
from datetime import datetime

import streamlit as st

from . import api


def current_user() -> str:
    return st.session_state.get("user") or "anonymous"


def fmt_time(iso: str) -> str:
    try:
        return datetime.fromisoformat(iso).astimezone().strftime("%Y-%m-%d %H:%M")
    except (TypeError, ValueError):
        return iso or ""


def fmt_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def kb_selector(label: str = "知識庫", key: str = "kb") -> dict | None:
    """知識庫下拉選單；沒有知識庫時提示先建立。"""
    try:
        kbs = api.list_kbs()
    except api.ApiError as exc:
        st.error(str(exc))
        return None
    if not kbs:
        st.info("還沒有任何知識庫，請先到「上傳文件」頁建立。")
        return None
    names = {f"{k['name']}（{k['document_count']} 份）": k for k in kbs}
    ids = [k["id"] for k in kbs]
    remembered = st.session_state.get("selected_kb_id")
    index = ids.index(remembered) if remembered in ids else 0
    choice = st.selectbox(label, list(names), index=index, key=key)
    kb = names[choice]
    st.session_state["selected_kb_id"] = kb["id"]
    return kb


def render_sources(sources: list[dict], cited: list[int]) -> None:
    if not sources:
        return
    cited_set = set(cited)
    ordered = sorted(sources, key=lambda s: (s["n"] not in cited_set, s["n"]))
    with st.expander(f"📚 參考來源（引用 {len(cited_set)} / 檢索 {len(sources)}）"):
        for s in ordered:
            mark = "✅" if s["n"] in cited_set else "▫️"
            score = s.get("rerank_score")
            score_txt = f" · 相關度 {score:.2f}" if score is not None else ""
            st.markdown(f"{mark} **[{s['n']}] {s['label']}**{score_txt}")
            text = s["text"] if len(s["text"]) <= 600 else s["text"][:600] + "…"
            # 片段裡的 Markdown 標題改成粗體，避免在來源區塊裡變成大標題
            st.caption(re.sub(r"(?m)^#{1,6}\s+(.+)$", r"**\1**", text))
