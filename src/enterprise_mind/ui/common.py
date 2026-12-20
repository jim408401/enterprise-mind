from __future__ import annotations

import re
from datetime import datetime, timedelta

import streamlit as st

from . import api
from .i18n import t


def current_user() -> str:
    return st.session_state.get("user") or "anonymous"


def fmt_time(iso: str) -> str:
    try:
        return datetime.fromisoformat(iso).astimezone().strftime("%Y-%m-%d %H:%M")
    except (TypeError, ValueError):
        return iso or ""


def day_group(iso: str) -> str:
    """Group chat history: today / yesterday / previous 7 days / older."""
    try:
        d = datetime.fromisoformat(iso).astimezone().date()
    except (TypeError, ValueError):
        return t("Older")
    today = datetime.now().astimezone().date()
    if d == today:
        return t("Today")
    if d == today - timedelta(days=1):
        return t("Yesterday")
    if d > today - timedelta(days=7):
        return t("Previous 7 days")
    return t("Older")


def fmt_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def location(item: dict) -> str:
    """Localized "p. 3–4, Section" / "sheet X" for a source or chunk."""
    parts = []
    if item.get("sheet"):
        parts.append(t("sheet {name}", name=item["sheet"]))
    elif item.get("page_start"):
        ps, pe = item["page_start"], item.get("page_end")
        parts.append(t("p. {a}", a=ps) if not pe or pe == ps else t("pp. {a}–{b}", a=ps, b=pe))
    if item.get("section") and not item.get("sheet"):
        parts.append(item["section"])
    return " · ".join(parts)


def kb_selector(label: str | None = None, key: str = "kb", *, label_visibility: str = "visible"):
    """Knowledge-base dropdown that remembers the last choice. None when there are none."""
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
        label or t("Knowledge base"),
        ids,
        index=ids.index(remembered) if remembered in ids else 0,
        format_func=lambda i: t(
            "{name} ({n} documents)", name=by_id[i]["name"], n=by_id[i]["document_count"]
        ),
        key=key,
        label_visibility=label_visibility,
    )
    st.session_state["selected_kb_id"] = kb_id
    return by_id[kb_id]


def badge_citations(text: str) -> str:
    """Render [1], [2] in answers as small badges that match the source list."""
    return re.sub(r"\[(\d{1,2})\]", r" :blue-badge[\1]", text)


def _snippet(text: str, limit: int = 500) -> str:
    text = text if len(text) <= limit else text[:limit] + "…"
    # demote Markdown headings to bold so they do not become large titles
    return re.sub(r"(?m)^#{1,6}\s+(.+)$", r"**\1**", text)


def render_sources(sources: list[dict], cited: list[int], key: str) -> None:
    if not sources:
        return
    cited_set = set(cited)
    used = [s for s in sources if s["n"] in cited_set]
    others = [s for s in sources if s["n"] not in cited_set]
    title = (
        t("Sources ({n})", n=len(used)) if used else t("Retrieved passages ({n})", n=len(sources))
    )
    with st.expander(title, icon=":material/menu_book:"):
        for s in used or others:
            _source_item(s)
        show_more = (
            used
            and others
            and st.toggle(t("Show {n} more results", n=len(others)), key=f"more_{key}")
        )
        for s in others if show_more else []:
            _source_item(s, muted=True)


def _source_item(s: dict, muted: bool = False) -> None:
    score = s.get("rerank_score")
    score_txt = " · " + t("relevance {score}", score=f"{score:.2f}") if score is not None else ""
    head = f":blue-badge[{s['n']}] **{s['filename']}**"
    loc = location(s)
    st.markdown(
        f"{head}　:gray[{loc}{score_txt}]" if not muted else f":gray[{head} {loc}{score_txt}]"
    )
    st.caption(_snippet(s["text"]))
