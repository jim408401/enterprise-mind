"""共用的對話框（新增知識庫、確認刪除、檢視切塊）。"""

from __future__ import annotations

import re

import streamlit as st

from . import api
from .common import current_user


@st.dialog("新增知識庫")
def create_kb_dialog() -> None:
    with st.form("new_kb", border=False):
        name = st.text_input("名稱", placeholder="例如：人資、IT、產品")
        desc = st.text_area("說明（選填）", placeholder="這個知識庫放哪些文件？", height=80)
        if st.form_submit_button("建立", type="primary", width="stretch"):
            if not name.strip():
                st.error("請輸入名稱")
                return
            try:
                kb = api.post(
                    "/knowledge-bases",
                    {"name": name.strip(), "description": desc, "created_by": current_user()},
                )
            except api.ApiError as exc:
                st.error(str(exc))
                return
            st.session_state["selected_kb_id"] = kb["id"]
            st.toast(f"已建立知識庫「{kb['name']}」", icon=":material/check:")
            st.rerun()


@st.dialog("確認刪除")
def confirm_delete_dialog(kind: str, name: str, path: str, after: str | None = None) -> None:
    st.markdown(f"確定要刪除{kind}「**{name}**」嗎？")
    st.caption("相關的檔案與向量也會一起刪除，無法復原。")
    left, right = st.columns(2)
    if left.button("取消", width="stretch"):
        st.rerun()
    if right.button("刪除", type="primary", icon=":material/delete:", width="stretch"):
        try:
            api.delete(path)
        except api.ApiError as exc:
            st.error(str(exc))
            return
        if after:
            st.session_state.pop(after, None)
        st.toast(f"已刪除「{name}」", icon=":material/delete:")
        st.rerun()


@st.dialog("切塊結果", width="large")
def chunks_dialog(doc: dict) -> None:
    st.caption(f"{doc['filename']} · 共 {doc['num_chunks']} 塊")
    try:
        chunks = api.get(f"/documents/{doc['id']}/chunks")
    except api.ApiError as exc:
        st.error(str(exc))
        return
    keyword = st.text_input("搜尋", placeholder="輸入關鍵字篩選", label_visibility="collapsed")
    if keyword:
        chunks = [c for c in chunks if keyword.lower() in c["text"].lower()]
        st.caption(f"符合 {len(chunks)} 塊")
    for c in chunks:
        loc = []
        if c.get("sheet"):
            loc.append(f"工作表 {c['sheet']}")
        elif c.get("page_start"):
            ps, pe = c["page_start"], c.get("page_end")
            loc.append(f"第 {ps} 頁" if ps == pe or not pe else f"第 {ps}–{pe} 頁")
        if c.get("section"):
            loc.append(c["section"])
        tags = " ".join(f":gray-badge[{k}]" for k in c.get("kinds", []))
        if c.get("ocr"):
            tags += " :orange-badge[OCR]"
        with st.container(border=True):
            st.markdown(f"**#{c['chunk_index']}** :gray[{' · '.join(loc)}] {tags}")
            # 標題降級成粗體，表格照常渲染
            st.markdown(re.sub(r"(?m)^#{1,6}\s+(.+)$", r"**\1**", c["text"]))
