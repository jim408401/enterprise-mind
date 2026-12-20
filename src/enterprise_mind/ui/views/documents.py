import streamlit as st

from enterprise_mind.ui import api
from enterprise_mind.ui.common import fmt_size, fmt_time, kb_selector

st.title("🗂️ 文件管理")

kb = kb_selector()
if kb is None:
    st.stop()

if kb.get("description"):
    st.caption(kb["description"])
st.caption(f"建立者 {kb['created_by']} · {fmt_time(kb['created_at'])}")

status_opts = {"全部": None, **{v: k for k, v in api.STATUS_LABEL.items()}}
c1, c2, c3 = st.columns([2, 1, 1])
status_choice = c1.selectbox("狀態篩選", list(status_opts))
if c2.button("🔄 整個知識庫重新索引", width="stretch"):
    try:
        api.post(f"/knowledge-bases/{kb['id']}/reindex")
        st.toast("已排入重新索引")
    except api.ApiError as exc:
        st.error(str(exc))
with c3.popover("🗑️ 刪除知識庫", width="stretch"):
    st.warning(f"會刪除「{kb['name']}」及其所有文件與向量，無法復原。")
    if st.button("確認刪除", type="primary", key="del_kb"):
        try:
            api.delete(f"/knowledge-bases/{kb['id']}")
            st.session_state.pop("selected_kb_id", None)
            st.rerun()
        except api.ApiError as exc:
            st.error(str(exc))

try:
    docs = api.get(f"/knowledge-bases/{kb['id']}/documents", status=status_opts[status_choice])
except api.ApiError as exc:
    st.error(str(exc))
    st.stop()

if not docs:
    st.info("沒有符合的文件。")
    st.stop()

st.dataframe(
    [
        {
            "檔名": d["filename"],
            "狀態": api.STATUS_LABEL.get(d["status"], d["status"]),
            "頁數": d["num_pages"],
            "Chunks": d["num_chunks"],
            "OCR 頁": d["ocr_pages"],
            "大小": fmt_size(d["size_bytes"]),
            "上傳者": d["uploaded_by"],
            "更新時間": fmt_time(d["updated_at"]),
        }
        for d in docs
    ],
    hide_index=True,
    width="stretch",
)
if any(d["status"] in api.PROCESSING for d in docs):
    st.caption("有文件處理中，重新整理頁面可看到最新狀態。")

st.subheader("文件操作")
by_label = {f"{d['filename']}（{api.STATUS_LABEL.get(d['status'], d['status'])}）": d for d in docs}
doc = by_label[st.selectbox("選擇文件", list(by_label))]

if doc["error"]:
    st.error(doc["error"])

a1, a2 = st.columns(2)
if a1.button("🔄 重新索引", width="stretch", disabled=doc["status"] in api.PROCESSING - {"queued"}):
    try:
        api.post(f"/documents/{doc['id']}/reindex")
        st.toast(f"已將 {doc['filename']} 排入重新索引")
        st.rerun()
    except api.ApiError as exc:
        st.error(str(exc))
with a2.popover("🗑️ 刪除文件", width="stretch"):
    st.warning(f"刪除「{doc['filename']}」及其向量？")
    if st.button("確認刪除", type="primary", key="del_doc"):
        try:
            api.delete(f"/documents/{doc['id']}")
            st.rerun()
        except api.ApiError as exc:
            st.error(str(exc))

if doc["status"] == "ready":
    with st.expander(f"檢視切塊結果（{doc['num_chunks']} 塊）"):
        try:
            chunks = api.get(f"/documents/{doc['id']}/chunks")
        except api.ApiError as exc:
            st.error(str(exc))
            chunks = []
        for c in chunks:
            loc = []
            if c.get("sheet"):
                loc.append(f"工作表 {c['sheet']}")
            elif c.get("page_start"):
                loc.append(
                    f"第 {c['page_start']} 頁"
                    if c["page_start"] == c.get("page_end")
                    else f"第 {c['page_start']}–{c['page_end']} 頁"
                )
            if c.get("section"):
                loc.append(c["section"])
            tags = " ".join(f"`{k}`" for k in c.get("kinds", [])) + (
                " `OCR`" if c.get("ocr") else ""
            )
            st.markdown(f"**#{c['chunk_index']}** {' · '.join(loc)} {tags}")
            st.text(c["text"])
            st.divider()
