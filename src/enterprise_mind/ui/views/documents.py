import streamlit as st

from enterprise_mind.ui import api
from enterprise_mind.ui.common import fmt_size, fmt_time, kb_selector
from enterprise_mind.ui.dialogs import chunks_dialog, confirm_delete_dialog, create_kb_dialog

st.title("文件管理")

left, mid, right = st.columns([6, 2, 1], vertical_alignment="bottom")
with left:
    kb = kb_selector()
with mid:
    if st.button("新增知識庫", icon=":material/add:", width="stretch"):
        create_kb_dialog()
if kb is None:
    st.info("還沒有知識庫，先建立一個吧。", icon=":material/info:")
    st.stop()
with right, st.popover("", icon=":material/more_vert:", width="stretch", help="知識庫操作"):
    if st.button("整個知識庫重新處理", icon=":material/refresh:", width="stretch"):
        api.post(f"/knowledge-bases/{kb['id']}/reindex")
        st.toast("已排入重新處理", icon=":material/refresh:")
    if st.button("刪除知識庫", icon=":material/delete:", width="stretch"):
        confirm_delete_dialog(
            "知識庫", kb["name"], f"/knowledge-bases/{kb['id']}", "selected_kb_id"
        )

info = f"建立者 {kb['created_by']} · {fmt_time(kb['created_at'])}"
st.caption(f"{kb['description']} · {info}" if kb.get("description") else info)


def _signature(docs: list[dict]) -> list:
    return [(d["id"], d["status"], d.get("progress")) for d in docs]


@st.fragment(run_every=2)
def watch_processing(kb_id: str, signature: list) -> None:
    """有文件處理中時，每 2 秒檢查一次；狀態有變化才重畫整頁（不會打斷正在操作的對話框）。"""
    try:
        docs = api.get(f"/knowledge-bases/{kb_id}/documents")
    except api.ApiError:
        return
    if _signature(docs) != signature:
        st.rerun(scope="app")


def documents_panel(kb: dict) -> None:
    try:
        all_docs = api.get(f"/knowledge-bases/{kb['id']}/documents")
    except api.ApiError as exc:
        st.error(str(exc))
        return
    if any(d["status"] in api.PROCESSING for d in all_docs):
        watch_processing(kb["id"], _signature(all_docs))

    processing = [d for d in all_docs if d["status"] in api.PROCESSING]
    failed = [d for d in all_docs if d["status"] == "failed"]
    ready = [d for d in all_docs if d["status"] == "ready"]
    m = st.columns(4)
    m[0].metric("文件", len(all_docs), border=True)
    m[1].metric("可查詢", len(ready), border=True)
    m[2].metric("處理中", len(processing), border=True)
    m[3].metric("失敗", len(failed), border=True)

    filt = st.segmented_control(
        "篩選",
        ["全部", "可查詢", "處理中", "失敗"],
        default="全部",
        label_visibility="collapsed",
        key="doc_filter",
    )

    docs = {"可查詢": ready, "處理中": processing, "失敗": failed}.get(filt or "全部", all_docs)
    if not docs:
        st.info("沒有符合的文件。", icon=":material/inbox:")
        return

    def dash(v) -> str:
        return "—" if v in (None, 0) else str(v)

    event = st.dataframe(
        [
            {
                "檔名": d["filename"],
                "狀態": api.status_text(d),
                "頁數": dash(d["num_pages"]),
                "切塊": dash(d["num_chunks"]),
                "OCR 頁": dash(d["ocr_pages"]),
                "大小": fmt_size(d["size_bytes"]),
                "上傳者": d["uploaded_by"],
                "更新時間": fmt_time(d["updated_at"]),
            }
            for d in docs
        ],
        hide_index=True,
        width="stretch",
        on_select="rerun",
        selection_mode="single-row",
        key="doc_table",
        column_config={"檔名": st.column_config.TextColumn(width="large")},
    )
    rows = event.selection.rows if event and event.selection else []
    if not rows:
        st.caption(":material/touch_app: 點選表格中的一列，可以檢視切塊、重新處理或刪除。")
        return

    doc = docs[rows[0]]
    with st.container(border=True):
        st.markdown(f"**{doc['filename']}**　{api.status_text(doc)}")
        if doc["error"]:
            st.error(doc["error"], icon=":material/error:")
        a, b, c = st.columns(3)
        if a.button(
            "檢視切塊",
            icon=":material/view_agenda:",
            width="stretch",
            disabled=doc["status"] != "ready",
        ):
            chunks_dialog(doc)
        if b.button(
            "重新處理",
            icon=":material/refresh:",
            width="stretch",
            disabled=doc["status"] in api.PROCESSING - {"queued"},
        ):
            try:
                api.post(f"/documents/{doc['id']}/reindex")
                st.toast(f"已將 {doc['filename']} 排入重新處理", icon=":material/refresh:")
            except api.ApiError as exc:
                st.error(str(exc))
        if c.button("刪除", icon=":material/delete:", width="stretch"):
            confirm_delete_dialog("文件", doc["filename"], f"/documents/{doc['id']}")


documents_panel(kb)
