import streamlit as st

from enterprise_mind.ui import api
from enterprise_mind.ui.common import current_user, fmt_size, kb_selector

st.title("📤 上傳文件")

with st.expander("➕ 建立新知識庫", expanded=False), st.form("new_kb", clear_on_submit=True):
    name = st.text_input("名稱", placeholder="例如：人資、IT、產品")
    desc = st.text_input("說明（選填）")
    if st.form_submit_button("建立") and name.strip():
        try:
            kb = api.post(
                "/knowledge-bases",
                {"name": name.strip(), "description": desc, "created_by": current_user()},
            )
            st.session_state["selected_kb_id"] = kb["id"]
            st.success(f"已建立知識庫「{kb['name']}」")
        except api.ApiError as exc:
            st.error(str(exc))

kb = kb_selector("上傳到哪個知識庫")
if kb is None:
    st.stop()

files = st.file_uploader(
    "拖曳或選擇檔案（可多檔）",
    type=["pdf", "docx", "xlsx", "png", "jpg", "jpeg"],
    accept_multiple_files=True,
    key=f"uploader_{st.session_state.get('upload_round', 0)}",
)

if st.button("開始上傳", type="primary", disabled=not files):
    with st.spinner(f"上傳 {len(files)} 個檔案…"):
        try:
            results = api.upload(kb["id"], files, current_user())
        except api.ApiError as exc:
            st.error(str(exc))
            results = []
    if results:
        st.session_state["last_upload"] = results
        st.session_state["upload_round"] = st.session_state.get("upload_round", 0) + 1
        st.rerun()

if results := st.session_state.get("last_upload"):
    st.subheader("上傳結果")
    st.dataframe(
        [
            {
                "檔名": r["filename"],
                "結果": api.ACTION_LABEL.get(r["action"], r["action"]),
                "說明": r["message"],
                "大小": fmt_size(r["document"]["size_bytes"]) if r.get("document") else "",
            }
            for r in results
        ],
        hide_index=True,
        width="stretch",
    )


@st.fragment(run_every=3)
def processing_status(kb_id: str) -> None:
    """每 3 秒更新一次處理中文件的狀態。"""
    try:
        docs = api.get(f"/knowledge-bases/{kb_id}/documents")
    except api.ApiError as exc:
        st.error(str(exc))
        return
    active = [d for d in docs if d["status"] in api.PROCESSING]
    failed = [d for d in docs if d["status"] == "failed"]
    st.subheader("處理進度")
    if not active and not failed:
        ready = sum(d["status"] == "ready" for d in docs)
        st.success(f"沒有處理中的文件，此知識庫共 {ready} 份文件可供問答。")
        return
    for d in active:
        st.write(f"{api.STATUS_LABEL[d['status']]}　{d['filename']}")
    if active:
        st.progress(
            sum(d["status"] == "ready" for d in docs) / max(len(docs), 1),
            text=f"處理中 {len(active)} 份",
        )
    for d in failed:
        st.error(f"{d['filename']}：{d['error']}（可到「文件管理」重新索引）")


processing_status(kb["id"])
