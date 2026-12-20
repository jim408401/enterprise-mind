import streamlit as st

from enterprise_mind.ui import api
from enterprise_mind.ui.common import current_user, fmt_size, kb_selector
from enterprise_mind.ui.dialogs import create_kb_dialog

st.title("上傳文件")
st.caption("支援 PDF、Word、Excel 與圖片。掃描檔與圖片會自動 OCR，處理完成後就能在知識問答中查詢。")

left, right = st.columns([4, 1], vertical_alignment="bottom")
with left:
    kb = kb_selector("上傳到")
with right:
    if st.button("新增知識庫", icon=":material/add:", width="stretch"):
        create_kb_dialog()

if kb is None:
    st.info("還沒有知識庫，先建立一個吧，例如「人資」或「IT」。", icon=":material/info:")
    st.stop()

files = st.file_uploader(
    "拖曳或選擇檔案（可一次選多個）",
    type=["pdf", "docx", "xlsx", "png", "jpg", "jpeg"],
    accept_multiple_files=True,
    key=f"uploader_{st.session_state.get('upload_round', 0)}",
)

if st.button(
    f"上傳 {len(files)} 個檔案" if files else "上傳",
    type="primary",
    icon=":material/cloud_upload:",
    disabled=not files,
):
    with st.spinner(f"上傳 {len(files)} 個檔案…"):
        try:
            results = api.upload(kb["id"], files, current_user())
        except api.ApiError as exc:
            st.error(str(exc))
            results = []
    if results:
        st.session_state["last_upload"] = results
        st.session_state["upload_round"] = st.session_state.get("upload_round", 0) + 1
        added = sum(r["action"] in ("created", "updated", "requeued") for r in results)
        st.toast(f"已加入 {added} 個檔案，背景處理中", icon=":material/cloud_done:")
        st.rerun()

if results := st.session_state.get("last_upload"):
    with st.container(border=True):
        st.markdown("**上次上傳**")
        for r in results:
            size = fmt_size(r["document"]["size_bytes"]) if r.get("document") else ""
            msg = f" · {r['message']}" if r["message"] else ""
            st.markdown(
                f"{api.ACTION_LABEL.get(r['action'], r['action'])}　{r['filename']} :gray[{size}{msg}]"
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
    ready = sum(d["status"] == "ready" for d in docs)

    st.subheader("處理進度")
    if not active and not failed:
        st.success(
            f"沒有處理中的文件，「{kb['name']}」共有 {ready} 份文件可供查詢。",
            icon=":material/task_alt:",
        )
        return
    if active:
        st.progress(ready / max(len(docs), 1), text=f"已完成 {ready} / {len(docs)} 份")
        for d in active:
            st.markdown(f"{api.status_text(d)}　{d['filename']}")
    for d in failed:
        st.error(
            f"**{d['filename']}**：{d['error']}　（可到「文件管理」重新處理）",
            icon=":material/error:",
        )


processing_status(kb["id"])
