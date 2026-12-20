import streamlit as st

from enterprise_mind.ui import api
from enterprise_mind.ui.common import current_user, fmt_size, kb_selector
from enterprise_mind.ui.dialogs import create_kb_dialog
from enterprise_mind.ui.i18n import t

st.title(t("Upload"))
st.caption(
    t(
        "PDF, Word, Excel and images. Scans and images are OCRed automatically; "
        "documents become searchable once processed."
    )
)

left, right = st.columns([4, 1], vertical_alignment="bottom")
with left:
    kb = kb_selector(t("Upload to"))
with right:
    if st.button(t("New knowledge base"), icon=":material/add:", width="stretch"):
        create_kb_dialog()

if kb is None:
    st.info(
        t('No knowledge base yet. Create one first, e.g. "HR" or "IT".'), icon=":material/info:"
    )
    st.stop()

files = st.file_uploader(
    t("Drag and drop or browse files (multiple allowed)"),
    type=["pdf", "docx", "xlsx", "png", "jpg", "jpeg"],
    accept_multiple_files=True,
    key=f"uploader_{st.session_state.get('upload_round', 0)}",
)

if st.button(
    t("Upload {n} files", n=len(files)) if files else t("Upload"),
    type="primary",
    icon=":material/cloud_upload:",
    disabled=not files,
):
    with st.spinner(t("Uploading {n} files…", n=len(files))):
        try:
            results = api.upload(kb["id"], files, current_user())
        except api.ApiError as exc:
            st.error(str(exc))
            results = []
    if results:
        st.session_state["last_upload"] = results
        st.session_state["upload_round"] = st.session_state.get("upload_round", 0) + 1
        added = sum(r["action"] in ("created", "updated", "requeued") for r in results)
        st.toast(
            t("Added {n} files; processing in the background", n=added),
            icon=":material/cloud_done:",
        )
        st.rerun()

if results := st.session_state.get("last_upload"):
    with st.container(border=True):
        st.markdown(f"**{t('Last upload')}**")
        for r in results:
            size = fmt_size(r["document"]["size_bytes"]) if r.get("document") else ""
            msg = f" · {r['message']}" if r["message"] else ""
            st.markdown(f"{api.action_text(r['action'])}　{r['filename']} :gray[{size}{msg}]")


@st.fragment(run_every=3)
def processing_status(kb_id: str) -> None:
    """Refresh the status of processing documents every 3 seconds."""
    try:
        docs = api.get(f"/knowledge-bases/{kb_id}/documents")
    except api.ApiError as exc:
        st.error(str(exc))
        return
    active = [d for d in docs if d["status"] in api.PROCESSING]
    failed = [d for d in docs if d["status"] == "failed"]
    ready = sum(d["status"] == "ready" for d in docs)

    st.subheader(t("Processing"))
    if not active and not failed:
        st.success(
            t('Nothing processing. "{kb}" has {n} searchable documents.', kb=kb["name"], n=ready),
            icon=":material/task_alt:",
        )
        return
    if active:
        st.progress(
            ready / max(len(docs), 1), text=t("{done} / {total} done", done=ready, total=len(docs))
        )
        for d in active:
            st.markdown(f"{api.status_text(d)}　{d['filename']}")
    for d in failed:
        st.error(
            t(
                "**{file}**: {err} (re-process it from Documents)",
                file=d["filename"],
                err=d["error"],
            ),
            icon=":material/error:",
        )


processing_status(kb["id"])
