import streamlit as st

from enterprise_mind.ui import api
from enterprise_mind.ui.common import fmt_size, fmt_time, kb_selector
from enterprise_mind.ui.dialogs import chunks_dialog, confirm_delete_dialog, create_kb_dialog
from enterprise_mind.ui.i18n import t

st.title(t("Documents"))

left, mid, right = st.columns([6, 2, 1], vertical_alignment="bottom")
with left:
    kb = kb_selector()
with mid:
    if st.button(t("New knowledge base"), icon=":material/add:", width="stretch"):
        create_kb_dialog()
if kb is None:
    st.info(t("No knowledge base yet. Create one first."), icon=":material/info:")
    st.stop()
with (
    right,
    st.popover("", icon=":material/more_vert:", width="stretch", help=t("Knowledge base actions")),
):
    if st.button(t("Re-process all documents"), icon=":material/refresh:", width="stretch"):
        api.post(f"/knowledge-bases/{kb['id']}/reindex")
        st.toast(t("Queued for re-processing"), icon=":material/refresh:")
    if st.button(t("Delete knowledge base"), icon=":material/delete:", width="stretch"):
        confirm_delete_dialog(
            "knowledge base", kb["name"], f"/knowledge-bases/{kb['id']}", "selected_kb_id"
        )

stale_total = (api.settings() or {}).get("stale_documents", 0)
if stale_total:
    with st.container(border=True):
        a, b = st.columns([4, 1], vertical_alignment="center")
        a.markdown(
            ":orange[:material/warning:] "
            + t(
                "{n} documents were indexed with a different embedding model or chunking setting.",
                n=stale_total,
            )
        )
        if b.button(t("Re-index now"), icon=":material/refresh:", width="stretch"):
            r = api.post("/reindex-stale")
            st.toast(t("Queued {n} documents", n=r["queued"]), icon=":material/refresh:")
            st.rerun()

info = t("Created by {user} · {time}", user=kb["created_by"], time=fmt_time(kb["created_at"]))
st.caption(f"{kb['description']} · {info}" if kb.get("description") else info)


def _signature(docs: list[dict]) -> list:
    return [(d["id"], d["status"], d.get("progress")) for d in docs]


@st.fragment(run_every=2)
def watch_processing(kb_id: str, signature: list) -> None:
    """While documents are processing, poll every 2 s and redraw only when something changed
    (so open dialogs are not interrupted)."""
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
    m[0].metric(t("Total"), len(all_docs), border=True)
    m[1].metric(t("Searchable"), len(ready), border=True)
    m[2].metric(t("In progress"), len(processing), border=True)
    m[3].metric(t("Failed"), len(failed), border=True)

    filt = st.segmented_control(
        "Filter",
        ["all", "ready", "processing", "failed"],
        format_func=lambda k: t(
            {"all": "All", "ready": "Searchable", "processing": "In progress", "failed": "Failed"}[
                k
            ]
        ),
        default="all",
        label_visibility="collapsed",
        key="doc_filter",
    )

    docs = {"ready": ready, "processing": processing, "failed": failed}.get(filt or "all", all_docs)
    if not docs:
        st.info(t("No matching documents."), icon=":material/inbox:")
        return

    def dash(v) -> str:
        return "—" if v in (None, 0) else str(v)

    event = st.dataframe(
        [
            {
                t("File"): d["filename"],
                t("Status"): api.status_text(d)
                + (f" · ⚠️ {t('Index outdated')}" if d.get("stale") else ""),
                t("Pages"): dash(d["num_pages"]),
                t("Chunks"): dash(d["num_chunks"]),
                t("OCR pages"): dash(d["ocr_pages"]),
                t("Size"): fmt_size(d["size_bytes"]),
                t("Uploaded by"): d["uploaded_by"],
                t("Updated"): fmt_time(d["updated_at"]),
            }
            for d in docs
        ],
        hide_index=True,
        width="stretch",
        on_select="rerun",
        selection_mode="single-row",
        key="doc_table",
        column_config={t("File"): st.column_config.TextColumn(width="large")},
    )
    rows = event.selection.rows if event and event.selection else []
    if not rows:
        st.caption(
            ":material/touch_app: " + t("Select a row to view chunks, re-process or delete.")
        )
        return

    doc = docs[rows[0]]
    with st.container(border=True):
        st.markdown(f"**{doc['filename']}**　{api.status_text(doc)}")
        if doc["error"]:
            st.error(doc["error"], icon=":material/error:")
        a, b, c = st.columns(3)
        if a.button(
            t("View chunks"),
            icon=":material/view_agenda:",
            width="stretch",
            disabled=doc["status"] != "ready",
        ):
            chunks_dialog(doc)
        if b.button(
            t("Re-process"),
            icon=":material/refresh:",
            width="stretch",
            disabled=doc["status"] in api.PROCESSING - {"queued"},
        ):
            try:
                api.post(f"/documents/{doc['id']}/reindex")
                st.toast(
                    t("Queued {file} for re-processing", file=doc["filename"]),
                    icon=":material/refresh:",
                )
            except api.ApiError as exc:
                st.error(str(exc))
        if c.button(t("Delete"), icon=":material/delete:", width="stretch"):
            confirm_delete_dialog("document", doc["filename"], f"/documents/{doc['id']}")


documents_panel(kb)
