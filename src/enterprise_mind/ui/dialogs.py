"""Shared dialogs: new knowledge base, confirm delete, view chunks."""

from __future__ import annotations

import re

import streamlit as st

from . import api
from .common import current_user, location
from .i18n import t


def create_kb_dialog() -> None:
    @st.dialog(t("New knowledge base"))
    def _dialog() -> None:
        with st.form("new_kb", border=False):
            name = st.text_input(t("Name"), placeholder=t("e.g. HR, IT, Product"))
            desc = st.text_area(
                t("Description (optional)"),
                placeholder=t("What goes in this knowledge base?"),
                height=80,
            )
            if st.form_submit_button(t("Create"), type="primary", width="stretch"):
                if not name.strip():
                    st.error(t("Enter a name"))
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
                st.toast(
                    t('Created knowledge base "{name}"', name=kb["name"]), icon=":material/check:"
                )
                st.rerun()

    _dialog()


def confirm_delete_dialog(kind: str, name: str, path: str, after: str | None = None) -> None:
    @st.dialog(t("Confirm delete"))
    def _dialog() -> None:
        st.markdown(t('Delete {kind} "**{name}**"?', kind=t(kind), name=name))
        st.caption(t("Related files and vectors are deleted too. This cannot be undone."))
        left, right = st.columns(2)
        if left.button(t("Cancel"), width="stretch"):
            st.rerun()
        if right.button(t("Delete"), type="primary", icon=":material/delete:", width="stretch"):
            try:
                api.delete(path)
            except api.ApiError as exc:
                st.error(str(exc))
                return
            if after:
                st.session_state.pop(after, None)
            st.toast(t('Deleted "{name}"', name=name), icon=":material/delete:")
            st.rerun()

    _dialog()


def chunks_dialog(doc: dict) -> None:
    @st.dialog(t("Chunk viewer"), width="large")
    def _dialog() -> None:
        st.caption(t("{file} · {n} chunks", file=doc["filename"], n=doc["num_chunks"]))
        try:
            chunks = api.get(f"/documents/{doc['id']}/chunks")
        except api.ApiError as exc:
            st.error(str(exc))
            return
        keyword = st.text_input(
            t("Search"), placeholder=t("Filter by keyword"), label_visibility="collapsed"
        )
        if keyword:
            chunks = [c for c in chunks if keyword.lower() in c["text"].lower()]
            st.caption(t("{n} matching chunks", n=len(chunks)))
        for c in chunks:
            tags = " ".join(f":gray-badge[{k}]" for k in c.get("kinds", []))
            if c.get("ocr"):
                tags += " :orange-badge[OCR]"
            with st.container(border=True):
                st.markdown(f"**#{c['chunk_index']}** :gray[{location(c)}] {tags}")
                # demote headings to bold; tables render as usual
                st.markdown(re.sub(r"(?m)^#{1,6}\s+(.+)$", r"**\1**", c["text"]))

    _dialog()
