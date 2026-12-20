"""Streamlit entry point: uv run enterprise-mind ui"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# `streamlit run` executes this file by path; make the package importable
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from enterprise_mind.ui import api  # noqa: E402
from enterprise_mind.ui.i18n import resolve_language, t  # noqa: E402

st.set_page_config(page_title="enterprise-mind", page_icon="📚", layout="wide")

settings = api.settings()
st.session_state["lang"] = resolve_language(
    (settings or {}).get("values", {}).get("ui_language", "auto")
)

here = Path(__file__).parent / "views"
pg = st.navigation(
    [
        st.Page(here / "chat.py", title=t("Chat"), icon=":material/forum:", default=True),
        st.Page(here / "upload.py", title=t("Upload"), icon=":material/upload_file:"),
        st.Page(here / "documents.py", title=t("Documents"), icon=":material/folder_open:"),
        st.Page(here / "evaluation.py", title=t("Evaluation"), icon=":material/analytics:"),
        st.Page(here / "settings.py", title=t("Settings"), icon=":material/settings:"),
    ]
)

# The user name only labels uploads and chats; render it on every page to keep session_state
st.session_state.setdefault("user", "")

pg.run()


# ---------- Sidebar footer: service status and user ----------
def _dot(ok: bool) -> str:
    return ":green[●]" if ok else ":red[●]"


with st.sidebar:
    st.space("medium")
    st.divider()
    h = api.health()
    if h is None:
        st.caption(f":red[●] {t('Backend offline')}")
    else:
        o, q = h.get("ollama", {}), h.get("qdrant", {})
        models_ok = bool(
            o.get("ok") and o.get("llm_model") and o.get("vlm_model") and o.get("embed_model")
        )
        st.caption(
            f"{_dot(True)} {t('Backend')}　{_dot(models_ok)} Ollama　"
            f"{_dot(bool(q.get('ok')))} Qdrant"
        )
        if not o.get("ok"):
            st.caption(f":red[{t('Cannot reach Ollama: {err}', err=o.get('error', ''))}]")
        elif not models_ok:
            st.caption(
                ":orange[:material/warning:] "
                + t("Some models are not installed. Open Settings to pick or download them.")
            )
    with st.popover(t("User name"), icon=":material/person:", width="stretch"):
        st.text_input(
            t("User name"),
            key="user",
            placeholder="anonymous",
            help=t("Used to label uploads and chat history."),
        )
        st.caption(t("Backend: {url}", url=api.API_URL))
