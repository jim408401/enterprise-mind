from pathlib import Path

import streamlit as st

from enterprise_mind.ui import api
from enterprise_mind.ui.common import badge_citations, current_user, day_group, render_sources
from enterprise_mind.ui.i18n import t


def load_conversation(conv_id: str) -> None:
    detail = api.get(f"/conversations/{conv_id}")
    st.session_state["conversation_id"] = conv_id
    st.session_state["messages"] = detail["messages"]
    st.session_state["chat_kbs"] = detail["kb_ids"]
    st.query_params["c"] = conv_id


def new_conversation() -> None:
    st.session_state.pop("conversation_id", None)
    st.session_state["messages"] = []
    st.query_params.pop("c", None)


# The URL carries the conversation id (?c=...), so a browser reload reopens it
if "conversation_id" not in st.session_state and (c := st.query_params.get("c")):
    st.session_state["conversation_id"] = c

# The backend is the source of truth: reload on every visit (including answers still generating)
if conv_id := st.session_state.get("conversation_id"):
    try:
        load_conversation(conv_id)
    except api.ApiError:
        new_conversation()

# ---------- Sidebar: chat history ----------
with st.sidebar:
    st.button(
        t("New chat"),
        icon=":material/add:",
        type="primary",
        width="stretch",
        on_click=new_conversation,
    )
    try:
        convs = api.get("/conversations", user=st.session_state.get("user") or None, limit=30)
    except api.ApiError:
        convs = []
    group = None
    for c in convs:
        g = day_group(c["updated_at"])
        if g != group:
            st.caption(g)
            group = g
        active = c["id"] == st.session_state.get("conversation_id")
        left, right = st.columns([6, 1], vertical_alignment="center", gap="small")
        if left.button(
            t("New chat") if c["title"] in ("New chat", "新對話") else c["title"],
            key=f"conv_{c['id']}",
            width="stretch",
            type="secondary" if active else "tertiary",
            icon=":material/chat_bubble:" if active else None,
        ):
            load_conversation(c["id"])
            st.rerun()
        if right.button(
            "",
            key=f"del_{c['id']}",
            icon=":material/delete:",
            type="tertiary",
            help=t("Delete chat"),
        ):
            api.delete(f"/conversations/{c['id']}")
            if active:
                new_conversation()
            st.rerun()

# ---------- Knowledge-base scope ----------
try:
    kbs = api.list_kbs()
except api.ApiError as exc:
    st.error(str(exc))
    st.stop()

if not kbs or not any(k["document_count"] for k in kbs):
    st.title(t("Chat"))
    st.info(
        t("No documents yet. Upload a few documents to start asking questions."),
        icon=":material/info:",
    )
    st.page_link(
        str(Path(__file__).parent / "upload.py"),
        label=t("Go to Upload"),
        icon=":material/upload_file:",
    )
    st.stop()

kb_names = {k["id"]: k["name"] for k in kbs}
messages: list[dict] = st.session_state.setdefault("messages", [])
generating = bool(messages) and messages[-1].get("status") == "generating"

head, scope = st.columns([1, 2], vertical_alignment="bottom")
head.title(t("Chat"))
with scope:
    selected = st.pills(
        t("Search in (none selected = all knowledge bases)"),
        options=list(kb_names),
        format_func=lambda i: kb_names[i],
        selection_mode="multi",
        default=[k for k in st.session_state.get("chat_kbs", []) if k in kb_names],
        key=f"scope_{st.session_state.get('conversation_id', 'new')}",
    )
st.session_state["chat_kbs"] = selected


# ---------- Messages ----------
def send_feedback(msg_id: str) -> None:
    value = st.session_state.get(f"fb_{msg_id}")
    try:
        api.put(f"/messages/{msg_id}/feedback", {"rating": value})
        st.toast(
            t("Thanks for the feedback!") if value is not None else t("Feedback cleared"),
            icon=":material/check:",
        )
    except api.ApiError as exc:
        st.toast(str(exc), icon=":material/error:")


def render_assistant(m: dict, question: str | None) -> None:
    with st.chat_message("assistant"):
        if m.get("status") == "error":
            st.error(m["content"], icon=":material/error:")
            return
        st.markdown(badge_citations(m["content"]))
        q = m.get("standalone_query")
        if q and question and q != question:
            st.caption(":material/search: " + t('Searched for "{q}"', q=q))
        if m.get("found") is False:
            st.caption(
                ":material/lightbulb: "
                + t("Try rephrasing, adding keywords, or searching all knowledge bases.")
            )
        render_sources(m.get("sources") or [], m.get("cited") or [], key=m.get("id", "new"))
        if m.get("id"):
            st.feedback(
                "thumbs",
                key=f"fb_{m['id']}",
                default=m.get("feedback"),
                on_change=send_feedback,
                args=(m["id"],),
            )


def suggestions() -> list[str]:
    """Suggested questions from recently processed documents, shown on an empty chat."""
    out: list[str] = []
    for k in kbs:
        if not k["document_count"]:
            continue
        try:
            docs = api.get(f"/knowledge-bases/{k['id']}/documents", status="ready")
        except api.ApiError:
            continue
        for d in docs[:2]:
            out.append(
                t('What are the key points of "{name}"?', name=Path(d["filename"]).stem[:24])
            )
        if len(out) >= 3:
            break
    return out[:3]


pending: str | None = None
if not messages:
    st.space("large")
    st.markdown(f"#### {t('What would you like to know?')}")
    total = sum(k["document_count"] for k in kbs)
    st.caption(
        t(
            "Searching {kbs} knowledge bases and {docs} documents. Answers cite their sources.",
            kbs=len(kbs),
            docs=total,
        )
    )
    picked = st.pills(
        t("Suggested questions"),
        suggestions(),
        label_visibility="collapsed",
        key="suggest",
        selection_mode="single",
    )
    if picked:
        pending = picked
else:
    last_q = None
    for m in messages[:-1] if generating else messages:
        if m["role"] == "user":
            last_q = m["content"]
            with st.chat_message("user"):
                st.markdown(m["content"])
        else:
            render_assistant(m, last_q)


@st.fragment(run_every=1)
def follow_generating(conv_id: str) -> None:
    """An answer is generating in the background (e.g. after switching pages): refresh every
    second, then redraw the page when it finishes."""
    try:
        msgs = api.get(f"/conversations/{conv_id}")["messages"]
    except api.ApiError as exc:
        st.error(str(exc))
        return
    last = msgs[-1]
    if last.get("status") != "generating":
        st.rerun(scope="app")
    with st.chat_message("assistant"):
        if last["content"]:
            st.markdown(badge_citations(last["content"]) + " ▌")
        else:
            st.caption(":material/hourglass_top: " + t("Searching and thinking…"))


if generating:
    follow_generating(st.session_state["conversation_id"])

question = st.chat_input(t("Ask a question about your documents"), disabled=generating)
question = question or pending
if question:
    with st.chat_message("user"):
        st.markdown(question)
    body = {
        "question": question,
        "conversation_id": st.session_state.get("conversation_id"),
        "kb_ids": selected,
        "user": current_user(),
    }
    state: dict = {"error": None}

    def tokens():
        try:
            for ev in api.chat_stream(body):
                t = ev["type"]
                if t == "meta":
                    st.session_state["conversation_id"] = ev["conversation_id"]
                    st.query_params["c"] = ev["conversation_id"]
                elif t == "token":
                    yield ev["text"]
                elif t == "error":
                    state["error"] = ev["message"]
        except api.ApiError as exc:
            state["error"] = str(exc)

    with st.chat_message("assistant"):
        stream = tokens()
        with st.spinner(t("Searching…")):
            first = next(stream, None)  # wait for the first token before rendering

        def chained():
            if first is not None:
                yield first
            yield from stream

        if first is not None:
            st.write_stream(chained())
        if state["error"]:
            st.error(state["error"])
            st.stop()
    # redraw from the backend: citation badges, sources, feedback and the sidebar history
    st.rerun()
