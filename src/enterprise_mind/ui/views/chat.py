import streamlit as st

from enterprise_mind.ui import api
from enterprise_mind.ui.common import current_user, render_sources

st.title("💬 知識問答")


def load_conversation(conv_id: str) -> None:
    detail = api.get(f"/conversations/{conv_id}")
    st.session_state["conversation_id"] = conv_id
    st.query_params["c"] = conv_id
    st.session_state["messages"] = detail["messages"]
    st.session_state["chat_kbs"] = detail["kb_ids"]


# 網址帶著對話 id（?c=...），重新整理瀏覽器也能回到同一個對話
if "conversation_id" not in st.session_state and (c := st.query_params.get("c")):
    st.session_state["conversation_id"] = c

# 對話內容以後端為準：切換頁面再回來時，重新載入（包含背景仍在產生的回答）
if conv_id := st.session_state.get("conversation_id"):
    try:
        load_conversation(conv_id)
    except api.ApiError:
        st.session_state.pop("conversation_id", None)
        st.session_state["messages"] = []

# ---------- 側欄：對話紀錄 ----------
with st.sidebar:
    st.divider()
    if st.button("➕ 新對話", width="stretch"):
        st.session_state.pop("conversation_id", None)
        st.session_state["messages"] = []
        st.query_params.pop("c", None)
        st.rerun()
    try:
        convs = api.get(
            "/conversations", user=current_user() if st.session_state.get("user") else None
        )
    except api.ApiError:
        convs = []
    if convs:
        st.caption("最近對話")
    for c in convs[:20]:
        active = c["id"] == st.session_state.get("conversation_id")
        if st.button(("▶ " if active else "") + c["title"], key=f"conv_{c['id']}", width="stretch"):
            load_conversation(c["id"])
            st.rerun()

# ---------- 知識庫範圍 ----------
try:
    kbs = api.list_kbs()
except api.ApiError as exc:
    st.error(str(exc))
    st.stop()
if not kbs:
    st.info("還沒有任何知識庫，請先到「上傳文件」頁建立並上傳文件。")
    st.stop()

kb_names = {k["id"]: k["name"] for k in kbs}
default = [k for k in st.session_state.get("chat_kbs", []) if k in kb_names]
selected = st.multiselect(
    "查詢範圍（不選＝全部知識庫）",
    options=list(kb_names),
    default=default,
    format_func=lambda i: kb_names[i],
)
st.session_state["chat_kbs"] = selected


# ---------- 對話內容 ----------
def render_message(m: dict) -> None:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant":
            q = m.get("standalone_query")
            prev_q = m.get("_question")
            if q and prev_q and q != prev_q:
                st.caption(f"🔎 搜尋：{q}")
            render_sources(m.get("sources", []), m.get("cited", []))


messages: list[dict] = st.session_state.setdefault("messages", [])
for i, m in enumerate(messages):
    if m["role"] == "assistant" and i > 0:
        m["_question"] = messages[i - 1]["content"]

generating = bool(messages) and messages[-1].get("status") == "generating"
for m in messages[:-1] if generating else messages:
    render_message(m)


@st.fragment(run_every=1)
def follow_generating(conv_id: str) -> None:
    """切換頁面回來時，回答可能仍在背景產生：每秒更新一次，完成後整頁重畫。"""
    try:
        msgs = api.get(f"/conversations/{conv_id}")["messages"]
    except api.ApiError as exc:
        st.error(str(exc))
        return
    last = msgs[-1]
    if last.get("status") != "generating":
        st.session_state["messages"] = msgs
        st.rerun(scope="app")
    with st.chat_message("assistant"):
        if last["content"]:
            st.markdown(last["content"] + " ▌")
        else:
            st.caption("⏳ 檢索與思考中…")


if generating:
    follow_generating(st.session_state["conversation_id"])

question = st.chat_input(
    "輸入問題，例如：病假超過三天要附什麼證明？",
    disabled=generating,
)
if question:
    messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    body = {
        "question": question,
        "conversation_id": st.session_state.get("conversation_id"),
        "kb_ids": selected,
        "user": current_user(),
    }
    state: dict = {"sources": [], "cited": [], "error": None}

    def tokens():
        try:
            for ev in api.chat_stream(body):
                t = ev["type"]
                if t == "meta":
                    st.session_state["conversation_id"] = ev["conversation_id"]
                    st.query_params["c"] = ev["conversation_id"]
                elif t == "query":
                    state["query"] = ev["standalone_query"]
                elif t == "sources":
                    state["sources"] = ev["sources"]
                elif t == "token":
                    yield ev["text"]
                elif t == "done":
                    state["cited"], state["answer"] = ev["cited"], ev["answer"]
                elif t == "error":
                    state["error"] = ev["message"]
        except api.ApiError as exc:
            state["error"] = str(exc)

    with st.chat_message("assistant"):
        stream = tokens()
        with st.spinner("檢索中…"):
            first = next(stream, None)  # 等到第一段文字出現再開始顯示

        def chained():
            if first is not None:
                yield first
            yield from stream

        text = st.write_stream(chained()) if first is not None else ""
        if state["error"]:
            st.error(state["error"])
        if state.get("query") and state["query"] != question:
            st.caption(f"🔎 搜尋：{state['query']}")
        render_sources(state["sources"], state["cited"])

    messages.append(
        {
            "role": "assistant",
            "content": state.get("answer") or (text if isinstance(text, str) else ""),
            "sources": state["sources"],
            "cited": state["cited"],
            "standalone_query": state.get("query"),
            "status": "done",
        }
    )
