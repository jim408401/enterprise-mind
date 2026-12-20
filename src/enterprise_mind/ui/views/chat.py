import streamlit as st

from enterprise_mind.ui import api
from enterprise_mind.ui.common import current_user, render_sources

st.title("💬 知識問答")

# ---------- 側欄：對話紀錄 ----------
with st.sidebar:
    st.divider()
    if st.button("➕ 新對話", width="stretch"):
        st.session_state.pop("conversation_id", None)
        st.session_state["messages"] = []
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
            detail = api.get(f"/conversations/{c['id']}")
            st.session_state["conversation_id"] = c["id"]
            st.session_state["messages"] = detail["messages"]
            st.session_state["chat_kbs"] = detail["kb_ids"]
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
messages: list[dict] = st.session_state.setdefault("messages", [])
for m in messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant":
            render_sources(m.get("sources", []), m.get("cited", []))

question = st.chat_input("輸入問題，例如：病假超過三天要附什麼證明？")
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
        }
    )
