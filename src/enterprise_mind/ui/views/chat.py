from pathlib import Path

import streamlit as st

from enterprise_mind.ui import api
from enterprise_mind.ui.common import badge_citations, current_user, day_group, render_sources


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


# 網址帶著對話 id（?c=...），重新整理瀏覽器也能回到同一個對話
if "conversation_id" not in st.session_state and (c := st.query_params.get("c")):
    st.session_state["conversation_id"] = c

# 對話內容以後端為準：切換頁面再回來時重新載入（包含背景仍在產生的回答）
if conv_id := st.session_state.get("conversation_id"):
    try:
        load_conversation(conv_id)
    except api.ApiError:
        new_conversation()

# ---------- 側欄：對話紀錄 ----------
with st.sidebar:
    st.button(
        "新對話",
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
            c["title"],
            key=f"conv_{c['id']}",
            width="stretch",
            type="secondary" if active else "tertiary",
            icon=":material/chat_bubble:" if active else None,
        ):
            load_conversation(c["id"])
            st.rerun()
        if right.button(
            "", key=f"del_{c['id']}", icon=":material/delete:", type="tertiary", help="刪除對話"
        ):
            api.delete(f"/conversations/{c['id']}")
            if active:
                new_conversation()
            st.rerun()

# ---------- 知識庫範圍 ----------
try:
    kbs = api.list_kbs()
except api.ApiError as exc:
    st.error(str(exc))
    st.stop()

if not kbs or not any(k["document_count"] for k in kbs):
    st.title("知識問答")
    st.info("知識庫裡還沒有文件。先上傳幾份文件，就可以開始提問。", icon=":material/info:")
    st.page_link(
        str(Path(__file__).parent / "upload.py"),
        label="前往上傳文件",
        icon=":material/upload_file:",
    )
    st.stop()

kb_names = {k["id"]: k["name"] for k in kbs}
messages: list[dict] = st.session_state.setdefault("messages", [])
generating = bool(messages) and messages[-1].get("status") == "generating"

head, scope = st.columns([1, 2], vertical_alignment="bottom")
head.title("知識問答")
with scope:
    selected = st.pills(
        "查詢範圍（不選＝全部知識庫）",
        options=list(kb_names),
        format_func=lambda i: kb_names[i],
        selection_mode="multi",
        default=[k for k in st.session_state.get("chat_kbs", []) if k in kb_names],
        key=f"scope_{st.session_state.get('conversation_id', 'new')}",
    )
st.session_state["chat_kbs"] = selected


# ---------- 對話內容 ----------
def send_feedback(msg_id: str) -> None:
    value = st.session_state.get(f"fb_{msg_id}")
    try:
        api.put(f"/messages/{msg_id}/feedback", {"rating": value})
        st.toast("謝謝回饋！" if value is not None else "已取消回饋", icon=":material/check:")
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
            st.caption(f":material/search: 以「{q}」搜尋")
        if m.get("found") is False:
            st.caption(
                ":material/lightbulb: 可以試著換個說法、補充關鍵字，或把查詢範圍改成全部知識庫。"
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
    """沒有對話時，用最近完成的文件產生幾個建議問題。"""
    out: list[str] = []
    for k in kbs:
        if not k["document_count"]:
            continue
        try:
            docs = api.get(f"/knowledge-bases/{k['id']}/documents", status="ready")
        except api.ApiError:
            continue
        for d in docs[:2]:
            out.append(f"「{Path(d['filename']).stem[:24]}」的重點是什麼？")
        if len(out) >= 3:
            break
    return out[:3]


pending: str | None = None
if not messages:
    st.space("large")
    st.markdown("#### 想查什麼？")
    total = sum(k["document_count"] for k in kbs)
    st.caption(f"目前可以從 {len(kbs)} 個知識庫、{total} 份文件中搜尋，回答會附上出處。")
    picked = st.pills(
        "建議問題",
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
    """回答在背景產生中（例如切換頁面回來）：每秒更新，完成後整頁重畫。"""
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
            st.caption(":material/hourglass_top: 檢索與思考中…")


if generating:
    follow_generating(st.session_state["conversation_id"])

question = st.chat_input("輸入問題，例如：病假超過三天要附什麼證明？", disabled=generating)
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
        with st.spinner("檢索中…"):
            first = next(stream, None)  # 等到第一段文字出現再開始顯示

        def chained():
            if first is not None:
                yield first
            yield from stream

        if first is not None:
            st.write_stream(chained())
        if state["error"]:
            st.error(state["error"])
            st.stop()
    # 完成後重畫：引用徽章、來源、回饋按鈕與側欄對話紀錄都以後端資料為準
    st.rerun()
