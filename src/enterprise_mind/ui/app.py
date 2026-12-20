"""Streamlit 前端入口：uv run enterprise-mind ui"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# streamlit run 以檔案路徑執行，確保能 import 套件
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from enterprise_mind.ui import api  # noqa: E402

st.set_page_config(page_title="enterprise-mind 知識庫", page_icon="📚", layout="wide")

here = Path(__file__).parent / "views"
pg = st.navigation(
    [
        st.Page(here / "chat.py", title="知識問答", icon=":material/forum:", default=True),
        st.Page(here / "upload.py", title="上傳文件", icon=":material/upload_file:"),
        st.Page(here / "documents.py", title="文件管理", icon=":material/folder_open:"),
        st.Page(here / "evaluation.py", title="評測", icon=":material/analytics:"),
    ]
)

# 使用者名稱只用來標記上傳者與對話；每個頁面都要渲染，session_state 才會保留
st.session_state.setdefault("user", "")

pg.run()


# ---------- 側欄底部：系統狀態與設定 ----------
def _dot(ok: bool) -> str:
    return ":green[●]" if ok else ":red[●]"


with st.sidebar:
    st.space("medium")
    st.divider()
    h = api.health()
    if h is None:
        st.caption(":red[●] 後端未啟動")
    else:
        o, q = h.get("ollama", {}), h.get("qdrant", {})
        models_ok = bool(o.get("ok") and o.get("vlm_model") and o.get("embed_model"))
        st.caption(f"{_dot(True)} 後端　{_dot(models_ok)} Ollama　{_dot(bool(q.get('ok')))} Qdrant")
    with st.popover("設定", icon=":material/settings:", width="stretch"):
        st.text_input(
            "使用者名稱",
            key="user",
            placeholder="anonymous",
            help="目前只用來標記上傳者與對話紀錄，之後加入登入功能時會改用帳號。",
        )
        st.caption(f"後端：{api.API_URL}")
        if h is not None:
            o = h.get("ollama", {})
            if not o.get("ok"):
                st.error(f"Ollama 無法連線：{o.get('error', '')}")
            elif not (o.get("vlm_model") and o.get("embed_model")):
                st.warning("Ollama 缺少模型，請執行 `uv run enterprise-mind check`")
