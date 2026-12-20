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
        st.Page(here / "chat.py", title="知識問答", icon="💬", default=True),
        st.Page(here / "upload.py", title="上傳文件", icon="📤"),
        st.Page(here / "documents.py", title="文件管理", icon="🗂️"),
    ]
)

with st.sidebar:
    st.text_input(
        "使用者名稱", key="user", placeholder="anonymous", help="會記錄在上傳與對話紀錄中"
    )
    h = api.health()
    if h is None:
        st.error(f"後端未啟動（{api.API_URL}）")
    else:
        o, q = h.get("ollama", {}), h.get("qdrant", {})
        ok = "🟢" if h["status"] == "ok" else "🟠"
        st.caption(
            f"{ok} 後端 · Ollama {'✓' if o.get('ok') else '✗'} · Qdrant {'✓' if q.get('ok') else '✗'}"
        )
        if o.get("ok") and not (o.get("vlm_model") and o.get("embed_model")):
            st.warning("Ollama 缺少模型，請執行 enterprise-mind check")

pg.run()
