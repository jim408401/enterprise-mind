import streamlit as st

from enterprise_mind.labels import STRATEGY_LABELS
from enterprise_mind.ui import api
from enterprise_mind.ui.common import fmt_size
from enterprise_mind.ui.i18n import lang, strategy_label, t

st.title(t("Settings"))
st.caption(t("Changes apply immediately to new questions and uploads."))

try:
    data = api.get("/settings")
except api.ApiError as exc:
    st.error(str(exc))
    st.stop()

values: dict = data["values"]
system: dict = data["system"]
try:
    models = api.get("/models")
except api.ApiError:
    models = None


def _installed(name: str) -> bool:
    if models is None:
        return True
    names = {m["name"] for m in models}
    return name in names or f"{name}:latest" in names or any(n.split(":")[0] == name for n in names)


def model_select(label: str, key: str, capability: str, help: str, allow_empty: bool = False):
    """Selectbox of installed Ollama models that have `capability`; keeps the current value."""
    current = values.get(key) or ""
    names = [m["name"] for m in models or [] if capability in m.get("capabilities", [])]
    if allow_empty:
        names = ["", *names]
    if current not in names:
        names.insert(1 if allow_empty else 0, current)
    by_name = {m["name"]: m for m in models or []}

    def fmt(n: str) -> str:
        if not n:
            return t("(same as chat model)")
        m = by_name.get(n)
        if m:
            extra = " · ".join(x for x in (m.get("parameter_size"), fmt_size(m["size"])) if x)
            return f"{n}  ({extra})" if extra else n
        return f"{n}  ⚠️ {t('not installed')}" if not _installed(n) else n

    return st.selectbox(label, names, index=names.index(current), format_func=fmt, help=help)


if models is None:
    st.warning(
        t("Ollama is not reachable, so model lists are unavailable. Start Ollama and reload."),
        icon=":material/warning:",
    )

tab_models, tab_retrieval, tab_chunking, tab_parsing, tab_ui, tab_system = st.tabs(
    [
        t("Models"),
        t("Retrieval"),
        t("Chunking"),
        t("Document parsing"),
        t("Interface"),
        t("System"),
    ]
)

new: dict = {}

with tab_models:
    c1, c2 = st.columns(2)
    with c1:
        new["llm_model"] = model_select(
            t("Chat model"),
            "llm_model",
            "completion",
            t("Answers questions and rewrites follow-ups."),
        )
        new["embed_model"] = model_select(
            t("Embedding model"),
            "embed_model",
            "embedding",
            t("Turns text into vectors. Changing it requires re-indexing."),
        )
    with c2:
        new["vlm_model"] = model_select(
            t("Vision model"),
            "vlm_model",
            "vision",
            t("Reads scanned pages and describes figures."),
        )
        new["eval_judge_model"] = (
            model_select(
                t("Evaluation judge model"),
                "eval_judge_model",
                "completion",
                t("Used by RAGAS. Empty = chat model."),
                allow_empty=True,
            )
            or None
        )
    with st.expander(t("Advanced")):
        a, b, c = st.columns(3)
        new["llm_temperature"] = a.slider(
            t("Temperature"), 0.0, 1.5, float(values["llm_temperature"]), 0.05
        )
        new["llm_num_ctx"] = b.select_slider(
            t("Context window (tokens)"),
            [2048, 4096, 8192, 16384, 32768, 65536, 131072],
            value=values["llm_num_ctx"]
            if values["llm_num_ctx"] in (2048, 4096, 8192, 16384, 32768, 65536, 131072)
            else 8192,
        )
        think_opts = {"auto": None, "on": True, "off": False}
        think = c.segmented_control(
            t("Thinking mode"),
            list(think_opts),
            default=next(k for k, v in think_opts.items() if v == values["llm_think"]),
            help=t("Lets reasoning models think before answering. Slower."),
        )
        new["llm_think"] = think_opts[think or "auto"]

with tab_retrieval:
    new["rerank_enabled"] = st.toggle(
        t("Use reranker"),
        value=values["rerank_enabled"],
        help=t(
            "Re-scores the top candidates with a cross-encoder. More accurate, slightly slower."
        ),
    )
    a, b = st.columns([3, 1])
    new["reranker_model"] = a.text_input(
        t("Reranker model"),
        values["reranker_model"],
        help=t("Hugging Face model id"),
        disabled=not new["rerank_enabled"],
    )
    devices = system.get("devices") or ["auto", "cpu"]
    cur_dev = values["reranker_device"] if values["reranker_device"] in devices else "auto"
    new["reranker_device"] = b.selectbox(
        t("Device"), devices, index=devices.index(cur_dev), disabled=not new["rerank_enabled"]
    )
    c1, c2 = st.columns(2)
    new["retrieval_prefetch"] = c1.slider(
        t("Candidates per search method"), 10, 200, values["retrieval_prefetch"], 5
    )
    new["retrieval_candidates"] = c2.slider(
        t("Candidates after fusion"), 5, 100, values["retrieval_candidates"], 1
    )
    new["context_top_k"] = c1.slider(
        t("Passages sent to the LLM"), 1, 20, values["context_top_k"], 1
    )
    new["history_turns"] = c2.slider(
        t("Conversation turns used for follow-ups"), 0, 20, values["history_turns"], 1
    )
    new["relevance_threshold"] = st.slider(
        t("Relevance threshold"),
        0.0,
        0.5,
        float(values["relevance_threshold"]),
        0.005,
        format="%.3f",
        help=t(
            'Below this rerank score a passage is dropped; if none remain, the answer is "not found".'
        ),
        disabled=not new["rerank_enabled"],
    )

with tab_chunking:
    strategies = list(STRATEGY_LABELS["en"])
    new["chunk_strategy"] = st.radio(
        t("Strategy"),
        strategies,
        index=strategies.index(values["chunk_strategy"]),
        format_func=lambda k: strategy_label(k, lang()),
        horizontal=True,
    )
    a, b = st.columns(2)
    new["chunk_size"] = a.slider(t("Chunk size (characters)"), 200, 3000, values["chunk_size"], 50)
    new["chunk_overlap"] = b.slider(
        t("Overlap (characters)"), 0, 600, min(values["chunk_overlap"], 600), 10
    )

with tab_parsing:
    st.caption(t("Changes here apply to new uploads and re-processed documents."))
    engines = ["auto", "vlm", "rapidocr"] + (["ocrmac"] if system.get("is_macos") else [])
    cur_engine = values["ocr_engine"] if values["ocr_engine"] in engines else "auto"
    new["ocr_engine"] = (
        st.segmented_control(
            t("OCR engine"),
            engines,
            default=cur_engine,
            help=t(
                "auto: VLM first, then the built-in engine (Apple Vision on macOS, RapidOCR elsewhere)"
            ),
        )
        or cur_engine
    )
    new["describe_pictures"] = st.toggle(
        t("Describe figures with the vision model"), value=values["describe_pictures"]
    )
    a, b = st.columns(2)
    new["picture_min_side"] = a.number_input(
        t("Minimum figure size (px)"), 32, 2000, values["picture_min_side"], 16
    )
    new["scanned_page_min_chars"] = b.number_input(
        t("Treat a page as scanned below this many characters"),
        0,
        2000,
        values["scanned_page_min_chars"],
        5,
    )

with tab_ui:
    langs = {"auto": t("Auto (browser)"), "en": "English", "zh-TW": "繁體中文"}
    new["ui_language"] = st.radio(
        t("Language"),
        list(langs),
        index=list(langs).index(values["ui_language"]),
        format_func=langs.get,
        horizontal=True,
    )

with tab_system:
    st.markdown(
        "\n".join(
            [
                f"- **{t('Platform')}**: {system['platform']}",
                f"- **Ollama**: `{system['ollama_base_url']}`",
                "- **"
                + t("Vector store")
                + "**: "
                + (
                    "Qdrant · " + t("Embedded (local folder)")
                    if system["qdrant"] == "local"
                    else f"Qdrant · `{system['qdrant']}`"
                ),
                f"- **{t('Data folder')}**: `{system['data_dir']}`",
                f"- **{t('Device')}**: {', '.join(d for d in system['devices'] if d != 'auto')}",
            ]
        )
    )
    if models is not None:
        st.caption(t("Installed models: {n}", n=len(models)))
        st.dataframe(
            [
                {
                    "Model": m["name"],
                    "Size": fmt_size(m["size"]),
                    "Params": m.get("parameter_size", ""),
                    "Capabilities": ", ".join(m.get("capabilities", [])),
                }
                for m in models
            ],
            hide_index=True,
            width="stretch",
        )


# ---------------- Save ----------------

changes = {k: v for k, v in new.items() if v != values.get(k)}
if any(k in changes for k in data["reindex_keys"]):
    st.warning(t("Saving will require re-indexing existing documents."), icon=":material/warning:")

left, right, _ = st.columns([1, 1, 3])
if left.button(t("Save settings"), type="primary", icon=":material/save:", width="stretch"):
    if not changes:
        st.toast(t("No changes"))
    else:
        try:
            api.put("/settings", changes)
            st.toast(t("Settings saved"), icon=":material/check:")
            st.rerun()
        except api.ApiError as exc:
            st.error(str(exc))
if right.button(t("Reset to defaults"), icon=":material/restart_alt:", width="stretch"):
    api.delete("/settings")
    st.toast(t("Settings reset"), icon=":material/restart_alt:")
    st.rerun()

if data.get("stale_documents"):
    with st.container(border=True):
        a, b = st.columns([4, 1], vertical_alignment="center")
        a.markdown(
            ":orange[:material/warning:] "
            + t(
                "{n} documents were indexed with a different embedding model or chunking setting.",
                n=data["stale_documents"],
            )
        )
        if b.button(t("Re-index now"), icon=":material/refresh:", width="stretch"):
            r = api.post("/reindex-stale")
            st.toast(t("Queued {n} documents", n=r["queued"]), icon=":material/refresh:")
            st.rerun()


# ---------------- Download models ----------------

st.divider()
st.subheader(t("Download a model"))


@st.fragment(run_every=2)
def pulls() -> None:
    try:
        items = api.get("/models/pull")
    except api.ApiError:
        return
    for p in items:
        if p["state"] == "running":
            st.progress(p.get("progress") or 0.0, text=f"{p['name']} · {p.get('status', '')}")
        elif p["state"] == "done":
            st.success(t("Downloaded {name}", name=p["name"]), icon=":material/check:")
        else:
            st.error(t("Download failed: {err}", err=p.get("error", "")), icon=":material/error:")


with st.form("pull", border=False):
    a, b = st.columns([4, 1], vertical_alignment="bottom")
    name = a.text_input(
        t("Download a model"),
        placeholder=t("Model name from the Ollama library, e.g. qwen3:8b"),
        label_visibility="collapsed",
    )
    submitted = b.form_submit_button(t("Download"), icon=":material/download:", width="stretch")
    if submitted and name.strip():
        try:
            api.post("/models/pull", {"name": name.strip()})
            st.toast(t("Started downloading {name}", name=name.strip()))
        except api.ApiError as exc:
            st.error(str(exc))
pulls()
