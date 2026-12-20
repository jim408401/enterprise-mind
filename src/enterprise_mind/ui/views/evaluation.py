from pathlib import Path

import pandas as pd
import streamlit as st

from enterprise_mind.evaluation.modes import best_mode
from enterprise_mind.ui import api
from enterprise_mind.ui.common import current_user, fmt_time
from enterprise_mind.ui.i18n import lang, metric_label, mode_label, progress_text, strategy_label, t

st.title(t("Evaluation"))
st.caption(
    t(
        "Measure retrieval and answer quality with a test set: generate questions, run, "
        "compare settings. Runs in the background, so you can switch pages."
    )
)

RUN_STATUS = {
    "queued": "⏳ " + t("Queued"),
    "running": "⚙️ " + t("Running"),
    "done": "✅ " + t("Ready"),
    "failed": "❌ " + t("Failed"),
}
MODE_ORDER = ["dense", "bm25", "hybrid", "hybrid_rerank"]
RAGAS_LABEL = {
    "faithfulness": "Faithfulness",
    "answer_relevancy": "Answer Relevancy",
    "context_precision": "Context Precision",
    "context_recall": "Context Recall",
}
LANG = lang()


def _pct(v) -> str:
    return "—" if v is None else f"{v * 100:.1f}%"


def _safe(fn, default=None):
    try:
        return fn()
    except api.ApiError as exc:
        st.error(str(exc))
        return default


kbs = _safe(api.list_kbs, []) or []
kb_name = {k["id"]: k["name"] for k in kbs}
if not kbs:
    st.info(
        t("No knowledge base yet. Create one and upload documents on the Upload page first."),
        icon=":material/info:",
    )
    st.page_link(
        str(Path(__file__).parent / "upload.py"),
        label=t("Go to Upload"),
        icon=":material/upload_file:",
    )
    st.stop()

runs = _safe(lambda: api.get("/eval/runs"), []) or []
active = next((r for r in runs if r["status"] in ("queued", "running")), None)


# ---------------- Active job ----------------


@st.fragment(run_every=2)
def active_job(run_id: str) -> None:
    try:
        r = api.get(f"/eval/runs/{run_id}")
    except api.ApiError:
        return
    if r["status"] in ("done", "failed"):
        st.rerun(scope="app")
    what = t("question generation") if r["kind"] == "generate" else t("evaluation")
    with st.container(border=True):
        st.markdown(
            t(
                '**{status}: {what} "{name}"**',
                status=RUN_STATUS[r["status"]],
                what=what,
                name=r["testset"],
            )
        )
        st.caption(progress_text(r.get("progress")) or t("Waiting for the background worker…"))


if active:
    active_job(active["id"])

last = runs[0] if runs else None
if last and last["status"] == "failed" and st.session_state.get("seen_failed") != last["id"]:
    st.error(t("Last job failed: {err}", err=last["error"]), icon=":material/error:")
    st.session_state["seen_failed"] = last["id"]

tab_sets, tab_run, tab_reports = st.tabs([t("Test sets"), t("Run"), t("Reports")])


# ---------------- Test sets ----------------


@st.dialog(t("Generate questions"))
def generate_dialog(default_name: str) -> None:
    st.caption(
        t(
            "Samples passages and asks the LLM for a question, a reference answer and the "
            "source sentence. About 10–30 s per question."
        )
    )
    name = st.text_input(
        t("Test set name"),
        value=default_name,
        help=t("Letters, digits, underscores and hyphens only"),
    )
    scope = st.pills(
        t("Knowledge bases"),
        list(kb_name),
        format_func=kb_name.get,
        selection_mode="multi",
        default=list(kb_name)[:1],
    )
    c1, c2 = st.columns(2)
    n = c1.number_input(t("Answerable questions"), 3, 200, 20, step=5)
    neg = c2.number_input(
        t("Unanswerable questions"),
        0,
        50,
        3,
        help=t("Checks that the system admits when it cannot find an answer"),
    )
    append = st.toggle(t("Append to the existing test set"), value=False)
    if st.button(t("Start"), type="primary", disabled=not (name and scope) or bool(active)):
        try:
            api.post(
                "/eval/runs",
                {
                    "kind": "generate",
                    "testset": name,
                    "kb_ids": scope,
                    "options": {"n": int(n), "n_negative": int(neg), "append": append},
                    "created_by": current_user(),
                },
            )
            st.session_state["testset"] = name
            st.rerun()
        except api.ApiError as exc:
            st.error(str(exc))


@st.dialog(t("Delete test set"))
def delete_testset_dialog(name: str) -> None:
    st.write(t('Delete test set "{name}"? This cannot be undone.', name=name))
    if st.button(t("Delete"), type="primary", icon=":material/delete:"):
        api.delete(f"/eval/testsets/{name}")
        st.session_state.pop("testset", None)
        st.rerun()


with tab_sets:
    sets = _safe(lambda: api.get("/eval/testsets"), []) or []
    names = [s["name"] for s in sets]
    top = st.columns([5, 2, 2, 1], vertical_alignment="bottom")
    if names:
        remembered = st.session_state.get("testset")
        name = top[0].selectbox(
            t("Test set"),
            names,
            index=names.index(remembered) if remembered in names else 0,
            format_func=lambda n: next(
                t("{name} ({n} questions)", name=n, n=s["items"]) for s in sets if s["name"] == n
            ),
        )
        st.session_state["testset"] = name
    else:
        name = None
        top[0].info(t("No test set yet. Generate one first."), icon=":material/info:")
    if top[1].button(
        t("Generate questions"),
        icon=":material/auto_awesome:",
        width="stretch",
        disabled=bool(active),
    ):
        generate_dialog(name or "default")
    if top[2].button(
        t("Add rated answers"),
        icon=":material/thumbs_up_down:",
        width="stretch",
        help=t("Adds chat questions you rated. Thumbs-up answers become the reference answer."),
    ):
        target = name or "default"
        r = _safe(lambda: api.post(f"/eval/testsets/{target}/from-feedback"))
        if r is not None:
            st.session_state["testset"] = target
            st.toast(t("Added {n} questions", n=r["added"]), icon=":material/check:")
            st.rerun()
    if name:
        with top[3].popover("", icon=":material/more_vert:", width="stretch"):
            if st.button(t("Delete test set"), icon=":material/delete:", width="stretch"):
                delete_testset_dialog(name)

    if name:
        items = _safe(lambda: api.get(f"/eval/testsets/{name}"), []) or []
        info = next(s for s in sets if s["name"] == name)
        m = st.columns(3)
        m[0].metric(t("Questions"), info["items"], border=True)
        m[1].metric(t("With evidence (retrieval-testable)"), info["with_evidence"], border=True)
        m[2].metric(t("Unanswerable"), info["items"] - info["answerable"], border=True)

        st.caption(
            t(
                "Edit, delete or add questions directly in the table, then Save. Evidence is the "
                "source sentence that answers the question; it decides whether retrieval found "
                "the right passage."
            )
        )
        cols = [
            "question",
            "reference",
            "evidence",
            "answerable",
            "filename",
            "page",
            "source",
            "kb_id",
            "document_id",
            "id",
        ]
        df = pd.DataFrame(items, columns=cols) if items else pd.DataFrame(columns=cols)
        df["answerable"] = df["answerable"].fillna(True).astype(bool)
        edited = st.data_editor(
            df,
            key=f"editor_{name}",
            num_rows="dynamic",
            hide_index=True,
            width="stretch",
            column_order=[
                "question",
                "reference",
                "evidence",
                "answerable",
                "filename",
                "page",
                "source",
            ],
            column_config={
                "question": st.column_config.TextColumn(
                    t("Question"), width="large", required=True
                ),
                "reference": st.column_config.TextColumn(t("Reference answer"), width="large"),
                "evidence": st.column_config.TextColumn(t("Evidence"), width="medium"),
                "answerable": st.column_config.CheckboxColumn(t("Answerable"), default=True),
                "filename": st.column_config.TextColumn(t("Document"), disabled=True),
                "page": st.column_config.NumberColumn(t("Page"), disabled=True, format="%d"),
                "source": st.column_config.TextColumn(t("Source"), disabled=True, default="manual"),
            },
        )
        if st.button(t("Save"), type="primary", icon=":material/save:"):
            rows = edited.astype(object).where(pd.notna(edited), None).to_dict("records")
            for r in rows:
                if not r.get("id"):
                    r.pop("id", None)
                    r["source"] = r.get("source") or "manual"
            res = _safe(lambda: api.put(f"/eval/testsets/{name}", rows))
            if res is not None:
                st.toast(t("Saved {n} questions", n=res["items"]), icon=":material/check:")
                st.rerun()


# ---------------- Run ----------------

with tab_run:
    sets = _safe(lambda: api.get("/eval/testsets"), []) or []
    if not sets:
        st.info(t("Generate a test set in the Test sets tab first."), icon=":material/info:")
    else:
        names = [s["name"] for s in sets]
        remembered = st.session_state.get("testset")
        ts = st.selectbox(
            t("Test set"),
            names,
            index=names.index(remembered) if remembered in names else 0,
            key="run_testset",
        )
        scope = st.pills(
            t("Knowledge base scope"),
            list(kb_name),
            format_func=kb_name.get,
            selection_mode="multi",
            help=t("None selected = the knowledge bases the questions came from"),
            key="run_scope",
        )
        st.markdown(t("**What to run**"))
        c1, c2 = st.columns(2)
        do_ret = c1.toggle(
            t("Retrieval test"),
            value=True,
            help=t(
                "Compares dense, BM25, hybrid and hybrid + rerank by Hit@k and MRR. "
                "No LLM calls; fast."
            ),
        )
        do_chunk = c1.toggle(
            t("Chunking comparison"),
            value=False,
            help=t(
                "Builds a temporary index per chunking strategy and compares them. "
                "Re-embeds documents; slower with many files."
            ),
        )
        do_ans = c2.toggle(
            t("Answer test"),
            value=True,
            help=t("Runs the full pipeline: answer rate, refusal accuracy, citation rate"),
        )
        do_ragas = c2.toggle(
            t("RAGAS scoring"),
            value=True,
            disabled=not do_ans,
            help=t(
                "Uses the local LLM as a judge for Faithfulness and more. "
                "About 1–3 min per question."
            ),
        )
        if do_ans and do_ragas:
            n_items = next(s["items"] for s in sets if s["name"] == ts)
            st.caption(
                t(
                    "Estimated RAGAS time: {a}–{b} minutes (depends on model speed)",
                    a=n_items,
                    b=n_items * 3,
                )
            )
        if st.button(
            t("Start evaluation"),
            type="primary",
            icon=":material/play_arrow:",
            disabled=bool(active) or not (do_ret or do_chunk or do_ans),
        ):
            try:
                api.post(
                    "/eval/runs",
                    {
                        "kind": "evaluate",
                        "testset": ts,
                        "kb_ids": scope or [],
                        "options": {
                            "retrieval": do_ret,
                            "chunking": do_chunk,
                            "answers": do_ans,
                            "ragas": do_ans and do_ragas,
                        },
                        "created_by": current_user(),
                    },
                )
                st.rerun()
            except api.ApiError as exc:
                st.error(str(exc))
        if active:
            st.caption(t("A job is running; start a new one when it finishes."))


# ---------------- Reports ----------------


def retrieval_section(ret: dict) -> None:
    st.subheader(t("Retrieval ({n} questions)", n=ret["n"]))
    modes = sorted(ret["modes"], key=lambda m: MODE_ORDER.index(m["mode"]))
    col_mode, col_lat = t("Retrieval mode"), t("Avg latency (ms)")
    df = pd.DataFrame(
        {
            col_mode: [mode_label(m["mode"], LANG) for m in modes],
            "Hit@1": [m["hit@1"] for m in modes],
            "Hit@3": [m["hit@3"] for m in modes],
            "Hit@5": [m["hit@5"] for m in modes],
            "Hit@10": [m["hit@10"] for m in modes],
            "MRR@10": [m["mrr@10"] for m in modes],
            col_lat: [m["latency_ms"] for m in modes],
        }
    )
    pct = st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)
    st.dataframe(
        df,
        hide_index=True,
        width="stretch",
        column_config={
            "Hit@1": pct,
            "Hit@3": pct,
            "Hit@5": pct,
            "Hit@10": pct,
            "MRR@10": st.column_config.NumberColumn(format="%.3f"),
            col_lat: st.column_config.NumberColumn(format="%.0f"),
        },
    )
    st.bar_chart(
        df.set_index(col_mode)[["Hit@5", "MRR@10"]], stack=False, horizontal=True, sort=False
    )
    st.caption(
        t(
            "Hit@k: share of questions whose correct passage is in the top k. MRR: mean "
            "reciprocal rank of the correct passage; closer to 1 means it is usually first."
        )
    )


def chunking_section(ch: dict) -> None:
    st.subheader(
        t(
            "Chunking strategies ({docs} documents, {size}-char chunks)",
            docs=ch["documents"],
            size=ch["chunk_size"],
        )
    )
    rows = []
    used = ""
    col_strategy = t("Strategy")
    for s in ch["strategies"]:
        m = best_mode(s["retrieval"]["modes"])
        used = mode_label(m["mode"], LANG)
        rows.append(
            {
                col_strategy: strategy_label(s["strategy"], LANG),
                t("Chunks"): s["chunks"],
                t("Avg chars"): s["avg_chars"],
                "Hit@1": m["hit@1"],
                "Hit@5": m["hit@5"],
                "MRR@10": m["mrr@10"],
            }
        )
    df = pd.DataFrame(rows)
    pct = st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)
    st.dataframe(
        df,
        hide_index=True,
        width="stretch",
        column_config={
            "Hit@1": pct,
            "Hit@5": pct,
            "MRR@10": st.column_config.NumberColumn(format="%.3f"),
        },
    )
    st.bar_chart(
        df.set_index(col_strategy)[["Hit@5", "MRR@10"]], stack=False, horizontal=True, sort=False
    )
    st.caption(
        t(
            "All rows use {mode}; only the chunking strategy changes. Hits are judged by the "
            "same evidence.",
            mode=used,
        )
    )


def answers_section(ans: dict) -> None:
    s = ans["summary"]
    st.subheader(
        t(
            "Answers ({pos} answerable, {neg} unanswerable)",
            pos=s["answerable"],
            neg=s["unanswerable"],
        )
    )
    m = st.columns(4)
    m[0].metric(
        t("Answer rate"),
        _pct(s.get("answer_rate")),
        help=t("Answerable questions not wrongly declined"),
        border=True,
    )
    m[1].metric(
        t("Refusal accuracy"),
        _pct(s.get("refusal_accuracy")),
        help=t("Unanswerable questions correctly declined"),
        border=True,
    )
    m[2].metric(
        t("Citation rate"),
        _pct(s.get("citation_rate")),
        help=t("Answers with at least one source"),
        border=True,
    )
    m[3].metric(
        t("Evidence in context"),
        _pct(s.get("context_hit_rate")),
        help=t("The reference evidence reached the LLM"),
        border=True,
    )
    if s.get("ragas"):
        st.markdown("**RAGAS**")
        r = st.columns(4)
        for col, (key, label) in zip(r, RAGAS_LABEL.items(), strict=True):
            v = s["ragas"].get(key)
            col.metric(
                label,
                "—" if v is None else f"{v:.3f}",
                help=metric_label(key, LANG),
                border=True,
            )
    if s.get("ragas_note"):
        st.warning(s["ragas_note"], icon=":material/warning:")
    with st.expander(t("Per-question results")):
        rows = []
        for r in ans["rows"]:
            rg = r.get("ragas") or {}
            rows.append(
                {
                    t("Question"): r["question"],
                    t("Answer"): r.get("answer") or r.get("error", ""),
                    t("Answerable"): r.get("answerable"),
                    t("Answered"): r.get("found"),
                    t("Cited"): ", ".join(str(c) for c in r.get("cited", [])),
                    "Faithfulness": rg.get("faithfulness"),
                    t("Seconds"): r.get("latency_s"),
                }
            )
        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            width="stretch",
            column_config={"Faithfulness": st.column_config.NumberColumn(format="%.2f")},
        )


@st.dialog(t("Delete report"))
def delete_run_dialog(run_id: str) -> None:
    st.write(t("Delete this report?"))
    if st.button(t("Delete"), type="primary", icon=":material/delete:"):
        api.delete(f"/eval/runs/{run_id}")
        st.rerun()


with tab_reports:
    done = [r for r in runs if r["kind"] == "evaluate" and r["status"] == "done"]
    if not done:
        st.info(t("No reports yet. Start one in the Run tab."), icon=":material/info:")
    else:

        def _label(r: dict) -> str:
            s = r.get("summary") or {}
            bits = [fmt_time(r["created_at"]), r["testset"]]
            if s.get("hit@5") is not None:
                bits.append(f"Hit@5 {_pct(s['hit@5'])}")
            if s.get("faithfulness") is not None:
                bits.append(f"Faithfulness {s['faithfulness']:.2f}")
            return " · ".join(bits)

        top = st.columns([8, 2, 1], vertical_alignment="bottom")
        by_id = {r["id"]: r for r in done}
        rid = top[0].selectbox(t("Report"), list(by_id), format_func=lambda i: _label(by_id[i]))
        detail = _safe(lambda: api.get(f"/eval/runs/{rid}", lang=LANG))
        if detail and detail.get("report"):
            rep = detail["report"]
            top[1].download_button(
                t("Download Markdown"),
                detail.get("markdown") or "",
                file_name=f"eval-{rep['testset']}-{rid[:8]}.md",
                icon=":material/download:",
                width="stretch",
            )
            with top[2].popover("", icon=":material/more_vert:", width="stretch"):
                if st.button(t("Delete report"), icon=":material/delete:", width="stretch"):
                    delete_run_dialog(rid)
            cfg = rep.get("config", {})
            st.caption(
                t(
                    "{n} questions · LLM {llm} · Embedding {emb} · Reranker {rr} · "
                    "Chunking {strategy} {size}",
                    n=rep["items"],
                    llm=cfg.get("llm_model"),
                    emb=cfg.get("embed_model"),
                    rr=cfg.get("reranker_model") or t("off"),
                    strategy=strategy_label(cfg.get("chunk_strategy") or "", LANG),
                    size=cfg.get("chunk_size"),
                )
            )
            if rep.get("retrieval"):
                retrieval_section(rep["retrieval"])
            if rep.get("chunking"):
                chunking_section(rep["chunking"])
            if rep.get("answers"):
                answers_section(rep["answers"])
        elif detail:
            st.warning(t("Report file not found."))
