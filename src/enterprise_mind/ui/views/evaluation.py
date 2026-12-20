from pathlib import Path

import pandas as pd
import streamlit as st

from enterprise_mind.evaluation.modes import best_mode
from enterprise_mind.ui import api
from enterprise_mind.ui.common import current_user, fmt_time

st.title("評測")
st.caption(
    "用一份評測集量化檢索與回答品質：自動出題 → 執行評測 → 比較不同設定。"
    "評測在背景執行，期間可以切到其他頁面。"
)

RUN_STATUS = {"queued": "⏳ 排隊中", "running": "⚙️ 執行中", "done": "✅ 完成", "failed": "❌ 失敗"}
MODE_ORDER = ["dense", "bm25", "hybrid", "hybrid_rerank"]
RAGAS_LABEL = {
    "faithfulness": "Faithfulness",
    "answer_relevancy": "Answer Relevancy",
    "context_precision": "Context Precision",
    "context_recall": "Context Recall",
}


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
        "還沒有知識庫。先到「上傳文件」建立知識庫並上傳文件，才能出題評測。", icon=":material/info:"
    )
    st.page_link(
        str(Path(__file__).parent / "upload.py"),
        label="前往上傳文件",
        icon=":material/upload_file:",
    )
    st.stop()

runs = _safe(lambda: api.get("/eval/runs"), []) or []
active = next((r for r in runs if r["status"] in ("queued", "running")), None)


# ---------------- 執行中的工作 ----------------


@st.fragment(run_every=2)
def active_job(run_id: str) -> None:
    try:
        r = api.get(f"/eval/runs/{run_id}")
    except api.ApiError:
        return
    if r["status"] in ("done", "failed"):
        st.rerun(scope="app")
    what = "出題" if r["kind"] == "generate" else "評測"
    with st.container(border=True):
        st.markdown(f"**{RUN_STATUS[r['status']]}：{what}「{r['testset']}」**")
        st.caption(r.get("progress") or "等待背景 worker 開始處理…")


if active:
    active_job(active["id"])

last = runs[0] if runs else None
if last and last["status"] == "failed" and st.session_state.get("seen_failed") != last["id"]:
    st.error(f"上一個工作失敗：{last['error']}", icon=":material/error:")
    st.session_state["seen_failed"] = last["id"]

tab_sets, tab_run, tab_reports = st.tabs(["評測集", "執行評測", "報告"])


# ---------------- 評測集 ----------------


@st.dialog("自動出題")
def generate_dialog(default_name: str) -> None:
    st.caption("從知識庫抽出段落，請 LLM 出題並附上標準答案與原文出處。每題約 10–30 秒。")
    name = st.text_input("評測集名稱", value=default_name, help="只能用中英文、數字、底線與連字號")
    scope = st.pills(
        "知識庫",
        list(kb_name),
        format_func=kb_name.get,
        selection_mode="multi",
        default=list(kb_name)[:1],
    )
    c1, c2 = st.columns(2)
    n = c1.number_input("有答案的題數", 3, 200, 20, step=5)
    neg = c2.number_input("無答案的題數", 0, 50, 3, help="測試系統會不會老實說找不到")
    append = st.toggle("加到既有評測集後面", value=False)
    if st.button("開始出題", type="primary", disabled=not (name and scope) or bool(active)):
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


@st.dialog("刪除評測集")
def delete_testset_dialog(name: str) -> None:
    st.write(f"確定要刪除評測集「{name}」嗎？這個動作無法復原。")
    if st.button("刪除", type="primary", icon=":material/delete:"):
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
            "評測集",
            names,
            index=names.index(remembered) if remembered in names else 0,
            format_func=lambda n: next(f"{n}（{s['items']} 題）" for s in sets if s["name"] == n),
        )
        st.session_state["testset"] = name
    else:
        name = None
        top[0].info("還沒有評測集，先自動出題。", icon=":material/info:")
    if top[1].button(
        "自動出題", icon=":material/auto_awesome:", width="stretch", disabled=bool(active)
    ):
        generate_dialog(name or "default")
    if top[2].button(
        "加入有評價的回答",
        icon=":material/thumbs_up_down:",
        width="stretch",
        help="把聊天中按過讚／倒讚的問題加進評測集。按讚的回答會當作標準答案。",
    ):
        target = name or "default"
        r = _safe(lambda: api.post(f"/eval/testsets/{target}/from-feedback"))
        if r is not None:
            st.session_state["testset"] = target
            st.toast(f"加入 {r['added']} 題", icon=":material/check:")
            st.rerun()
    if name:
        with top[3].popover("", icon=":material/more_vert:", width="stretch"):
            if st.button("刪除評測集", icon=":material/delete:", width="stretch"):
                delete_testset_dialog(name)

    if name:
        items = _safe(lambda: api.get(f"/eval/testsets/{name}"), []) or []
        info = next(s for s in sets if s["name"] == name)
        m = st.columns(3)
        m[0].metric("題數", info["items"], border=True)
        m[1].metric("有原文出處（可評檢索）", info["with_evidence"], border=True)
        m[2].metric("無答案題", info["items"] - info["answerable"], border=True)

        st.caption(
            "可以直接在表格中修改、刪除或新增題目，改完按「儲存」。"
            "「原文出處」是文件中能回答問題的原句，用來判斷有沒有檢索到正確段落。"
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
                "question": st.column_config.TextColumn("問題", width="large", required=True),
                "reference": st.column_config.TextColumn("標準答案", width="large"),
                "evidence": st.column_config.TextColumn("原文出處", width="medium"),
                "answerable": st.column_config.CheckboxColumn("有答案", default=True),
                "filename": st.column_config.TextColumn("文件", disabled=True),
                "page": st.column_config.NumberColumn("頁", disabled=True, format="%d"),
                "source": st.column_config.TextColumn("來源", disabled=True, default="manual"),
            },
        )
        if st.button("儲存", type="primary", icon=":material/save:"):
            rows = edited.astype(object).where(pd.notna(edited), None).to_dict("records")
            for r in rows:
                if not r.get("id"):
                    r.pop("id", None)
                    r["source"] = r.get("source") or "manual"
            res = _safe(lambda: api.put(f"/eval/testsets/{name}", rows))
            if res is not None:
                st.toast(f"已儲存 {res['items']} 題", icon=":material/check:")
                st.rerun()


# ---------------- 執行評測 ----------------

with tab_run:
    sets = _safe(lambda: api.get("/eval/testsets"), []) or []
    if not sets:
        st.info("先在「評測集」分頁自動出題。", icon=":material/info:")
    else:
        names = [s["name"] for s in sets]
        remembered = st.session_state.get("testset")
        ts = st.selectbox(
            "評測集",
            names,
            index=names.index(remembered) if remembered in names else 0,
            key="run_testset",
        )
        scope = st.pills(
            "知識庫範圍",
            list(kb_name),
            format_func=kb_name.get,
            selection_mode="multi",
            help="不選＝使用題目所屬的知識庫",
            key="run_scope",
        )
        st.markdown("**評測項目**")
        c1, c2 = st.columns(2)
        do_ret = c1.toggle(
            "檢索評測",
            value=True,
            help="比較向量、BM25、混合、混合＋Rerank 的 Hit@k 與 MRR；不需呼叫 LLM，很快",
        )
        do_chunk = c1.toggle(
            "Chunking 策略比較",
            value=False,
            help="用三種切塊策略各建一份暫存索引再比較；需要重新向量化，文件多時較久",
        )
        do_ans = c2.toggle(
            "回答評測", value=True, help="實際跑完整問答，計算作答率、拒答正確率、引用率"
        )
        do_ragas = c2.toggle(
            "RAGAS 評分",
            value=True,
            disabled=not do_ans,
            help="用本機 LLM 當評審計算 Faithfulness 等指標；每題約 1–3 分鐘",
        )
        if do_ans and do_ragas:
            n_items = next(s["items"] for s in sets if s["name"] == ts)
            st.caption(f"預估時間：RAGAS 約 {n_items}–{n_items * 3} 分鐘（依題數與模型速度而定）")
        if st.button(
            "開始評測",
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
            st.caption("已有工作在執行中，完成後才能開始新的評測。")


# ---------------- 報告 ----------------


def retrieval_section(ret: dict) -> None:
    st.subheader(f"檢索評測（{ret['n']} 題）")
    modes = sorted(ret["modes"], key=lambda m: MODE_ORDER.index(m["mode"]))
    df = pd.DataFrame(
        {
            "檢索方式": [m["label"] for m in modes],
            "Hit@1": [m["hit@1"] for m in modes],
            "Hit@3": [m["hit@3"] for m in modes],
            "Hit@5": [m["hit@5"] for m in modes],
            "Hit@10": [m["hit@10"] for m in modes],
            "MRR@10": [m["mrr@10"] for m in modes],
            "平均耗時 (ms)": [m["latency_ms"] for m in modes],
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
            "平均耗時 (ms)": st.column_config.NumberColumn(format="%.0f"),
        },
    )
    st.bar_chart(
        df.set_index("檢索方式")[["Hit@5", "MRR@10"]], stack=False, horizontal=True, sort=False
    )
    st.caption(
        "Hit@k：正確段落出現在前 k 名的比例。MRR：正確段落名次倒數的平均，越接近 1 代表越常排第一。"
    )


def chunking_section(ch: dict) -> None:
    st.subheader(f"Chunking 策略比較（{ch['documents']} 份文件，chunk {ch['chunk_size']} 字）")
    rows = []
    mode_label = ""
    for s in ch["strategies"]:
        m = best_mode(s["retrieval"]["modes"])
        mode_label = m["label"]
        rows.append(
            {
                "策略": s["label"],
                "塊數": s["chunks"],
                "平均字數": s["avg_chars"],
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
        df.set_index("策略")[["Hit@5", "MRR@10"]], stack=False, horizontal=True, sort=False
    )
    st.caption(f"檢索方式皆為{mode_label}，只改變切塊策略；以同一份評測集的原文出處判斷是否命中。")


def answers_section(ans: dict) -> None:
    s = ans["summary"]
    st.subheader(f"回答評測（有答案 {s['answerable']} 題、無答案 {s['unanswerable']} 題）")
    m = st.columns(4)
    m[0].metric(
        "作答率", _pct(s.get("answer_rate")), help="有答案的題目沒有誤答「找不到」", border=True
    )
    m[1].metric(
        "拒答正確率",
        _pct(s.get("refusal_accuracy")),
        help="沒有答案的題目正確回答「找不到」",
        border=True,
    )
    m[2].metric("引用率", _pct(s.get("citation_rate")), help="作答時至少附一個來源", border=True)
    m[3].metric(
        "原文出處命中率",
        _pct(s.get("context_hit_rate")),
        help="送進 LLM 的資料中包含標準答案的原文出處",
        border=True,
    )
    if s.get("ragas"):
        st.markdown("**RAGAS**")
        r = st.columns(4)
        for col, (key, label) in zip(r, RAGAS_LABEL.items(), strict=True):
            v = s["ragas"].get(key)
            col.metric(label, "—" if v is None else f"{v:.3f}", border=True)
    if s.get("ragas_note"):
        st.warning(s["ragas_note"], icon=":material/warning:")
    with st.expander("逐題結果"):
        rows = []
        for r in ans["rows"]:
            rg = r.get("ragas") or {}
            rows.append(
                {
                    "問題": r["question"],
                    "回答": r.get("answer") or r.get("error", ""),
                    "有答案": r.get("answerable"),
                    "系統作答": r.get("found"),
                    "引用": ", ".join(str(c) for c in r.get("cited", [])),
                    "Faithfulness": rg.get("faithfulness"),
                    "秒": r.get("latency_s"),
                }
            )
        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            width="stretch",
            column_config={"Faithfulness": st.column_config.NumberColumn(format="%.2f")},
        )


@st.dialog("刪除報告")
def delete_run_dialog(run_id: str) -> None:
    st.write("確定要刪除這份評測報告嗎？")
    if st.button("刪除", type="primary", icon=":material/delete:"):
        api.delete(f"/eval/runs/{run_id}")
        st.rerun()


with tab_reports:
    done = [r for r in runs if r["kind"] == "evaluate" and r["status"] == "done"]
    if not done:
        st.info("還沒有評測報告。到「執行評測」分頁開始第一次評測。", icon=":material/info:")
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
        rid = top[0].selectbox("報告", list(by_id), format_func=lambda i: _label(by_id[i]))
        detail = _safe(lambda: api.get(f"/eval/runs/{rid}"))
        if detail and detail.get("report"):
            rep = detail["report"]
            top[1].download_button(
                "下載 Markdown",
                detail.get("markdown") or "",
                file_name=f"eval-{rep['testset']}-{rid[:8]}.md",
                icon=":material/download:",
                width="stretch",
            )
            with top[2].popover("", icon=":material/more_vert:", width="stretch"):
                if st.button("刪除報告", icon=":material/delete:", width="stretch"):
                    delete_run_dialog(rid)
            cfg = rep.get("config", {})
            st.caption(
                f"{rep['items']} 題 · LLM {cfg.get('llm_model')} · Embedding {cfg.get('embed_model')}"
                f" · Reranker {cfg.get('reranker_model') or '未啟用'} · 切塊 {cfg.get('chunk_strategy')}"
                f" {cfg.get('chunk_size')} 字"
            )
            if rep.get("retrieval"):
                retrieval_section(rep["retrieval"])
            if rep.get("chunking"):
                chunking_section(rep["chunking"])
            if rep.get("answers"):
                answers_section(rep["answers"])
        elif detail:
            st.warning("找不到這份報告的檔案。")
