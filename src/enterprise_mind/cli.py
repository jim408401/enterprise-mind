"""命令列：enterprise-mind [start] | api | worker | ui | check | download-models"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys


def _resolve_kbs(names: list[str] | None, db_path) -> list[str]:
    from sqlalchemy import or_, select

    from .db import KnowledgeBase, session_scope

    if not names:
        return []
    ids = []
    with session_scope(db_path) as db:
        for n in names:
            kb = db.scalars(
                select(KnowledgeBase).where(or_(KnowledgeBase.id == n, KnowledgeBase.name == n))
            ).first()
            if kb is None:
                raise SystemExit(f"找不到知識庫：{n}")
            ids.append(kb.id)
    return ids


def _eval(args) -> int:
    """在目前的行程直接執行（不經過背景 worker），進度印在終端機。"""
    from .db import EvalRun, session_scope
    from .evaluation.runner import run_job
    from .services import get_services

    svc = get_services()
    kb_ids = _resolve_kbs(args.kb, svc.settings.db_path)
    if args.eval_cmd == "generate":
        kind = "generate"
        opts = {"n": args.n, "n_negative": args.negative, "append": args.append}
    else:
        kind = "evaluate"
        opts = {
            "retrieval": not args.no_retrieval,
            "chunking": args.chunking,
            "answers": not args.no_answers,
            "ragas": not args.no_ragas,
        }
    with session_scope(svc.settings.db_path) as db:
        run = EvalRun(kind=kind, testset=args.name, kb_ids=kb_ids, options=opts, created_by="cli")
        db.add(run)
        db.flush()
        run_id = run.id

    import threading
    import time

    done = threading.Event()

    def watch() -> None:
        last = None
        while not done.is_set():
            with session_scope(svc.settings.db_path) as db:
                p = db.get(EvalRun, run_id).progress
            if p and p != last:
                print(f"  {p}", flush=True)
                last = p
            time.sleep(1)

    t = threading.Thread(target=watch, daemon=True)
    t.start()
    run_job(run_id, svc)
    done.set()
    t.join(timeout=2)
    with session_scope(svc.settings.db_path) as db:
        run = db.get(EvalRun, run_id)
        status, error, summary = run.status, run.error, run.summary
    if status != "done":
        print(f"✗ 失敗：{error}")
        return 1
    if kind == "generate":
        print(f"✓ 已產生 {summary['generated']} 題，評測集「{args.name}」共 {summary['total']} 題")
        print(f"  檔案：{svc.settings.eval_dir / 'testsets' / (args.name + '.jsonl')}")
    else:
        md = svc.settings.eval_dir / "reports" / f"{run_id}.md"
        print(md.read_text(encoding="utf-8"))
        print(f"\n報告已存到 {md}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="enterprise-mind")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_start = sub.add_parser("start", help="一鍵啟動全部服務（預設指令）")
    p_start.add_argument("--api-port", type=int, default=8000)
    p_start.add_argument("--ui-port", type=int, default=8501)
    p_start.add_argument("--pull", action="store_true", help="缺少的 Ollama 模型自動下載")
    p_start.add_argument("--no-browser", action="store_true", help="不要自動開啟瀏覽器")

    p_api = sub.add_parser("api", help="啟動 FastAPI 服務")
    p_api.add_argument("--host", default="127.0.0.1")
    p_api.add_argument("--port", type=int, default=8000)
    p_api.add_argument("--reload", action="store_true")

    p_worker = sub.add_parser("worker", help="啟動 Huey 背景入庫 worker")
    p_worker.add_argument("-w", "--workers", type=int, default=1, help="24GB Mac 建議 1")

    p_ui = sub.add_parser("ui", help="啟動 Streamlit 前端")
    p_ui.add_argument("--port", type=int, default=8501)
    p_ui.add_argument("--headless", action="store_true", help="不要自動開啟瀏覽器")

    sub.add_parser("check", help="檢查 Ollama 模型與 Qdrant 連線")

    p_eval = sub.add_parser("eval", help="評測：出題、檢索／Chunking／回答評測")
    eval_sub = p_eval.add_subparsers(dest="eval_cmd", required=True)
    p_gen = eval_sub.add_parser("generate", help="從知識庫自動出題")
    p_gen.add_argument("--kb", action="append", required=True, help="知識庫名稱或 id，可重複")
    p_gen.add_argument("--name", default="default", help="評測集名稱")
    p_gen.add_argument("-n", type=int, default=20, help="有答案的題數")
    p_gen.add_argument("--negative", type=int, default=3, help="知識庫沒有答案的題數")
    p_gen.add_argument("--append", action="store_true", help="加到既有評測集後面")
    p_run = eval_sub.add_parser("run", help="執行評測並輸出報告")
    p_run.add_argument("--name", default="default", help="評測集名稱")
    p_run.add_argument("--kb", action="append", help="限定知識庫（預設用題目所屬的知識庫）")
    p_run.add_argument("--no-retrieval", action="store_true", help="略過檢索評測")
    p_run.add_argument("--chunking", action="store_true", help="比較 Chunking 策略（較久）")
    p_run.add_argument("--no-answers", action="store_true", help="略過回答評測")
    p_run.add_argument("--no-ragas", action="store_true", help="回答評測不跑 RAGAS")
    sub.add_parser("download-models", help="下載 Reranker 與 Docling 模型（之後可完全離線）")

    argv = list(sys.argv[1:] if argv is None else argv)
    # 不帶子指令（或只帶 start 的選項）＝一鍵啟動
    if not argv or (argv[0].startswith("-") and argv[0] not in ("-h", "--help")):
        argv = ["start", *argv]
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)

    if args.cmd == "start":
        from .launcher import start

        return start(
            args.api_port, args.ui_port, auto_pull=args.pull, open_browser=not args.no_browser
        )

    if args.cmd == "api":
        import uvicorn

        uvicorn.run(
            "enterprise_mind.api.main:app", host=args.host, port=args.port, reload=args.reload
        )
        return 0

    if args.cmd == "worker":
        # 上次被中斷、卡在處理中的文件重新排入佇列
        from .evaluation.runner import recover_interrupted_runs
        from .ingest import recover_interrupted
        from .services import get_services
        from .tasks import enqueue_eval, enqueue_ingest

        for doc_id in recover_interrupted(get_services()):
            logging.info("重新排入上次中斷的文件 %s", doc_id)
            enqueue_ingest(doc_id)
        for run_id in recover_interrupted_runs(get_services()):
            logging.info("重新排入上次中斷的評測 %s", run_id)
            enqueue_eval(run_id)
        cmd = [
            sys.executable,
            "-m",
            "huey.bin.huey_consumer",
            "enterprise_mind.tasks.huey",
            "-w",
            str(args.workers),
            "-k",
            "thread",
        ]
        return subprocess.call(cmd)

    if args.cmd == "ui":
        from pathlib import Path

        app = Path(__file__).parent / "ui" / "app.py"
        cmd = [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(app),
            "--server.port",
            str(args.port),
            "--server.address",
            "127.0.0.1",
            "--browser.gatherUsageStats",
            "false",
            "--client.toolbarMode",
            "minimal",
            "--server.headless",
            "true" if args.headless else "false",
        ]
        return subprocess.call(cmd)

    if args.cmd == "download-models":
        from pathlib import Path

        from huggingface_hub import snapshot_download

        from .config import get_settings

        s = get_settings()
        print(f"下載 Reranker {s.reranker_model} …")
        snapshot_download(s.reranker_model)
        target = s.docling_artifacts_path or (s.data_dir / "docling-models")
        print(f"下載 Docling 模型到 {target} …")
        rc = subprocess.call(
            [
                str(Path(sys.executable).with_name("docling-tools")),
                "models",
                "download",
                "layout",
                "tableformer",
                "-o",
                str(target),
            ]
        )
        if rc == 0:
            print(f"完成。請在 .env 設定 EM_DOCLING_ARTIFACTS_PATH={target}")
        return rc

    if args.cmd == "eval":
        return _eval(args)

    if args.cmd == "check":
        from .ollama import OllamaError
        from .services import get_services

        svc = get_services()
        ok = True
        try:
            models = svc.ollama.ping()
            for name in (svc.settings.vlm_model, svc.settings.embed_model):
                found = any(m.startswith(name) for m in models)
                ok &= found
                print(
                    f"{'✓' if found else '✗'} Ollama 模型 {name}"
                    + ("" if found else f"（請執行 ollama pull {name}）")
                )
        except OllamaError as exc:
            ok = False
            print(f"✗ 無法連線 Ollama：{exc}")
        try:
            svc.vectors.ensure_collection()
            print(
                f"✓ Qdrant {svc.settings.qdrant_url}（collection: {svc.settings.qdrant_collection}）"
            )
        except Exception as exc:  # noqa: BLE001
            ok = False
            print(f"✗ 無法連線 Qdrant：{exc}（請先 docker compose up -d）")
        return 0 if ok else 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
