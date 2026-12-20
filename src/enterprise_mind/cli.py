"""Command line: enterprise-mind [start] | api | worker | ui | check | download-models | eval"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import time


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
                raise SystemExit(f"Knowledge base not found: {n}")
            ids.append(kb.id)
    return ids


def _eval_options(args) -> tuple[str, dict]:
    if args.eval_cmd == "generate":
        return "generate", {"n": args.n, "n_negative": args.negative, "append": args.append}
    return "evaluate", {
        "retrieval": not args.no_retrieval,
        "chunking": args.chunking,
        "answers": not args.no_answers,
        "ragas": not args.no_ragas,
    }


def _print_result(kind: str, name: str, status: str, error, summary, markdown, eval_dir) -> int:
    if status != "done":
        print(f"Failed: {error}")
        return 1
    if kind == "generate":
        print(
            f"Generated {summary['generated']} questions; test set '{name}' has {summary['total']}"
        )
        print(f"  File: {eval_dir / 'testsets' / (name + '.jsonl')}")
    else:
        print(markdown or "")
    return 0


def _eval_via_api(api: str, args, kind: str, opts: dict, kb_ids: list[str], eval_dir) -> int:
    import httpx

    c = httpx.Client(base_url=api, timeout=30, trust_env=False)
    r = c.post(
        "/eval/runs",
        json={
            "kind": kind,
            "testset": args.name,
            "kb_ids": kb_ids,
            "options": opts,
            "created_by": "cli",
        },
    )
    if r.status_code >= 400:
        print(f"Failed: {r.json().get('detail', r.text)}")
        return 1
    run_id, last = r.json()["id"], None
    while True:
        run = c.get(f"/eval/runs/{run_id}").json()
        if run.get("progress") and run["progress"] != last:
            print(f"  {run['progress']}", flush=True)
            last = run["progress"]
        if run["status"] in ("done", "failed"):
            return _print_result(
                kind,
                args.name,
                run["status"],
                run["error"],
                run["summary"],
                run.get("markdown"),
                eval_dir,
            )
        time.sleep(1)


def _eval(args) -> int:
    """Runs through the API when it is up (it owns the vector store), otherwise in this process."""
    import threading

    import httpx

    from .config import get_settings
    from .db import EvalRun, session_scope

    s = get_settings()
    kb_ids = _resolve_kbs(args.kb, s.db_path)
    kind, opts = _eval_options(args)
    try:
        httpx.get(f"{args.api}/health", timeout=3, trust_env=False)
        return _eval_via_api(args.api, args, kind, opts, kb_ids, s.eval_dir)
    except httpx.HTTPError:
        pass

    from .evaluation.runner import run_job
    from .services import get_services

    svc = get_services()
    with session_scope(s.db_path) as db:
        run = EvalRun(kind=kind, testset=args.name, kb_ids=kb_ids, options=opts, created_by="cli")
        db.add(run)
        db.flush()
        run_id = run.id

    done = threading.Event()

    def watch() -> None:
        last = None
        while not done.is_set():
            with session_scope(s.db_path) as db:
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
    with session_scope(s.db_path) as db:
        run = db.get(EvalRun, run_id)
        status, error, summary = run.status, run.error, run.summary
    md = s.eval_dir / "reports" / f"{run_id}.md"
    text = md.read_text(encoding="utf-8") if md.exists() else None
    return _print_result(kind, args.name, status, error, summary, text, s.eval_dir)


def _download_models() -> int:
    from pathlib import Path

    from huggingface_hub import snapshot_download

    from .config import get_settings

    s = get_settings()
    print(f"Downloading reranker {s.reranker_model}...")
    snapshot_download(s.reranker_model)
    target = s.docling_artifacts_path or (s.data_dir / "docling-models")
    print(f"Downloading Docling models to {target}...")
    tool = Path(sys.executable).with_name(
        "docling-tools.exe" if sys.platform == "win32" else "docling-tools"
    )
    rc = subprocess.call(
        [str(tool), "models", "download", "layout", "tableformer", "-o", str(target)]
    )
    if rc != 0:
        return rc
    print("Checking the built-in OCR engine...")
    try:
        from .parsing.ocr import builtin_engine

        builtin_engine()
    except Exception as exc:  # noqa: BLE001
        print(f"  Built-in OCR unavailable: {exc}")
    print("Done. Models are cached locally; enterprise-mind now runs offline.")
    return 0


def _check() -> int:
    from .ollama import OllamaError, model_installed
    from .services import get_services

    svc = get_services()
    s = svc.settings
    ok = True
    try:
        installed = svc.ollama.ping()
        for role, name in (
            ("answers", s.llm_model),
            ("vision/OCR", s.vlm_model),
            ("embedding", s.embed_model),
        ):
            found = model_installed(name, installed)
            ok &= found
            print(
                f"{'OK ' if found else 'MISSING'} Ollama model for {role}: {name}"
                + ("" if found else f"  (ollama pull {name})")
            )
    except OllamaError as exc:
        ok = False
        print(f"MISSING Ollama at {s.ollama_base_url}: {exc}")
    if s.qdrant_local:
        print(f"OK  Qdrant: embedded storage in {s.qdrant_local_path}")
    else:
        try:
            svc.vectors.client.get_collections()
            print(f"OK  Qdrant: {s.qdrant_url}")
        except Exception as exc:  # noqa: BLE001
            ok = False
            print(f"MISSING Qdrant at {s.qdrant_url}: {exc}  (docker compose up -d)")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="enterprise-mind")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_start = sub.add_parser("start", help="Start everything (default command)")
    p_start.add_argument("--api-port", type=int, default=8000)
    p_start.add_argument("--ui-port", type=int, default=8501)
    p_start.add_argument("--pull", action="store_true", help="Download missing Ollama models")
    p_start.add_argument("--no-browser", action="store_true", help="Do not open a browser")

    p_api = sub.add_parser("api", help="Run the FastAPI server")
    p_api.add_argument("--host", default="127.0.0.1")
    p_api.add_argument("--port", type=int, default=8000)
    p_api.add_argument("--reload", action="store_true")

    p_worker = sub.add_parser("worker", help="Run the background worker (Qdrant server mode)")
    p_worker.add_argument("-w", "--workers", type=int, default=1)

    p_ui = sub.add_parser("ui", help="Run the Streamlit web UI")
    p_ui.add_argument("--port", type=int, default=8501)
    p_ui.add_argument("--headless", action="store_true", help="Do not open a browser")

    sub.add_parser("check", help="Check Ollama models and Qdrant")
    sub.add_parser("download-models", help="Download reranker and Docling models for offline use")

    p_eval = sub.add_parser("eval", help="Evaluation: generate questions, run evaluations")
    p_eval.add_argument("--api", default="http://127.0.0.1:8000", help="API to use if running")
    eval_sub = p_eval.add_subparsers(dest="eval_cmd", required=True)
    p_gen = eval_sub.add_parser("generate", help="Generate a test set from knowledge bases")
    p_gen.add_argument("--kb", action="append", required=True, help="Knowledge base name or id")
    p_gen.add_argument("--name", default="default", help="Test set name")
    p_gen.add_argument("-n", type=int, default=20, help="Answerable questions")
    p_gen.add_argument("--negative", type=int, default=3, help="Unanswerable questions")
    p_gen.add_argument("--append", action="store_true", help="Add to an existing test set")
    p_run = eval_sub.add_parser("run", help="Run an evaluation and print the report")
    p_run.add_argument("--name", default="default", help="Test set name")
    p_run.add_argument("--kb", action="append", help="Limit to knowledge bases")
    p_run.add_argument("--no-retrieval", action="store_true", help="Skip the retrieval test")
    p_run.add_argument("--chunking", action="store_true", help="Compare chunking strategies")
    p_run.add_argument("--no-answers", action="store_true", help="Skip the answer test")
    p_run.add_argument("--no-ragas", action="store_true", help="Answer test without RAGAS")

    argv = list(sys.argv[1:] if argv is None else argv)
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
        from .config import get_settings

        if get_settings().qdrant_local:
            print("With embedded Qdrant storage the API runs the worker; start the API instead.")
            return 1
        from .worker import requeue_interrupted

        requeue_interrupted()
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
        return _download_models()

    if args.cmd == "eval":
        return _eval(args)

    if args.cmd == "check":
        return _check()
    return 1


if __name__ == "__main__":
    sys.exit(main())
