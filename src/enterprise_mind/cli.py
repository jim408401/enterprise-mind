"""命令列：enterprise-mind [start] | api | worker | ui | check | download-models"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys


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
        from .ingest import recover_interrupted
        from .services import get_services
        from .tasks import enqueue_ingest

        for doc_id in recover_interrupted(get_services()):
            logging.info("重新排入上次中斷的文件 %s", doc_id)
            enqueue_ingest(doc_id)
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
