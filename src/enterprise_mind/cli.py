"""命令列：enterprise-mind api | worker | check"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="enterprise-mind")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_api = sub.add_parser("api", help="啟動 FastAPI 服務")
    p_api.add_argument("--host", default="127.0.0.1")
    p_api.add_argument("--port", type=int, default=8000)
    p_api.add_argument("--reload", action="store_true")

    p_worker = sub.add_parser("worker", help="啟動 Huey 背景入庫 worker")
    p_worker.add_argument("-w", "--workers", type=int, default=1, help="24GB Mac 建議 1")

    sub.add_parser("check", help="檢查 Ollama 模型與 Qdrant 連線")

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )

    if args.cmd == "api":
        import uvicorn

        uvicorn.run(
            "enterprise_mind.api.main:app", host=args.host, port=args.port, reload=args.reload
        )
        return 0

    if args.cmd == "worker":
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
