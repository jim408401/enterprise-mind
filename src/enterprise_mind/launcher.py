"""一鍵啟動：Qdrant（Docker）→ 檢查 Ollama 模型 → 同時啟動 API、worker、前端。

Ctrl+C 會一起關閉；任何一個服務意外結束，其餘服務也會停止。
"""

from __future__ import annotations

import contextlib
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx

from .config import get_settings

COLORS = {"api": "\033[36m", "worker": "\033[35m", "ui": "\033[32m", "ollama": "\033[33m"}
RESET = "\033[0m"


def say(msg: str) -> None:
    print(f"\033[1m▸ {msg}{RESET}", flush=True)


def _reachable(url: str, timeout: float = 2.0) -> bool:
    try:
        httpx.get(url, timeout=timeout, trust_env=False)
        return True
    except httpx.HTTPError:
        return False


def _wait(url: str, seconds: int) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if _reachable(url):
            return True
        time.sleep(1)
    return False


def _project_root() -> Path | None:
    """往上找 docker-compose.yml，讓指令在子目錄執行也能用。"""
    for d in [Path.cwd(), *Path.cwd().parents]:
        if (d / "docker-compose.yml").exists():
            return d
    return None


def ensure_qdrant(url: str) -> bool:
    if url == ":memory:" or _reachable(url):
        return True
    root = _project_root()
    if root is None or shutil.which("docker") is None:
        say(f"連不到 Qdrant（{url}），也找不到 docker 或 docker-compose.yml")
        return False
    say("啟動 Qdrant（docker compose up -d）…")
    rc = subprocess.call(["docker", "compose", "up", "-d"], cwd=root)
    if rc != 0:
        say("docker compose 失敗，請確認 Docker Desktop 已開啟")
        return False
    if not _wait(url, 60):
        say("Qdrant 60 秒內沒有回應")
        return False
    return True


def ensure_ollama(base_url: str, procs: list) -> bool:
    if _reachable(f"{base_url}/api/tags"):
        return True
    if sys.platform == "darwin" and Path("/Applications/Ollama.app").exists():
        say("開啟 Ollama App…")
        subprocess.call(["open", "-a", "Ollama"])
    elif shutil.which("ollama"):
        say("啟動 ollama serve…")
        procs.append(("ollama", _spawn("ollama", ["ollama", "serve"])))
    else:
        say("找不到 Ollama，請先安裝：brew install ollama")
        return False
    if not _wait(f"{base_url}/api/tags", 30):
        say("Ollama 30 秒內沒有回應")
        return False
    return True


def ensure_models(base_url: str, models: list[str], auto_pull: bool) -> bool:
    tags = httpx.get(f"{base_url}/api/tags", timeout=5, trust_env=False).json().get("models", [])
    have = [m.get("name", "") for m in tags]
    missing = [m for m in models if not any(h == m or h.startswith(m + ":") for h in have)]
    if not missing:
        return True
    say(f"Ollama 缺少模型：{', '.join(missing)}")
    if not auto_pull:
        answer = input("要現在下載嗎？(y/N) ").strip().lower() if sys.stdin.isatty() else ""
        if answer not in ("y", "yes"):
            say("請手動執行：" + "；".join(f"ollama pull {m}" for m in missing))
            return False
    return all(subprocess.call(["ollama", "pull", m]) == 0 for m in missing)


def _spawn(name: str, cmd: list[str]) -> subprocess.Popen:
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
        start_new_session=True,  # 自己管理關閉，避免 Ctrl+C 讓子行程各自印一堆錯誤
    )
    color = COLORS.get(name, "")
    prefix = f"{color}{name:>6} │{RESET} "

    def pump() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(prefix + line)
            sys.stdout.flush()

    threading.Thread(target=pump, daemon=True).start()
    return proc


def _stop(procs: list[tuple[str, subprocess.Popen]]) -> None:
    for _, p in procs:
        if p.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(p.pid, signal.SIGTERM)
    deadline = time.monotonic() + 10
    for _, p in procs:
        try:
            p.wait(timeout=max(0.1, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)


def start(
    api_port: int = 8000, ui_port: int = 8501, auto_pull: bool = False, open_browser: bool = True
) -> int:
    s = get_settings()
    procs: list[tuple[str, subprocess.Popen]] = []

    if not ensure_qdrant(s.qdrant_url):
        return 1
    if not ensure_ollama(s.ollama_base_url, procs):
        return 1
    if not ensure_models(
        s.ollama_base_url, sorted({s.vlm_model, s.llm_model, s.embed_model}), auto_pull
    ):
        _stop(procs)
        return 1

    exe = [sys.executable, "-m", "enterprise_mind.cli"]
    api_url = f"http://127.0.0.1:{api_port}"
    os.environ["EM_API_URL"] = api_url  # 前端連到這個 API

    say("啟動 API、worker、前端…")
    procs.append(("api", _spawn("api", [*exe, "api", "--port", str(api_port)])))
    procs.append(("worker", _spawn("worker", [*exe, "worker"])))
    if not _wait(f"{api_url}/health", 60):
        say("API 60 秒內沒有啟動，請看上方 api 的錯誤訊息")
        _stop(procs)
        return 1
    ui_cmd = [*exe, "ui", "--port", str(ui_port)]
    if not open_browser:
        ui_cmd.append("--headless")
    procs.append(("ui", _spawn("ui", ui_cmd)))

    say(f"全部就緒 → 前端 http://127.0.0.1:{ui_port}　API 文件 {api_url}/docs　（Ctrl+C 結束）")
    try:
        while True:
            for name, p in procs:
                if p.poll() is not None:
                    say(f"{name} 已結束（代碼 {p.returncode}），關閉其他服務")
                    return p.returncode or 1
            time.sleep(1)
    except KeyboardInterrupt:
        print()
        say("關閉中…")
        return 0
    finally:
        _stop(procs)
        say("已全部關閉（Qdrant 容器保持執行，關閉請用 docker compose down）")
