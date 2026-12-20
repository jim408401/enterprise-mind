"""One command start: vector store -> Ollama -> API, worker and web UI.

Works on macOS, Linux and Windows. Ctrl+C stops everything; if one service exits,
the others are stopped too.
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
from .ollama import model_installed

WINDOWS = os.name == "nt"
COLORS = {"api": "\033[36m", "worker": "\033[35m", "ui": "\033[32m", "ollama": "\033[33m"}
RESET = "\033[0m"


def say(msg: str) -> None:
    print(f"\033[1m> {msg}{RESET}", flush=True)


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
    for d in [Path.cwd(), *Path.cwd().parents]:
        if (d / "docker-compose.yml").exists():
            return d
    return None


def ensure_qdrant(url: str) -> bool:
    if url in (":memory:", "local") or _reachable(url):
        return True
    root = _project_root()
    if root is None or shutil.which("docker") is None:
        say(
            f"Cannot reach Qdrant at {url}. Start it, or set EM_QDRANT_URL=local to use "
            "embedded storage without Docker."
        )
        return False
    say("Starting Qdrant (docker compose up -d)...")
    if subprocess.call(["docker", "compose", "up", "-d"], cwd=root) != 0:
        say("docker compose failed. Is Docker running?")
        return False
    if not _wait(url, 60):
        say("Qdrant did not respond within 60 seconds")
        return False
    return True


def _ollama_app() -> list[str] | None:
    """Command that opens the Ollama desktop app, if it is installed."""
    if sys.platform == "darwin" and Path("/Applications/Ollama.app").exists():
        return ["open", "-a", "Ollama"]
    if WINDOWS:
        exe = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama app.exe"
        if exe.exists():
            return [str(exe)]
    return None


def ensure_ollama(base_url: str, procs: list) -> bool:
    if _reachable(f"{base_url}/api/tags"):
        return True
    app = _ollama_app()
    if app:
        say("Opening the Ollama app...")
        subprocess.Popen(app)
    elif shutil.which("ollama"):
        say("Starting ollama serve...")
        procs.append(("ollama", _spawn("ollama", ["ollama", "serve"])))
    else:
        say("Ollama is not installed. Get it from https://ollama.com/download")
        return False
    if not _wait(f"{base_url}/api/tags", 30):
        say("Ollama did not respond within 30 seconds")
        return False
    return True


def ensure_models(base_url: str, models: list[str], auto_pull: bool) -> bool:
    tags = httpx.get(f"{base_url}/api/tags", timeout=5, trust_env=False).json().get("models", [])
    have = [m.get("name", "") for m in tags]
    missing = [m for m in models if not model_installed(m, have)]
    if not missing:
        return True
    say(f"Ollama is missing: {', '.join(missing)}")
    if not auto_pull:
        answer = input("Download now? [y/N] ").strip().lower() if sys.stdin.isatty() else ""
        if answer not in ("y", "yes"):
            say(
                "Continuing without them. Pick installed models on the Settings page, or run: "
                + "; ".join(f"ollama pull {m}" for m in missing)
            )
            return True
    for m in missing:
        say(f"Downloading {m}...")
        with httpx.stream(
            "POST", f"{base_url}/api/pull", json={"model": m}, timeout=None, trust_env=False
        ) as resp:
            last = ""
            for line in resp.iter_lines():
                if '"error"' in line:
                    say(f"Download failed: {line}")
                    return False
                status = (
                    line.split('"status":"', 1)[-1].split('"', 1)[0] if '"status"' in line else ""
                )
                if status and status != last:
                    print(f"  {status}", flush=True)
                    last = status
    return True


def _spawn(name: str, cmd: list[str]) -> subprocess.Popen:
    kwargs: dict = {}
    if WINDOWS:
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True  # we stop children ourselves
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"},
        **kwargs,
    )
    prefix = f"{COLORS.get(name, '')}{name:>6} |{RESET} "

    def pump() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(prefix + line)
            sys.stdout.flush()

    threading.Thread(target=pump, daemon=True).start()
    return proc


def _terminate(p: subprocess.Popen, force: bool = False) -> None:
    with contextlib.suppress(ProcessLookupError, OSError):
        if WINDOWS:
            if force:
                p.kill()
            else:
                p.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            os.killpg(p.pid, signal.SIGKILL if force else signal.SIGTERM)


def _stop(procs: list[tuple[str, subprocess.Popen]]) -> None:
    for _, p in procs:
        if p.poll() is None:
            _terminate(p)
    deadline = time.monotonic() + 10
    for _, p in procs:
        try:
            p.wait(timeout=max(0.1, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            _terminate(p, force=True)


def start(
    api_port: int = 8000, ui_port: int = 8501, auto_pull: bool = False, open_browser: bool = True
) -> int:
    if WINDOWS:
        os.system("")  # enable ANSI colors in the Windows console
    s = get_settings()
    procs: list[tuple[str, subprocess.Popen]] = []

    def _interrupt(_signum, _frame):
        raise KeyboardInterrupt

    # treat SIGTERM (and SIGHUP when the terminal closes) like Ctrl+C so children are stopped
    for name in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), _interrupt)

    try:
        if not ensure_qdrant(s.qdrant_url):
            return 1
        if not ensure_ollama(s.ollama_base_url, procs):
            return 1
        if not ensure_models(
            s.ollama_base_url, sorted({s.vlm_model, s.llm_model, s.embed_model}), auto_pull
        ):
            return 1

        exe = [sys.executable, "-m", "enterprise_mind.cli"]
        api_url = f"http://127.0.0.1:{api_port}"
        os.environ["EM_API_URL"] = api_url  # the web UI talks to this API

        say("Starting the API, worker and web UI...")
        procs.append(("api", _spawn("api", [*exe, "api", "--port", str(api_port)])))
        if not s.qdrant_local:  # with embedded storage the API runs the worker itself
            procs.append(("worker", _spawn("worker", [*exe, "worker"])))
        if not _wait(f"{api_url}/health", 90):
            say("The API did not start within 90 seconds; see the api lines above")
            return 1
        ui_cmd = [*exe, "ui", "--port", str(ui_port)]
        if not open_browser:
            ui_cmd.append("--headless")
        procs.append(("ui", _spawn("ui", ui_cmd)))

        say(f"Ready: web UI http://127.0.0.1:{ui_port}  API docs {api_url}/docs  (Ctrl+C to stop)")
        while True:
            for name, p in procs:
                if p.poll() is not None:
                    say(f"{name} exited with code {p.returncode}; stopping the rest")
                    return p.returncode or 1
            time.sleep(1)
    except KeyboardInterrupt:
        print()
        say("Stopping...")
        return 0
    finally:
        if procs:
            _stop(procs)
            say("Stopped.")
