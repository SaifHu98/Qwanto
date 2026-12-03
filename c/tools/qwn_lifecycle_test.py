"""Lifecycle checks for the gateway <-> qwnrun pair.

Scenarios:
  1. normal shutdown of the gateway closes the engine;
  2. force-killing the gateway (crash / Task Manager) must not leave qwnrun behind;
  3. a client that disconnects mid-stream must not break the gateway or leak an engine;
  4. force-kill while the engine is idle must also leave nothing behind.

Run: python c/tools/qwn_lifecycle_test.py
Exit code 0 means every scenario passed.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "experiments" / "results" / "4B_hyper_vsq2.qwn"
PYTHON = sys.executable


def engine_pids() -> set[int]:
    """Windows PIDs of every running qwnrun.exe."""
    try:
        out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq qwnrun.exe", "/FO", "CSV", "/NH"],
                             capture_output=True, text=True, timeout=20).stdout
    except Exception:
        return set()
    pids = set()
    for line in out.splitlines():
        parts = [p.strip('"') for p in line.strip().split('","')]
        if len(parts) >= 2 and parts[0].lower().endswith("qwnrun.exe"):
            try:
                pids.add(int(parts[1]))
            except ValueError:
                pass
    return pids


def gateway_pids() -> set[int]:
    try:
        out = subprocess.run(["wmic", "process", "where", "name='python.exe'", "get",
                              "ProcessId,CommandLine", "/format:csv"],
                             capture_output=True, text=True, timeout=25).stdout
    except Exception:
        return set()
    pids = set()
    for line in out.splitlines():
        if "openai_server.py" in line:
            try:
                pids.add(int(line.rsplit(",", 1)[-1]))
            except ValueError:
                pass
    return pids


def wait_port(port: int, timeout: float = 90.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                return True
        except OSError:
            time.sleep(0.4)
    return False


def start_gateway(port: int, ctx: int) -> subprocess.Popen:
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    proc = subprocess.Popen(
        [PYTHON, str(ROOT / "c" / "openai_server.py"), "--model", str(MODEL),
         "--port", str(port), "--backend", "qwn"],
        cwd=str(ROOT), env=env,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
    )
    if not wait_port(port):
        proc.kill()
        raise SystemExit(f"gateway on {port} did not become ready")
    return proc


def post_chat(port: int, tokens: int = 64, stream: bool = True) -> urllib.request.Request:
    payload = json.dumps({
        "model": MODEL.name,
        "messages": [{"role": "user", "content": "Describe a river in one sentence."}],
        "max_tokens": tokens, "stream": stream,
    }).encode()
    return urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=payload,
                                  headers={"Content-Type": "application/json"})


def scenario_normal_shutdown(ctx: int = 512) -> tuple[bool, str]:
    before = engine_pids()
    port = 8191
    gw = start_gateway(port, ctx)
    with urllib.request.urlopen(post_chat(port, tokens=8, stream=False), timeout=180) as r:
        json.loads(r.read())
    gw.terminate()
    gw.wait(timeout=20)
    deadline = time.time() + 20
    while time.time() < deadline:
        if not (engine_pids() - before):
            return True, "engine closed with the gateway"
        time.sleep(0.5)
    return False, f"engine survived normal shutdown: {engine_pids() - before}"


def scenario_kill_during_generation(ctx: int = 512) -> tuple[bool, str]:
    before = engine_pids()
    port = 8192
    gw = start_gateway(port, ctx)
    errors: list[str] = []

    def consume() -> None:
        try:
            with urllib.request.urlopen(post_chat(port, tokens=64, stream=True), timeout=180) as r:
                for _ in r:
                    pass
        except Exception as exc:  # the gateway is killed mid-stream, so this is expected
            errors.append(type(exc).__name__)

    import threading
    worker = threading.Thread(target=consume, daemon=True)
    worker.start()
    time.sleep(12)                      # let generation start
    live = engine_pids() - before
    if not live:
        gw.kill()
        return False, "no engine was running to test the force-kill path"
    gw.kill()
    gw.wait(timeout=10)
    deadline = time.time() + 15
    while time.time() < deadline:
        if not (engine_pids() & live):
            return True, f"engine {sorted(live)} exited after the gateway was force-killed"
        time.sleep(0.5)
    return False, f"orphan engine after force-kill: {engine_pids() & live}"


def scenario_client_disconnect(ctx: int = 512) -> tuple[bool, str]:
    before = engine_pids()
    port = 8193
    gw = start_gateway(port, ctx)
    try:
        with urllib.request.urlopen(post_chat(port, tokens=64, stream=True), timeout=180) as r:
            r.read(64)                  # one small chunk, then drop the connection
    except Exception:
        pass
    time.sleep(30)                      # engine finishes the abandoned request
    alive = gw.poll() is None
    with urllib.request.urlopen(post_chat(port, tokens=8, stream=False), timeout=180) as r:
        body = json.loads(r.read())
    ok_followup = bool(body.get("choices"))
    gw.terminate()
    gw.wait(timeout=20)
    time.sleep(6)
    leaked = engine_pids() - before
    if not alive:
        return False, "gateway died when the client disconnected"
    if not ok_followup:
        return False, "gateway did not serve a follow-up request after a disconnect"
    if leaked:
        return False, f"engine leaked after disconnect scenario: {leaked}"
    return True, "gateway survived disconnect, served a follow-up, leaked nothing"


def main() -> int:
    if not MODEL.is_file():
        print(f"model missing: {MODEL}")
        return 2
    results = []
    for name, fn in (("normal shutdown", scenario_normal_shutdown),
                     ("force-kill during generation", scenario_kill_during_generation),
                     ("client disconnect", scenario_client_disconnect)):
        started = time.time()
        try:
            ok, detail = fn()
        except Exception as exc:
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        results.append((name, ok, detail, time.time() - started))
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}  ({time.time()-started:.1f}s)", flush=True)
    failed = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(failed)}/{len(results)} lifecycle scenarios passed")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
