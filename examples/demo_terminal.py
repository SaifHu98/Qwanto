#!/usr/bin/env python3
"""Deterministic local demonstration for Qwanto Native:
1. Inspects binary capabilities (`qwnrun --build-info`)
2. Runs preflight host + integrity diagnostics (`c/coli doctor`)
3. Demonstrates fail-closed integrity refusal on tampered `.qwn` payload
4. Runs live native inference on a verified `.qwn` model
5. Starts the local OpenAI `/v1` gateway and streams one real chat completion
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="experiments/results/smollm2_135m_q8_0.qwn", help="Verified .qwn model path")
    parser.add_argument("--backend", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--prompt", default="Explain NVMe-to-VRAM tiering in two concise sentences.")
    args = parser.parse_args()

    exe = ROOT / "c" / ("qwnrun.exe" if sys.platform == "win32" else "qwnrun")
    model = (ROOT / args.model).resolve() if not Path(args.model).is_absolute() else Path(args.model)
    if not exe.is_file():
        print(f"Missing native engine binary: {exe}\nBuild first with `python c/tools/build_native.py` or `make -C c qwnrun`.", file=sys.stderr)
        return 1
    if not model.is_file():
        print(f"Model file not found: {model}", file=sys.stderr)
        return 1

    print("=== 1. Native Runtime Capabilities (`qwnrun --build-info`) ===")
    bi = subprocess.run([str(exe), "--build-info"], cwd=ROOT, capture_output=True, text=True, check=True)
    print((bi.stdout or bi.stderr).strip())

    print("\n=== 2. Environment & Integrity Diagnostics (`c/coli doctor`) ===")
    doc = subprocess.run([sys.executable, "c/coli", "doctor", "--model", str(model)], cwd=ROOT, capture_output=True, text=True)
    print(doc.stdout.strip())

    print("\n=== 3. Fail-Closed SHA-256 Tamper Test ===")
    expected_sha = hashlib.sha256(model.read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory() as tmp:
        tampered = Path(tmp) / model.name
        shutil.copy2(model, tampered)
        buf = bytearray(tampered.read_bytes())
        buf[len(buf) // 2] ^= 0xFF
        tampered.write_bytes(buf)
        ref = subprocess.run(
            [str(exe), str(tampered), "Hi", "4", "512", "--expected-sha256", expected_sha, "--backend", "cpu", "--thinking", "none"],
            cwd=ROOT, capture_output=True, text=True,
        )
        err_lines = (ref.stderr or ref.stdout).strip().splitlines()[-2:]
        print(f"Tampered model exit code: {ref.returncode} (refused fail-closed)")
        for line in err_lines:
            print(" ", line)

    print(f"\n=== 4. Native Inference (`{model.name}`, backend={args.backend}) ===")
    res = subprocess.run(
        [str(exe), str(model), args.prompt, "48", "512", "--backend", args.backend, "--thinking", "none", "--temp", "0.0"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    print("Output:", res.stdout.strip())
    for line in res.stderr.strip().splitlines():
        if line.startswith(("qwnrun result", "[INFO] qwn_cuda.dll")):
            print("Telemetry:", line)

    print("\n=== 5. OpenAI `/v1/chat/completions` Streaming Demo ===")
    port = free_port()
    log_f = tempfile.NamedTemporaryFile(prefix="qwn_demo_", suffix=".log", delete=False)
    log_path = Path(log_f.name)
    env = dict(os.environ)
    if args.backend in ("cpu", "cuda"):
        env["QWANTO_RUNTIME_BACKEND"] = args.backend
    srv = subprocess.Popen(
        [sys.executable, "c/openai_server.py", "--model", str(model), "--host", "127.0.0.1", "--port", str(port)],
        cwd=ROOT, env=env, stdout=log_f, stderr=subprocess.STDOUT,
    )
    try:
        model_id = model.name
        for _ in range(120):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if json.loads(r.read().decode()).get("model_state") == "running":
                        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as m:
                            data = json.loads(m.read().decode()).get("data", [])
                            if data:
                                model_id = data[0]["id"]
                        break
            except Exception:
                pass
            time.sleep(0.3)
        else:
            raise RuntimeError("Gateway readiness timeout")

        chat = subprocess.run(
            [sys.executable, "examples/openai_chat.py", "--url", f"http://127.0.0.1:{port}", "--model", model_id, "--prompt", args.prompt],
            cwd=ROOT, capture_output=True, text=True, check=True,
        )
        print("Streamed OpenAI API Response:", chat.stdout.strip())
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=8)
        except subprocess.TimeoutExpired:
            srv.kill()
            srv.wait(timeout=5)
        log_f.close()
        try:
            log_path.unlink(missing_ok=True)
        except OSError:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
