"""Run one submit request and store the native runtime telemetry line.

Usage:
    python experiments/qwn_cuda_telemetry.py <model.qwn> <out.json> [backend]
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    model, out_path = sys.argv[1], Path(sys.argv[2])
    backend = sys.argv[3] if len(sys.argv) > 3 else "cuda"
    prompt = "The capital of France is".encode("utf-8")
    cmd = [str(ROOT / "c/qwnrun.exe"), model, "--serve",
           "--backend", backend, "--ctx-size", "512", "--max-tokens", "1",
           "--kv-cache", "fp16", "--threads", "16"]
    env = os.environ.copy()
    env["SERVE"] = "1"
    process = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, env=env)
    assert process.stdin and process.stdout
    while True:
        line = process.stdout.readline()
        if not line:
            raise SystemExit("qwnrun closed before READY")
        if b"READY" in line:
            process.stdout.readline()
            break
    process.stdin.write(f"SUBMIT probe 0 {len(prompt)} 1 0.0 1.0\n".encode())
    process.stdin.write(prompt + b"\n")
    process.stdin.flush()
    stat = None
    while True:
        line = process.stdout.readline()
        if not line:
            break
        text = line.decode("utf-8", "replace").strip()
        if text.startswith("DONE probe STAT"):
            stat = text
            break
    process.kill()
    process.wait(timeout=5)
    if stat is None:
        stderr = process.stderr.read().decode("utf-8", "replace")[-3000:]
        raise SystemExit(f"no DONE line; stderr:\n{stderr}")
    fields = {}
    for item in stat.split():
        if "=" in item:
            key, value = item.split("=", 1)
            fields[key] = value
    doc = {"model": model, "backend_requested": backend,
           "stat_line": stat, "fields": fields}
    out_path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    for key in ("backend_actual", "kernel", "gpu_matmul_count",
                "cpu_fallback_count", "gpu_projection_count",
                "unsupported_projection_count", "actual_device"):
        print(f"{key}={fields.get(key)}")
    print("WROTE", out_path)


if __name__ == "__main__":
    main()
