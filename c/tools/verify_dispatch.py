#!/usr/bin/env python3
"""Verify CPU/CUDA kernel dispatch parity and throughput side by side.

Inspired by opensetlabs/openset-llm (MIT License) `scripts/verify-dispatch.sh`
adapted to Qwanto's `qwnrun` runtime telemetry (`backend_actual`, `kernel`,
`gpu_matmul_count`, `cpu_fallback_count`, `prefill_tok_per_sec`,
`decode_tok_per_sec`).

Usage:
    python c/tools/verify_dispatch.py --model experiments/results/smollm2_135m_q8_0.qwn
    python c/tools/verify_dispatch.py --model experiments/results/q35_4b_hf_q8_0.qwn --arms avx2 vnni cuda
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

DEFAULT_ARMS = ("scalar", "avx2", "vnni", "cuda")
DEFAULT_PROMPT = (
    "In systems programming, CPU cache locality improves throughput because"
)

_TELEMETRY_RE = re.compile(r"([a-zA-Z0-9_]+)=([^\s]+)")
_PROMPT_HDR_RE = re.compile(r"^Prompt tokens:\s*\d+,\s*generating up to \d+ tokens\.\.\.\s*\r?\n?")


def default_binary() -> Path:
    exe = "qwnrun.exe" if os.name == "nt" else "qwnrun"
    return PROJECT_ROOT / "c" / exe


def query_build_info(binary: Path) -> dict[str, Any]:
    proc = subprocess.run(
        [str(binary), "--build-info", "--json"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    raw = (proc.stdout or "").strip() or (proc.stderr or "").strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {}


def cuda_device_available(binary: Path) -> bool:
    dll_name = "qwn_cuda.dll" if os.name == "nt" else "libqwn_cuda.so"
    if not (binary.parent / dll_name).exists():
        return False
    proc = subprocess.run(
        [str(binary), "--list-gpus"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    return proc.returncode == 0 and ("CUDA" in combined or "NVIDIA" in combined or "GeForce" in combined or "[0]" in combined)


def parse_stderr_telemetry(stderr: str) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    for line in stderr.splitlines():
        if line.startswith("qwnrun result:") or line.startswith("qwnrun result detail:") or "qwnrun telemetry:" in line:
            for key, val in _TELEMETRY_RE.findall(line):
                if key in ("prefill_tok_per_sec", "decode_tok_per_sec", "first_token_ms",
                           "ttft_ms", "wall_seconds", "tok_per_sec", "ppl", "avg_nll",
                           "prefill_ms", "decode_wall_ms", "total_end_to_end_ms"):
                    try:
                        parsed[key] = float(val)
                        continue
                    except ValueError:
                        pass
                if key in ("tokens", "prompt_tokens", "generated_tokens", "threads",
                           "active_threads", "gpu_matmul_count", "cpu_fallback_count"):
                    try:
                        parsed[key] = int(val)
                        continue
                    except ValueError:
                        pass
                parsed[key] = val
    if "backend_actual" not in parsed and "backend" in parsed:
        parsed["backend_actual"] = parsed["backend"]
    if "first_token_ms" not in parsed and "ttft_ms" in parsed:
        parsed["first_token_ms"] = parsed["ttft_ms"]
    return parsed


def run_arm(
    binary: Path,
    model: Path,
    arm: str,
    prompt: str,
    max_tokens: int,
    ctx_size: int,
    kv_cache: str,
    threads: int | None,
) -> dict[str, Any]:
    cmd = [
        str(binary),
        str(model),
        prompt,
        "--max-tokens",
        str(max_tokens),
        "--ctx-size",
        str(ctx_size),
        "--temp",
        "0",
        "--seed",
        "42",
        "--thinking",
        "none",
        "--kv-cache",
        kv_cache,
    ]
    if threads is not None and threads > 0:
        cmd.extend(["--threads", str(threads)])
    if arm == "cuda":
        cmd.extend(["--backend", "cuda"])
    else:
        cmd.extend(["--backend", "cpu", "--kernel", arm])

    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    telem = parse_stderr_telemetry(proc.stderr or "")
    raw_out = (proc.stdout or "").strip()
    gen_out = _PROMPT_HDR_RE.sub("", raw_out).strip()
    return {
        "arm": arm,
        "returncode": proc.returncode,
        "output": gen_out,
        "raw_output": raw_out,
        "stderr": (proc.stderr or "").strip(),
        "telemetry": telem,
    }


def prefix_match_ratio(a: str, b: str) -> float:
    if a == b:
        return 1.0
    n = max(len(a), len(b), 1)
    same = 0
    for ca, cb in zip(a, b):
        if ca != cb:
            break
        same += 1
    return same / n


def verify_arms(
    binary: Path,
    model: Path,
    arms: list[str],
    prompt: str,
    max_tokens: int,
    ctx_size: int,
    kv_cache: str,
    threads: int | None,
    strict_exact_arms: tuple[str, ...] = ("scalar", "avx2", "cuda"),
    require_cuda: bool = False,
) -> dict[str, Any]:
    cuda_available = cuda_device_available(binary)

    effective_arms = list(arms)
    if "cuda" in effective_arms and not cuda_available and not require_cuda:
        effective_arms = [a for a in effective_arms if a != "cuda"]

    results = [
        run_arm(binary, model, arm, prompt, max_tokens, ctx_size, kv_cache, threads)
        for arm in effective_arms
    ]

    reference_output: str | None = None
    reference_arm: str | None = None
    for preferred in ("scalar", "avx2", "cuda", "vnni"):
        match = next((r for r in results if r["arm"] == preferred and r["returncode"] == 0), None)
        if match is not None:
            reference_output = match["output"]
            reference_arm = preferred
            break

    failures: list[str] = []
    for r in results:
        arm = r["arm"]
        t = r["telemetry"]
        if r["returncode"] != 0:
            failures.append(f"{arm}: exited with rc={r['returncode']}")
            r["match"] = "error"
            continue
        if int(t.get("tokens", 0)) <= 0 or not r["output"]:
            failures.append(f"{arm}: produced 0 generated tokens (empty output)")
            r["match"] = "empty"
            continue

        if arm == "cuda":
            if t.get("backend_actual") != "cuda":
                failures.append(f"cuda: backend_actual={t.get('backend_actual')!r} (expected 'cuda')")
            if int(t.get("cpu_fallback_count", -1)) != 0:
                failures.append(f"cuda: cpu_fallback_count={t.get('cpu_fallback_count')} (expected 0)")
            if int(t.get("gpu_matmul_count", 0)) <= 0:
                failures.append(f"cuda: gpu_matmul_count={t.get('gpu_matmul_count')} (expected > 0)")
        else:
            if t.get("backend_actual") != "cpu":
                failures.append(f"{arm}: backend_actual={t.get('backend_actual')!r} (expected 'cpu')")
            actual_kernel = str(t.get("kernel", ""))
            if arm != "scalar" and arm not in actual_kernel:
                failures.append(f"{arm}: kernel={actual_kernel!r} did not dispatch {arm}")

        if reference_output is not None:
            if r["output"] == reference_output:
                r["match"] = "exact"
            else:
                ratio = prefix_match_ratio(r["output"], reference_output)
                r["match"] = f"prefix={ratio:.2f}"
                if arm in strict_exact_arms and reference_arm in strict_exact_arms:
                    failures.append(
                        f"{arm}: greedy output diverged from {reference_arm} "
                        f"({r['match']})"
                    )
        else:
            r["match"] = "n/a"

    return {
        "model": str(model),
        "binary": str(binary),
        "prompt": prompt,
        "max_tokens": max_tokens,
        "kv_cache": kv_cache,
        "reference_arm": reference_arm,
        "cuda_available": cuda_available,
        "arms": results,
        "failures": failures,
        "passed": len(failures) == 0,
    }


def format_report(summary: dict[str, Any]) -> str:
    lines = [
        f"Dispatch Verification: {summary['model']} (kv_cache={summary['kv_cache']}, max_tokens={summary['max_tokens']})",
        f"{'Arm':<8} {'Backend':<8} {'Kernel':<22} {'Prefill tok/s':>13} {'Decode tok/s':>12} {'TTFT ms':>9} {'GPU mm':>8} {'FB':>4} {'Match':<12}",
        "-" * 102,
    ]
    for r in summary["arms"]:
        t = r["telemetry"]
        lines.append(
            f"{r['arm']:<8} "
            f"{str(t.get('backend_actual', '-')):<8} "
            f"{str(t.get('kernel', '-')):<22} "
            f"{t.get('prefill_tok_per_sec', 0.0):>13.2f} "
            f"{t.get('decode_tok_per_sec', 0.0):>12.2f} "
            f"{t.get('first_token_ms', 0.0):>9.2f} "
            f"{int(t.get('gpu_matmul_count', 0)):>8} "
            f"{int(t.get('cpu_fallback_count', 0)):>4} "
            f"{r.get('match', '-'):<12}"
        )
    if summary["failures"]:
        lines.append("FAILURES:")
        lines.extend(f"  - {f}" for f in summary["failures"])
    else:
        lines.append("STATUS: PASS")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify CPU/CUDA dispatch parity and throughput.")
    parser.add_argument("--model", required=True, help="Path to verified .qwn model")
    parser.add_argument("--binary", default=str(default_binary()), help="Path to qwnrun executable")
    parser.add_argument("--arms", nargs="+", default=list(DEFAULT_ARMS),
                        choices=list(DEFAULT_ARMS), help="Dispatch arms to verify")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--ctx-size", type=int, default=512)
    parser.add_argument("--kv-cache", default="fp16",
                        choices=["fp16", "q8", "turboquant-q4", "turboquant-paper", "auto"])
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    binary = Path(args.binary)
    model = Path(args.model)
    if not binary.exists():
        print(f"error: qwnrun binary not found: {binary}", file=sys.stderr)
        return 2
    if not model.exists():
        print(f"error: model not found: {model}", file=sys.stderr)
        return 2

    summary = verify_arms(
        binary=binary,
        model=model,
        arms=args.arms,
        prompt=args.prompt,
        max_tokens=args.max_tokens,
        ctx_size=args.ctx_size,
        kv_cache=args.kv_cache,
        threads=args.threads or None,
        require_cuda=args.require_cuda,
    )
    print(format_report(summary))
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
