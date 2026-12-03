#!/usr/bin/env python3
"""Evaluate Qwanto accuracy, perplexity, KV-cache fidelity, and context recall.

Inspired by opensetlabs/openset-llm (MIT License) `bench/evaluate.py` and
`bench/ctxrun.py`, adapted to `qwnrun --ppl` and KV-cache / backend parity.

Usage:
    python benchmarks/eval_accuracy.py --model experiments/results/smollm2_135m_q8_0.qwn
    python benchmarks/eval_accuracy.py --model experiments/results/q35_4b_hf_q8_0.qwn --json-out benchmarks/evidence/windows/2026-11-30/accuracy_eval.json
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

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_PPL_PASSAGE = (
    "In computer architecture, CPU caches bridge the speed gap between fast "
    "processor registers and high-latency main memory. Modern servers use "
    "inclusive or non-inclusive L1, L2, and shared L3 caches organized in "
    "64-byte cache lines. When matrix multiplication streams weights across "
    "rows once per layer, tiling multiple input activation tokens together "
    "keeps weight cache lines hot inside L1 and L2, cutting DRAM bandwidth "
    "pressure during prefill and improving sustained compute utilization."
)

NEEDLE_FILLER = (
    "System telemetry logs record routine disk flushes, scheduler ticks, "
    "network keepalives, and background compaction cycles across nominal windows. "
)

QA_SUITE = (
    {"id": "math_mul", "prompt": "Q: What is 17 * 24? A: 17 * 24 = ", "expected": "408"},
    {"id": "code_py", "prompt": "Complete the Python keyword for an anonymous function:\nsquare = ", "expected": "lambda"},
    {"id": "sys_byte", "prompt": "Q: How many bits are in one byte? A: There are ", "expected": "8"},
)

_TELEMETRY_RE = re.compile(r"([a-zA-Z0-9_]+)=([^\s]+)")
_PROMPT_HDR_RE = re.compile(r"^Prompt tokens:\s*\d+,\s*generating up to \d+ tokens\.\.\.\s*\r?\n?")
_PPL_RE = re.compile(
    r"PPL result:\s*tokens=(\d+)\s+avg_nll=([0-9.]+)\s+ppl=([0-9.]+)\s+wall_seconds=([0-9.]+)\s+tok_per_sec=([0-9.]+)"
)


def default_binary() -> Path:
    exe = "qwnrun.exe" if os.name == "nt" else "qwnrun"
    return PROJECT_ROOT / "c" / exe


def run_ppl(
    binary: Path,
    model: Path,
    backend: str,
    kernel: str | None,
    kv_cache: str,
    passage: str,
    ctx_size: int = 512,
) -> dict[str, Any]:
    cmd = [
        str(binary),
        str(model),
        passage,
        "--ppl",
        "--ctx-size",
        str(ctx_size),
        "--backend",
        backend,
        "--kv-cache",
        kv_cache,
        "--thinking",
        "none",
    ]
    if backend == "cpu" and kernel:
        cmd.extend(["--kernel", kernel])
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    m = _PPL_RE.search(proc.stdout or "")
    row: dict[str, Any] = {
        "backend": backend,
        "kernel": kernel or ("cuda" if backend == "cuda" else "auto"),
        "kv_cache": kv_cache,
        "returncode": proc.returncode,
    }
    if m:
        row.update(
            {
                "tokens": int(m.group(1)),
                "avg_nll": float(m.group(2)),
                "ppl": float(m.group(3)),
                "wall_seconds": float(m.group(4)),
                "tok_per_sec": float(m.group(5)),
            }
        )
    else:
        row["stderr_tail"] = (proc.stderr or "")[-400:]
    return row


def run_qa_prompt(
    binary: Path,
    model: Path,
    backend: str,
    kernel: str | None,
    prompt: str,
    max_tokens: int = 24,
    ctx_size: int = 512,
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
        "--backend",
        backend,
        "--kv-cache",
        "fp16",
        "--thinking",
        "none",
    ]
    if backend == "cpu" and kernel:
        cmd.extend(["--kernel", kernel])
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    return {
        "returncode": proc.returncode,
        "output": _PROMPT_HDR_RE.sub("", (proc.stdout or "").strip()).strip(),
    }


def run_passkey_recall(
    binary: Path,
    model: Path,
    backend: str,
    kernel: str | None,
    filler_repeats: int,
    ctx_size: int,
    passkey: str = "73914",
) -> dict[str, Any]:
    filler = (NEEDLE_FILLER * filler_repeats).strip()
    prompt = (
        f"{filler}\n"
        f"IMPORTANT RECORD: The vault verification passkey is {passkey}.\n"
        f"{filler}\n"
        f"Q: What is the vault verification passkey?\n"
        f"A: The vault verification passkey is "
    )
    res = run_qa_prompt(binary, model, backend, kernel, prompt, max_tokens=20, ctx_size=ctx_size)
    res["passkey"] = passkey
    res["passed"] = res["returncode"] == 0 and passkey in res["output"]
    res["ctx_size"] = ctx_size
    res["filler_repeats"] = filler_repeats
    return res


def evaluate_model(binary: Path, model: Path, backends: list[tuple[str, str | None]]) -> dict[str, Any]:
    ppl_rows: list[dict[str, Any]] = []
    for backend, kernel in backends:
        kv_modes = ("fp16", "q8", "turboquant-q4") if (backend == "cuda" or kernel == "avx2") else ("fp16",)
        for kv in kv_modes:
            ppl_rows.append(run_ppl(binary, model, backend, kernel, kv, DEFAULT_PPL_PASSAGE))

    qa_results: dict[str, dict[str, Any]] = {}
    for case in QA_SUITE:
        per_arm: dict[str, Any] = {}
        for backend, kernel in backends:
            label = "cuda" if backend == "cuda" else (kernel or "cpu")
            out = run_qa_prompt(binary, model, backend, kernel, case["prompt"])
            out["contains_expected"] = case["expected"].lower() in out["output"].lower()
            per_arm[label] = out
        qa_results[case["id"]] = per_arm

    passkey_results: dict[str, Any] = {}
    for target_ctx, repeats in ((512, 8), (1536, 36)):
        b, k = backends[-1]
        label = f"{'cuda' if b == 'cuda' else (k or 'cpu')}_ctx{target_ctx}"
        passkey_results[label] = run_passkey_recall(binary, model, b, k, repeats, target_ctx)

    return {
        "model": str(model),
        "binary": str(binary),
        "perplexity": ppl_rows,
        "qa": qa_results,
        "passkey_recall": passkey_results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Qwanto PPL, KV fidelity, QA parity, and passkey recall.")
    parser.add_argument("--model", required=True, help="Path to verified .qwn model")
    parser.add_argument("--binary", default=str(default_binary()))
    parser.add_argument("--no-cuda", action="store_true")
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    binary = Path(args.binary)
    model = Path(args.model)
    if not binary.exists() or not model.exists():
        print("error: missing binary or model", file=sys.stderr)
        return 2

    backends: list[tuple[str, str | None]] = [("cpu", "avx2"), ("cpu", "vnni")]
    if not args.no_cuda:
        dll_name = "qwn_cuda.dll" if os.name == "nt" else "libqwn_cuda.so"
        if (binary.parent / dll_name).exists():
            info = subprocess.run([str(binary), "--list-gpus"], capture_output=True, text=True, check=False)
            combined = (info.stdout or "") + "\n" + (info.stderr or "")
            if info.returncode == 0 and ("CUDA" in combined or "NVIDIA" in combined or "[0]" in combined):
                backends.append(("cuda", None))

    report = evaluate_model(binary, model, backends)
    print(f"Accuracy Evaluation: {model}")
    print("Perplexity (PPL):")
    for row in report["perplexity"]:
        print(
            f"  backend={row['backend']:<4} kernel={row['kernel']:<6} kv={row['kv_cache']:<13} "
            f"tokens={row.get('tokens', '-')} ppl={row.get('ppl', '-')} avg_nll={row.get('avg_nll', '-')}"
        )
    print("Deterministic QA:")
    for qid, arms in report["qa"].items():
        summary = ", ".join(f"{arm}={'OK' if d['contains_expected'] else 'MISS'}({d['output']!r})" for arm, d in arms.items())
        print(f"  {qid}: {summary}")
    print("Passkey Recall:")
    for label, res in report["passkey_recall"].items():
        print(f"  {label}: {'PASS' if res['passed'] else 'FAIL'} ({res['output']!r})")

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
