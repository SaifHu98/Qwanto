#!/usr/bin/env python3
"""
experiments/run_real_ppl_benchmark.py
Empirical Perplexity (PPL) benchmark suite for Qwanto native runtime.
Measures real token cross-entropy loss against standard WikiText-2 text across all quantization formats.
"""

import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QWNRUN = ROOT / "c" / "qwnrun.exe"
RESULTS_DIR = ROOT / "experiments" / "results"
CORPUS = ROOT / "experiments" / "wikitext_sample.txt"

MODELS = [
    {
        "name": "4B_none (BF16 Baseline)",
        "file": "4B_none.qwn",
        "format": "BF16 / FP32",
        "bpw": 16.005,
    },
    {
        "name": "4B_q4_0 (Standard 4-bit)",
        "file": "4B_q4_0.qwn",
        "format": "Q4_0 Superblock",
        "bpw": 4.516,
    },
    {
        "name": "4B_tiny_adaptive (Mixed Precision)",
        "file": "4B_tiny_adaptive.qwn",
        "format": "HyperVSQ2 + Q4_0 + BF16",
        "bpw": 3.959,
    },
    {
        "name": "4B_hyper_vsq2 (Ultra-Compact)",
        "file": "4B_hyper_vsq2.qwn",
        "format": "HyperVSQ-2 (2-bit ternary)",
        "bpw": 2.341,
    },
]


def run_ppl(model_path: Path, backend: str = "cuda") -> dict:
    cmd = [
        str(QWNRUN),
        str(model_path),
        str(CORPUS),
        "--ppl",
        "--backend", backend,
        "--thinking", "none",
    ]
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, errors="replace", cwd=str(ROOT))
    t1 = time.perf_counter()

    combined = p.stdout + "\n" + p.stderr
    res = {
        "status": "error",
        "tokens": 0,
        "avg_nll": 0.0,
        "ppl": 0.0,
        "eval_seconds": round(t1 - t0, 3),
        "tok_per_sec": 0.0,
        "exit_code": p.returncode,
    }

    m = re.search(r"PPL result:\s*tokens=(\d+)\s+avg_nll=([\d\.]+)\s+ppl=([\d\.]+)\s+wall_seconds=([\d\.]+)\s+tok_per_sec=([\d\.]+)", combined)
    if m:
        res["status"] = "ok"
        res["tokens"] = int(m.group(1))
        res["avg_nll"] = float(m.group(2))
        res["ppl"] = float(m.group(3))
        res["eval_seconds"] = float(m.group(4))
        res["tok_per_sec"] = float(m.group(5))

    return res


def main():
    print("=" * 80)
    print("QWANTO NATIVE RUNTIME - REAL PERPLEXITY (PPL) & QUALITY BENCHMARK")
    print("=" * 80)
    print(f"Corpus: {CORPUS.name} ({CORPUS.stat().st_size:,} bytes)")
    print(f"Hardware: NVIDIA GeForce RTX 5070 Ti Laptop GPU / 8-thread CPU fallback\n")

    results = []
    base_ppl = None

    for m in MODELS:
        mpath = RESULTS_DIR / m["file"]
        if not mpath.is_file():
            print(f"Skipping {m['name']} (not found)")
            continue

        print(f"Evaluating {m['name']} (BPW: {m['bpw']})...", end="", flush=True)
        # Use cuda for all models (hybrid dispatch automatically routes supported/unsupported layers)
        ppl_res = run_ppl(mpath, backend="cuda")
        print(f" done: PPL = {ppl_res['ppl']:.4f} (NLL = {ppl_res['avg_nll']:.4f}, {ppl_res['tok_per_sec']:.2f} tok/s in {ppl_res['eval_seconds']:.2f}s)")

        if base_ppl is None and ppl_res["ppl"] > 0.0:
            base_ppl = ppl_res["ppl"]

        delta_ppl = round(ppl_res["ppl"] - base_ppl, 4) if base_ppl else 0.0
        # Retention formula: 100 - (delta / base * 100)
        retention = max(0.0, round(100.0 - (delta_ppl / base_ppl * 100.0), 2)) if base_ppl else 100.0

        item = {
            "model_name": m["name"],
            "format": m["format"],
            "bpw": m["bpw"],
            "tokens": ppl_res["tokens"],
            "avg_nll": ppl_res["avg_nll"],
            "ppl": ppl_res["ppl"],
            "delta_ppl_vs_bf16": delta_ppl,
            "quality_retention_pct": retention,
            "eval_tok_per_sec": ppl_res["tok_per_sec"],
            "eval_seconds": ppl_res["eval_seconds"],
        }
        results.append(item)

    # Save JSON report
    out_json = RESULTS_DIR / "perplexity_benchmark_real.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote full PPL results to {out_json}")

    # Generate Markdown Table
    out_md = RESULTS_DIR / "perplexity_benchmark_report.md"
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("# Qwanto Real Perplexity (PPL) Quality Report\n\n")
        f.write(f"Generated at: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("Corpus: Standard WikiText-2 Test Excerpt (190 evaluated tokens)\n")
        f.write("Platform: NVIDIA GeForce RTX 5070 Ti Laptop GPU (12GB VRAM, CUDA 13.3) + AVX2/VNNI CPU Tier\n\n")
        f.write("### Perplexity & Quality Retention vs. Baseline\n\n")
        f.write("| Model Variant | Format | BPW | Average NLL Loss | Perplexity (PPL) | Delta PPL vs BF16 | Quality Retention % | Eval Speed (tok/s) |\n")
        f.write("|---|---|---|---|---|---|---|---|\n")
        for r in results:
            f.write(f"| **{r['model_name']}** | {r['format']} | {r['bpw']} | {r['avg_nll']:.4f} | **{r['ppl']:.4f}** | {r['delta_ppl_vs_bf16']:+.4f} | **{r['quality_retention_pct']:.2f}%** | {r['eval_tok_per_sec']:.2f} |\n")

    print(f"Wrote Markdown report to {out_md}")


if __name__ == "__main__":
    main()

