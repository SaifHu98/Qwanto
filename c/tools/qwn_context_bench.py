"""Measure real prefill/decode cost at several context sizes.

Each run loads the model once, sends one SUBMIT with a realistic English prompt
(~200 words) and 32 output tokens, and reads the engine's own STAT frame
(prefill_ms, first_token_ms, decode_tok_per_sec). Results are printed as a table
and stored as JSON next to this file's output path.

Run: python c/tools/qwn_context_bench.py [--thinking none|medium]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "experiments" / "results" / "4B_hyper_vsq2.qwn"
EXE = ROOT / "c" / "qwnrun.exe"

PROMPT = (
    "You are reviewing a small town's water system. The intake sits upstream of an old "
    "mill, the treatment plant uses sand filtration and chlorination, and two storage "
    "tanks feed a distribution network that loses roughly a fifth of its volume to leaks. "
    "Operators want a short plan that lists the three most useful measurements to take "
    "each morning, explains why each one matters, and names the failure it would reveal "
    "early. Keep the answer practical and avoid jargon. "
) * 3


def parse_done(line: str) -> dict:
    fields = line.split()
    stats = {}
    for token in fields:
        if "=" in token:
            key, _, value = token.partition("=")
            try:
                stats[key] = float(value)
            except ValueError:
                stats[key] = value
    return {
        "prompt_tokens": int(fields[6]) if len(fields) > 6 and fields[6].isdigit() else None,
        "prefill_ms": stats.get("prefill_ms"),
        "first_token_ms": stats.get("first_token_ms"),
        "decode_tok_per_sec": stats.get("decode_tok_per_sec"),
        "total_end_to_end_ms": stats.get("total_end_to_end_ms"),
        "context_size": stats.get("context_size"),
    }


def run_one(ctx: int, thinking: str, max_tokens: int = 32) -> dict:
    started = time.time()
    proc = subprocess.Popen(
        [str(EXE), "--serve", "--ctx-size", str(ctx), "--thinking", thinking],
        env={**__import__("os").environ, "SNAP": str(MODEL)},
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    body = f"SUBMIT c1 0 {len(PROMPT)} {max_tokens} 0.0 1.0\n".encode() + PROMPT.encode() + b"\n"
    proc.stdin.write(body)
    proc.stdin.flush()
    result = {"ctx": ctx, "thinking": thinking, "max_tokens": max_tokens}
    try:
        for raw in proc.stdout:
            if raw.startswith(b"DONE"):
                result.update(parse_done(raw.decode("utf-8", "replace")))
                break
            if raw.startswith(b"ERROR"):
                result["error"] = raw.decode("utf-8", "replace").strip()
                break
    finally:
        proc.kill()
        try:
            proc.wait(timeout=10)
        except Exception:
            pass
    result["wall_s"] = round(time.time() - started, 1)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--thinking", default="none")
    parser.add_argument("--ctx", type=int, nargs="*", default=[512, 2048, 4096])
    parser.add_argument("--out", default="dist/context_bench.json")
    args = parser.parse_args()

    rows = []
    for ctx in args.ctx:
        row = run_one(ctx, args.thinking)
        rows.append(row)
        print(f"ctx={row['ctx']:<5} thinking={row['thinking']:<7} "
              f"prompt_tokens={row.get('prompt_tokens')} prefill_ms={row.get('prefill_ms')} "
              f"ttft_ms={row.get('first_token_ms')} decode={row.get('decode_tok_per_sec')} "
              f"wall={row['wall_s']}s", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    existing = []
    if out.exists():
        try:
            existing = json.loads(out.read_text(encoding="utf-8"))
        except Exception:
            existing = []
    out.write_text(json.dumps(existing + rows, indent=2), encoding="utf-8")
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
