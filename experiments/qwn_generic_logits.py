"""Compare Qwanto's native logits and greedy decode with an HF reference.

Launches ``qwnrun --serve``, replays the reference token ids one at a time,
collects the native logits, then continues greedily from the final prompt
token.  The output JSON carries per-case metrics, so a regression is visible
without re-reading a 150k-value logits vector by eye.

Usage:
    python experiments/qwn_generic_logits.py <model.qwn> <reference.json> <out.json>
        [--backend cpu|cuda] [--threads 16] [--max-new 16] [--tokenizer DIR]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
ROOT = Path(__file__).resolve().parents[1]


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def _ranked(logits: list[float], k: int) -> list[int]:
    return sorted(range(len(logits)), key=logits.__getitem__, reverse=True)[:k]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("reference")
    parser.add_argument("out")
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--max-new", type=int, default=16)
    parser.add_argument("--tokenizer", default=None)
    args = parser.parse_args()

    reference = json.loads(Path(args.reference).read_text(encoding="utf-8"))
    eos_id = reference.get("eos_token_id")
    cmd = [
        str(ROOT / "c/qwnrun.exe"), args.model, "--serve",
        "--backend", args.backend, "--ctx-size", "512", "--max-tokens", "1",
        "--kv-cache", "fp16", "--threads", str(args.threads),
    ]
    env = os.environ.copy()
    env["SERVE"] = "1"
    process = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, encoding="utf-8",
        errors="backslashreplace", bufsize=1, env=env)
    assert process.stdin and process.stdout

    while True:
        line = process.stdout.readline()
        if not line:
            stderr = process.stderr.read() if process.stderr else ""
            raise SystemExit(f"qwnrun closed before READY: {stderr[-2000:]}")
        if "READY" in line:
            print("READY", line.strip(), flush=True)
            stat = process.stdout.readline()
            if stat and not stat.startswith("STAT "):
                raise RuntimeError(f"unexpected post-ready line: {stat!r}")
            break

    def readline() -> str:
        line = process.stdout.readline()
        if not line:
            raise RuntimeError("qwnrun closed")
        return line.rstrip("\r\n")

    def reset() -> None:
        process.stdin.write("RESET\n")
        process.stdin.flush()
        if readline() != "RESET":
            raise RuntimeError("bad reset acknowledgement")

    def forward(token: int) -> list[float]:
        process.stdin.write(f"FORWARD {token}\n")
        process.stdin.flush()
        header = readline()
        if not header.startswith("LOGITS "):
            raise RuntimeError(f"bad logits header: {header!r}")
        vocab = int(header.split()[1])
        return [float(readline()) for _ in range(vocab)]

    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)

    cases = []
    all_top1 = all_top5 = 0
    min_cosine = 1.0
    for case in reference["cases"]:
        reset()
        logits = None
        for token in case["tokens"]:
            logits = forward(token)
        assert logits is not None
        native_top = _ranked(logits, 10)
        hf_top = case["top_ids"]
        cosine = _cosine(logits, case["logits"])
        top1 = native_top[:1] == hf_top[:1]
        overlap = len(set(native_top[:5]) & set(hf_top[:5]))
        all_top1 += int(top1)
        all_top5 += int(overlap == 5)
        min_cosine = min(min_cosine, cosine)
        max_abs = max(abs(x - y) for x, y in zip(logits, case["logits"]))
        mean_abs = sum(abs(x - y) for x, y in zip(logits, case["logits"])) / len(logits)

        greedy = []
        next_id = native_top[0]
        for _ in range(args.max_new):
            greedy.append(next_id)
            if eos_id is not None and next_id == eos_id:
                break
            logits = forward(next_id)
            next_id = _ranked(logits, 1)[0]

        hf_greedy = case.get("greedy_ids", [])
        prefix = 0
        for a, b in zip(greedy, hf_greedy):
            if a != b:
                break
            prefix += 1
        row = {
            "case": case["case"],
            "tokens": case["tokens"],
            "top_ids": native_top,
            "top_values": [round(logits[i], 6) for i in native_top],
            "hf_top_ids": hf_top,
            "top1_match": top1,
            "top5_overlap": overlap,
            "cosine": round(cosine, 8),
            "max_abs_diff": round(max_abs, 6),
            "mean_abs_diff": round(mean_abs, 6),
            "greedy_ids": greedy,
            "hf_greedy_ids": hf_greedy,
            "greedy_prefix_match": prefix,
            "greedy_exact": greedy == hf_greedy,
            "greedy_text": (tokenizer.decode(greedy, skip_special_tokens=False)
                            if tokenizer else None),
        }
        print("CASE", case["case"], "top1", top1, "top5", overlap,
              "cos", round(cosine, 6), "greedy", prefix, "/", len(hf_greedy),
              flush=True)
        cases.append(row)

    process.kill()
    process.wait(timeout=5)
    doc = {
        "model": args.model,
        "backend": args.backend,
        "threads": args.threads,
        "reference": args.reference,
        "cases": cases,
        "summary": {
            "cases": len(cases),
            "top1_matches": all_top1,
            "top5_all_matches": all_top5,
            "min_cosine": round(min_cosine, 8),
            "greedy_exact_cases": sum(1 for row in cases if row["greedy_exact"]),
        },
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n",
                        encoding="utf-8")
    print("WROTE", out_path, json.dumps(doc["summary"]), flush=True)


if __name__ == "__main__":
    main()
