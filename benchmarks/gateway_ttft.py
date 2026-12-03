#!/usr/bin/env python3
"""Measure gateway time-to-first-token through the real streaming API.

The benchmark calls ``POST /v1/chat/completions`` with ``stream=true`` and
records the wall time until the first non-empty ``delta.content``.  It also
records the server-reported ``usage`` so a prompt-size label cannot silently
diverge from what the model actually processed.

No dependencies beyond the Python standard library.  ``QWANTO_API_KEY`` is
read from the environment and is never written to the output.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import urllib.error
import urllib.request

SCHEMA_VERSION = "1"
# The Qwen3.5 single-user-message chat template adds 19 tokens on the
# measured model.  This is only a convenience for reproducing 24/512-token
# rows; the reported usage is always authoritative and a mismatch is a
# non-zero result.
QWEN35_CHAT_TEMPLATE_OVERHEAD = 19


def build_prompt(prompt: str, prompt_tokens: int | None) -> tuple[str, int | None]:
    """Return a prompt and the requested token count (if any)."""
    if prompt_tokens is None:
        return prompt, None
    if prompt_tokens < 1:
        raise ValueError("--prompt-tokens must be positive")
    repeats = max(1, prompt_tokens - QWEN35_CHAT_TEMPLATE_OVERHEAD)
    return (" the" * repeats).strip(), prompt_tokens


def stream_once(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    api_key: str | None,
    timeout: float,
) -> dict[str, Any]:
    """Run one streaming request and return its TTFT and usage."""
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    if api_key:
        request.add_header("Authorization", f"Bearer {api_key}")

    started = time.perf_counter()
    first_content_at: float | None = None
    usage: dict[str, Any] | None = None
    content_chars = 0
    with urllib.request.urlopen(request, timeout=timeout) as response:
        for raw in response:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            try:
                event = json.loads(data)
            except json.JSONDecodeError:
                continue
            if isinstance(event.get("usage"), dict):
                usage = event["usage"]
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                content = delta.get("content")
                if content:
                    content_chars += len(content)
                    if first_content_at is None:
                        first_content_at = time.perf_counter() - started
    finished = time.perf_counter()
    if first_content_at is None:
        raise RuntimeError("stream completed without a non-empty delta.content")

    return {
        "ttft_ms": round(first_content_at * 1000.0, 3),
        "total_ms": round((finished - started) * 1000.0, 3),
        "content_chars": content_chars,
        "usage": usage,
    }


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = round(fraction * (len(ordered) - 1))
    index = max(0, min(len(ordered) - 1, int(index)))
    return ordered[index]


def summarize(samples: list[dict[str, Any]], expected: int | None) -> dict[str, Any]:
    valid = [sample for sample in samples if "ttft_ms" in sample]
    values = [float(sample["ttft_ms"]) for sample in valid]
    prompt_tokens = sorted(
        {
            int(sample["usage"]["prompt_tokens"])
            for sample in valid
            if isinstance(sample.get("usage"), dict)
            and isinstance(sample["usage"].get("prompt_tokens"), int)
        }
    )
    match = None
    if expected is not None and prompt_tokens:
        match = prompt_tokens == [expected]
    return {
        "samples": len(samples),
        "measured_samples": len(valid),
        "errors": len(samples) - len(valid),
        "ttft_ms": {
            "median": round(statistics.median(values), 3) if values else None,
            "p50": round(statistics.median(values), 3) if values else None,
            "p95": round(percentile(values, 0.95), 3) if values else None,
            "min": round(min(values), 3) if values else None,
            "max": round(max(values), 3) if values else None,
        },
        "prompt_tokens": prompt_tokens,
        "prompt_tokens_expected": expected,
        "prompt_tokens_match": match,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True, help="Model id exposed by /v1/models")
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument(
        "--prompt-tokens",
        type=int,
        default=None,
        help="Convenience: build a Qwen3.5 prompt of this size and verify usage",
    )
    parser.add_argument("--max-tokens", type=int, default=1)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--json-out", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        prompt, expected = build_prompt(args.prompt, args.prompt_tokens)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.samples < 1:
        print("error: --samples must be positive", file=sys.stderr)
        return 2
    if args.warmup < 0:
        print("error: --warmup must be non-negative", file=sys.stderr)
        return 2

    api_key = os.environ.get("QWANTO_API_KEY") or None
    for index in range(args.warmup):
        try:
            stream_once(
                args.base_url,
                args.model,
                prompt,
                args.max_tokens,
                api_key,
                args.timeout,
            )
        except (OSError, RuntimeError, urllib.error.URLError) as exc:
            print(f"warmup {index + 1} failed: {exc}", file=sys.stderr)
            return 2

    samples: list[dict[str, Any]] = []
    for index in range(args.samples):
        try:
            samples.append(
                stream_once(
                    args.base_url,
                    args.model,
                    prompt,
                    args.max_tokens,
                    api_key,
                    args.timeout,
                )
            )
        except (OSError, RuntimeError, urllib.error.URLError) as exc:
            samples.append({"error": str(exc)})

    report = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "base_url": args.base_url.rstrip("/"),
        "model": args.model,
        "prompt": prompt,
        "max_tokens": args.max_tokens,
        "samples": samples,
        "summary": summarize(samples, expected),
    }
    text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    sys.stdout.write(text)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text, encoding="utf-8")

    if report["summary"]["measured_samples"] == 0:
        return 2
    if report["summary"]["prompt_tokens_match"] is False:
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
