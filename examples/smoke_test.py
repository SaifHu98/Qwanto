#!/usr/bin/env python3
"""Quick 3-check smoke test for a running Qwanto OpenAI-compatible gateway.

Inspired by opensetlabs/openset-llm (MIT License) `scripts/smoke-test.sh`.

Checks:
  1. GET /health
  2. GET /v1/models
  3. POST /v1/chat/completions (streaming SSE)

Usage:
    python examples/smoke_test.py --url http://127.0.0.1:8080
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request


def _request(url: str, api_key: str, method: str = "GET", payload: dict | None = None) -> tuple[int, str]:
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.status, resp.read().decode("utf-8", errors="replace")


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke-test a running Qwanto OpenAI gateway.")
    parser.add_argument("--url", default=os.environ.get("QWANTO_URL", "http://127.0.0.1:8080"))
    parser.add_argument("--api-key", default=os.environ.get("QWANTO_API_KEY", ""))
    parser.add_argument("--model", default="")
    args = parser.parse_args()

    base = args.url.rstrip("/")
    print(f"[1/3] Checking GET {base}/health ...")
    status, body = _request(f"{base}/health", args.api_key)
    health = json.loads(body)
    print(f"      HTTP {status} status={health.get('status')} backend={health.get('backend', 'unknown')}")

    print(f"[2/3] Checking GET {base}/v1/models ...")
    status, body = _request(f"{base}/v1/models", args.api_key)
    models = [m["id"] for m in json.loads(body).get("data", []) if isinstance(m, dict) and "id" in m]
    print(f"      HTTP {status} models={models}")
    if not models:
        print("error: /v1/models returned no loaded models", file=sys.stderr)
        return 1

    target_model = args.model or models[0]
    print(f"[3/3] Streaming POST {base}/v1/chat/completions (model={target_model}) ...")
    status, sse_body = _request(
        f"{base}/v1/chat/completions",
        args.api_key,
        method="POST",
        payload={
            "model": target_model,
            "messages": [{"role": "user", "content": "Reply in one short sentence: what is Qwanto?"}],
            "max_tokens": 32,
            "temperature": 0.0,
            "stream": True,
        },
    )
    chunks: list[str] = []
    for line in sse_body.splitlines():
        if not line.startswith("data: "):
            continue
        raw = line[6:].strip()
        if raw == "[DONE]":
            break
        obj = json.loads(raw)
        delta = (obj.get("choices") or [{}])[0].get("delta", {})
        if delta.get("content"):
            chunks.append(delta["content"])
    text = "".join(chunks).strip()
    print(f"      HTTP {status} streamed_chars={len(text)} text={text!r}")
    if not text:
        print("error: gateway stream yielded empty text", file=sys.stderr)
        return 1
    print("PASS: All 3 gateway smoke checks succeeded.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except urllib.error.HTTPError as exc:
        print(f"HTTP error {exc.code}: {exc.read().decode('utf-8', errors='replace')}", file=sys.stderr)
        raise SystemExit(1)
