#!/usr/bin/env python3
"""OpenAI-compatible chat client example for a local Qwanto gateway.

Start the server first:
    python c/openai_server.py --model path/to/model.qwn --port 8000

Or using the CLI launcher:
    python c/coli web --model path/to/model.qwn
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request


def _headers(api_key: str | None) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def chat_completion(
    base_url: str,
    model: str,
    prompt: str,
    *,
    api_key: str | None = None,
    stream: bool = True,
    max_tokens: int = 256,
    temperature: float = 0.0,
) -> str:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a concise, accurate systems assistant."},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": stream,
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=_headers(api_key),
        method="POST",
    )
    chunks: list[str] = []
    with urllib.request.urlopen(req, timeout=120) as resp:
        if not stream:
            body = json.loads(resp.read().decode("utf-8"))
            text = body["choices"][0]["message"]["content"]
            print(text)
            return text

        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            event = json.loads(data)
            delta = event["choices"][0].get("delta", {}).get("content", "")
            if delta:
                print(delta, end="", flush=True)
                chunks.append(delta)
        print()
        return "".join(chunks)


def main() -> int:
    parser = argparse.ArgumentParser(description="Query Qwanto's OpenAI /v1/chat/completions API")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="Gateway base URL")
    parser.add_argument("--model", default="qwanto", help="Model id reported by /v1/models")
    parser.add_argument("--prompt", default="Explain tiered VRAM/RAM/NVMe KV-cache memory in two sentences.")
    parser.add_argument("--no-stream", action="store_true", help="Disable SSE streaming")
    args = parser.parse_args()

    api_key = os.environ.get("QWANTO_API_KEY")
    try:
        chat_completion(
            args.url,
            args.model,
            args.prompt,
            api_key=api_key,
            stream=not args.no_stream,
        )
    except urllib.error.URLError as exc:
        print(f"Failed to reach {args.url}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
