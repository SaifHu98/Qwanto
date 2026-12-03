#!/usr/bin/env python3
"""Minimal local-only RAG example powered by a running Qwanto OpenAI gateway.

Reads markdown/text files inside a local workspace directory, ranks passages
by lexical term overlap + length-normalized TF scoring (zero external deps),
and sends the grounded context to `/v1/chat/completions`.

Start the gateway first:
    python c/openai_server.py --model path/to/model.qwn --port 8000
"""

from __future__ import annotations

import argparse
import collections
import math
import os
from pathlib import Path
import re
import sys

from openai_chat import chat_completion

TOKEN_RE = re.compile(r"[a-z0-9_]+")


def chunk_documents(root: Path, chunk_chars: int = 900) -> list[tuple[str, str]]:
    chunks: list[tuple[str, str]] = []
    for path in sorted(root.glob("*.md")):
        text = path.read_text(encoding="utf-8", errors="replace").strip()
        for start in range(0, len(text), chunk_chars):
            snippet = text[start : start + chunk_chars].strip()
            if snippet:
                chunks.append((path.name, snippet))
    return chunks


def rank_chunks(query: str, chunks: list[tuple[str, str]], top_k: int = 3) -> list[tuple[str, str]]:
    q_terms = collections.Counter(TOKEN_RE.findall(query.lower()))
    if not q_terms or not chunks:
        return chunks[:top_k]

    scored: list[tuple[float, str, str]] = []
    for source, text in chunks:
        doc_terms = collections.Counter(TOKEN_RE.findall(text.lower()))
        overlap = sum(min(q_terms[t], doc_terms[t]) for t in q_terms)
        score = overlap / math.sqrt(max(1, len(doc_terms)))
        scored.append((score, source, text))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [(src, txt) for _, src, txt in scored[:top_k]]


def main() -> int:
    parser = argparse.ArgumentParser(description="Local zero-dependency RAG over Markdown docs via Qwanto")
    parser.add_argument("--docs", default="docs", help="Directory containing *.md files")
    parser.add_argument("--query", default="How does Qwanto tier weights across VRAM, RAM, and NVMe?")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="qwanto")
    args = parser.parse_args()

    docs_dir = Path(args.docs).resolve()
    if not docs_dir.is_dir():
        print(f"Directory not found: {docs_dir}", file=sys.stderr)
        return 1

    top = rank_chunks(args.query, chunk_documents(docs_dir), top_k=3)
    context = "\n\n".join(f"[{name}]\n{snippet}" for name, snippet in top)
    prompt = (
        "Answer the question strictly using the local excerpts below.\n\n"
        f"{context}\n\nQuestion: {args.query}"
    )
    chat_completion(
        args.url,
        args.model,
        prompt,
        api_key=os.environ.get("QWANTO_API_KEY"),
        stream=True,
        max_tokens=256,
        temperature=0.0,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
