from __future__ import annotations

import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "benchmarks" / "gateway_ttft.py"

_spec = importlib.util.spec_from_file_location("gateway_ttft", SCRIPT)
gateway_ttft = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(gateway_ttft)


class _SseHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def do_POST(self) -> None:  # noqa: N802 - http.server contract
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        events = [
            b'data: {"choices":[{"delta":{"content":"Paris"}}]}\n\n',
            b'data: {"choices":[],"usage":{"prompt_tokens":24,'
            b'"completion_tokens":1,"total_tokens":25}}\n\n',
            b"data: [DONE]\n\n",
        ]
        for event in events:
            self.wfile.write(event)
            self.wfile.flush()

    def log_message(self, *_args: object) -> None:
        pass


def test_prompt_sizing_uses_chat_template_overhead() -> None:
    prompt, expected = gateway_ttft.build_prompt("ignored", 24)
    assert expected == 24
    assert len(prompt.split()) == 5


def test_stream_once_parses_sse_and_usage() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _SseHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        sample = gateway_ttft.stream_once(
            f"http://127.0.0.1:{server.server_address[1]}",
            "test-model",
            "prompt",
            1,
            None,
            5.0,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert sample["ttft_ms"] >= 0
    assert sample["usage"]["prompt_tokens"] == 24
    assert sample["content_chars"] == len("Paris")


def test_summary_flags_prompt_token_mismatch() -> None:
    sample = {"ttft_ms": 12.5, "usage": {"prompt_tokens": 24}}
    good = gateway_ttft.summarize([sample], 24)
    bad = gateway_ttft.summarize([sample], 512)
    assert good["prompt_tokens_match"] is True
    assert bad["prompt_tokens_match"] is False
    assert good["ttft_ms"]["median"] == 12.5
