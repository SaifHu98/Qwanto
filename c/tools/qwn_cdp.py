"""Minimal Chrome DevTools Protocol client (stdlib only).

Used to drive the packaged desktop application's WebView2 window during GUI
acceptance testing: it speaks enough WebSocket to call Runtime.evaluate.

    client = CDPClient(ws_url)
    client.evaluate("document.title")
"""

from __future__ import annotations

import base64
import json
import os
import socket
import struct
import time
import urllib.request


class CDPError(RuntimeError):
    pass


def list_targets(port: int, timeout: float = 8.0) -> list[dict]:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=timeout) as response:
        return json.loads(response.read())


def page_target(port: int, timeout: float = 8.0) -> dict:
    for target in list_targets(port, timeout):
        if target.get("type") == "page" and target.get("webSocketDebuggerUrl"):
            return target
    raise CDPError("no page target with a WebSocket URL")


class CDPClient:
    def __init__(self, ws_url: str, timeout: float = 30.0):
        self.timeout = timeout
        scheme, _, rest = ws_url.partition("://")
        if scheme not in ("ws", "wss"):
            raise CDPError(f"unsupported WebSocket URL: {ws_url}")
        hostport, _, path = rest.partition("/")
        host, _, port_text = hostport.partition(":")
        self.sock = socket.create_connection((host, int(port_text or 80)), timeout=timeout)
        key = base64.b64encode(os.urandom(16)).decode()
        request = (
            f"GET /{path} HTTP/1.1\r\nHost: {hostport}\r\nUpgrade: websocket\r\n"
            f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(request.encode())
        header = b""
        while b"\r\n\r\n" not in header:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise CDPError("connection closed during handshake")
            header += chunk
        if b"101" not in header.split(b"\r\n", 1)[0]:
            raise CDPError(f"handshake failed: {header.splitlines()[0]!r}")
        self._buffer = b""
        self._next_id = 1

    # ---- framing -------------------------------------------------------
    def _send_frame(self, payload: bytes) -> None:
        mask = os.urandom(4)
        header = bytearray([0x81])
        length = len(payload)
        if length < 126:
            header.append(0x80 | length)
        elif length < (1 << 16):
            header.append(0x80 | 126)
            header += struct.pack(">H", length)
        else:
            header.append(0x80 | 127)
            header += struct.pack(">Q", length)
        header += mask
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        self.sock.sendall(bytes(header) + masked)

    def _read_exact(self, count: int) -> bytes:
        while len(self._buffer) < count:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise CDPError("connection closed")
            self._buffer += chunk
        data, self._buffer = self._buffer[:count], self._buffer[count:]
        return data

    def _read_message(self) -> str:
        fragments = []
        while True:
            first, second = self._read_exact(2)
            fin = first & 0x80
            opcode = first & 0x0F
            length = second & 0x7F
            if length == 126:
                length = struct.unpack(">H", self._read_exact(2))[0]
            elif length == 127:
                length = struct.unpack(">Q", self._read_exact(8))[0]
            payload = self._read_exact(length)
            if opcode == 0x8:
                raise CDPError("server closed the WebSocket")
            if opcode == 0x9:
                continue
            fragments.append(payload)
            if fin:
                return b"".join(fragments).decode("utf-8", "replace")

    # ---- API -----------------------------------------------------------
    def call(self, method: str, params: dict | None = None, timeout: float | None = None):
        message_id = self._next_id
        self._next_id += 1
        self._send_frame(json.dumps({"id": message_id, "method": method,
                                     "params": params or {}}).encode())
        deadline = time.time() + (timeout or self.timeout)
        while time.time() < deadline:
            message = json.loads(self._read_message())
            if message.get("id") != message_id:
                continue
            if "error" in message:
                raise CDPError(str(message["error"]))
            return message.get("result", {})
        raise CDPError(f"timeout waiting for {method}")

    def evaluate(self, expression: str, timeout: float | None = None):
        result = self.call("Runtime.evaluate",
                           {"expression": expression, "returnByValue": True,
                            "awaitPromise": True}, timeout=timeout)
        if result.get("exceptionDetails"):
            raise CDPError(str(result["exceptionDetails"]))
        return result.get("result", {}).get("value")

    def close(self) -> None:
        try:
            self.sock.close()
        except Exception:
            pass
