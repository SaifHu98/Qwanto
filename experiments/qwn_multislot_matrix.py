"""Measure the qwnrun gateway with one process per KV slot.

For each slot count the script starts a fresh gateway, warms every worker,
runs exactly that many concurrent streaming requests, records TTFT / wall /
completion tokens / RSS, then cancels a long stream and proves the pool
replaced the worker and still serves a normal request.

Prompts carry unique markers, so a response containing another request's
marker is reported as cross-slot contamination rather than hidden by a cache
hit.  No result is written unless the gateway itself is healthy.

Usage:
    python experiments/qwn_multislot_matrix.py \
        --model experiments/results/qwen25_0_5b_q8_0.qwn \
        --slots 1,2,4,8 \
        --out experiments/results/multislot_matrix.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import os
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]


def wait_health(port: int, timeout: float = 240.0) -> dict:
    deadline = time.time() + timeout
    last = ""
    while time.time() < deadline:
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
            conn.request("GET", "/health")
            response = conn.getresponse()
            body = response.read().decode("utf-8", "replace")
            conn.close()
            if response.status == 200:
                return json.loads(body)
            last = f"HTTP {response.status}: {body[:200]}"
        except Exception as error:  # gateway may still be loading weights
            last = str(error)
        time.sleep(0.5)
    raise RuntimeError(f"gateway on port {port} never became healthy: {last}")


def worker_processes(gateway_pid: int) -> list[psutil.Process]:
    try:
        parent = psutil.Process(gateway_pid)
        return [p for p in parent.children(recursive=True)
                if p.is_running() and "qwnrun" in (p.name() or "").lower()]
    except psutil.Error:
        return []


def memory_snapshot(gateway_pid: int) -> dict:
    workers = worker_processes(gateway_pid)
    def rss(process):
        try:
            return process.memory_info().rss
        except psutil.Error:
            return 0
    def private(process):
        try:
            return getattr(process.memory_info(), "private", 0)
        except psutil.Error:
            return 0
    try:
        gateway = psutil.Process(gateway_pid)
        gateway_rss = gateway.memory_info().rss
    except psutil.Error:
        gateway_rss = 0
    return {
        "worker_count": len(workers),
        "workers_rss_bytes": sum(rss(p) for p in workers),
        "workers_private_bytes": sum(private(p) for p in workers),
        "gateway_rss_bytes": gateway_rss,
        "worker_pids": sorted(p.pid for p in workers),
    }


def stream_request(port: int, prompt: str, marker: str,
                   max_tokens: int, model: str) -> dict:
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    })
    started = time.perf_counter()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    conn.request("POST", "/v1/chat/completions", body,
                 {"Content-Type": "application/json"})
    response = conn.getresponse()
    if response.status != 200:
        detail = response.read().decode("utf-8", "replace")[:500]
        conn.close()
        raise RuntimeError(f"HTTP {response.status}: {detail}")
    ttft = None
    pieces: list[str] = []
    usage = None
    while True:
        line = response.readline()
        if not line:
            break
        line = line.strip()
        if not line.startswith(b"data: "):
            continue
        payload = line[6:]
        if payload == b"[DONE]":
            break
        event = json.loads(payload)
        if event.get("usage"):
            usage = event["usage"]
        for choice in event.get("choices", []):
            content = (choice.get("delta") or {}).get("content")
            if content:
                if ttft is None:
                    ttft = time.perf_counter() - started
                pieces.append(content)
    elapsed = time.perf_counter() - started
    conn.close()
    text = "".join(pieces)
    completion = int((usage or {}).get("completion_tokens", 0))
    return {
        "elapsed_s": round(elapsed, 4),
        "ttft_s": round(ttft, 4) if ttft is not None else None,
        "completion_tokens": completion,
        "text": text,
        "marker": marker,
        "marker_present": marker in text,
        "foreign_markers": [],
    }


def ask_plain(port: int, prompt: str, model: str) -> dict:
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 8,
        "temperature": 0,
    })
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    conn.request("POST", "/v1/chat/completions", body,
                 {"Content-Type": "application/json"})
    response = conn.getresponse()
    payload = response.read().decode("utf-8", "replace")
    status = response.status
    conn.close()
    if status != 200:
        raise RuntimeError(f"HTTP {status}: {payload[:500]}")
    return json.loads(payload)


def cancel_probe(port: int, gateway_pid: int, model: str) -> dict:
    before = [p.pid for p in worker_processes(gateway_pid)]
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content":
                      "Repeat the word ocean exactly 2000 times, separated by spaces."}],
        "max_tokens": 2048,
        "temperature": 0,
        "stream": True,
    }).encode()
    headers = (b"POST /v1/chat/completions HTTP/1.1\r\n"
               b"Host: 127.0.0.1\r\nContent-Type: application/json\r\n"
               b"Content-Length: " + str(len(body)).encode() +
               b"\r\nConnection: close\r\n\r\n")
    sock = socket.create_connection(("127.0.0.1", port), timeout=30)
    sock.sendall(headers + body)
    got_content = False
    deadline = time.time() + 60
    while time.time() < deadline:
        chunk = sock.recv(4096)
        if not chunk:
            break
        if b'"content"' in chunk:
            got_content = True
            break
    sock.close()
    replaced = False
    replacement_s = None
    started = time.time()
    while time.time() - started < 20:
        time.sleep(0.2)
        after = [p.pid for p in worker_processes(gateway_pid)]
        if after and before and set(after) != set(before):
            replaced = True
            replacement_s = round(time.time() - started, 3)
            break
    recovery = ask_plain(port, "Say OK only.", model)
    return {
        "content_seen_before_disconnect": got_content,
        "worker_replaced": replaced,
        "worker_replaced_after_s": replacement_s,
        "recovery_http_ok": True,
        "recovery_text": recovery["choices"][0]["message"]["content"],
        "workers_after": [p.pid for p in worker_processes(gateway_pid)],
    }


def measure_slots(slots: int, args, port: int) -> dict:
    log_path = Path(args.out).with_name(f"multislot_{slots}.log")
    log = log_path.open("w", encoding="utf-8")
    env = os.environ.copy()
    env["QWANTO_DISABLE_SETTINGS"] = "1"
    env["QWANTO_RUNTIME_BACKEND"] = "cpu"
    command = [
        sys.executable, str(ROOT / "c" / "openai_server.py"),
        "--model", str(args.model),
        "--engine", str(args.engine),
        "--backend", "qwn",
        "--kv-slots", str(slots),
        "--port", str(port),
        "--max-tokens", "4096",
    ]
    started = time.perf_counter()
    process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                               stderr=subprocess.STDOUT,
                               start_new_session=True)
    try:
        health = wait_health(port)
        load_s = time.perf_counter() - started
        before = memory_snapshot(process.pid)
        warm = [f"Warm the worker with codeword warm{i}-{uuid.uuid4().hex[:6]}; reply briefly."
                for i in range(slots)]
        with concurrent.futures.ThreadPoolExecutor(slots) as executor:
            list(executor.map(lambda q: ask_plain(port, q, args.model_id), warm))

        prompts = []
        for index in range(slots):
            marker = f"MARK{slots}-{index}-{uuid.uuid4().hex[:8]}"
            prompts.append((
                f"Reply with only the codeword {marker}. Do not add any other word.",
                marker))
        wall_start = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(slots) as executor:
            results = list(executor.map(
                lambda item: stream_request(port, item[0], item[1], 48,
                                            args.model_id),
                prompts))
        wall = time.perf_counter() - wall_start
        after = memory_snapshot(process.pid)

        all_markers = {marker for _, marker in prompts}
        for result in results:
            result["foreign_markers"] = sorted(
                marker for marker in all_markers
                if marker != result["marker"] and marker in result["text"])
        contamination = [r for r in results if r["foreign_markers"]]
        total_tokens = sum(r["completion_tokens"] for r in results)
        ttfts = [r["ttft_s"] for r in results if r["ttft_s"] is not None]
        cancellation = cancel_probe(port, process.pid, args.model_id)
        post_cancel = memory_snapshot(process.pid)
        return {
            "slots": slots,
            "clients": slots,
            "gateway_healthy": health.get("status") == "running",
            "gateway_load_s": round(load_s, 3),
            "wall_s": round(wall, 4),
            "completion_tokens": total_tokens,
            "throughput_tokens_per_s": round(total_tokens / wall, 2)
            if wall else 0.0,
            "ttft_s": {
                "min": round(min(ttfts), 4) if ttfts else None,
                "max": round(max(ttfts), 4) if ttfts else None,
                "mean": round(sum(ttfts) / len(ttfts), 4) if ttfts else None,
            },
            "latency_s": [r["elapsed_s"] for r in results],
            "own_marker_present": sum(1 for r in results if r["marker_present"]),
            "cross_slot_contamination": contamination,
            "memory_before": before,
            "memory_after": after,
            "memory_after_cancel": post_cancel,
            "responses": [{
                "marker": r["marker"],
                "text": r["text"][:300],
                "completion_tokens": r["completion_tokens"],
                "ttft_s": r["ttft_s"],
            } for r in results],
            "cancellation": cancellation,
        }
    finally:
        try:
            for child in psutil.Process(process.pid).children(recursive=True):
                child.terminate()
        except psutil.Error:
            pass
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
        log.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="experiments/results/qwen25_0_5b_q8_0.qwn")
    parser.add_argument("--engine", default="c/qwnrun.exe")
    parser.add_argument("--slots", default="1,2,4,8")
    parser.add_argument("--port-base", type=int, default=8140)
    parser.add_argument("--out", default="experiments/results/multislot_matrix.json")
    args = parser.parse_args()
    args.model = Path(args.model).resolve()
    args.model_id = args.model.name
    args.engine = Path(args.engine).resolve()
    counts = [int(part) for part in args.slots.split(",") if part.strip()]
    report = {"model": str(args.model), "engine": str(args.engine),
              "runs": [], "started_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    for index, slots in enumerate(counts):
        print(f"[slots={slots}] starting", flush=True)
        result = measure_slots(slots, args, args.port_base + index)
        report["runs"].append(result)
        print(json.dumps({
            "slots": slots,
            "load_s": result["gateway_load_s"],
            "wall_s": result["wall_s"],
            "throughput": result["throughput_tokens_per_s"],
            "ttft": result["ttft_s"],
            "markers": result["own_marker_present"],
            "contamination": len(result["cross_slot_contamination"]),
            "cancel_replaced": result["cancellation"]["worker_replaced"],
        }, ensure_ascii=False), flush=True)
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n",
                              encoding="utf-8")
    print("WROTE", args.out)


if __name__ == "__main__":
    main()
