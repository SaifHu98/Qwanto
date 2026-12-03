"""Real multi-client load test for the Qwanto gateway.

Runs the shipped gateway (c/coli serve) against a real .qwn model, drives
concurrent streaming chat completions, and records latency, TTFT, decode rate,
GPU utilisation, RSS, cancellation latency and shutdown behaviour.

Usage: python c/tools/qwn_load_test.py [--model PATH] [--port 8123]
"""
import argparse
import http.client
import json
import os
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable


def _rss_bytes(pid):
    import ctypes

    class PMC(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                    ("PrivateUsage", ctypes.c_size_t)]

    handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
    if not handle:
        return 0
    counters = PMC()
    counters.cb = ctypes.sizeof(counters)
    ok = ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), ctypes.sizeof(counters))
    ctypes.windll.kernel32.CloseHandle(handle)
    return counters.WorkingSetSize if ok else 0


def _pids_by_image(name):
    out = subprocess.run(["tasklist", "/FI", f"IMAGENAME eq {name}", "/FO", "CSV", "/NH"],
                         capture_output=True, text=True, check=False).stdout
    pids = []
    for line in out.splitlines():
        parts = [p.strip('"') for p in line.split('","')]
        if len(parts) >= 2 and parts[0].lower() == name.lower():
            try:
                pids.append(int(parts[1]))
            except ValueError:
                pass
    return pids


class GpuSampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.samples = []
        self.stop_flag = False

    def run(self):
        while not self.stop_flag:
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, check=False, timeout=5).stdout.strip()
                if out:
                    mem, util = [int(x.strip()) for x in out.split(",")[:2]]
                    self.samples.append((mem, util))
            except Exception:
                pass
            time.sleep(0.4)


class Gateway:
    def __init__(self, model, port, ctx, max_queue, api_key=None, kv_slots=1):
        self.model, self.port, self.ctx = model, port, ctx
        self.model_id = None
        self.api_key = api_key
        env = dict(os.environ)
        env.pop("QWANTO_API_KEY", None)
        env["PYTHONUNBUFFERED"] = "1"
        if api_key:
            env["QWANTO_API_KEY"] = api_key
        log = Path(os.environ.get("TEMP", "/tmp")) / f"qwanto_gateway_{port}.log"
        self.log_path = log
        self.log = open(log, "w", encoding="utf-8", errors="replace")
        self.proc = subprocess.Popen(
            [PY, str(ROOT / "c" / "coli"), "serve", "--model", str(model),
             "--host", "127.0.0.1", "--port", str(port), "--ctx", str(ctx),
             "--max-queue", str(max_queue), "--kv-slots", str(kv_slots)],
            stdout=self.log, stderr=subprocess.STDOUT, env=env, cwd=str(ROOT))

    def wait_ready(self, timeout=180):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"gateway exited with {self.proc.returncode}; see {self.log_path}")
            try:
                req = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/models")
                if self.api_key:
                    req.add_header("Authorization", f"Bearer {self.api_key}")
                with urllib.request.urlopen(req, timeout=2) as resp:
                    if resp.status == 200:
                        payload = json.loads(resp.read().decode("utf-8"))
                        entries = payload.get("data") or []
                        if entries:
                            self.model_id = entries[0]["id"]
                            return True
            except Exception:
                time.sleep(0.5)
        raise RuntimeError("gateway did not become ready")

    def stop(self, timeout=20):
        self.proc.terminate()
        try:
            code = self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            code = self.proc.wait(timeout=10)
        self.log.close()
        return code


def stream_request(port, prompt, max_tokens, api_key=None, cancel_after_chunks=None,
                   model_id="qwanto-local"):
    """One streaming chat completion. Returns timing dict."""
    body = json.dumps({
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
    })
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    started = time.perf_counter()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    result = {"ok": False, "ttft_ms": None, "total_ms": None, "chunks": 0,
              "chars": 0, "cancelled": False, "error": None}
    try:
        conn.request("POST", "/v1/chat/completions", body=body, headers=headers)
        resp = conn.getresponse()
        if resp.status != 200:
            result["error"] = f"http {resp.status}: {resp.read(200)!r}"
            return result
        first_at = None
        while True:
            line = resp.readline()
            if not line:
                break
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            try:
                chunk = json.loads(payload)
            except Exception:
                continue
            delta = ""
            try:
                delta = chunk["choices"][0]["delta"].get("content") or ""
            except Exception:
                pass
            if delta:
                result["chunks"] += 1
                result["chars"] += len(delta)
                if first_at is None:
                    first_at = time.perf_counter()
                    result["ttft_ms"] = (first_at - started) * 1000.0
                if cancel_after_chunks is not None and result["chunks"] >= cancel_after_chunks:
                    result["cancelled"] = True
                    result["ok"] = True
                    break
        result["ok"] = True
    except Exception as exc:  # network errors, cancels, timeouts
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        result["total_ms"] = (time.perf_counter() - started) * 1000.0
        try:
            conn.close()
        except Exception:
            pass
    return result


def pct(values, q):
    if not values:
        return 0.0
    values = sorted(values)
    idx = min(len(values) - 1, max(0, int(round((q / 100.0) * (len(values) - 1)))))
    return values[idx]


def run_config(port, concurrency, prompt, max_tokens, model_id, requests_per_client=2):
    spans = []
    results = []
    lock = threading.Lock()

    def client(_i):
        local = []
        for _ in range(requests_per_client):
            r = stream_request(port, prompt, max_tokens, model_id=model_id)
            with lock:
                results.append(r)
                spans.append((time.perf_counter(), r["total_ms"]))
            local.append(r)
        return local

    wall_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        list(pool.map(client, range(concurrency)))
    wall = time.perf_counter() - wall_start
    lat = [r["total_ms"] for r in results if r["total_ms"]]
    ttft = [r["ttft_ms"] for r in results if r["ttft_ms"]]
    ok = sum(1 for r in results if r["ok"] and not r["error"])
    tokens = sum(r["chunks"] for r in results)
    decode_tps = sum(r["chunks"] for r in results) / (sum(lat) / 1000.0) if lat else 0.0
    return {
        "concurrency": concurrency,
        "requests": len(results),
        "ok": ok,
        "failed": len(results) - ok,
        "errors": sorted({r["error"] for r in results if r["error"]})[:3],
        "wall_s": round(wall, 2),
        "p50_ms": round(pct(lat, 50), 1),
        "p95_ms": round(pct(lat, 95), 1),
        "p99_ms": round(pct(lat, 99), 1),
        "ttft_p50_ms": round(pct(ttft, 50), 1),
        "decode_tok_per_s": round(decode_tps, 2),
        "tokens": tokens,
        "throughput_req_per_s": round(len(results) / wall, 2) if wall else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "experiments" / "results" / "4B_hyper_vsq2.qwn"))
    ap.add_argument("--port", type=int, default=8123)
    ap.add_argument("--max-queue", type=int, default=16)
    ap.add_argument("--ctx", default="512,2048,4096")
    ap.add_argument("--out", default=str(ROOT / "dist" / "load_test_results.json"))
    args = ap.parse_args()

    matrix = []
    for ctx in [int(c) for c in args.ctx.split(",")]:
        words = {512: 30, 2048: 260, 4096: 700}.get(ctx, 30)
        prompt = ("Qwanto load test sentence number. " * (words // 6 + 1)).strip()
        gateway = Gateway(args.model, args.port, ctx, args.max_queue)
        print(f"\n=== ctx={ctx} starting gateway ===", flush=True)
        gateway.wait_ready()
        gpu = GpuSampler()
        gpu.start()

        def total_rss():
            return _rss_bytes(gateway.proc.pid) + sum(_rss_bytes(p) for p in _pids_by_image("qwnrun.exe"))

        base_rss = total_rss()
        def save():
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(matrix, indent=2), encoding="utf-8")

        for conc in (1, 2, 4, 8):
            row = run_config(args.port, conc, prompt, 16, gateway.model_id)
            row["ctx"] = ctx
            matrix.append(row)
            save()
            print(f"ctx={ctx} c={conc}: ok={row['ok']}/{row['requests']} "
                  f"p50={row['p50_ms']}ms p95={row['p95_ms']}ms ttft={row['ttft_p50_ms']}ms "
                  f"decode={row['decode_tok_per_s']} tok/s wall={row['wall_s']}s", flush=True)
        gpu.stop_flag = True
        gpu.join(timeout=3)
        gpu_mem = [m for m, _ in gpu.samples] or [0]
        gpu_util = [u for _, u in gpu.samples] or [0]
        after_rss = total_rss()
        matrix.append({"ctx": ctx, "kind": "resources",
                       "gpu_mem_peak_mib": max(gpu_mem), "gpu_mem_idle_mib": gpu_mem[0],
                       "gpu_util_peak_pct": max(gpu_util), "gpu_util_avg_pct": round(statistics.mean(gpu_util), 1),
                       "python_rss_baseline_mib": round(base_rss / 2**20, 1),
                       "python_rss_after_mib": round(after_rss / 2**20, 1)})
        save()
        print(f"ctx={ctx} gpu_peak={max(gpu_mem)}MiB util_peak={max(gpu_util)}% "
              f"rss {round(base_rss/2**20,1)}->{round(after_rss/2**20,1)} MiB", flush=True)
        # cancellation + disconnect + shutdown during an active request
        cancel_s = []
        for _ in range(3):
            t0 = time.perf_counter()
            r = stream_request(args.port, prompt, 64, cancel_after_chunks=2, model_id=gateway.model_id)
            cancel_s.append((time.perf_counter() - t0) * 1000.0)
        follow = stream_request(args.port, prompt, 8, model_id=gateway.model_id)
        matrix.append({"ctx": ctx, "kind": "cancellation",
                       "cancel_ms_p50": round(pct(cancel_s, 50), 1),
                       "followup_ok": follow["ok"] and not follow["error"]})
        save()
        print(f"ctx={ctx} cancel_p50={round(pct(cancel_s, 50), 1)}ms followup_ok={follow['ok']}", flush=True)

        mid = gateway.model_id
        long_stream = threading.Thread(
            target=lambda: stream_request(args.port, prompt, 64, model_id=mid), daemon=True)
        long_stream.start()
        time.sleep(1.0)
        t0 = time.perf_counter()
        code = gateway.stop()
        shutdown_s = time.perf_counter() - t0
        orphan = _pids_by_image("qwnrun.exe")
        matrix.append({"ctx": ctx, "kind": "shutdown", "exit_code": code,
                       "shutdown_ms": round(shutdown_s * 1000.0, 1),
                       "orphan_qwnrun": len(orphan)})
        save()
        print(f"ctx={ctx} shutdown exit={code} {round(shutdown_s*1000,1)}ms orphans={len(orphan)}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(matrix, indent=2), encoding="utf-8")
    print(f"\nsaved {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
