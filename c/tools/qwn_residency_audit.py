"""Residency audit harness for the Qwanto residency default (developer tool).

Runs qwnrun under explicit placement budgets and reports the planner's own
numbers plus the OS-observed peak working set, so the RAM-tier default and the
initial-prefetch cap can be audited without guessing.
"""
import ctypes
import os
import re
import subprocess
import sys
import tempfile
import time


class PMC(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


def peak_run(args, env_overrides=None):
    """Run qwnrun while sampling peak working set.

    The child writes its telemetry to a file rather than a pipe: a Windows
    anonymous pipe buffers only 4 KiB, so a parent that waits for exit without
    draining deadlocks qwnrun on its own telemetry output.
    """
    env = dict(os.environ)
    env.update(env_overrides or {})
    log_path = os.path.join(tempfile.gettempdir(), "qwn_audit_run.log")
    started = time.perf_counter()
    with open(log_path, "w", encoding="utf-8", errors="replace") as log:
        proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, env=env)
        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, proc.pid)
        peak = 0
        while proc.poll() is None:
            counters = PMC()
            counters.cb = ctypes.sizeof(counters)
            if handle and ctypes.windll.psapi.GetProcessMemoryInfo(
                    handle, ctypes.byref(counters), ctypes.sizeof(counters)):
                peak = max(peak, counters.PeakWorkingSetSize)
            time.sleep(0.1)
        wall = time.perf_counter() - started
        if handle:
            ctypes.windll.kernel32.CloseHandle(handle)
    with open(log_path, "r", encoding="utf-8", errors="replace") as log:
        out = log.read()
    return proc.returncode, peak, wall, out


def field(text, key):
    match = re.search(key + r"=([^\s]+)", text)
    return match.group(1) if match else "?"


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "experiments/results/1.5B_q4_0.qwn"
    tokens = sys.argv[2] if len(sys.argv) > 2 else "16"
    base = ["./c/qwnrun.exe", model, "The capital of France is", tokens, "512",
            "--threads", "8"]
    configs = [
        ("default (host-derived)", {}),
        ("RAM_GB=0.5", {"RAM_GB": "0.5"}),
        ("RAM_GB=64 (over host)", {"RAM_GB": "64"}),
    ]
    print("model=%s tokens=%s" % (model, tokens), flush=True)
    print("%-26s %-12s %-13s %-10s %-10s %-9s %-8s" % (
        "config", "planned_ram", "planned_nvme", "prefetch", "tok/s", "peak_RSS", "wall_s"),
        flush=True)
    for label, env in configs:
        rc, peak, wall, out = peak_run(base, env)
        print("%-26s %-12s %-13s %-10s %-10s %-9s %-8.1f" % (
            label, field(out, "planned_ram_bytes"), field(out, "planned_nvme_bytes"),
            field(out, "prefetch_calls"), field(out, "tok_per_sec"),
            "%.0fMiB" % (peak / (1024 * 1024)), wall), flush=True)

    rc, peak, wall, out = peak_run(["./c/qwnrun.exe", model, "hi", "2", "512",
                                    "--backend", "cuda"], {})
    print("\nexplicit --backend cuda: rc=%d" % rc, flush=True)
    for line in out.splitlines():
        if re.search(r"error|cuda|backend_actual", line, re.I):
            print("   " + line.strip()[:170], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
