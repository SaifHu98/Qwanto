#!/usr/bin/env python3
"""build_native.py — Automated, robust C runtime builder for Qwanto Native.

Builds qwnrun with AVX2, AVX-VNNI, OpenMP, and dynamic CUDA acceleration.
Uses Clang on Windows when available, or MSVC/GCC as fallback.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

C_DIR = Path(__file__).resolve().parents[1]

QWNRUN_LIB_SRCS = [
    "qwn_runtime_config.c", "qwanto_decode.c", "qwanto_native.c", "qwanto_kernels.c",
    "qwanto_turboquant.c", "qwanto_gpu.c", "qwanto_autopilot.c", "qwanto_thinking.c",
    "qwn_speculative.c", "qwanto_agentic.c", "qwanto_bitdecoding.c", "qwanto_jetspec.c",
    "qwanto_talon.c", "qwanto_sliminfer.c", "qwanto_pquant.c", "qwanto_littlebit.c",
    "qwn_paged_kv.c",
]


def find_omp_lib() -> str | None:
    if sys.platform != "win32":
        return None
    try:
        res = subprocess.run(["clang", "--print-file-name=libomp.lib"], capture_output=True, text=True, check=False)
        omp_path = res.stdout.strip()
        if os.path.isfile(omp_path) and "\\arm64\\" not in omp_path.lower():
            return omp_path
    except Exception:
        pass
    for root_dir in [r"C:\Program Files\Microsoft Visual Studio", r"C:\Program Files (x86)\Microsoft Visual Studio"]:
        if os.path.isdir(root_dir):
            for root, _, files in os.walk(root_dir):
                if "libomp.lib" in files and (r"\lib\x64" in root or r"\lib\amd64" in root):
                    return os.path.join(root, "libomp.lib")
    return None


def build_qwnrun() -> int:
    omp_lib = find_omp_lib() if sys.platform == "win32" else None
    cc = os.environ.get("CC", "clang" if sys.platform == "win32" else "gcc")
    ext = ".exe" if sys.platform == "win32" else ""
    moe_trace = os.environ.get("QWN_MOE_TRACE_BUILD") == "1"
    target_bin = C_DIR / (f"qwnrun_trace{ext}" if moe_trace else f"qwnrun{ext}")

    srcs = [str(C_DIR / "qwnrun.c")] + [str(C_DIR / s) for s in QWNRUN_LIB_SRCS]
    # QWN_BUILD_OPT_FLAGS mirrors c/Makefile so `qwnrun --build-info` reports the
    # flags the binary was actually built with instead of "Unavailable".
    opt_flags = "O3,mavx2,mf16c,mfma,fopenmp"
    flags = [
        "-O3", "-mavx2", "-mf16c", "-mfma", "-fopenmp",
        "-DQWN_BUILD_OPT_FLAGS=" + opt_flags,
        "-D_CRT_SECURE_NO_WARNINGS", "-D_FILE_OFFSET_BITS=64", "-DNDEBUG",
        "-Wno-deprecated-declarations", "-I.", "-I" + str(C_DIR),
    ]
    if moe_trace:
        # Developer-only routing dumps; the production binary is unchanged.
        flags.append("-DQWN_MOE_TRACE")
    ldflags = []
    if sys.platform == "win32":
        ldflags.append("-lpsapi")
        if omp_lib:
            ldflags.append(omp_lib)
    else:
        ldflags.append("-lm")
        if sys.platform == "linux":
            ldflags.extend(["-pthread", "-ldl"])

    cmd = [cc] + flags + srcs + ["-o", str(target_bin)] + ldflags
    print(f"[build] Compiling {target_bin.name} with {cc} (OpenMP={'yes' if omp_lib or sys.platform != 'win32' else 'no'})...")
    res = subprocess.run(cmd, cwd=C_DIR, check=False)
    if res.returncode != 0:
        print(f"[ERROR] Failed to compile {target_bin.name}", file=sys.stderr)
        return res.returncode
    print(f"[OK] Successfully built {target_bin}")
    return 0


if __name__ == "__main__":
    sys.exit(build_qwnrun())

