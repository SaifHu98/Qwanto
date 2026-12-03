"""
c/run_c_tests.py — Cross-Platform Native C Test Suite Runner
============================================================

Discovers and executes all compiled native C test binaries under c/tests/
using the project's official tools/run_tests.py harness.
Compatible with Windows PowerShell, cmd.exe, and Linux/macOS.
"""

import os
import subprocess
import sys
from pathlib import Path

C_DIR = Path(__file__).resolve().parent
TESTS_DIR = C_DIR / "tests"
RUNNER = C_DIR / "tools" / "run_tests.py"

# Standard test binaries matching c/Makefile test-c targets
STANDARD_TEST_BINS = [
    "test_compat_direct.exe",
    "test_decode_batch.exe",
    "test_grammar.exe",
    "test_hypervsq2_kernels.exe",
    "test_i4_acc512.exe",
    "test_idot.exe",
    "test_json.exe",
    "test_kv_alloc.exe",
    "test_kv_cache.exe",
    "test_qwanto_arch.exe",
    "test_qwanto_native.exe",
    "test_runtime_config.exe",
    "test_scheduler.exe",
    "test_schema_gbnf.exe",
    "test_speculative.exe",
    "test_st.exe",
    "test_tier.exe",
    "test_turboquant_paper.exe",
]

def main():
    print("=" * 70)
    print("QWANTO NATIVE C TEST SUITE EXECUTION")
    print("=" * 70)

    # Locate available test binaries
    available_bins = []
    for b_name in STANDARD_TEST_BINS:
        bin_path = TESTS_DIR / b_name
        # Fallback without .exe on Unix
        if not bin_path.exists():
            bin_path = TESTS_DIR / b_name.replace(".exe", "")
        if bin_path.exists():
            available_bins.append(str(bin_path))
        else:
            print(f"Warning: Test binary not found: {b_name}")

    print(f"Discovered {len(available_bins)} compiled test binaries in {TESTS_DIR}.\n")

    # Run via tools/run_tests.py
    cmd = [sys.executable, str(RUNNER)] + available_bins
    res = subprocess.run(cmd)

    if res.returncode == 0:
        print("\n" + "=" * 70)
        print(f"[SUCCESS] ALL {len(available_bins)} NATIVE C TEST SUITES PASSED!")
        print("=" * 70)
    else:
        print("\n" + "=" * 70)
        print(f"[FAILURE] One or more C tests failed with returncode {res.returncode}")
        print("=" * 70)

    sys.exit(res.returncode)

if __name__ == "__main__":
    main()

