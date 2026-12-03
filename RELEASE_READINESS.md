# Qwanto Release & Publication Readiness Status

**Updated:** `2026-12-03`
**Track A — Public GitHub Source Publication:** `READY FOR PUBLIC SOURCE PUBLICATION`
**Track B — Binary GA End-User Release:** `NO RELEASE — BLOCKED` (signing, installers, macOS verification, `4B_hyper_vsq2.qwn`)

---

## Verified Local Engineering Evidence

| Domain | Verification Command | Result | Notes |
| --- | --- | --- | --- |
| **Native C (Windows Clang/OpenMP)** | `python c/tools/build_and_run_c_tests.py` | **PASS (23/23)** | `test_i4_acc512` skipped on non-AVX512 Windows target build; 22 active suites + VNNI batch parity pass |
| **Native C (Linux WSL Ubuntu-24.04 GCC)** | `make -C c CC=gcc qwnrun test-c` | **PASS (exit 0)** | Includes `test_i4_acc512: ok` (AVX-512) and `test_uring: ok`; `test_tier`/`compat direct` POSIX skips where gated |
| **Web Dashboard (`web/`)** | `cd web && npm run build && npm test` | **PASS (12 files, 63 tests)** | TypeScript `tsc -b`, Vite bundle, Vitest suite |
| **4-Arm Dispatch Parity** | `python c/tools/verify_dispatch.py` | **PASS** | `scalar == avx2 == vnni == cuda` exact match on `SmolLM2-135M`; `avx2 == vnni == cuda` exact on `Qwen3.5-4B`; `cpu_fallback_count=0` |
| **Accuracy & KV-Cache Eval** | `python benchmarks/eval_accuracy.py` | **PASS (recorded)** | `Qwen3.5-4B` PPL `25.9855` (`AVX2`) == `25.9855` (`CUDA`), `3/3` QA exact across arms, `cuda_ctx512` passkey `PASS` (`cuda_ctx1536` `FAIL` disclosed honestly) |
| **10x Reproducible Benchmarks** | `benchmarks/evidence/windows/2026-11-30/` | **MEASURED** | Warmup + 10 runs across `SmolLM2-135M`, `Qwen2.5-0.5B`, `Granite-1B-A400M`, `Qwen3.5-4B`, plus `gateway_ttft_10x.json` |
| **Gateway & Examples** | `examples/demo_terminal.py` & `examples/smoke_test.py` | **PASS** | Verifies `--build-info`, `c/coli doctor`, fail-closed tamper refusal, CUDA telemetry, `/health`, `/v1/models`, streaming SSE |

---

## Remaining Blockers Before Binary GA Installer Release

1. **Blocked Model Artifact:** `experiments/results/4B_hyper_vsq2.qwn` SHA-256 (`776fa131...`) mismatches manifest (`43c128cd...`) and remains fail-closed **BLOCKED**.
2. **Unsigned & Unpackaged Installers:** Local Windows host lacks code-signing certificates/HSM, `cargo-tauri`, `pyinstaller`, `makensis`, and `wix`; `.github/workflows/release.yml` is CI-configured rather than locally built/signed.
3. **macOS Verification:** Local verification runs on Windows 11 and Linux WSL2; macOS Metal/Apple Silicon builds remain CI-only until executed on `macos-latest` runners or Apple hardware.
4. **`thinking_level=low` Disabled:** Remains fail-closed (`HTTP 400`) to prevent layer-truncated low-quality outputs; `none`, `medium`, and `high` are supported.
