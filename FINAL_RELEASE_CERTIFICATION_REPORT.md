# Qwanto — Final Release Certification & Security Audit Report

- **Date:** 2026-11-28 (Release Blocker Closure Gate; preserves [2026-11-26 Closure Gate](#2026-11-26-final-regression-security-integration--benchmark-results) and [2026-11-24 Baseline Certification](#2026-11-24-baseline-certification-historical))
- **Workspace:** `G:\1\EcoUni\qwanto` (`HEAD c83a880aaa09cd29edd0c8263af90de7e217ce79`)
- **Closure Artifacts & Clean Logs:** [`artifacts/closure-2026-11-28/`](artifacts/closure-2026-11-28/), [`final_regression.json`](artifacts/closure-2026-11-28/logs/final_regression.json), [`integration_closure.json`](artifacts/closure-2026-11-28/logs/integration_closure.json), [`thinking_comparison.json`](artifacts/closure-2026-11-28/logs/thinking_comparison.json)
- **Final Release Decision:** **`NO RELEASE — BLOCKED`**

---

## Executive Summary & Final Release Decision (2026-11-28 Release Blocker Closure)

**Decision: `NO RELEASE — BLOCKED`** for public binary/installer distribution or GA tagging.

All software engineering, integrity, `thinking_level=low`, and CI workflow blockers identified on 2026-11-26 have been **closed at their root cause and verified with `all_zero_exit: true` across all 12 suites** ([`final_regression.json`](artifacts/closure-2026-11-28/logs/final_regression.json)):

1. **`thinking_level=low` Cleanly Disabled Across C, CLI, Autopilot, and Gateway API:**
   - **Root Cause & Verification:** `QWN_THINK_LOW` truncated 32-layer Qwen3.5-4B inference at 4 layers (`n_layers_max=4`), emitting 24 repeated `</think>` tokens (`layers_skipped=672`) or degenerate strings without architecture-level early-exit training. Comparing `none` (`142.9–1,015.0 ms` latency), `medium` (`160.2–1,296.2 ms`), and `high` (`3,859.1–3,936.7 ms` with chain-of-thought reasoning) across `arithmetic`, `python_code`, `science_fact`, and `arabic_fact` on live `q35_4b_hf_q8_0.qwn` CUDA ([`thinking_comparison.json`](artifacts/closure-2026-11-28/logs/thinking_comparison.json)) confirmed all three supported modes produce coherent, template-leak-free responses (`all_passed: true`).
   - **Enforcement:** Added `QWN_THINK_NONE = 3`, removed the 4-layer cap, and made `qwn_decoder_forward_thinking()`, `qwn_decoder_prefill_thinking()`, `qwn_decoder_generate_thinking()`, `qwn_runtime_config_validate()`, `qwnrun` `SUBMIT`, `c/tools/qwn_thinking.py`, `c/tools/qwanto_autopilot.py`, `c/qwanto_autopilot.c`, and `_parse_request_thinking_level()` (`c/openai_server.py`) fail closed (`HTTP 400`, CLI exit non-zero, `ValueError`) on `low` / `fast` / `0` / `reasoning_effort=low|minimal`. Verified across `test_thinking` (`170/170`), `test_autopilot` (`165/165`), `test_runtime_config`, `test_thinking_quality`, `test_autopilot_quality`, and live SSE integration.
2. **Standalone CLI & Python Model Integrity Fail-Closed Closure (Zero `Deferred` / Zero Self-Hash TOFU):**
   - Removed `"Deferred"` fallback from `qwn_decoder_open_with_config()` (`c/qwanto_decode.c`) and removed `record_on_first_pass=True` TOFU self-hashing from `verify_qwn_integrity()` (`c/model_acquisition.py`) and all callers in `c/openai_server.py`.
   - Both C (`qwn_resolve_model_pin()`) and Python now cross-check `<model>.manifest.json`, `docs/model-manifest.json`, `experiments/certification/certified_models.json`, `verified-models.json` (`size_bytes` + `sha256`), `--expected-sha256`, and `QWANTO_EXPECTED_SHA256`, refusing unpinned external `.qwn` files, conflicting hashes, `QWANTO_VERIFY_SHA256=1` without a pin, `QWANTO_VERIFY_SHA256=0` bypasses, `--no-verify` flags, and `BLOCKED` entries (`4B_hyper_vsq2.qwn` stays `BLOCKED` against unchanged expected hash `43c128cd...`).
   - Added explicit verification-before-trust registration via `qwnrun --register-model <path> --expected-sha256 <hex64>`, `coli register <path> --expected-sha256 <hex64>`, and Gateway API `register: true` (requiring an explicit trusted hash or manifest), verified by `test_security_integrity.py` (`6/6`), `test_qwn_decoder.py` (`6/6`), and Linux WSL CLI tests.
3. **Cross-Platform Validation & CI/Release Workflow Fixes:**
   - **Windows + CUDA:** Built `c/qwnrun.exe` (`748,544` B, SHA-256 `94df53ce...`); passed `23/23` C tests (`test_i4_acc512.exe` skipped on Win32 clang build without AVX-512), `3/3` `.cu` CUDA tests + `8/8` Scalar/VNNI vs CUDA decoder parity (`0` mismatches, `cpu_fallbacks=0`), `333 passed / 17 skipped` pytest, `10/10` live Gateway CUDA/CPU SSE integration scenarios, `12/63` Web Vitest + `tsc -b && vite build`, `20/20` Rust Cargo tests + clean-target release binary build (detected stale `D:\EcoUni\qwanto` incremental path cache in existing `desktop/src-tauri/target/release/`).
   - **Linux (Real Execution via WSL Ubuntu-24.04, GCC 13.3.0):** Built `glm` and `qwnrun`, passed `21/21` `make test-c` binaries including `test_i4_acc512` (`AVX512-VNNI: ok`) and `test_uring: ok`, passed live CLI fail-closed integrity (`EXT_UNPINNED_RC=1`), `--thinking low` (`LOW_RC=2`), `4B_hyper_vsq2` (`BLK_RC=1`), `--register-model` + pinned inference, and `8` pure-stdlib `unittest` suites (`87` tests `OK`; `pytest`-dependent tests skipped as `pytest` is absent in WSL Python 3.12.3).
   - **macOS & Packaging/Signing Fixes:** Fixed Windows resource extension bug in [`.github/workflows/release.yml`](.github/workflows/release.yml) (`qwnrun.exe` & `qwanto-gateway.exe` matching `gateway_manager.rs:354` smoke test and Authenticode SignTool paths) enforced by [`c/tools/check_release_workflow.py`](c/tools/check_release_workflow.py); added `macos-latest` to `native-c-engine` in [`.github/workflows/ci.yml`](.github/workflows/ci.yml).
   - **Signing Status Verified:** Windows Kits `signtool.exe` `10.0.28000.0` confirms `c/qwnrun.exe` and `c/qwn_cuda.dll` are unsigned (`SignTool Error: No signature found`), while `c/libomp140.x86_64.dll` carries a valid Microsoft SHA-256 RFC3161 signature.

**Why Release Remains `NO RELEASE — BLOCKED` (Concrete Environment/Artifact Blockers):**
1. **Desktop Installer Packaging Not Executable on Host:** `cargo-tauri`, `pyinstaller`, `makensis`, and `wix` (`candle`/`light`) are `MISSING` on the host; neither frozen `qwanto-gateway.exe` sidecar packaging nor MSI/NSIS installer generation nor interactive WebView2 GUI installer smoke tests could run locally (WebView2 Runtime `158.0.4370.45` is present).
2. **Code Signing Not Provisioned:** Windows `c/qwnrun.exe` and `c/qwn_cuda.dll` remain unsigned (no Azure Artifact Signing credentials/certificate on host; no macOS Developer ID / Apple notarization credentials; no Linux GPG signing key).
3. **macOS Hardware Build Unexecuted:** No macOS runner/hardware was available locally (`ci.yml` adds `macos-latest` CI coverage only).
4. **External Hardware/Model Scope Exclusions:** External GGUF models (`Qwen3.8-27B-UD-IQ2_M.gguf`, `DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf`, `DeepSeek-V4-Pro-Qwen3.5-4B-MTP-BF16.gguf`) and HyperVSQ-2 production checkpoint (`4B_hyper_vsq2.qwn`, permanently `BLOCKED` on disk mismatch `776fa131...` != `43c128cd...`) are not shipped/certified.

### 2026-11-28 Clean-State Regression & Cross-Platform Matrix (`final_regression.json`, `all_zero_exit: true`)

| Suite | Scope / Command | Exit Code | Result Summary | Log / Evidence |
| :--- | :--- | :---: | :--- | :--- |
| Native Windows Build | `python c/tools/build_native.py` | `0` | Built `c/qwnrun.exe` (`748,544` B, `94df53ce...`) | [`reg_build_qwnrun.log`](artifacts/closure-2026-11-28/logs/reg_build_qwnrun.log) |
| Live Integration Closure | `python -u .../run_integration_closure_2026_11_28.py` | `0` | **10/10 PASS**: Web/CORS/headers, `4B_hyper_vsq2` blocked, 4 verified models SSE+non-stream, `low`/0/`fast`/`reasoning_effort=low` -> `HTTP 400`, `none`/`medium`/`high` coherent, concurrency/cancel/CUDA OOM/crash/2-slot CPU | [`reg_integration_closure.log`](artifacts/closure-2026-11-28/logs/reg_integration_closure.log) |
| Thinking Coherence Probe | Qwen3.5-4B CUDA across 4 prompts + `low` `400` | `0` | **4/4 `low` `400`**; `none`/`medium`/`high` coherent on arithmetic (`323`), Python, science, Arabic | [`thinking_comparison.json`](artifacts/closure-2026-11-28/logs/thinking_comparison.json) |
| Native C Suite (Win32) | `python c/tools/build_and_run_c_tests.py` | `0` | **23/23 passed** (`test_thinking` `170/170`, `test_autopilot` `165/165`, `test_runtime_config`, `test_speculative` `433/433`; `test_i4_acc512` skipped without AVX-512 build flag) | [`reg_c_tests.log`](artifacts/closure-2026-11-28/logs/reg_c_tests.log) |
| CUDA `.cu` & Decoder Parity | `nvcc` 3 `.cu` + `test_qwn_hypervsq2_cuda_decoder` | `0` | **3/3 `.cu` PASS**; **8/8 Scalar & VNNI vs CUDA parity PASS** (`0` mismatches, `cpu_fallbacks=0`) | [`reg_cuda_and_parity.log`](artifacts/closure-2026-11-28/logs/reg_cuda_and_parity.log) |
| Python Full Suite (Win32) | `python -m pytest c/tests/ -v -rs` | `0` | **333 passed, 17 skipped** (`3` no `make` on Win32, `14` absent external GGUFs) | [`reg_pytest.log`](artifacts/closure-2026-11-28/logs/reg_pytest.log) |
| Web Build & Vitest | `cd web && npm run build && npm test` | `0` | `tsc -b && vite build` clean (`286.44 kB` JS); **12 files / 63 Vitest passed** | [`reg_web_build.log`](artifacts/closure-2026-11-28/logs/reg_web_build.log), [`reg_web_test.log`](artifacts/closure-2026-11-28/logs/reg_web_test.log) |
| Desktop Rust Test & Clean Release | `cargo test` + `cargo build --release --target-dir <clean>` | `0` | **20/20 passed**; release binary compiles cleanly (`desktop/src-tauri/target/release` has stale `D:\` cache); NSIS/MSI/Tauri CLI absent | [`reg_desktop_cargo.log`](artifacts/closure-2026-11-28/logs/reg_desktop_cargo.log), [`reg_desktop_cargo_release.log`](artifacts/closure-2026-11-28/logs/reg_desktop_cargo_release.log) |
| Linux WSL (`Ubuntu-24.04`) | `make CC=gcc glm qwnrun test-c` + CLI + Python stdlib | `0` | **21/21 `make test-c`** (incl. `test_i4_acc512` & `test_uring: ok`), `EXT_UNPINNED_RC=1`, `LOW_RC=2`, `BLK_RC=1`, `--register-model` + pinned inference OK, **87 stdlib `unittest` OK** | [`reg_linux_wsl.log`](artifacts/closure-2026-11-28/logs/reg_linux_wsl.log) |
| Hygiene & Signing Probe | 5 hygiene scripts + Windows Kits `signtool.exe` | `0` | **5/5 hygiene scripts PASS** (51 MD links, brand SHA, 9 skills, release contract, 942-file secrets); `signtool`: `qwnrun.exe` & `qwn_cuda.dll` unsigned (`rc=1`), `libomp140` valid (`rc=0`) | [`reg_hygiene.log`](artifacts/closure-2026-11-28/logs/reg_hygiene.log), [`reg_signing_probe.log`](artifacts/closure-2026-11-28/logs/reg_signing_probe.log) |

---

## 2026-11-26 Closure Gate (Historical Preserved)

> Preserved verbatim below from [`artifacts/closure-2026-11-26/`](artifacts/closure-2026-11-26/).

- **Date:** 2026-11-26 (Resumed Final Closure & Release Gate; preserves [2026-11-24 Baseline Certification](#2026-11-24-baseline-certification-historical))
- **Workspace:** `G:\1\EcoUni\qwanto` (`HEAD c83a880aaa09cd29edd0c8263af90de7e217ce79`)
- **Closure Artifacts & Clean Logs:** [`artifacts/closure-2026-11-26/`](artifacts/closure-2026-11-26/), [`final_regression.json`](artifacts/closure-2026-11-26/logs/final_regression.json), [`benchmark_10x_closure.json`](artifacts/closure-2026-11-26/logs/benchmark_10x_closure.json)
- **Final Release Decision:** **`NO RELEASE`**

---

## Executive Summary & Final Release Decision (2026-11-26 Closure Gate)

**Decision: `NO RELEASE`** for tagged public GA release.

All single-host Windows runtime/correctness engineering blockers from 2026-11-24 and the resumed `python_pytest` failure have been **resolved and verified with exit code `0` across all 9 clean-state regression suites** (`all_zero_exit: true` in [`final_regression.json`](artifacts/closure-2026-11-26/logs/final_regression.json)):

1. **Interrupted Certification Recovery & Pytest Fix (`test_engine_pool.py`):** Verified intact recovery of `G:\1\EcoUni\qwanto` after the earlier drive drop; preserved the failed snapshot in [`reg_pytest_2026-11-26_failure.log`](artifacts/closure-2026-11-26/logs/reg_pytest_2026-11-26_failure.log). Root cause: `EnginePool.generate()` (`c/openai_server.py`) unconditionally passed `thinking_level=thinking_level` to workers, whereas `FakeEngine.generate()` in `c/tests/test_engine_pool.py` lacked `thinking_level=None`, raising `TypeError` on threads and breaking parallel/cancel pool tests. Fixed both (`EnginePool.generate` forwards `thinking_level` only when non-`None`, `FakeEngine.generate` updated + `test_pool_forwards_thinking_level_per_request` added, `Engine._drain_stderr` guards missing `FakeProcess.stderr`), raising full Python `pytest` to **331 passed, 17 skipped, 0 warnings** (`rc=0`).
2. **CPU VNNI Numerical Correctness Closed (`8/8` Parity PASS):** Implemented 2-stage residual `int8` activation quantization with underflow guard in [`c/qwanto_kernels.c`](c/qwanto_kernels.c). `test_q8_0_gemv.exe` passed (`worst normalised error 9.26e-06`, VNNI `0.000002`); Scalar and VNNI vs CUDA decoder parity passed **8/8** across `smollm2_135m_q8_0`, `qwen25_0_5b_q8_0`, `granite_1b_a400m_q8_0`, and `q35_4b_hf_q8_0` (`EXIT_CODE=0`, `0` mismatches, `top3_agreement=true`, VNNI `max_abs = 0.00174–0.00697`, `cpu_fallbacks=0`).
3. **Chat Formatting & Per-Request `thinking_level` Closed (with Documented `low` Mode Defect):** Added unified template detection/rendering (`qwen35`, `chatml`, `granite`), unified `StreamParser`/`parse_chat_output()` control-token filtering, native multi-EOG `stop_ids[16]`, default non-thinking mapped to `none`, and per-request `SUBMIT ... thinking=<level>` propagation without `os.environ` mutation (`HTTP 400` on invalid values). Zero leaked template tokens (`<|im_end|>`, `<think>`, `</think>`, `<|assistant|>`, `</sop>`, `<|student|>`) verified across all 4 active verified models and all 4 modes (`none`, `low`, `medium`, `high`).
4. **Model Integrity Lockdown & MoE Auto Policy:** Kept [`docs/model-manifest.json`](docs/model-manifest.json) expected hash for `4B_hyper_vsq2.qwn` (`43c128cd...`) intact and marked `status: "BLOCKED"` (`776fa131...` fails closed on CLI `rc=1`, `/v1/qwanto/models/verify` -> `invalid_qwn`, `/v1/qwanto/load` -> `400`). CLI bypass flags (`--no-verify`, etc.) and `QWANTO_VERIFY_SHA256=0` override attempts fail closed. Granite MoE `auto` selects CPU (`66.54 tok/s`, `dispatch_reason=auto_policy_non_resident_moe_prefers_cpu`) while explicit `--backend cuda` remains fail-closed (`0` CPU fallbacks).

**Why Decision Remains `NO RELEASE`:**
- **Cross-Platform & Packaging Untested:** Linux/macOS native/CUDA builds (`make` tests skipped: 3), Windows MSI/NSIS `tauri build` packaging, interactive WebView2 desktop GUI smoke tests, and Authenticode code signing remain unexecuted.
- **Live `thinking_level="low"` Output Degeneration:** `QWN_THINK_LOW` (`c/qwanto_thinking.c`) hard-caps layers at `n_layers_max = 4` of 32; in live Qwen3.5-4B SSE verification ([`integration_closure.json`](artifacts/closure-2026-11-26/logs/integration_closure.json)), `low` emitted incoherent repetition (`" 一门一门精..."`, `"instein..."`), while `none`, `medium`, and `high` were coherent.
- **No Certified HyperVSQ-2 Production Model:** `4B_hyper_vsq2.qwn` remains `BLOCKED` and excluded (HyperVSQ-2 verification covers C/CUDA ABI unit kernels only).
- **Remaining Operational Scope:** Unmanifested local `.qwn` files passed directly to standalone `qwnrun.exe` without `QWANTO_VERIFY_SHA256=1` or hash pin keep `model_sha256=Deferred`; Granite explicit CUDA (`15.03 tok/s`) remains ~4.46x slower than AVX2 CPU (`67.08 tok/s`).

---

## 2026-11-26 Final Regression, Security, Integration & Benchmark Results

### Clean-State Regression Suite (`final_regression.json`, `all_zero_exit: true`)

| Suite | Command / Scope | Exit Code | Result Summary | Log File |
| :--- | :--- | :---: | :--- | :--- |
| Clean Native Build | `python c/tools/build_native.py` | `0` | Built `c/qwnrun.exe` (`722,432` B, SHA-256 `06c21f0c...`) | [`reg_build_qwnrun.log`](artifacts/closure-2026-11-26/logs/reg_build_qwnrun.log) |
| Live Full-Stack Integration | `python -u .../run_integration_closure.py` | `0` | **10/10 scenarios PASS** (`4B_hyper_vsq2` blocked, 4 verified models clean SSE+non-stream, `none`/`low`/`medium`/`high` + 400 invalid, CUDA concurrency/cancel/OOM/crash recovery, 2-slot CPU isolation) | [`integration_closure.json`](artifacts/closure-2026-11-26/logs/integration_closure.json) |
| Native C Suite | `python c/tools/build_and_run_c_tests.py` | `0` | **21/21 passed** (`test_i4_acc512` runtime skipped: no AVX-512 flag; `test_q8_0_gemv` max err `9.26e-06` / VNNI `2e-06`; 140 HyperVSQ-2 diff; 433 Saguaro asserts) | [`reg_c_tests.log`](artifacts/closure-2026-11-26/logs/reg_c_tests.log) |
| CUDA `.cu` & Decoder Parity | `nvcc` (3 `.cu`) + `test_qwn_hypervsq2_cuda_decoder` | `0` | **3/3 `.cu` PASS**; **8/8 Scalar & VNNI vs CUDA parity PASS** (`0` mismatches, `top3_agreement=true`, `cpu_fallbacks=0`) | [`reg_cuda_and_parity.log`](artifacts/closure-2026-11-26/logs/reg_cuda_and_parity.log) |
| Python Full Suite | `python -m pytest c/tests/ -v -rs` | `0` | **331 passed, 17 skipped**, 0 warnings (`3` no `make`, `14` absent external GGUFs) | [`reg_pytest.log`](artifacts/closure-2026-11-26/logs/reg_pytest.log) |
| Web Build | `cd web && npm run build` | `0` | `tsc -b && vite build` clean (`dist/assets/index-owaTG-eb.js` `286.44 kB`) | [`reg_web_build.log`](artifacts/closure-2026-11-26/logs/reg_web_build.log) |
| Web Unit Tests | `cd web && npm test` | `0` | **12 files / 63 Vitest passed** | [`reg_web_test.log`](artifacts/closure-2026-11-26/logs/reg_web_test.log) |
| Desktop Tauri Rust | `cargo test --manifest-path desktop/src-tauri/Cargo.toml` | `0` | Compiled clean; **20/20 passed** | [`reg_desktop_cargo.log`](artifacts/closure-2026-11-26/logs/reg_desktop_cargo.log) |
| Hygiene & Secrets | `check_doc_links`, `brand`, `skills`, `release_workflow`, `audit_secrets` | `0` | **5/5 passed** (`51` MD files, brand SHA verified, `9` skill pkgs, `942` files secret scan clean) | [`reg_hygiene.log`](artifacts/closure-2026-11-26/logs/reg_hygiene.log) |

### Final Verified Binary & Model SHA-256 Fingerprints (`final_hashes.json`)

| Artifact | Size (Bytes) | SHA-256 | Gate Status |
| :--- | ---: | :--- | :--- |
| `c/qwnrun.exe` | 722,432 | `06c21f0c6082204fd7a6510cda7a7a8ef3bb7b6a10433aebe7635691af5dfb00` | Verified final rebuild (C/CUDA sources identical to benchmark `6a6a0f5d...` except PE timestamp) |
| `c/qwn_cuda.dll` | 1,763,328 | `bec81555c0bef0e04613f46851a826cc5f92eb4b8bc43def80b5903e99cf1fbd` | Verified byte-identical across baseline & benchmark |
| `c/coli_cuda.dll` | 651,264 | `33cd5225c00cfed847a7358b6319eca98b076c0240a28fe1cf6ad9302b42a51a` | Verified byte-identical |
| `c/libomp140.x86_64.dll` | 661,856 | `4a20c1e5c115c29771a12324513eb109badac72180f79481527ad996ffb33` | Verified byte-identical |
| `experiments/results/smollm2_135m_q8_0.qwn` | 145,432,992 | `e8ceaffe80ccbba309f8068f1d7e4d3f38f4090bbebfe0edf88b80fad75b65f6` | Verified |
| `experiments/results/qwen25_0_5b_q8_0.qwn` | 531,696,720 | `388cdb2480a68d21e7bd5e02009c9f30d60461f1e2342cb8a2635efff63b179c` | Verified |
| `experiments/results/granite_1b_a400m_q8_0.qwn` | 1,422,597,392 | `50e0e47fc30a141b64c8a458a9ef38548cce8828bffa3719c1f562f6ec6f3c1a` | Verified |
| `experiments/results/q35_4b_hf_q8_0.qwn` | 4,483,181,840 | `797630d8318708b194a675d04706f027e71c8820225f43c5efeebb290e37b45a` | Verified |
| `experiments/results/4B_hyper_vsq2.qwn` | 1,277,273,592 | `776fa131617a7b13b606377115a1d064cf6e1b50512a74d4eff5574b35819804` | **BLOCKED** (Manifest expects `43c128cd...`) |

### 2026-11-26 Closure 10x Benchmarks (`benchmark_10x_closure.json`, `thinking=none`, `warmup=2`, `runs=10`, `max_tokens=64`)

Environment (`env_manifest.json`): Windows 11 (`10.0.26300`), 32 logical CPUs (AMD Ryzen 9 9955HX), RTX 5070 Ti Laptop GPU (`12,227 MiB`, CC `12.0`, Driver `616.87`, NVCC `13.3`), Clang `21.1.6`, Python `3.14.6`, Node `v24.18.0`, Rust `1.98.0`. Executed cleanly at `2026-11-26T22:16:56+0300` with identical C/CUDA sources and identical `qwn_cuda.dll` (`bec81555...`; note `qwnrun.exe` pre-rebuild binary `6a6a0f5d...`).

| Model | Mode / Actual Kernel | TTFT Med / P95 (ms) | Prefill Med (tok/s) | Decode Med / P95 (tok/s) | Peak RAM (MiB) | Res / Delta VRAM (MiB) | GPU Telemetry (Ker / Xfer / Sync ms) | CPU Fallbacks |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :---: |
| `smollm2_135m_q8_0` | CUDA (`q8-0-34-warp-f32`) | 7.56 / 8.10 | 5,822.45 | **258.55 / 265.25** | 350.66 | 181.90 / 330.0 | Resident (`0 / 0 / 0`, `164,580` matmuls) | 0 |
| `smollm2_135m_q8_0` | CPU (`avx2`) | 53.83 / 56.58 | 817.51 | 125.30 / 128.53 | 223.38 | 0 / 0 | — | 0 |
| `smollm2_135m_q8_0` | CPU (`vnni`, 2-stage) | 76.11 / 80.39 | 578.16 | 117.24 / 118.42 | 223.34 | 0 / 0 | — | 0 |
| `qwen25_0_5b_q8_0` | CUDA (`q8-0-34-warp-f32`) | 16.33 / 16.54 | 2,694.31 | **241.19 / 244.30** | 765.80 | 525.29 / 790.0 | Resident (`0 / 0 / 0`, `131,820` matmuls) | 0 |
| `qwen25_0_5b_q8_0` | CPU (`avx2`) | 112.95 / 113.79 | 389.73 | 36.92 / 37.04 | 640.62 | 0 / 0 | — | 0 |
| `qwen25_0_5b_q8_0` | CPU (`vnni`, 2-stage) | 143.19 / 151.64 | 307.40 | 36.16 / 36.38 | 640.69 | 0 / 0 | — | 0 |
| `granite_1b_a400m_q8_0` | `auto` -> CPU (`avx2`) | 168.17 / 172.37 | 255.71 | **66.54 / 67.10** | 1,482.56 | 0 / 0 | Policy: `auto_policy_non_resident_moe_prefers_cpu` | 0 |
| `granite_1b_a400m_q8_0` | CPU (`avx2`) | 169.43 / 172.75 | 253.80 | **67.08 / 67.35** | 1,482.63 | 0 / 0 | — | 0 |
| `granite_1b_a400m_q8_0` | CUDA (`q8-0-34-warp-f32`) | 404.93 / 409.21 | 106.19 | **15.03 / 15.50** | 1,617.11 | 1,343.35 / 1,810.0 | `16,630.7 / 1,868.0 / 26,809.2` (`30,816` router GEMVs) | 0 |
| `q35_4b_hf_q8_0` | CUDA (`q8-0-34-warp-f32`) | 155.83 / 386.43 | 301.62 | **68.47 / 69.43** | 4,887.38 | 4,379.04 / 9,151.0 | Resident (`0 / 0 / 0`, `194,220` matmuls) | 0 |
| `q35_4b_hf_q8_0` | CPU (`avx2`) | 1,807.22 / 1,816.41 | 26.01 | 5.50 / 5.54 | 4,767.53 | 0 / 0 | — | 0 |

---

## 2026-11-24 Baseline Certification Historical

*(Preserved verbatim from the initial audit before 2026-11-26 defect closure)*

# Qwanto — Final Release Certification & Security Audit Report (2026-11-24)

- **Date:** 2026-11-24
- **Workspace:** `G:\1\EcoUni\qwanto` (HEAD `c83a880aaa09cd29edd0c8263af90de7e217ce79` + working-tree changes recorded in [artifacts/certification-2026-11-24/git_diff.patch](artifacts/certification-2026-11-24/git_diff.patch))
- **Certification Artifacts & Logs:** [`artifacts/certification-2026-11-24/`](artifacts/certification-2026-11-24/)
- **Final Release Decision:** **`NO RELEASE`**

---

## Executive Summary & Verdict Rationale

**Decision: `NO RELEASE`** for general availability / tagged public release of the current repository state.

While the native engine, hardened `.qwn` SHA-256 verification gates, OpenAI-compatible HTTP gateway, CUDA Q8\_0/HyperVSQ-2 kernels (vs Scalar FP32 reference), React/Vite Web UI, and Tauri Rust host build/unit tests all passed cleanly on Windows 11 + RTX 5070 Ti, four concrete release-blocking findings were established with executable evidence:

1. **Manifest Integrity & Output Failure on `4B_hyper_vsq2.qwn`:** `docs/model-manifest.json` pins SHA-256 `43c128cdbf164e5aee8a192075961a514f87eda1c7c97c5d897d02eda2d29e36`, whereas the on-disk `experiments/results/4B_hyper_vsq2.qwn` computes to `776fa131617a7b13b606377115a1d064cf6e1b50512a74d4eff5574b35819804`. Our fail-closed integrity gate correctly blocked Gateway verification/activation, and unpinned CLI runs produce degenerate repetitive tokens (`"ودودود..."`).
2. **CUDA vs Default CPU (`vnni`) Parity Failures on Q8\_0 Models (`EXIT_CODE=1`):** Although CUDA Q8\_0 matches Scalar FP32 CPU tightly (`max_abs <= 8.09e-5`, `0` mismatches, `EXIT_CODE=0` across all 4 tested models in [logs/cuda_parity_scalar.log](artifacts/certification-2026-11-24/logs/cuda_parity_scalar.log)), the default CPU `vnni` path introduces `0.326–1.732` logit drift (`113,188` mismatches on Qwen2.5-0.5B, `48,848` mismatches + **argmax token flip `28 vs 198`** on SmolLM2-135M, and `25,650` mismatches on Qwen3.5-4B in [logs/cuda_tests.log](artifacts/certification-2026-11-24/logs/cuda_tests.log)). Under the uniform unformatted benchmark prompt, SmolLM2 CUDA emitted immediate EOS (`completion_tokens=0`) while CPU VNNI generated 64 tokens.
3. **OpenAI Chat Template & `thinking_level` Defects:** Live `/v1/chat/completions` responses leak raw control/template markers (`<|endoftext|>`, `<|im_start|>`, `<|user|>`, `</sop>`, `<|student|>`, unmatched `</think>`) across Qwen3.5-4B, Qwen2.5-0.5B, and SmolLM2-135M, and per-request `thinking_level` (`low`/`high`) mutates `os.environ["QWN_THINKING_LEVEL"]` globally without propagating per request across persistent `qwnrun --serve` `SUBMIT` frames.
4. **Cross-Platform, Packaging & Signing Coverage:** Windows native DLLs (`qwn_cuda.dll`, `libomp140.x86_64.dll`) and installers are unsigned (no Authenticode certificate); Tauri desktop runtime interactive WebView2 E2E launch and Linux/macOS native/CUDA builds were not executed on this single-host Windows certification pass.

---

## 1. Baseline Freeze & Binary Integrity Manifest

Frozen baseline captured before certification changes in [`artifacts/certification-2026-11-24/freeze_manifest.json`](artifacts/certification-2026-11-24/freeze_manifest.json), [`git_status.txt`](artifacts/certification-2026-11-24/git_status.txt), [`git_diff_stat.txt`](artifacts/certification-2026-11-24/git_diff_stat.txt), and [`artifacts/certification-2026-11-24/bin/`](artifacts/certification-2026-11-24/bin/). No CUDA kernels, Decoder forward/math kernels, Tokenizer logic, or MoE kernels were altered. Only Section 2 security/integrity enforcement (`c/model_acquisition.py`, `c/openai_server.py`, `c/qwanto_decode.c`) was updated, producing a targeted rebuild of `c/qwnrun.exe` while CUDA DLLs remained byte-identical:

| Artifact | Freeze SHA-256 | Post-Audit SHA-256 | Size (Bytes) | Status |
| :--- | :--- | :--- | ---: | :--- |
| `c/qwn_cuda.dll` | `bec81555c0bef0e04613f46851a826cc5f92eb4b8bc43def80b5903e99cf1fbd` | `bec81555c0bef0e04613f46851a826cc5f92eb4b8bc43def80b5903e99cf1fbd` | 1,763,328 | Unchanged (byte-identical) |
| `c/coli_cuda.dll` | `33cd5225c00cfed847a7358b6319eca98b076c0240a28fe1cf6ad9302b42a51a` | `33cd5225c00cfed847a7358b6319eca98b076c0240a28fe1cf6ad9302b42a51a` | 651,264 | Unchanged (byte-identical) |
| `c/libomp140.x86_64.dll` | `4a20c1e5c115c29771a12324513eb109badac72180f79481527ad79d996ffb33` | `4a20c1e5c115c29771a12324513eb109badac72180f79481527ad79d996ffb33` | 661,856 | Unchanged |
| `c/qwnrun.exe` | `901afa350751c75489659f9774db41dbdf406ed89bb17912e24dc850e45ba253` | `e3ce8efb29ad0468a6c43eeae1130d3e1d7874a81a6bf77711c4c97ef1723767` | 711,680 | Rebuilt solely for Section 2 SHA-256/manifest gate |

Full final binary and model fingerprint archive: [`artifacts/certification-2026-11-24/final_hashes.json`](artifacts/certification-2026-11-24/final_hashes.json).

---

## 2. Security & Integrity Audit Results

1. **SHA-256 Verification & Anti-Bypass Enforcement:**
   - Python Gateway (`verify_qwn_integrity()` in [`c/model_acquisition.py`](c/model_acquisition.py)) hashes `.qwn` containers via OpenSSL `hashlib.file_digest` (~1.9–2.0 GiB/s measured: `138.7 MiB` in `68.7 ms`, `507.1 MiB` in `256.5 ms`, `4275.5 MiB` in `2216.9 ms`), pins first-verified hashes in `verified-models.json`, and enforces matches against sidecar `.manifest.json` and `docs/model-manifest.json` during `/v1/qwanto/models/verify`, `/v1/qwanto/load`, `reload_backend()`, and `serve()` startup, forwarding `QWANTO_VERIFY_SHA256=1` and `QWANTO_EXPECTED_SHA256` to `qwnrun.exe`.
   - Native runtime (`qwn_decoder_open_with_config` in [`c/qwanto_decode.c`](c/qwanto_decode.c)) parses optional `<model>.manifest.json`, verifies full `qwn_sha256_file_hex()` whenever `QWANTO_VERIFY_SHA256=1`, `QWANTO_EXPECTED_SHA256`, or a sidecar manifest is present, fails closed on corrupt manifests, and rejects `QWANTO_VERIFY_SHA256=0` override attempts when a hash pin exists.
2. **Path Traversal, Auth, Headers & DLL Sideloading:**
   - Enforced `_is_safe_path()` containment (`HTTP 403`) on `POST /v1/qwanto/load` and resolved latent `threads=None` `TypeError` HTTP 500 bug in [`c/openai_server.py`](c/openai_server.py).
   - Enforced `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and `Referrer-Policy: strict-origin-when-cross-origin` across JSON, SSE streaming responses, and static UI serving (`serve_static`, gap fixed during integration pass).
   - Verified Windows `LoadLibraryExA(..., LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32)` ignores poisoned `qwn_cuda.dll` in CWD.
3. **Adversarial Verification (`c/tests/test_security_integrity.py`):**
   - Verified 1-byte payload tampering rejection across `verify_qwn_integrity`, `/v1/qwanto/models/verify`, `/v1/qwanto/load` (`HTTP 400`), and direct `qwnrun.exe`; verified `QWANTO_VERIFY_SHA256=0` bypass blocking; verified path traversal `HTTP 403`; verified SSE and `GET /` defense headers; verified CWD `qwn_cuda.dll` decoy immunity.

---

## 3. Full-Stack Integration Matrix (`Web UI → Gateway → EnginePool → qwnrun → CUDA`)

Executed via [`run_integration_cert.py`](artifacts/certification-2026-11-24/run_integration_cert.py) against live `c/openai_server.py` + built `web/dist/` + real `qwnrun.exe` workers. Log: [`integration_cert.log`](artifacts/certification-2026-11-24/logs/integration_cert.log), [`integration_cert.json`](artifacts/certification-2026-11-24/logs/integration_cert.json), [`integration_server_stderr.log`](artifacts/certification-2026-11-24/logs/integration_server_stderr.log) (`exit 0`, **10/10** scenarios passed functional execution with documented limitations):

| Scenario | Verified Scope & Observed Outcome | Status / Notes |
| :--- | :--- | :--- |
| Web UI, CORS & Defense Headers | `GET /` (`200`), JS bundle `/assets/index-owaTG-eb.js` (`200`), `OPTIONS` CORS `http://localhost:5173` (`204`), `/health` (`running`), `/v1/models`, security headers verified | **PASS** |
| CUDA Chat, SSE & Telemetry | Loaded `q35_4b_hf_q8_0.qwn` (`backend_actual=cuda`, `gpu_matmul_count=10428`, `cpu_fallback_count=0`), verified SHA-256 + `cuda_dll_sha256`, SSE `[DONE]` + usage + SSE defense headers | **PASS** (reply contained `</think>` repetition / template tokens) |
| Thinking & Streaming Probe | Tested `thinking_level="low"` vs `"high"` over persistent gateway on `q35_4b_hf_q8_0.qwn` | **PASS (with gap)**: both HTTP `200`, `per_request_override_effective=false` |
| Cross-User State Isolation (CUDA) | User A shared secret `ALPHA_SECRET_9482`; User B immediately queried it on same single-slot CUDA worker -> `"UNKNOWN"`, zero leakage | **PASS** |
| Multi-User CUDA Concurrency | 4 concurrent SSE threads (`ALPHA`, `BRAVO`, `CHARLIE`, `DELTA`) all returned HTTP `200` + `[DONE]`, FIFO wait `0, 379, 762, 1114 ms` | **PASS** |
| Request Cancel & Disconnect | Client closed TCP socket mid-stream after 2 SSE chunks; worker PID `36192` replaced by `25616`; follow-up request returned HTTP `200` | **PASS** |
| Live Model Switching (CPU/CUDA) | Switched `qwen25` (CPU) -> `granite` MoE (CUDA) -> `smollm2` (CUDA), all load `200` / `backend_actual` matched / chat `200` | **PASS** (`smollm2`/`qwen25` showed template artifacts) |
| CUDA OOM & Recovery | Loaded `q35_4b` with `gpu_memory_budget_mb=32`; lazy GPU projection upload failed closed (`HTTP 500 engine_error`, `0` CPU fallbacks); `/health` stayed `200`; recovered on `qwen25` (`200`) | **PASS** |
| Worker Crash & Auto-Respawn | Force-killed child `qwnrun.exe` PID `27524`; first request failed cleanly (`500`, triggering respawn to PID `13616`); second request succeeded (`200`) | **PASS** (first post-kill call fails before respawn) |
| CPU Multi-Slot & CUDA Slot Guard | Direct `EnginePool` refused CUDA `slots=2` with `RuntimeError`; CPU `slots=2` spawned 2 isolated PIDs (`21908`, `12080`) concurrently | **PASS** |

---

## 4. Reproducible Performance (10x Benchmark Across All 5 Models)

### Environment & Toolchain Manifest

Recorded in [`env_manifest.json`](artifacts/certification-2026-11-24/env_manifest.json):
- **OS:** Microsoft Windows 11 Pro (`10.0.26300`, 64-bit)
- **CPU:** AMD Ryzen 9 9955HX 16-Core Processor (`16` cores / `32` logical threads), `33,438,425,088` bytes (~31.1 GiB) host RAM
- **GPU & Driver:** NVIDIA GeForce RTX 5070 Ti Laptop GPU (`12,227 MiB` VRAM, Compute Capability `12.0`), NVIDIA Driver `616.87`, NVCC `release 13.3, V13.3.73`
- **Compilers & Runtimes:** `clang 21.1.6`, `rustc 1.98.0` / `cargo 1.98.0`, `Python 3.14.6` (`pytest 9.1.1`), `Node v24.18.0` / `npm 12.0.2`

### Standardized Protocol (`run_cert_benchmarks.py`)

- **Harness:** Persistent `openai_server.Engine` (`qwnrun.exe --serve`), `ctx_size=2048`, `max_tokens=64`, `temperature=0.0`, `top_p=1.0`, `QWN_THINKING_LEVEL=none`, **2 warmups + 10 timed iterations** per `(model, backend)` pair. P95 uses nearest-rank (`ceil(0.95 * 10) - 1`).
- **Logs:** [`benchmark_10x_results.json`](artifacts/certification-2026-11-24/logs/benchmark_10x_results.json), [`benchmark_10x.log`](artifacts/certification-2026-11-24/logs/benchmark_10x.log) (`exit 0`).

| Model & Layout (Size) | Verified | Backend (Kernel) | TTFT Med / P95 (ms) | Prefill Med (tok/s) | Decode Med / P95 (tok/s) | Peak RAM (MiB) | CUDA Res / Delta VRAM (MiB) | GPU Matmuls (Total 12 runs) | CPU Fallbacks | CUDA vs CPU Decode |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `smollm2_135m_q8_0` (138.7 MiB) | Yes | CUDA (`q8-0-34-warp-f32`) | 7.08 / 7.55 | 4,942.32 | **0.00 / 0.00** *(EOS at tok 0)* | 350.71 | 181.90 / 330.0 | 2,532 | 0 | N/A *(7.56x prefill)* |
| `smollm2_135m_q8_0` (138.7 MiB) | Yes | CPU (`vnni`) | 53.58 / 69.80 | 653.53 | 138.35 / 152.69 | 230.27 | 0.00 / 0.0 | 0 | 0 | baseline |
| `qwen25_0_5b_q8_0` (507.1 MiB) | Yes | CUDA (`q8-0-34-warp-f32`) | 13.87 / 14.36 | 2,596.14 | **182.54 / 184.80** | 765.71 | 525.29 / 790.0 | 131,628 | 0 | **6.20x** |
| `qwen25_0_5b_q8_0` (507.1 MiB) | Yes | CPU (`vnni`) | 194.55 / 216.29 | 179.90 | 29.43 / 30.89 | 661.61 | 0.00 / 0.0 | 0 | 0 | baseline |
| `granite_1b_a400m_q8_0` (1,356.7 MiB) | Yes | CUDA (`q8-0-34-warp-f32`) | 381.16 / 405.09 | 91.83 | **15.29 / 15.77** | 1,634.11 | 1,346.53 / 1,822.0 | 572,373 | 0 | **0.26x** *(CPU faster)* |
| `granite_1b_a400m_q8_0` (1,356.7 MiB) | Yes | CPU (`vnni`) | 194.00 / 205.56 | 180.44 | 59.76 / 60.59 | 1,492.98 | 0.00 / 0.0 | 0 | 0 | baseline |
| `4B_hyper_vsq2` (1,218.1 MiB) | **No** *(manifest mismatch)* | CUDA (`hypervsq2-74-resident`) | 100.92 / 101.58 | 346.82 | **80.67 / 80.92** *(degenerate)* | 1,837.89 | 1,316.71 / 1,694.0 | 201,216 | 0 | **7.48x** *(unverified)* |
| `4B_hyper_vsq2` (1,218.1 MiB) | **No** *(manifest mismatch)* | CPU (`vnni-delayed-reduction`) | 2,484.59 / 2,528.17 | 14.09 | 10.78 / 10.82 *(degenerate)* | 1,749.95 | 0.00 / 0.0 | 0 | 0 | baseline |
| `q35_4b_hf_q8_0` (4,275.5 MiB) | Yes | CUDA (`q8-0-34-warp-f32`) | 117.96 / 121.01 | 296.71 | **54.70 / 55.95** | 4,887.11 | 4,379.04 / 4,670.0 | 190,380 | 0 | **13.20x** |
| `q35_4b_hf_q8_0` (4,275.5 MiB) | Yes | CPU (`vnni`) | 1,603.58 / 1,682.79 | 21.83 | 4.14 / 4.20 | 4,799.27 | 0.00 / 0.0 | 0 | 0 | baseline |

*Notes:* `nvidia-smi --query-compute-apps` returned empty PID entries on Windows WDDM, so GPU VRAM is reported via BOTH device-level delta (`nvidia-smi --query-gpu=memory.used` delta vs idle) and native runtime accounting (`gpu_resident_bytes`, plus `45–72 MiB` KV cache). Notice `smollm2` CUDA matched FP32 Scalar CPU on step-0 EOS while VNNI CPU diverged (`138.35 tok/s`).

---

## 5. Final Regression Suite Results (Clean State Logs & Exit Codes)

| Suite | Command / Scope | Exit Code | Result Summary | Log File |
| :--- | :--- | :---: | :--- | :--- |
| Native C Suite | `python c/tools/build_and_run_c_tests.py` | `0` | **21/21 binaries passed** (`test_i4_acc512` skipped runtime: AVX-512 build flag unset; 140/140 HyperVSQ-2 diff; 433/433 Saguaro speculative asserts) | [`c_tests.log`](artifacts/certification-2026-11-24/logs/c_tests.log) |
| CUDA `.cu` Unit Tests | `nvcc` + `test_qwn_hypervsq2_cuda_abi`, `test_cuda_q8_kv`, `test_cuda_q8_0` | `0` | **3/3 passed** (`max_abs_error=1.19e-7` Q8 KV; ABI v1 & Q8\_0/Q4\_0 verified) | [`cuda_tests.log`](artifacts/certification-2026-11-24/logs/cuda_tests.log) |
| CUDA Parity (Scalar CPU Ref) | `test_qwn_hypervsq2_cuda_decoder` with `scalar` on all 4 tested `.qwn` | `0` | **4/4 passed** (`max_abs`: `0.0259` `4B_hyper_vsq2`, `1.98e-5` `qwen25`, `8.02e-5` `smollm2`, `8.09e-5` `q35_4b`; 0 mismatches) | [`cuda_parity_scalar.log`](artifacts/certification-2026-11-24/logs/cuda_parity_scalar.log) |
| CUDA Parity (Default `vnni`) | `test_qwn_hypervsq2_cuda_decoder` with `vnni` on 4 `.qwn` | **`1`** | **1/4 passed (`4B_hyper_vsq2` only); 3/4 FAILED** (`qwen25` `max_abs=1.732`, `smollm2` `max_abs=0.656` argmax flip, `q35_4b` `max_abs=0.326`) | [`cuda_tests.log`](artifacts/certification-2026-11-24/logs/cuda_tests.log) |
| Python Full Suite | `python -m pytest c/tests/ -v` & `-rs -q` | `0` | **325 passed, 17 skipped**, 4 known `FakeProcess` warnings (`3` `make` missing on Win32, `2` missing Qwen3.8 GGUF, `12` missing external GGUFs) | [`pytest.log`](artifacts/certification-2026-11-24/logs/pytest.log), [`pytest_skips.log`](artifacts/certification-2026-11-24/logs/pytest_skips.log) |
| Web UI Build & Unit Tests | `cd web && npm run build && npm test` | `0` | `tsc -b && vite build` clean (`dist/assets/index-owaTG-eb.js` 286.44 kB); **12 files / 63 Vitest passed** | [`web_build.log`](artifacts/certification-2026-11-24/logs/web_build.log), [`web_test.log`](artifacts/certification-2026-11-24/logs/web_test.log) |
| Desktop Tauri (Rust) | `cargo test --manifest-path desktop/src-tauri/Cargo.toml` | `0` | Compiled `qwanto-desktop` cleanly; **20/20 unit tests passed** | [`desktop_cargo.log`](artifacts/certification-2026-11-24/logs/desktop_cargo.log) |
| Hygiene, Links, Release & Secrets | `check_doc_links`, `check_brand_assets`, `check_skill_packages`, `check_release_workflow`, `audit_secrets` | `0` | **5/5 passed** (`51` MD files checked, brand asset SHA verified, `9` skill packages, release unsigned policy, `941` files secret scan clean) | [`hygiene.log`](artifacts/certification-2026-11-24/logs/hygiene.log) |

---

## 6. Architecture Support Matrix (Current Certification Status)

| Architecture / Family | Rep. Artifact / Fixture | CPU Inference | CUDA Inference | Parity & Quality Status |
| :--- | :--- | :--- | :--- | :--- |
| Hybrid GDN + GQA (Qwen3.5 Q8\_0) | `experiments/results/q35_4b_hf_q8_0.qwn` | **Supported** (`4.14 tok/s`) | **Supported** (`54.70 tok/s`, 0 fallbacks) | Scalar CUDA parity `max_abs=8.09e-5` (PASS); VNNI parity `0.326` top-3 diff (FAIL); coherent text; `/v1/chat` leaks `<\|im_start\|>`/`</think>` |
| Dense Qwen2 (Q8\_0) | `experiments/results/qwen25_0_5b_q8_0.qwn` | **Supported** (`29.43 tok/s`) | **Supported** (`182.54 tok/s`, 0 fallbacks) | Scalar CUDA parity `1.98e-5` (PASS); VNNI parity `1.732` (FAIL); coherent text; `/v1/chat` shows minor template token leakage |
| Routed MoE 32-Expert (Granite Q8\_0+F32 Router) | `experiments/results/granite_1b_a400m_q8_0.qwn` | **Supported** (`59.76 tok/s`) | **Degraded Perf** (`15.29 tok/s`, 0 fallbacks) | Coherent identical output CPU & CUDA; CUDA ~3.9x slower than CPU due to unbatched tiny expert dispatches |
| Dense Llama (SmolLM2 Q8\_0) | `experiments/results/smollm2_135m_q8_0.qwn` | **Supported** (`138.35 tok/s`) | **Parity Sensitivity** (`4,942 tok/s` prefill) | Scalar CUDA parity `8.02e-5` (PASS); VNNI parity `0.656` + **argmax flip** (FAIL); raw completion hit EOS at tok 0 on CUDA/Scalar |
| Hybrid HyperVSQ-2 (`4B_hyper_vsq2`) | `experiments/results/4B_hyper_vsq2.qwn` | Unverified Artifact | Unverified Artifact (`80.67 tok/s`) | Blocked by SHA-256 `repo_manifest` mismatch (`43c128cd...` != `776fa131...`); produces degenerative `"ودود..."` tokens |
| Mistral / MQA (`tiny_mistral_f32`, `tiny_mqa_f32`) | Synthetic F32 fixtures | Fixture-only (`VERIFIED_COMPONENT`) | Not certified | No real full-scale Q8\_0 checkpoint tested in this audit |
| Mamba / SSM / RWKV / Multimodal / Embedding | `ArchRegistry` stubs | **Unsupported (Fail-closed)** | **Unsupported (Fail-closed)** | Blocked by architecture gate |

---

## 7. What Failed, What Was Not Tested, & Remaining Risks

- **Failed / Broken:**
  1. `test_qwn_hypervsq2_cuda_decoder` against default CPU `vnni` on all three Q8\_0 models (`EXIT_CODE=1`, `max_abs=0.326–1.732`, argmax divergence on SmolLM2).
  2. `4B_hyper_vsq2.qwn` fail-closed SHA-256 rejection against `docs/model-manifest.json` + degenerate token generation.
  3. `/v1/chat/completions` chat-template stop-token enforcement (`<|endoftext|>`, `<|im_start|>`, `<|user|>`, `</sop>`, `<|student|>`) and per-request `thinking_level` persistence over `qwnrun --serve`.
- **Not Tested in This Certification Pass:**
  1. Linux and macOS native/CUDA builds (`Makefile` POSIX/Metal targets, `test_uring`, GNU `make` tests skipped on Win32).
  2. Packaged NSIS/MSI desktop installer creation (`tauri build`), code signing, and interactive clean-machine GUI launch of the Tauri WebView2 shell.
  3. External GGUF-dependent tests (`DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M`, `DeepSeek-V4-Pro-Qwen3.5-4B-MTP-BF16`, `Qwen3.8-27B-UD-IQ2_M`).
  4. Multi-GPU / multi-node inference or CUDA multi-slot concurrent KV execution (explicitly unsupported).
- **Remaining Security & Operational Risks:**
  1. **Unsigned Windows Binaries/Installers:** Release artifacts remain unsigned; distribution triggers Windows SmartScreen warnings and relies solely on side-by-side directory isolation (`LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR`) and runtime SHA-256 checks.
  2. **Standalone Unpinned CLI Invocation:** Direct CLI `qwnrun.exe <unmanifested.qwn>` without `QWANTO_VERIFY_SHA256=1`, `QWANTO_EXPECTED_SHA256`, or `.manifest.json` still runs with `model_sha256=Deferred` for local iteration; Gateway API paths always enforce verification.
  3. **Global Env Race on `thinking_level` & First-Call Worker Crash Error:** Concurrent requests altering `thinking_level` mutate process-wide `os.environ`, and an unexpected child `qwnrun.exe` crash fails one HTTP call (`500`) before `EnginePool` replaces the worker.

---

## 8. Installation & Runtime Requirements

- **Supported Certified Host Baseline (Current Verification):** Windows 11 x86\_64, 16+ GB host RAM (32 GB recommended for 4B + OS headroom), NVIDIA GPU with Compute Capability >= 8.9 (tested on RTX 5070 Ti 12 GB, driver 616.87, CUDA 13.3 runtime) or AVX2/F16C CPU; Python >= 3.12 (tested 3.14.6), Node >= 20 / npm (tested v24.18.0) for building `web/dist/`.
- **Build & Serve:**
  - Native engine: built in `c/` (`qwnrun.exe`, `qwn_cuda.dll`, `libomp140.x86_64.dll` colocated).
  - Dashboard: `cd web && npm install && npm run build`.
  - Run certified Gateway: `python c/openai_server.py --backend qwn --model <verified_model.qwn> --cors-origin <origin>` (set `QWANTO_API_KEY` outside loopback; do not expose `0.0.0.0` unauthenticated).

---

## 9. Release Gate Criteria Required Before Re-Certification (`RELEASE`)

1. Re-convert or remove stale `4B_hyper_vsq2.qwn` and reconcile `docs/model-manifest.json` so all shipping catalog entries pass strict SHA-256 verification and coherent text checks.
2. Address or clearly gate CPU `vnni` parity drift vs FP32/CUDA (`--kernel avx2` default vs calibrated VNNI gate so `test_qwn_hypervsq2_cuda_decoder` passes `EXIT_CODE=0` on shipped Q8\_0 models).
3. Fix `/v1/chat/completions` stop-token termination / template detection and forward per-request `thinking_level` cleanly in `SUBMIT` frames (removing global `os.environ` mutation).
4. Execute clean CI/packaging verification for Windows installer + Linux/macOS targets and interactive desktop Tauri GUI smoke tests.
