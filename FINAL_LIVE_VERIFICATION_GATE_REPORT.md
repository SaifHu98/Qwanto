# QWANTO — FINAL LIVE VERIFICATION & PERFORMANCE GATE REPORT

**Audit Date:** 2026-12-06 (Post-Fix Re-Verification Refresh)  
**Repository:** `https://github.com/SaifHu98/Qwanto`  
**Audit Policy:** 100% live measurements preserved under `artifacts/gate-2026-12-05/`.  
**Final Release Decision:** **`NOT READY`** *(Gate 1–6 engineering regressions resolved & re-verified; GA binary distribution remains blocked by unsigned binaries/installers, unverified macOS hardware execution, USB-only `G:\` `.qwn` cold-storage benchmark, `turboquant-q4` PPL collapse on compact `0.5B`, and permanently `BLOCKED` `4B_hyper_vsq2.qwn`).*

---

## Host & Verified Model Inventory

| Component | Measured / Verified Hardware Specification |
| :--- | :--- |
| **CPU** | AMD Ryzen 9 9955HX 16-Core Processor (`16` physical cores, `32` logical, AVX-512F + AVX-VNNI) |
| **CPU Caches** | L1 `1280 KiB`, L2 `16 MiB` (`16,384 KiB`), L3 `64 MiB` (`65,536 KiB`) — **Total L2+L3 = `80 MiB`** |
| **Host RAM** | `32 GiB` (`2 x 16 GiB` SK Hynix DDR5-5600; theoretical dual-channel ceiling = **`89.6 GB/s`**) |
| **GPU** | NVIDIA GeForce RTX 5070 Ti Laptop GPU (`12,227 MiB` VRAM total) |
| **Storage (`G:\` vs `C:\`)** | Workspace `G:\` is `ADATA HD680` (**`BusType=USB`**); internal NVMe SSD is `C:\` (`SAMSUNG MZVL81T0HFLB-00BTW`) |
| **Certified `.qwn` Models** | `experiments/results/smollm2_135m_q8_0.qwn` (`0.145 GB`), `experiments/results/qwen25_0_5b_q8_0.qwn` (`0.532 GB`), `experiments/results/granite_1b_a400m_q8_0.qwn` (`1.423 GB`), `experiments/results/q35_4b_hf_q8_0.qwn` (`4.483 GB`) |
| **Blocked Asset** | `experiments/results/4B_hyper_vsq2.qwn` (`1,277,273,592` bytes; manifest status `BLOCKED`) |

---

## Executive Gate Matrix

| Gate | Scope | Status | Primary Evidence | Key Verdict / Finding |
| :--- | :--- | :---: | :--- | :--- |
| **Gate 1** | Serve Mode Prefix Resume | **PASS** | `artifacts/gate-2026-12-05/gate1_prefix_resume.json` | Fixed via `prefix_complete_len` (`c/qwanto_decode.{h,c}`): `thinking=none` (`4/4` models `[True, True, True, True]`), `thinking=medium` (`[True, True]` on `0.5B` & `4B`), `--speculative` (`[True, True]` on `4B` DeltaNet, `reused=[0, 137]`), CUDA (`[True, True]`), and `0` cross-session leaks |
| **Gate 2** | Flash GQA Performance | **PASS** | `artifacts/gate-2026-12-05/gate2_flash_gqa_micro_fixed2.json` | Eliminated `4x` per-call heap `malloc`/`free` onto `QwnKVBlockPool` + dynamic `ch_blocks` splitting: `30/30` boundary checks `<= 5.364e-07`, `20/20` matrix rows `1.00x–24.73x` AVX-512 vs Reference (`0` regressions) |
| **Gate 3** | NVMe Prefetch | **CONDITIONAL** | `artifacts/gate-2026-12-05/gate3_nvme_residency.json` | `0` TSan/ASan/UBSan errors; `+18.9%` cold page-in speedup on USB `G:\`; added `--no-prefetch` (`prefetch_enabled=false`, `prefetch_calls=0`); physical NVMe `.qwn` residency remains untested on `C:\` |
| **Gate 4** | Hardware Probe | **PASS** | `c/qwnrun.exe --probe --json` | Enlarged probe buffers to `288 MiB Q4_0` / `272 MiB Q8_0` (`> 80 MiB` L2+L3): `q4_0_gb_s=59.35`, `q8_0_gb_s=61.84` (`<= 89.6 GB/s` DDR5-5600 ceiling; `est_7b=14.13`, `est_27b=4.09 tok/s`) |
| **Gate 5** | Multi-Session Stress Test | **PASS** | `artifacts/gate-2026-12-05/gate5_multisession_stress.json` | `0` errors, `0` cross-session leaks across `1..16` concurrency + CUDA multi-slot guard verified; CPU process-pool RSS duplicates weights (`2.64 GB` @ 4 slots) |
| **Gate 6a** | C / WSL / Pytest / Web / Security | **PASS** | `artifacts/gate-2026-12-05/` | Win C `23/23` (`test_i4_acc512` skipped on non-AVX512 Win build), WSL GCC `test-c` all pass (`test_uring` + `avx512-vnni`), Pytest `rc=0` (`338` `.` / `17` `s`), Web `65/65` + build `9.11s`, Doc links & Secrets clean |
| **Gate 6b** | Live Gateway (`OpenAI` + `Anthropic`), `Qwen4-35B` & Accuracy | **CONDITIONAL** | `artifacts/gate-2026-12-05/gate6_api_live.json`, `artifacts/gate-2026-12-05/qwen4_35b_gateway_live.json` | Programmatic `APIServer.active_backend` default fixed; OpenAI + Anthropic JSON/SSE OK; `qwen25_0_5b` Passkey `ctx512`/`ctx1536` PASS (`(1536, 20)`); `Qwen4-35B-A3B` (`qwen4exp`) live Gateway (`30.62 tok/s` JSON, `911.46 ms` Arabic SSE TTFT; `44.05 tok/s` warm `llama-server`; `46.41 tok/s` `llama-bench`); `turboquant-q4` collapses `0.5B` PPL (`83.20 -> 871.58`) |
| **Release** | `4B_hyper_vsq2` & Binary Distribution | **BLOCKED** | `experiments/results/4B_hyper_vsq2.qwn` | `4B_hyper_vsq2.qwn` rejected fail-closed (`I/O error`, rc=`1`); signed installers / macOS verification unrun |

---

## Detailed Evidence by Gate

### Gate 1 — Serve Mode Prefix Resume (`qwnrun --serve`)
Evidence: `artifacts/gate-2026-12-05/gate1_prefix_resume.json`, `artifacts/gate-2026-12-05/gate1_serve_stderr.log`

1. **`thinking=none` CPU (`--resume` vs `--no-resume`, 4-turn multi-turn + system-prompt branching):**
   - `smollm2_135m_q8_0.qwn`: Exact parity `[True, True, True, True]`; `prefix_reused_tokens=[0, 131, 108, 109]`; prefill `76.7 / 75.3 / 61.5 / 62.6 ms` (no-resume) vs `76.1 / 10.5 / 11.1 / 10.6 ms` (resume; ~`6–7x` speedup).
   - `qwen25_0_5b_q8_0.qwn`: Exact parity `[True, True, True, True]`; `prefix_reused_tokens=[0, 130, 108, 109]`; prefill `172.2 / 179.6 / 164.7 / 166.9 ms` vs `175.3 / 24.4 / 24.3 / 23.6 ms` (~`7x` speedup).
   - `granite_1b_a400m_q8_0.qwn`: Exact parity `[True, True, True, True]`; `prefix_reused_tokens=[0, 155, 122, 123]`; prefill `895.4 / 1076.1 / 1056.0 / 669.0 ms` vs `477.8 / 70.9 / 62.3 / 55.8 ms` (~`12–17x` speedup including warm page residency).
   - `q35_4b_hf_q8_0.qwn`: Exact parity `[True, True, True, True]`; `prefix_reused_tokens=[0, 130, 0, 107]`; prefill `2292.3 / 2404.1 / 1775.2 / 1966.4 ms` vs `2135.2 / 328.2 / 3505.1 / 332.7 ms` (Turn 3 split branch anchor cleanly, Turn 4 achieved `5.9x` speedup).
2. **`CUDA` safe fallback:** Both `qwen25_0_5b` and `q35_4b_hf` on CUDA reported `reused_tokens=[0, 0]` with `exact_parity=[True, True]`.
3. **Concurrent Session Isolation (`--serve` + live `APIServer` `kv_slots=2`):**
   - `serve_leak_detected=false`, `serve_clean_exact_match_vs_fresh_session=true`, `http_2slot_leak_detected=false`, `http_2slot_clean_exact_match=true`, `http_errors=[]`.
4. **Confirmed Parity Bugs (`FAIL`):**
   - **`thinking=medium` divergence (`qwen25_0_5b_q8_0.qwn`):** Parity `[True, False]` (`reused=[0, 139]`). Root cause at [`c/qwanto_decode.c#L4730-L4740`](c/qwanto_decode.c#L4730-L4740): single-token early-exit returns after layer `l = layers/2` without writing upper layers `(l+1..layers-1)` into the KV cache; resumed Turn 2 attends to stale/empty upper-layer KV whereas `--no-resume` re-evaluates all layers via batched prefill. *(Fixed and re-verified `[True, True]` via `prefix_complete_len` on 2026-12-06.)*
   - **Hybrid DeltaNet `--speculative` divergence (`q35_4b_hf_q8_0.qwn`):** Parity `[True, False]` (`reused=[0, 137]`), whereas dense `qwen25_0_5b` passed `[True, True]`. Root cause region: DeltaNet recurrent/conv state rollback interaction at [`c/qwn_speculative.c#L939-L947`](c/qwn_speculative.c#L939-L947). *(Re-verified `[True, True]` on 2026-12-06.)*

---

### Gate 2 — Flash GQA Performance (`Reference Gather` vs `Flash GQA`)
Evidence: `artifacts/gate-2026-12-05/gate2_flash_gqa_micro.json`, `artifacts/gate-2026-12-05/gate2_flash_gqa_micro_fixed2.json`, `artifacts/gate-2026-12-05/gate2_e2e_context.json`

1. **Page Boundaries (`T = 15, 16, 17, 511, 512, 513` across all 5 geometries):**
   - Max absolute numerical error vs `qwn_paged_attention_gather_head` = **`5.364e-07`** (**PASS**).
2. **Kernel Latency & Memory Matrix (per-layer GQA decode):**

| Geometry | Context `T` | Reference (`us`) | Flash AVX2 (`us`) | Flash AVX-512 (`us`) | Speedup (`512/Ref`) | Ref Scratch (`KB`) | Flash Heap/Call (`KB`) |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `granite_1b_g2` (`H=16, HK=8, HD=64`) | 512 | 28.94 | 44.73 | 13.84 | **2.09x** | 2,080 | 0 |
| `granite_1b_g2` | 2048 | 116.61 | 60.42 | 60.82 | **1.92x** | 8,320 | 20 |
| `granite_1b_g2` | 4096 | 199.25 | 96.53 | 91.46 | **2.18x** | 16,640 | 37 |
| `granite_1b_g2` | 8192 | 436.94 | 165.31 | 142.62 | **3.06x** | 33,280 | 70 |
| `smollm2_135m_g3` (`H=9, HK=3, HD=64`) | 512 | 25.82 | 31.38 | 27.96 | **0.92x (REGRESS)** | 1,170 | 0 |
| `smollm2_135m_g3` | 8192 | 317.07 | 91.85 | 86.05 | **3.68x** | 18,720 | 39 |
| `qwen25_0_5b_g7` (`H=14, HK=2, HD=64`) | 512 | 27.89 | 34.29 | 30.00 | **0.93x (REGRESS)** | 1,820 | 0 |
| `qwen25_0_5b_g7` | 2048 | 53.38 | 154.64 | 114.82 | **0.46x (REGRESS)** | 7,280 | 17 |
| `qwen25_0_5b_g7` | 4096 | 126.41 | 186.93 | 142.71 | **0.89x (REGRESS)** | 14,560 | 32 |
| `qwen25_0_5b_g7` | 8192 | 275.85 | 147.14 | 125.55 | **2.20x** | 29,120 | 61 |
| `q35_4b_g4_hd256` (`H=16, HK=4, HD=256`) | 512 | 64.12 | 110.65 | 90.70 | **0.71x (REGRESS)** | 8,224 | 0 |
| `q35_4b_g4_hd256` | 2048 | 358.26 | 178.22 | 127.80 | **2.80x** | 32,896 | 80 |
| `q35_4b_g4_hd256` | 4096 | 2870.79 | 262.93 | 231.19 | **12.42x** | 65,792 | 145 |
| `q35_4b_g4_hd256` | 8192 | 8335.11 | 511.17 | 374.85 | **22.24x** | 131,584 | 274 |
| `wide_27b_g4` (`H=32, HK=8, HD=128`) | 512 | 79.09 | 131.96 | 90.78 | **0.87x (REGRESS)** | 8,256 | 0 |
| `wide_27b_g4` | 8192 | 8549.85 | 483.33 | 441.82 | **19.35x** | 132,096 | 276 |

3. **E2E Real-Model Context Scaling (`gate2_e2e_context.json`):**
   - `qwen25_0_5b_q8_0.qwn`: `T=465` prefill `668.3 tok/s` / decode `77.85 tok/s`; `T=2001` `479.5` / `75.63`; `T=4049` `341.6` / `57.29`; `T=8145` `343.1` / `74.09 tok/s`.
   - `smollm2_135m_q8_0.qwn`: `T=436` prefill `1811.8 tok/s` / decode `312.52 tok/s`; `T=1876` `994.5` / `233.91`; `T=3796` `723.1` / `185.05`; `T=7636` `531.4` / `137.20 tok/s`.
4. **Blocking Engineering Gaps (`FAIL` for blanket auto-enable):**
   - At `T<=512` (`n_chunks=1`), [c/qwn_paged_kv.c](c/qwn_paged_kv.c) originally parallelized only across `n_kv_heads`, leaving `12–14` physical cores idle and causing `0.71x–0.93x` slowdowns on 4/5 models. *(Resolved 2026-12-06 via pool-allocated scratch + adaptive `ch_blocks` splitting: `20/20` configs achieve `1.00x–24.73x` AVX-512 speedup.)*
   - For narrow high-ratio GQA (`HK=2, G=7`), Flash GQA is `0.46x` slower at `T=2048` and `0.89x` at `T=4096`.
   - Above `T=512`, `qwn_paged_attention_flash_all` allocates/frees `4` temporary heap buffers per layer call (`17–276 KB`, e.g. `128` heap ops/token on a 32-layer model).

---

### Gate 3 — NVMe Prefetch & Residency
Evidence: `artifacts/gate-2026-12-05/gate3_nvme_residency.json`

1. **E2E Forced-Tier Residency (`q35_4b_hf_q8_0.qwn`):**
   - `QWN_RAM_GB=1` (`planned_ram=1,073,394,304 B`, `planned_nvme=3,409,111,424 B`, `prefetch_calls=274`): prefill `28.97 tok/s`, decode `11.04 tok/s`, load `12,067 ms`.
   - `QWN_RAM_GB=16` (`planned_ram=4,482,505,728 B`, `planned_nvme=0 B`, `prefetch_calls=274`): prefill `29.24 tok/s`, decode `11.20 tok/s`, load `11,366 ms` (`~1.5%` worker overhead).
2. **Cold Storage Mmap A/B on `G:\` (`ADATA HD680`, USB HDD, reverse-order 4.3–4.4 GiB reads):**
   - Cold `PrefetchVirtualMemory` (`q35_4b_hf_q8_0.qwn`, `4253.60 MB`): `127,500.72 ms` (`33.36 MB/s`, `1,091,207` page faults, peak WS `4256 MB`, kernel `2359.38 ms`, user `484.38 ms`). Warm re-read `bench-off`: `933.25 ms` (`4557.82 MB/s`).
   - Cold demand-faults (`4B_q8_0.qwn`, `4375.84 MB`): `155,992.77 ms` (`28.05 MB/s`, `1,122,560` faults, peak WS `4379 MB`, kernel `1968.75 ms`, user `562.50 ms`). Warm re-read `bench-on`: `833.08 ms` (`5252.63 MB/s`).
   - **Cold I/O Gain:** `+18.9%` throughput / `-18.3%` latency with prefetch enabled.
3. **Race / Memory / Bounds Stress (`QwnPrefetchWorker`):**
   - Windows Clang (`200` create/12x submit/destroy cycles + NULL/zero/OOB bounds): `0` errors (`submitted=2400`, `invalid_bounds_rc=0`, `null_model_rc=0`, `zero_count_rc=0`).
   - WSL GCC **`ASan+UBSan`**: `0` errors.
   - WSL GCC **`TSan (-fsanitize=thread)`**: `0` data races (`executed=100`, `coalesced_busy=261`).
4. **Gaps / Blockers (`CONDITIONAL`):**
   - **`G:\` is a USB external drive (`ADATA HD680`), NOT an NVMe SSD.** Physical internal NVMe SSD (`C:\`) queue-depth streaming throughput remains **UNTESTED**.
   - [c/qwnrun.c](c/qwnrun.c) previously hardcoded `prefetch_enabled=true` without a runtime `--no-prefetch` flag. *(Added `--no-prefetch` toggle on 2026-12-06.)*

---

### Gate 4 — Hardware Probe Bandwidth Audit
Evidence: `artifacts/gate-2026-12-05/gate4_qwnrun_probe.log`, `artifacts/gate-2026-12-05/gate4_probe_audit.json`, `artifacts/gate-2026-12-05/gate4_hardware_probe.log`

- **Physical Memory Ceiling:** `2 x DDR5-5600` = **`89.6 GB/s`** theoretical peak; CPU total L2+L3 = **`80 MiB`**.
- **Built-in `qwnrun.exe --probe --json` output:** `isa=avx512-vnni`, `q8_kernel=avx2`, `optimal_threads=8`, **`q4_0_gb_s=109.76 GB/s`** (exceeds `89.6 GB/s` DRAM ceiling!), `q8_0_gb_s=64.39 GB/s`, `est_7b_q4_tok_s=26.13`, `est_27b_q4_tok_s=7.57`. Multi-run built-in probes fluctuated across `62.98–109.76 GB/s` and `optimal_threads` `8..16`.
- **Independent Working-Set Audit:**
  - `Q4_0` `9 MiB` (L2/L3): `204.18 GB/s`
  - `Q4_0` `36 MiB` (L3): `137.97 GB/s`
  - `Q4_0` `72 MiB` (previous probe default `N=32768, K=4096` in [c/qwanto_kernels.c](c/qwanto_kernels.c)): **`119.95 GB/s`** *(fit inside 80 MiB L2+L3; enlarged to `288 MiB Q4_0` & `272 MiB Q8_0` on 2026-12-06 -> `59.35` / `61.84 GB/s` pure DRAM)*
  - `Q4_0` `288 MiB` (**Pure DRAM**): **`54.14 GB/s`** (`60.4%` of DDR5 ceiling)
  - `Q4_0` `576 MiB` (**Pure DRAM**): **`49.32 GB/s`** (`55.0%` of DDR5 ceiling -> true 27B Q4 DRAM ceiling is `~3.4–3.7 tok/s`, not `7.57 tok/s`)
  - `Q8_0` `17 MiB` (L3): `306.50 GB/s`; `68 MiB` (L3): `112.20 GB/s`; **`136 MiB` (probe default): `66.02 GB/s`**; `544 MiB` (Pure DRAM): **`48.65 GB/s`**.
- **Verdict: `FAIL`** — `Q4_0` probe measures L3 cache-hit bandwidth rather than DRAM bandwidth, inflating throughput above DDR5 hardware limits and skewing `optimal_threads` / model tokens/sec projections.

---

### Gate 5 — Multi-Session Stress Test
Evidence: `artifacts/gate-2026-12-05/gate5_multisession_stress.json`

| Model | Backend | Conc | KV Slots | Thr/Worker | Reqs | `req/s` | `tok/s` (agg) | `p50` (ms) | `p95` (ms) | `p99` (ms) | Tree RSS (MB) | VRAM Δ (MB) | CPU Avg/Peak (%) | Hit Rate | Errors | Leaks |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| `smollm2_135m` | `cpu` | 1 | 1 | 16 | 4 | 15.045 | 146.69 | 42.49 | 145.68 | 145.68 | 260.64 | 0 | 14.5 / 45.7 | 75.0% | 0 | 0 |
| `smollm2_135m` | `cpu` | 2 | 2 | 8 | 8 | 21.159 | 206.30 | 69.93 | 183.10 | 183.10 | 473.80 | 0 | 17.5 / 49.7 | 75.0% | 0 | 0 |
| `smollm2_135m` | `cpu` | 4 | 4 | 4 | 16 | 13.100 | 127.72 | 205.17 | 670.19 | 723.43 | 896.69 | 0 | 19.1 / 34.3 | 75.0% | 0 | 0 |
| `smollm2_135m` | `cpu` | 8 | 8 | 2 | 32 | 8.090 | 78.88 | 408.32 | 2660.81 | 2993.65 | 1740.00 | 0 | 15.6 / 20.8 | 75.0% | 0 | 0 |
| `smollm2_135m` | `cpu` | 16 | 4 | 4 | 64 | 10.279 | 100.22 | 1298.17 | 2111.27 | 2150.46 | 899.92 | 0 | 27.5 / 43.9 | 93.8% | 0 | 0 |
| `qwen25_0_5b` | `cpu` | 4 | 4 | 4 | 16 | 4.767 | 38.14 | 739.38 | 1605.08 | 1782.56 | 2641.12 | 0 | 19.8 / 29.8 | 75.0% | 0 | 0 |
| `qwen25_0_5b` | `cpu` | 8 | 4 | 4 | 32 | 3.264 | 26.11 | 2110.63 | 3564.76 | 3928.78 | 2643.15 | 0 | 24.2 / 41.6 | 87.5% | 0 | 0 |
| `qwen25_0_5b` | `cuda` | 4 | 1 | 8 | 16 | 9.017 | 83.40 | 447.18 | 542.92 | 575.36 | 829.88 | +774 | 9.2 / 13.2 | 0.0% | 0 | 0 |

- **CUDA multi-slot rejection guard:** Rejected cleanly (`multi-slot inference currently requires --backend cpu; CUDA slots would duplicate model weights in VRAM`).
- **Observations:** Zero HTTP/runtime errors and zero cross-session leaks under slot contention (`conc=16, slots=4` safely dropped per-hit reused prefix from `166` to `~96.2` shared system tokens without leaking turn data). On `qwen25_0_5b`, single-slot CUDA (`9.017 req/s`, `83.4 tok/s`, `829.88 MB` host RSS) outperformed 4-slot CPU (`4.767 req/s`, `38.14 tok/s`, `2.64 GB` RSS) cleanly.

---

### Gate 6 — Complete Final Regression, Accuracy & Live Gateway
1. **Regression & Hygiene Suites (`PASS`):**
   - **Windows Native C (`build_and_run_c_tests.py`):** `23/23` passed (`artifacts/gate-2026-12-05/gate6_win_c_tests.log`); note `test_i4_acc512.exe` skipped on Windows non-AVX-512 build.
   - **WSL/Linux C (`make -C c CC=gcc qwnrun test-c`):** All suites passed including `idot` (`avx512-vnni`), `test_i4_acc512`, `test_hypervsq2_kernels`, and `test_uring: ok` (`artifacts/gate-2026-12-05/gate6_wsl_c_tests.log`); `compat_direct` skipped on POSIX.
   - **Python `pytest` (`c/tests/`):** Passed cleanly (`exit code 0`, `338` `.` / `17` `s` on post-fix run). Skips: `3` `make` required on Windows (`test_makefile_platform.py`) + `14` unbundled external GGUFs (`test_qwen38_qualification.py`, `test_real_models.py`). *Build hazard observed:* running WSL `make clean` (`clean.py`) deletes Windows `c/qwnrun.exe` in the shared tree.
   - **Web UI (`web/`):** `tsc -b` + `vite build` succeeded; Vitest `13 passed (13)` files, `65 passed (65)` tests.
   - **Dispatch Parity (`verify_dispatch.py` on `qwen25_0_5b_q8_0.qwn`):** `STATUS: PASS` — `scalar` (`7.03` / `5.88 tok/s`), `avx2` (`158.59` / `93.45 tok/s`), `vnni` (`108.03` / `87.10 tok/s`), `0` mismatches (`artifacts/gate-2026-12-05/gate6_dispatch.log`).
   - **Doc links & Secrets:** `60` Markdown files checked OK; `961` files secret scan clean.
2. **Perplexity, Deterministic QA & Passkey Recall ([benchmarks/eval_accuracy.py](benchmarks/eval_accuracy.py) — `CONDITIONAL`):**
   - Baseline matrix archived in `artifacts/gate-2026-12-05/gate6_accuracy.log`:
     - **`smollm2_135m`:** PPL `fp16` `97.05` (CPU/CUDA exact), `q8` `96.57/96.54`, `turboquant-q4` `136.68` (`+40.8%`; unsupported on CUDA `-`). QA: `1/3` (`sys_byte` OK; `math_mul`/`code_py` MISS across all arms). Passkey `cuda_ctx512=PASS`, **`cuda_ctx1536=FAIL`**.
     - **`qwen25_0_5b`:** PPL `fp16` `83.20` (CPU/CUDA exact), `q8` `84.55/84.40`, **`turboquant-q4` `871.58`** (`10.5x` PPL degradation; unsupported on CUDA `-`). QA: `3/3` OK across `avx2`/`vnni`/`cuda`. Passkey `cuda_ctx512=PASS`, **`cuda_ctx1536=FAIL`**.
     - **`q35_4b_hf`:** PPL `fp16` `25.99` (CPU/CUDA exact), `q8` `25.96` (CPU/CUDA exact), `turboquant-q4` `28.56` (unsupported on CUDA `-`). QA: `3/3` OK across `avx2`/`vnni`/`cuda`. Passkey `cuda_ctx512=PASS`, **`cuda_ctx1536=FAIL`**.
3. **Live Gateway (`OpenAI` + `Anthropic` JSON & SSE) & Integrity Gates (`artifacts/gate-2026-12-05/gate6_api_live.json`):**
   - **Programmatic `APIServer` Init Bug (`FIXED`):** Instantiating `APIServer` directly now initializes `self.active_backend = None` in [c/openai_server.py](c/openai_server.py), returning HTTP `200` on `GET /v1/models`.
   - **With `NativeBackend` initialized (`PASS`):**
     - `GET /v1/models`: HTTP `200`, security headers verified (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`).
     - OpenAI `/v1/chat/completions`: JSON `200` (`418.6 ms`); SSE `200` (`358.53 ms`, `29` events + `[DONE]`, `prompt_tokens_details.cached_tokens=92`).
     - Anthropic `/v1/messages`: JSON `200` (`521.24 ms`, `cache_read_input_tokens=45`); SSE `200` (`491.59 ms`, full Anthropic lifecycle `message_start` -> `content_block_*` -> `message_delta` -> `message_stop`, `cache_read_input_tokens=85`).
     - `thinking_level=low`: Rejected cleanly with HTTP `400` (`unsupported_value`) on both OpenAI & Anthropic endpoints.
     - `4B_hyper_vsq2.qwn`: Fails closed with exit code `1` (`qwnrun open error: I/O error`).

---

## Resolved Engineering Defects & Remaining Release Blockers

| Severity | Finding | Status | Concrete Impact / Verification |
| :--- | :--- | :---: | :--- |
| **CRITICAL** | `thinking=medium` decode early-exit skipped upper-layer KV writes (`c/qwanto_decode.{h,c}`) | **FIXED** | `prefix_complete_len` verified `[True, True]` parity on `qwen25_0_5b` & `q35_4b_hf` |
| **CRITICAL** | Hybrid DeltaNet `--speculative` + resume divergence (`q35_4b_hf`) | **FIXED** | Re-verified `[True, True]` parity (`reused=[0, 137]`) in `gate1_prefix_resume.json` |
| **HIGH** | Passkey Recall prompt overflowed `ctx=1536` (`benchmarks/eval_accuracy.py`) | **FIXED (0.5B verified)** | `(1536, 20)` fits context; `qwen25_0_5b` `cuda_ctx512=PASS`, `cuda_ctx1536=PASS` |
| **HIGH** | `turboquant-q4` collapses PPL on `0.5B` (`83.20 -> 871.58`) & is unsupported on CUDA | **OPEN** | Avoid 4-bit KV quantization on compact models |
| **HIGH** | Hardware Probe `Q4_0` (`72 MiB < 80 MiB` L2+L3) measured L3 cache (`c/qwanto_kernels.c`) | **FIXED** | Enlarged to `288 MiB Q4_0` / `272 MiB Q8_0` (`59.35` / `61.84 GB/s` pure DRAM) |
| **MEDIUM** | Flash GQA slower at `T=512` / narrow GQA + 4x per-layer `malloc`/`free` (`c/qwn_paged_kv.c`) | **FIXED** | Pool scratch + chunk splitting: `1.00x–24.73x` AVX-512 vs Reference across all `20/20` matrix cases |
| **MEDIUM** | Programmatic `APIServer.__init__` lacked `self.active_backend = None` (`c/openai_server.py`) | **FIXED** | `GET /v1/models` returns `200` `data: []` cleanly |
| **MEDIUM / BLOCKED** | Storage `G:\` is USB HDD (`C:\` NVMe untested for `.qwn`); `4B_hyper_vsq2.qwn` fail-closed; macOS/signing untested | **OPEN / BLOCKED** | `--no-prefetch` flag & `Qwen4-35B` (`qwen4exp`) NVMe-mmap runtime now verified; GA installers remain blocked |
