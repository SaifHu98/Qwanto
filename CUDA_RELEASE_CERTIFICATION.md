# Qwanto CUDA Release Certification

**Decision:** **`CONDITIONAL`**
**Date:** 2026-12-10
**Base Commit:** `8f1f058` (`perf(cuda,runtime): CUDA Graph decode, high-ILP Q8_0, resident MoE, universal GGUF/HF formats & README`)
**Working Tree Code Change:** [`c/cuda/qwn_hypervsq2_cuda_abi.cu`](c/cuda/qwn_hypervsq2_cuda_abi.cu) (synchronized tracked source with CUDA Graph + GPU-Resident MoE implementation and fixed multi-chunk prefill async DMA token overwrite race `d_all_tokens` when `count > max_prefill_batch`).
**Evidence Directory:** [`artifacts/cuda-cert-2026-12-09/`](artifacts/cuda-cert-2026-12-09/) (machine-readable JSON + raw logs for Phases A–F and `hashes.json`).

---

## Executive Summary & Certification Decision

The Qwanto Native `.qwn` CUDA inference path and the separate `llama.cpp` GGUF path passed functional, numerical, graph-capture, MoE routing/residency, performance-matrix, lifecycle, and leak checks on Windows 11 / RTX 5070 Ti Laptop GPU after the source-to-binary sync and multi-chunk prefill DMA race fix in `qwn_cuda_abi_resident_prefill`.

**Decision is `CONDITIONAL` (not unqualified `PASS`) for two explicit, recorded reasons:**
1. **Phase E 24-Hour Continuous Soak Not Executed:** Interactive certification cannot hold a 24-hour wall-clock endurance run. Instead, a bounded **120.01 s sustained soak** (`1,159` requests, `37,080` completion tokens, `0` errors, `0 MiB` VRAM residual after unload) plus 10x load/unload (`0 MiB` drift), 4-model hot switching, 5x mid-stream SSE cancellations, concurrency (`1/2/4`), and PID crash recovery were executed live. An unattended 24-hour soak runner is required before any GA promotion.
2. **Phase A Synthetic Near-Tie Top-1 Flip on `granite_1b_a400m_q8_0.qwn` at `PREFILL_IDS 2048`:** Prefill raw float32 logits passed tolerances (`max_abs_err=0.15`, `mean_abs_err=0.023226`, `l2_rel_err=0.005074`, `cosine_sim=0.99998768`, identical Top-5 `[330, 10888, 6484, 41795, 14911]`), and decode step 1 maintained `cosine_sim=0.99999633` (`max_abs_err=0.072972`, `l2_rel_err=0.002711`). However, AVX2's Top-1 vs Top-2 gap was `0.00286` (`330` vs `101`), so FP16 KV / FMA rounding swapped `330 <-> 101` at step 1 and diverged downstream steps 2–4 on that synthetic checkpoint (`32`, `512`, `4088` logits checkpoints, greedy `512/2048/4096` text & token IDs, and PPL `512/2048/4096` all passed exact).

---

## Test Environment & Verified Checksums

### Hardware & Toolchain (`artifacts/cuda-cert-2026-12-09/`)
- **OS:** `Windows-11-10.0.26300-SP0` (plus WSL `Ubuntu-24.04` for POSIX C test verification)
- **CPU:** `AMD Ryzen 9 9955HX 16-Core Processor` (`31.14 GiB` RAM)
- **GPU:** `NVIDIA GeForce RTX 5070 Ti Laptop GPU` (`12227 MiB` VRAM, Driver `616.87`)
- **Compilers:** `clang version 21.1.6` / `nvcc Build cuda_13.3.r13.3/compiler.38244171_0`

### Binary & Model SHA-256 Registry ([`hashes.json`](artifacts/cuda-cert-2026-12-09/hashes.json))

| Artifact | Size (bytes) | SHA-256 |
| --- | ---: | --- |
| `c/qwnrun.exe` | 859,136 | `6b2534031a9b468e2e6d07e39b44d05500ea171e5d5b650f713ed96a3bbb752a` |
| `c/qwn_cuda.dll` | 2,459,648 | `67fba2b89986e1fe0d267dc0df0686446e45739a7c86624af8d42aeee961b497` |
| `c/coli_cuda.dll` | 651,264 | `6ff5e590f8b77f5a642a2a71cbc3434a42a08e8ba8f2bd04c5d294fde976282a` |
| `c/llama-server.exe` | 10,240 | `89cf6c57ec784e1b214de8ba8c0aa680f6dd6956488e94a9871d39dab1d887bf` |
| `c/llama-server-impl.dll` | 10,164,224 | `ab344c526d1983910d2f1af6efb0a3279dfda0cfcdb5571238964ac139d2cfec` |
| `experiments/results/smollm2_135m_q8_0.qwn` | 145,432,992 | `e8ceaffe80ccbba309f8068f1d7e4d3f38f4090bbebfe0edf88b80fad75b65f6` |
| `experiments/results/qwen25_0_5b_q8_0.qwn` | 531,696,720 | `388cdb2480a68d21e7bd5e02009c9f30d60461f1e2342cb8a2635efff63b179c` |
| `experiments/results/granite_1b_a400m_q8_0.qwn` | 1,422,597,392 | `50e0e47fc30a141b64c8a458a9ef38548cce8828bffa3719c1f562f6ec6f3c1a` |
| `experiments/results/q35_4b_hf_q8_0.qwn` | 4,483,181,840 | `797630d8318708b194a675d04706f027e71c8820225f43c5efeebb290e37b45a` |
| `D:\ABDM\Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf` | 36,007,915,296 | `15de1f950864ffa55ab2dcfe1da06addb69cff87e83538afed2165024d329e05` |

Fail-closed SHA-256 verification and the `4B_hyper_vsq2.qwn` block remain untouched (`QWANTO_VERIFY_SHA256=0` overrides fail closed).

---

## Defect Found & Fixed During Certification

1. **Source-to-Binary Sync Regression in `c/cuda/qwn_hypervsq2_cuda_abi.cu`:** At certification start, tracked `c/cuda/qwn_hypervsq2_cuda_abi.cu` lacked CUDA Graph capture and GPU-Resident MoE implementations present in `c/qwn_cuda.dll`. Restored full implementation (verified `cuda_graph=True`, `moe_topk=True`, `4,281` lines) and rebuilt `c/qwn_cuda.dll` & `c/coli_cuda.dll` with zero warnings.
2. **Multi-Chunk CUDA Prefill DMA Race (`qwn_cuda_abi_resident_prefill`):** Phase A `PREFILL_IDS` exposed severe divergence when `count > 128` tokens (`max_abs=29.75` at `512`, `cos=0.292`) while `count <= 128` matched (`max_abs=0.001881`). Root cause: the chunk loop (`chunk_cap = 64`) reused a single host pinned buffer `rm->h_tokens_pin` with `std::memcpy` ahead of queued `cudaMemcpyAsync(rm->d_tokens, rm->h_tokens_pin, ...)` DMA transfers.
   - **Fix:** For `count > chunk_cap`, allocate `d_all_tokens` on device once and upload `tokens` synchronously via `cudaMemcpy(..., cudaMemcpyHostToDevice)` before the chunk loop, passing `d_all_tokens + off` to `k_embed_lookup` and freeing after `cudaStreamSynchronize`.
   - **Verification:** Re-running the sweep eliminated divergence across every boundary (`cnt=129: max_abs=0.002726`, `cnt=255: 0.001335`, `cnt=256: 0.002376`, `cnt=257: 0.001257`, `cnt=512: 0.002017`, 100% top-1 agreement).

---

## Phase A — CUDA Correctness vs AVX2 (`phase_a_correctness.{json,log}`)

**Explicit Numerical Tolerances:**
- `l2_rel_err <= 0.01`, `mean_abs_err <= 0.05`, `max_abs_err <= 0.30`, `cosine_sim >= 0.999`, `top1_match == True` across prefill + 4 greedy `FORWARD` steps (`kv_cache = fp16`).
- `ppl_rel_diff <= 0.01` (`|ppl_cuda - ppl_avx2| / ppl_avx2`).

| Model | Prefill Logits (`32..4096`) | 4-Step Decode Token IDs | Greedy Decode (`512..8192`) | PPL AVX2 vs CUDA (`512..8192`) | Status |
| --- | --- | --- | --- | --- | --- |
| `smollm2_135m_q8_0.qwn` | `max_abs 0.001747–0.004917`, `l2_rel <= 8.8e-5`, `cos = 1.0` | Exact match `4/4` (`max_abs <= 0.010407`) | Exact match `512/2048/4096/8192`, `cpu_fb=0` | `2.712 == 2.712` (`512`), `1.5212 == 1.5212` (`2K–8K`), `rel=0.0` | **PASS** |
| `qwen25_0_5b_q8_0.qwn` | `max_abs 0.003170–0.007683`, `l2_rel <= 6.02e-4`, `cos >= 0.99999982` | Exact match `4/4` (`max_abs <= 0.007871`) | Exact match `512/2048/4096/8192`, `cpu_fb=0` | `2.5471` vs `2.5470` (`512`), `1.4800` vs `1.4799` (`2K–8K`), `rel <= 6.8e-5` | **PASS** |
| `granite_1b_a400m_q8_0.qwn` (`max_ctx=4096`) | `32/512/4088`: `max_abs <= 0.119297`, `cos >= 0.99999699`; `2048`: `max_abs=0.15`, `cos=0.99998768`, Top-5 exact | Exact on `32/512/4088` (`max_abs <= 0.152685`); **`2048` step-1 near-tie flip (`margin=0.00286`, `330 <-> 101`)** | Exact match `512/2048/4096` (`8192` UNSUPPORTED), `cpu_fb=0` | `2.4316` vs `2.4318` (`512`), `1.4516 == 1.4516` (`2K/4K`), `rel <= 8.2e-5` | **CONDITIONAL (near-tie @ 2048)** |
| `q35_4b_hf_q8_0.qwn` | `max_abs 0.000200–0.000743`, `l2_rel <= 6.2e-5`, `cos = 1.0` | Exact match `4/4` (`max_abs <= 0.000734`) | Exact match `512/2048/4096/8192`, `cpu_fb=0` | `2.0261 == 2.0261` (`512`), `5.5172 == 5.5172` (`2K–8K`), `rel=0.0` | **PASS** |

---

## Phase B — CUDA Graph Certification (`phase_b_cuda_graph.{json,log}`)

**Config:** `ctx=2048`, `kv-cache=fp16`, `max_tokens=64`, `temp=0`, `thinking=none`, `--no-resume`, `warmup=5`, `iterations=20`.

| Model | Graph ON Decode (tok/s) | `QWN_CUDA_NO_GRAPH=1` (tok/s) | Speedup | TTFT ON / OFF (ms) | VRAM Peak (MiB) | Max Logit Diff & Greedy IDs | Logical Launches / Req |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `smollm2_135m_q8_0.qwn` | **653.23** | 209.88 | **3.112x** | 6.94 / 6.20 | 330 | `0.000000` / Exact | 29,635 (1 replay/step) |
| `qwen25_0_5b_q8_0.qwn` | **464.56** | 205.93 | **2.256x** | 9.85 / 9.63 | 790 | `0.000000` / Exact | 23,773 (1 replay/step) |
| `granite_1b_a400m_q8_0.qwn` | **453.99** | 219.23 | **2.071x** | 11.89 / 11.79 | 1,684 | `0.000000` / Exact | 25,285 (1 replay/step) |
| `q35_4b_hf_q8_0.qwn` | **82.10** | 77.27 | **1.063x** | 73.24 / 74.16 | 4,672 | `0.000634` / Exact | 31,589 (1 replay/step) |

- **Gateway Lifecycle (`smollm2_135m` CUDA):** `/v1/qwanto/unload` dropped GPU VRAM from `330 MiB -> 0 MiB`; reloading via `/v1/qwanto/load` re-activated CUDA Graph with identical output (`reload_pass=True`); aborting an active SSE stream after `828 bytes` left the server healthy and deterministic (`cancel_pass=True`). **Phase B Verdict: `PASS`**.

---

## Phase C — MoE CUDA Verification (`phase_c_moe.{json,log}`)

1. **Existing Regression Suites:** `pytest c/tests/test_moe_prefill_parity.py c/tests/test_moe_closure.py -v` exited `0`.
2. **CUDA MoE Top-K / Ordering Kernel Unit Test (`k_test_moe_topk_softmax` vs CPU reference):** `order_exact=true` across 32 experts (including exact score tie `e[5] == e[17]`), `top_k=8` IDs `[12, 1, 23, 27, 16, 8, 19, 30]`, `max_weight_err=7.4505806e-09` (`exit_code=0`).
3. **Synthetic MoE-Only GPU-Resident Isolation (`D=64, I=64, 8 experts, topK=3, 2 layers`, zeroed attention projections):**
   - `mode=cuda-resident`, `gpu_matmul_count=290`, `cpu_fallback_count=0`.
   - CUDA F32-act vs AVX2: `max_abs_err=1e-06`, `l2_rel_err=0.0`, `cosine=1.0`, `top1_match=True`.
   - CUDA DP4A (`QWN_CUDA_DP4A=1`) vs AVX2: `max_abs_err=0.055763`, `l2_rel_err=0.017794`, `cosine=0.99984176`, `top1_match=True`.
4. **Live Granite-1B-A400M (`granite_1b_a400m_q8_0.qwn`, `40` layers, `32` experts/layer, `topK=8`, `320` active expert evaluations/token):**
   - GPU-Resident footprint: `1,521,687,744` bytes (`1,451.19 MiB`), `gpu_matmul_count=23,698`, `cpu_fallback_count=0`, `unsupported_projection_count=0`, kernel `q8-0-34-warp-f32`.
   - *(Telemetry note: GPU-resident MoE executes `lt.moe_router` via `gpu_linear_async` inside the CUDA Graph / resident stream rather than host-dispatched `qwn_cuda_abi_f32_gemv`, so `cuda_f32_router_gemv_count` remains `0` while all router + expert matmuls run on GPU in `gpu_matmul_count`.)*
   - CUDA vs AVX2 prefill logits (`64` tok): `max_abs_err=0.001863`, `l2_rel_err=0.000183`, `cosine=0.99999998`, `top1=328==328`; 32-token greedy output matched CPU identically for both default (`458.94 tok/s`) and `QWN_CUDA_DP4A=1` (`384.17 tok/s`, `max_abs_err=0.338605`). Default F32-act CUDA is both faster and 140x more accurate. **Phase C Verdict: `PASS`** (sole `.qwn` MoE model in workspace).

---

## Phase D — Performance Matrix (`phase_d_matrix.{json,log}`)

**Methodology:** Fixed apples-to-apples prompt (`~147–161` tokens), `output_tokens=32`, `warmup=5`, `iterations=20`, `kv_cache=fp16`, `thinking=none`, `--no-resume`. Note `--prefill-batch 1` uses CUDA's `chunk_cap=64` (`qwanto_decode.c:641`), while `--prefill-batch 2` and `4` cap CUDA prefill chunks at `2` and `4` tokens respectively. Representative `batch=1` (`chunk=64`) matrix rows below (`batch=2/4` stored in `phase_d_matrix.json`):

| Model | Ctx | Prompt Tok | Prefill (tok/s) | Decode (tok/s) | TTFT (ms) | E2E p50 / p95 (ms) | VRAM Peak (MiB) | RAM Peak (MiB) | GPU% / CPU% |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `smollm2_135m_q8_0.qwn` | 512 | 160 | 5,961.29 | 436.70 | 26.841 | 94.0 / 110.0 | 294 | 324.89 | 93.4 / 2.60 |
| `smollm2_135m_q8_0.qwn` | 2048 | 160 | 5,974.78 | 436.37 | 26.787 | 94.0 / 109.0 | 330 | 359.05 | 94.9 / 2.53 |
| `smollm2_135m_q8_0.qwn` | 4096 | 160 | 5,977.44 | 438.57 | 26.769 | 94.0 / 109.0 | 384 | 404.70 | 95.5 / 2.46 |
| `smollm2_135m_q8_0.qwn` | 8192 | 160 | 5,977.13 | 437.05 | 26.770 | 94.0 / 110.0 | 528 | 495.64 | 94.2 / 2.60 |
| `qwen25_0_5b_q8_0.qwn` | 512 | 148 | 2,647.30 | 367.43 | 55.909 | 141.0 / 156.0 | 768 | 756.97 | 97.0 / 2.49 |
| `qwen25_0_5b_q8_0.qwn` | 2048 | 148 | 2,647.33 | 367.51 | 55.908 | 141.0 / 156.0 | 790 | 775.55 | 96.9 / 2.42 |
| `qwen25_0_5b_q8_0.qwn` | 4096 | 148 | 2,659.64 | 365.83 | 55.651 | 141.0 / 156.0 | 814 | 800.02 | 96.5 / 2.55 |
| `qwen25_0_5b_q8_0.qwn` | 8192 | 148 | 2,641.41 | 367.59 | 56.034 | 141.0 / 157.0 | 862 | 849.13 | 96.4 / 2.55 |
| `granite_1b_a400m_q8_0.qwn` | 512 | 161 | 1,940.19 | 341.47 | 82.986 | 172.0 / 188.0 | 1,618 | 1,555.51 | 97.4 / 2.70 |
| `granite_1b_a400m_q8_0.qwn` | 2048 | 161 | 1,940.46 | 341.91 | 82.974 | 172.0 / 188.0 | 1,684 | 1,627.96 | 96.9 / 2.73 |
| `granite_1b_a400m_q8_0.qwn` | 4096 | 161 | 1,927.62 | 343.64 | 83.527 | 172.0 / 188.0 | 1,780 | 1,724.49 | 97.1 / 2.68 |
| `granite_1b_a400m_q8_0.qwn` | 8192 | — | — | — | — | — | — | — | `UNSUPPORTED (max_ctx=4096)` |
| `q35_4b_hf_q8_0.qwn` | 512 | 147 | 284.74 | 80.48 | 516.275 | 922.0 / 922.0 | 4,622 | 4,706.89 | 99.2 / 2.18 |
| `q35_4b_hf_q8_0.qwn` | 2048 | 147 | 284.68 | 80.01 | 516.392 | 922.0 / 922.0 | 4,670 | 4,899.08 | 99.2 / 2.17 |
| `q35_4b_hf_q8_0.qwn` | 4096 | 147 | 285.21 | 80.40 | 515.422 | 922.0 / 922.0 | 4,736 | 5,155.40 | 99.1 / 2.15 |
| `q35_4b_hf_q8_0.qwn` | 8192 | 147 | 284.08 | 80.21 | 517.478 | 922.0 / 922.0 | 4,864 | 5,668.57 | 99.1 / 2.17 |

**Long-Prompt Probes (`batch=1`, `warmup=2`, `iters=5`):** At `ctx=8192`, `smollm2_135m` (`2,500` ptok) `prefill=2,462.26 / decode=60.38 tok/s`; `qwen25_0_5b` (`2,308` ptok) `prefill=1,624.15 / decode=75.50 tok/s`; `q35_4b_hf` (`2,307` ptok) `prefill=268.01 / decode=65.51 tok/s`; `granite_1b` at `ctx=4096` (`1,253` ptok) `prefill=1,488.64 / decode=119.31 tok/s`. **Phase D Verdict: `PASS`**.

---

## Before vs After Comparison (Qwanto Native `.qwn` CUDA)

Comparison against [`artifacts/qualification-2026-12-06/cuda_qwn_baseline_v2.json`](artifacts/qualification-2026-12-06/cuda_qwn_baseline_v2.json) (`ctx=1024`, `max_tokens=64`, pre-CUDA Graph / pre-Resident MoE) alongside Phase B (`ctx=2048`, `max_tokens=64`, Graph ON) and Phase D (`ctx=2048`, `batch=1`, `ptok=147–161`, `max_tokens=32`):

| Model | Before Decode (`baseline_v2`) | After Phase B (`gen=64`, Graph ON) | After Phase D (`gen=32`, `ptok=147–161`) | Delta (Before -> Phase B) |
| --- | ---: | ---: | ---: | ---: |
| `smollm2_135m_q8_0.qwn` | 206.67 tok/s | **653.23 tok/s** | 436.37 tok/s | **+3.16x** |
| `qwen25_0_5b_q8_0.qwn` | 197.80 tok/s | **464.56 tok/s** | 367.51 tok/s | **+2.35x** |
| `granite_1b_a400m_q8_0.qwn` | 16.50 tok/s (prefill 21.38) | **453.99 tok/s** | 341.91 tok/s (prefill 1,940.46) | **+27.51x decode / +90.8x prefill** |
| `q35_4b_hf_q8_0.qwn` | 69.99 tok/s | **82.10 tok/s** | 80.01 tok/s | **+1.17x** |

---

## Phase E — Stress, Lifecycle, Concurrency & Soak (`phase_e_stability.{json,log}`)

- **Multi-Slot Fail-Closed Guard:** Launching `--backend qwn --kv-slots 2` with `QWANTO_RUNTIME_BACKEND=cuda` rejected cleanly (non-zero exit).
- **10x Load/Unload + VRAM Leak Audit (`smollm2 <-> qwen25`):** `10/10` cycles HTTP 200; unloaded VRAM drift = **`0 MiB`**.
- **Hot Switching (`smollm2 -> qwen25 -> granite -> q35_4b -> smollm2`):** `5/5` HTTP 200 with valid CUDA outputs.
- **Mid-Generation SSE Cancellation (`5x`):** `5/5` aborted cleanly mid-stream and recovered HTTP 200 immediately on follow-up request.
- **Concurrent Sessions (`1 / 2 / 4` clients via `GenerationScheduler`):** `100%` HTTP 200, `0` cross-session token leaks.
- **Child Engine Crash Recovery:** Killing child `qwnrun.exe` PID (`17008`) yielded deterministic fail-closed `HTTP 500` (`engine_error`) rather than silent auto-respawn; explicit `POST /v1/qwanto/load` returned `200` and restored `200` inference cleanly.
- **120s Sustained Continuous CUDA Soak (`qwen25_0_5b`):** `120.01 s`, **`1,159` requests**, **`0` errors**, **`37,080` completion tokens**, `vram_start=790 MiB`, `vram_end=790 MiB`, `vram_final_unloaded=0 MiB`.
- **24-Hour Continuous Endurance:** **`NOT EXECUTED IN INTERACTIVE SESSION`** (`CONDITIONAL_NO_24H_SOAK`).

---

## Phase F — Independent `Qwen4-35B-A3B` GGUF (`llama.cpp`) Qualification (`phase_f_qwen4_gguf.{json,log}`)

*Strictly separate from Qwanto Native `.qwn` CUDA — executed via `llama-server-impl.dll` behind `c/openai_server.py` (`QWANTO_MODEL_PATHS=D:\ABDM`).*

| Context | Cold/Warm Boot | Health & Models | JSON E2E tok/s (`48` tok) | SSE TTFT (ms) & `[DONE]` | VRAM (MiB) | Host RAM Used (MiB) | Status |
| ---: | ---: | --- | ---: | --- | ---: | ---: | --- |
| 4096 | 38.51 s | HTTP 200 / 200 | 1.95 (incl. prefill) | 431.73 ms / `true` | 10,264 | 26,891.3 | **PASS** |
| 8192 | 26.49 s | HTTP 200 / 200 | 11.45 (warm weights) | 452.25 ms / `true` | 10,364 | 26,059.4 | **PASS** |
| 16384 | 41.27 s | HTTP 200 / 200 | 5.90 | 373.52 ms / `true` | 10,564 | 26,343.6 | **PASS** |

- **Concurrency (`1 / 2 / 4` clients at `ctx=8192`):** `100%` HTTP 200, `0` cross-session leaks, `VRAM <= 10,374 MiB`, `RAM <= 26.6 GiB` (`1`: `3.397 s`, `2`: `1.474 s`, `4`: `2.764 s`).
- **Hot Switching (`Qwen4 GGUF -> q35_4b.qwn CUDA -> Qwen4 GGUF`):** HTTP `200` across all reloads and inferences (`vram_q35_mib=4670`).
- **Unload, Shutdown & Restart:** `/v1/qwanto/unload` returned VRAM to **`0 MiB`**; fresh cold Gateway boot with `--backend llama-cpp` succeeded (`HTTP 200` health + inference). **Phase F Verdict: `PASS`**.

---

## Final Post-Edit Regression Gate

- **CUDA Unit & Kernel Build/Tests (`run_cu_tests.bat`):** `3/3` PASS (`HyperVSQ-2 ABI v1`, `CUDA Q8 KV max_abs_error=1.1920929e-07`, `CUDA Q8_0/Q4_0 GEMV`), exit `0`.
- **Windows Native C Suite (`python c/tools/build_and_run_c_tests.py`):** `23/23` PASS (`test_i4_acc512` runtime-skipped on non-AVX-512 Windows clang build), exit `0`.
- **WSL Native C Tests (`wsl make -C c test-c`):** `21/21` PASS (`test_i4_acc512: ok`, `idot avx512-vnni: ok`, `test_uring: ok`; `compat_direct` skipped on POSIX), exit `0`.
- **Python Test Suite (`python -m pytest c/tests/ -q`):** **`341 passed, 17 skipped`** (`0` failed), exit `0`.
- **Hygiene, Link & Workflow Checks:** `audit_secrets.py` (`963` files clean, exit `0`), `check_doc_links.py` (`60` Markdown files OK, exit `0`), `check_release_workflow.py` (`exit 0`).
- **Tracked Modified Files:** Only [`c/cuda/qwn_hypervsq2_cuda_abi.cu`](c/cuda/qwn_hypervsq2_cuda_abi.cu) (`git diff --stat`: `1132 insertions(+), 81 deletions(-)`).

---

## Known Limitations

1. **24-Hour Soak Unexecuted:** Only a 120.01 s continuous soak was run in this session; an automated 24-hour runner must pass before GA promotion.
2. **Granite-1B Near-Tie Top-1 Sensitivity:** On synthetic random IDs (`PREFILL_IDS 2048`), an AVX2 Top-1 margin of `0.00286` swapped rank 1 & 2 vs CUDA. Real English greedy decode and PPL (`512/2048/4096`) match CPU cleanly.
3. **Cold 4.8 GB `.qwn` SHA-256 Startup Latency:** Single-threaded C SHA-256 (`64 KiB` reads) over `q35_4b_hf_q8_0.qwn` (`4.48 GiB`) takes `~128 s` when OS disk cache is cold (e.g., after `Qwen4-35B` evicts standby pages), so clients invoking `/v1/qwanto/load` on 4B+ `.qwn` models after RAM eviction should use a `>= 180–300 s` timeout.
4. **No Automatic Mid-Request Child Respawn on Crash:** Killing `qwnrun.exe` returns a clean fail-closed `HTTP 500` (`engine_error`); recovery requires `POST /v1/qwanto/load` (or process restart).
5. **Single-Slot CUDA Concurrency Policy:** `EnginePool` intentionally refuses `--kv-slots > 1` on CUDA to avoid duplicating weights in VRAM; parallel clients serialize cleanly through `GenerationScheduler`.
6. **Release Scope Exclusions:** Signed binaries/installers, Apple macOS physical hardware verification, and blocked `4B_hyper_vsq2.qwn` remain out of scope and blocked for GA.
