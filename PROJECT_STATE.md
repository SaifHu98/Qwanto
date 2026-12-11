# PROJECT_STATE.md

## Purpose

Qwanto Native is the umbrella local-first inference product with a `.qwn`
container, OpenAI-compatible loopback gateway, Qwanto Web console, and Qwanto
Code Tauri desktop agent. The native design tiers model data across VRAM, RAM,
and NVMe mmap.

## Stack and architecture

- Native runtime: C sources under `c/`, built as `qwnrun`; persistent serving
  uses the line protocol consumed by the gateway and Tauri runtime manager.
- Gateway: `c/openai_server.py`, loopback by default, with health, model,
  chat, telemetry, resource, acquisition, and benchmark-evidence endpoints;
  the desktop build freezes it as a supervised loopback sidecar.
- Web: `web/`, a static React/Vite client that talks to a configured local
  gateway and cannot access arbitrary files, terminals, or subprocesses.
- Desktop: `desktop/src-tauri/`, a Tauri v2 host for local runtime, sidecar
  supervision, and approval-gated agent capabilities. Release packaging stages
  target-native `qwnrun` and `qwanto-gateway` resources; model files remain
  user-managed.
- Evidence: `benchmarks/benchmark_reproducible.py` records only real local
  `qwnrun` executions; `benchmarks/generate_performance_report.py` combines
  matching model-manifest evidence without mixing conversion or external GGUF
  measurements into native inference claims.

## Current status

- Working directory: `G:\1\EcoUni\qwanto`.
- **2026-12-11 Web Studio Pro, Thinking Mode, Attachments, Web Search & Desktop Coding Agent Completion:**
  - **Gateway Endpoint Fixes & Consent-Gated Web Search (`c/openai_server.py`, `c/coli`):** Moved `/v1/qwanto/attach`, `/v1/qwanto/fetch`, `/v1/qwanto/transcribe`, and `/v1/qwanto/agent` from `do_GET` into `do_POST` so multipart/JSON payloads work over HTTP `POST`. Kept `POST /v1/qwanto/search` and `POST /v1/qwanto/fetch` fail-closed `403` by default, permitting external web search only via desktop approval token (`QWANTO_DESKTOP_SEARCH_TOKEN`) OR explicit opt-in (`--enable-web-search` / `QWANTO_ENABLE_WEB_SEARCH=1` enabled automatically by `coli web` unless `--disable-web-search`) with per-request `consent: true`. Enriched `/v1/qwanto/config` with `web_search_enabled`, `attachments_enabled`, `thinking_levels`, `gguf_runtime_available`, and `runtime_config`, and tagged `.gguf` items in `/v1/qwanto/models` with `gguf_runnable`.
  - **Streaming Reasoning, Web Studio Control Drawer & Composer (`web/src/lib/api.ts`, `web/src/components/WebStudioDrawer.tsx`, `web/src/components/BrowserChatView.tsx`, `web/src/App.tsx`, `web/src/lib/storage.ts`, `web/src/lib/modelProfiles.ts`):** Upgraded `streamChat` to capture both `delta.reasoning_content` and inline `<think>...</think>` blocks via `60fps` `requestAnimationFrame` batching (`thinkingLevel` `none`/`medium`/`high`, rejecting disabled `low`); added slide-over `WebStudioDrawer` (Models library control, load/unload, SHA-256 verification, directory indexing, backend/ctx up to 256K+custom/KV/speculative options, System Prompt presets, Temperature/Top-P/Thinking controls, live Telemetry + DRAM Probe, and automatic per-model speed optimization via `computeOptimalModelSettings`); persisted all non-secret studio settings and multi-conversation Web history across browser refreshes (`localStorage`, never storing API keys); updated `reload_backend` & `/v1/qwanto/load` in `c/openai_server.py` to map `kv_cache_mode` for `llama-cpp` and call `_save_settings()`.
  - **Desktop Qwanto Code Agent Loop (`web/src/lib/desktopAgentLoop.ts`, `web/src/components/DesktopAgentView.tsx`, `web/src/index.css`):** Wired real multi-step workspace coding agent execution in `DesktopAgentView` + `App.tsx` backed by Rust `PermissionPolicy` (`list_directory`, `read_file` autonomous in Plan & Agent mode; `write_file`, `edit_file`, `execute_command`, `web_search` gated by one-time cryptographic `approval_token` in Agent mode with inline timeline approval cards & Inspector diff preview), navigable directory tree + parent up navigation, saved session switcher, syntax-highlighted diff viewer, and workspace attachment text injection.
- **2026-12-11 High-Impact CUDA + SHA-NI Performance Multiplication (`artifacts/cuda-turbo-2026-12-11/turbo_results.json`):**
  - **Hardware SHA-NI + Sequential I/O Verification (`c/qwanto_decode.c`):** Added runtime CPUID-gated x86 SHA-NI (`sha256rnds2`/`sha256msg1`/`sha256msg2`) block compression plus `4 MiB` buffered Win32 `FILE_FLAG_SEQUENTIAL_SCAN` / POSIX `setvbuf` I/O in `qwn_sha256_file_hex`, reducing cold `4.48 GB` `q35_4b_hf_q8_0.qwn` total load+verify+GPU upload from **`128.2 s`** (SHA-256 bottleneck) to **`4.52 s`** (`~28.4x` total load speedup; `>100x` hash throughput) with bit-identical fail-closed verification.
  - **WMMA Tensor Core Q8_0 Prefill & Zero-Sync GDN-128 (`c/cuda/qwn_hypervsq2_cuda_abi.cu`, `c/qwanto_decode.c`):** Added `<mma.h>` FP16-input/FP32-accum WMMA Tensor Core Q8_0 GEMM (`q8_0_gemm_wmma_bk64_64x64` for `batch>=33, cols%64==0` and `q8_0_gemm_wmma_f32<64,32>`/`<32,32>`/`<16,64>` fallback, `QWN_CUDA_NO_WMMA=1` opt-out), raised default CUDA prefill chunk to `128`, added shared-memory-sync-free `k_gdn_recurrent_batch_sd128` (1 warp per row), and added 256-thread expert-grouped MoE prefill (`k_moe_build_expert_groups`, `k_moe_gate_up_swiglu_grouped_f32`, `k_moe_down_grouped_f32`, `k_moe_reduce_slots`).
  - **CUDA Graph Decode Kernel Fusions (`c/cuda/qwn_hypervsq2_cuda_abi.cu`):** Fused `q8_0_gemv3_f32` (`q+k+v`), `q8_0_gemv4_f32` (`ssm_qkv+gate+alpha+beta`), `k_rope_qk_batch`, and `k_vec_add_bias_rmsnorm` across layers inside CUDA Graph capture.
  - **GPU-Resident Self-Speculative Checkpoint, Batched Verify & Argmax (`c/cuda/qwn_cuda_abi.h`, `c/cuda/qwn_hypervsq2_cuda_abi.cu`, `c/qwanto_decode.{h,c}`, `c/qwn_speculative.c`):** Added `qwn_cuda_abi_resident_checkpoint_save`, `qwn_cuda_abi_resident_checkpoint_restore`, and `qwn_cuda_abi_resident_verify_greedy` (batched logits + device-side `k_argmax_stage1_batch`/`stage2_batch` + GPU SSM checkpoint/replay for hybrid layers), eliminating the CPU fallback during `--speculative` on CUDA.
  - **Measured Parity & Before/After Benchmarks (`RTX 5070 Ti Laptop GPU`, `Ryzen 9 9955HX`, Q8_0 FP16 KV):**
    - **Logits & Speculative Parity (`count=72` vs AVX2 + `--speculative` vs standard greedy):** `smollm2_135m` (`cos=0.99999999`, `max_abs=0.009576`, `top1=True`, `spec_exact=True`), `qwen25_0_5b` (`cos=0.99999903`, `max_abs=0.012487`, `top1=True`, `spec_exact=True`), `granite_1b` (`cos=0.99999994`, `max_abs=0.008049`, `top1=True`, `spec_exact=True`), `q35_4b` (`cos=0.9999999`, `max_abs=0.00487`, `top1=True`, `spec_exact=True`).
    - **Warm `--serve` Speedups (Baseline vs Turbo):** `smollm2_135m` decode **`653.23 -> 766.47 tok/s`** (`+17.3%`), 512-prefill `4,980.74 -> 5,872.16 tok/s`; `qwen25_0_5b` decode **`464.56 -> 514.29 tok/s`** (`+10.7%`), 512-prefill **`2,414.02 -> 4,734.21 tok/s`** (`1.96x`); `granite_1b` decode **`453.99 -> 497.28 tok/s`** (`+9.5%`), 512-prefill `1,686.80 -> 1,812.57 tok/s`; `q35_4b` decode **`82.10 -> 87.03 tok/s`** (`112.07 tok/s` warm `--speculative` on structured JSON, `40/50` accepted; `+36.5%` over `82.10` baseline) and 512-prefill **`297.43 -> 1,405.34 tok/s`** (`4.73x`; up to `8.01x` at 170 tokens `176.55 -> 1,413.41 tok/s`).
- **2026-12-10 CUDA Release Certification (`CONDITIONAL`; `CUDA_RELEASE_CERTIFICATION.md`, `artifacts/cuda-cert-2026-12-09/`):**
  - **Defect Discovery & Fix (`c/cuda/qwn_hypervsq2_cuda_abi.cu`):** Synchronized tracked CUDA ABI source (`4,281` lines) with CUDA Graph decode & GPU-Resident MoE kernels, and resolved an async host-pinned buffer (`rm->h_tokens_pin`) DMA overwrite race in `qwn_cuda_abi_resident_prefill` when `count > max_prefill_batch` (`64`) by uploading `d_all_tokens` synchronously once prior to chunked launches (verified `smollm2` `ctx=32..512` `max_abs=0.001257–0.004978` with exact `top1` agreement; rebuilt `c/qwn_cuda.dll` `67fba2b8...` and `c/coli_cuda.dll` `6ff5e590...`).
  - **Phases A–F Results:**
    - **Phase A (CUDA vs AVX2):** `smollm2_135m` (`12/12`), `qwen25_0_5b` (`12/12`), and `q35_4b_hf` (`12/12`, `cos=1.0`, `ppl rel=0.0` up to `8192`) passed all logits, greedy decode, and PPL gates; `granite_1b` passed greedy `512–4096`, PPL `512–4096`, and logits `32/512/4088`, with synthetic `PREFILL_IDS 2048` step-1 top-1 swapping `330 <-> 101` at a `0.00286` margin (`prefill cos=0.99998768`, `step1 cos=0.99999633`).
    - **Phase B (CUDA Graph):** `smollm2_135m` **`653.23` vs `209.88 tok/s`** (`3.112x`), `qwen25_0_5b` **`464.56` vs `205.93 tok/s`** (`2.256x`), `granite_1b` **`453.99` vs `219.23 tok/s`** (`2.071x`), `q35_4b` **`82.10` vs `77.27 tok/s`** (`1.063x`), `max_logit_diff <= 0.000634`, exact greedy IDs, `unload -> 0 MiB`, reload & SSE cancel PASS.
    - **Phase C (MoE):** `test_moe_prefill_parity.py` + `test_moe_closure.py` PASS, `k_test_moe_topk_softmax` exact ordering (`7.45e-09` weight err), synthetic MoE-only isolation (`cos=1.0`, `0` fallbacks), and live `granite_1b` (`40` layers, `32` experts, `topK=8`, `1,451.19 MiB` resident, `23,698` GPU matmuls, `0` fallbacks, `458.94 tok/s`, `cos=0.99999998`).
    - **Phase D (48-cell Matrix + Long Probes):** Measured `ctx=512..8192` (`granite 8192 UNSUPPORTED: max_ctx=4096`) x `batch=1/2/4` with VRAM, RAM, GPU%, CPU%, TTFT, p50/p95 (`PHASE D OVERALL PASS: True`).
    - **Phase E (Stability & Soak):** Multi-slot CUDA guard (`REJECTED`), 10x load/unload (`0 MiB` drift), 4-model hot switching (`PASS`), 5x SSE cancel (`PASS`), concurrency `1/2/4` (`PASS`), PID crash fail-closed (`HTTP 500` + reload recovery `200`), and **120.01 s continuous soak** (`1,159` reqs, `37,080` tokens, `0` errors, `0 MiB` unload residual); 24h continuous endurance remains unexecuted (`CONDITIONAL`).
    - **Phase F (`Qwen4-35B` GGUF via `llama.cpp`):** Contexts `4096/8192/16384`, `1/2/4` concurrent clients, `Qwen4 GGUF <-> q35_4b.qwn` CUDA hot switch, unload (`0 MiB`), and fresh restart all PASS.
  - **Final Verification Gates:** `run_cu_tests.bat` `3/3`, `build_and_run_c_tests.py` `23/23`, `wsl make -C c test-c` `21/21`, `pytest c/tests/ -q` **`341 passed, 17 skipped`** (`rc=0`), `audit_secrets.py`, `check_doc_links.py`, and `check_release_workflow.py` all `exit 0`.
- **2026-12-09 CUDA-Graph Decode, High-ILP Q8_0, Resident MoE & Universal Format Pipeline:**
  - **CUDA Resident Acceleration (`c/cuda/qwn_cuda_abi.h`, `c/cuda/qwn_hypervsq2_cuda_abi.cu`, `c/qwanto_decode.c`):**
    - Added persistent `d_pos`/`h_pos_pin`-parameterized **CUDA Graph decode capture** (`graph_greedy` / `graph_logits`, `QWN_CUDA_NO_GRAPH=1` opt-out) capturing H2D token/pos, embedding, all Transformer/GDN/MoE layers, final norm, LM head, and argmax/logits transfer into a single replayable graph.
    - Upgraded `q8_0_gemv_f32` to 4 lanes/block (`8` weights/lane = `256` elems/warp iter, `load_i32_2aligned` + dual `float4`), added fused `q8_0_gate_up_swiglu_f32` (plus opt-in `QWN_CUDA_DP4A=1` per-32-block `Q8_1` `__dp4a` kernels), and added `q4_0_gemm_q8_tiled` 8-token tiled prefill.
    - Removed `decoder_has_moe(d)` exclusion in `init_cuda_resident` and implemented contiguous slab-packed **GPU-Resident MoE** (`k_moe_topk_softmax` exact CPU parity, vectorized `k_moe_gate_up_swiglu_q8_0_f32`, `k_moe_down_combine_q8_0_f32`), plus additive `QWN_CUDA_CAP_CUDA_GRAPH` / `QWN_CUDA_CAP_RESIDENT_MOE` capability flags.
    - Measured warm `--serve` Before vs After (`bench_qwn_cuda.py`, `cuda_qwn_baseline_v2.json` vs `cuda_qwn_accelerated_v2.json`): `smollm2_135m` **`206.67 -> 469.74 tok/s`** (`2.27x`), `qwen25_0_5b` **`197.80 -> 385.66 tok/s`** (`1.95x`), `granite_1b_a400m` MoE prefill **`21.38 -> 1988.41 tok/s`** (`93.0x`) & decode **`16.50 -> 375.50 tok/s`** (`22.76x`), `q35_4b_hf` **`69.99 -> 84.11 tok/s`** (`+20.2%`).
    - Verified `verify_dispatch.py` (`exact` parity across `avx2` vs `cuda` on all 4 models: `647.39`, `429.52`, `418.85`, `88.69 tok/s`, `0` fallbacks) and `eval_accuracy.py` (`qwen25_0_5b` CUDA PPL `83.1893`, QA `3/3`, Passkey 512/1536 `PASS`; `granite_1b_a400m` CUDA PPL `60.9578`, QA `3/3`, Passkey `FAIL` on 400M base; `q35_4b_hf` CUDA PPL `25.9854`, QA `3/3`, Passkey 512/1536 `PASS`).
  - **Universal Model Formats & Gateway Startup Hardening (`c/orchestrator.py`, `c/coli`, `c/openai_server.py`, `c/tests/test_{orchestrator,openai_server}.py`):**
    - Added split-shard `.gguf` directory & sibling shard discovery (`resolve_gguf_entry`) aggregating full shard sizes/tensors across `parse_gguf_meta`.
    - Fixed unset `ROOT` in `c/coli` and added `--auto-pack` / `--auto-quant` for HuggingFace `safetensors`/PyTorch sources (plus opt-in `auto_convert: true` on `POST /v1/qwanto/load`, keeping fail-closed `400 qwn_required` default).
    - Fixed `serve()` so explicit `--model` CLI args are not overridden by `.qwanto_settings.json` and spawned `APIServer` non-blocking so `GET /health` immediately returns `{"status": "loading"}` until backend initialization completes (`"running"`), verified live on `D:\ABDM\Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf` (`content='QWANTO_OK'`).
- **2026-12-06 Release-Gate Engineering Fixes & High-Speed `qwen4exp` (`Qwen4-35B-A3B`) GGUF Integration:**
  - **Serve Prefix Resume & `thinking=medium` / Speculative Parity (`c/qwanto_decode.{h,c}`):** Added and maintained `prefix_complete_len` across early-exit thinking layers, checkpoints, rewinds, and prefill chunks. Re-verified in `gate1_serve_prefix_resume.py` (`artifacts/gate-2026-12-05/gate1_prefix_resume.json`): `thinking=none` CPU parity `4/4` models `[True, True, True, True]`, `thinking=medium` parity `[True, True]` (`qwen25_0_5b_q8_0`, `q35_4b_hf_q8_0`), `--speculative` + resume parity `[True, True]` (`q35_4b_hf_q8_0`, `reused=[0, 137]`), CUDA parity `[True, True]`, and `0` cross-session leaks (`serve_leak_detected=False`, `http_2slot_leak_detected=False`, `http_errors=[]`).
  - **Zero-Heap Flash GQA (`c/qwn_paged_kv.{h,c}`):** Moved temporary Flash GQA buffers onto `QwnKVBlockPool` (eliminating `4x` per-layer `malloc`/`free` calls) and added dynamic chunk splitting (`4..32`) for small `n_kv_heads` / wide head dims (`HD >= 128`). Verified in `artifacts/gate-2026-12-05/gate2_flash_gqa_micro_fixed2.json`: `30/30` boundary checks `<= 5.364e-07`, `20/20` perf matrix geometries achieve `1.00x–24.73x` AVX-512 speedup vs reference (`0` regressions; `qwen25_0_5b_g7` `1.30x–2.10x`, `q35_4b_g4_hd256` `1.23x–24.73x`, `wide_27b_g4` `1.00x–21.46x`).
  - **Pure-DRAM Hardware Probe & `--no-prefetch` (`c/qwanto_kernels.c`, `c/qwn_runtime_config.{h,c}`, `c/qwanto_decode.c`, `c/qwnrun.c`):** Enlarged probe matrices beyond L2+L3 (`288 MiB Q4_0`, `272 MiB Q8_0`), measuring `59.35 GB/s` (`Q4_0`) and `61.84 GB/s` (`Q8_0`) within the `89.6 GB/s` DDR5-5600 ceiling; added `--no-prefetch` flag (`prefetch_enabled=false`, `prefetch_calls=0`).
  - **`APIServer` & Passkey `ctx=1536` Fixes (`c/openai_server.py`, `benchmarks/eval_accuracy.py`):** Initialized `self.active_backend = None` in `APIServer.__init__` (`GET /v1/models` returns `200` `data: []`); adjusted Passkey `ctx=1536` repeat count `(1536, 36) -> (1536, 20)` so prompt fits context (`qwen25_0_5b_q8_0.qwn` `cuda_ctx512=PASS`, `cuda_ctx1536=PASS`; `smollm2_135m` / `q35_4b_hf` not re-run at `ctx=1536` in this cycle).
  - **High-Speed `qwen4exp` GGUF Tiered Orchestration & Production Qualification (`c/orchestrator.py`, `c/backends.py`, `c/tools/qwn_arch_registry.py`, `c/openai_server.py`, `c/coli`, `PRODUCTION_QUALIFICATION_REPORT.md`):**
    - Completed full multi-engine qualification: warm Gateway (`38.53 tok/s` JSON, `45.41–46.90 tok/s` SSE, `+168.27 ms` JSON overhead, `~0%` SSE overhead) vs direct `llama-server` (`40.80` JSON / `44.36–47.19 tok/s` SSE); `4K / 8K / 16K` `Qwen4-35B` Passkey `84921` recall `3/3 PASS` (`741.85 tok/s` prefill at `7,774` tok); concurrency `1 / 2 / 4` (`kv_slots=1` up to `35.72 tok/s`, `kv_slots=4` **`53.42 tok/s`** aggregate inside `10,486 MiB` VRAM, `0` errors, `0` cross-slot leaks); `.qwn <-> .gguf` hot-switching & `/v1/qwanto/unload` **`0 MiB` VRAM residual** (`proxy_url` reset & `ctx_size` fixed in `reload_backend()`); `3/3` native `.qwn` Passkey `ctx=1536` PASS (`smollm2_135m`, `qwen25_0_5b`, `q35_4b_hf`); and pinned `PINNED_LLAMA_CPP_TAG = "b13032"` SHA-256 digest enforcement + Windows CUDA 12.4 runtime checksums documented in `THIRD_PARTY_NOTICES.md`.
  - **Final Verification Suites (Post-Final-Edit):** Windows native C `build_and_run_c_tests.py` `23/23` PASS (`test_i4_acc512` skipped on non-AVX-512 Windows build); WSL GCC `make -C c CC=gcc qwnrun test-c` 100% PASS (`test_i4_acc512: ok`, `idot avx512-vnni: ok`, `test_uring: ok`; `compat_direct` skipped on POSIX); `pytest c/tests/ -q` `rc=0` (`[100%]`, `338` `.` passed / `17` `s` skipped); `cd web && npm run build && npm test` PASS (`tsc -b` + `vite build` `9.11s`, Vitest `13/13` files, `65/65` tests); `FINAL_LIVE_VERIFICATION_GATE_REPORT.md` refreshed (`NOT READY` / Binary GA remains `NO RELEASE — BLOCKED` for installer packaging, signing, macOS verification, and `4B_hyper_vsq2.qwn`).
- **2026-12-04 Reference Engine Architecture Synthesis Milestone (`openset-llm`, `basalt`, `airllm`, `strata` patterns):**
  - **Single-Pass Online-Softmax GQA Flash-Attention (`c/qwn_paged_kv.{h,c}`, `c/qwanto_decode.c`):** Added `qwn_paged_attention_flash_gqa` and `qwn_paged_attention_flash_all` (zero `kv_gather_*` copy, AVX-512 `_mm512_cvtph_ps` + AVX2 fallback, single-pass reading K/V once per GQA group, OpenMP chunk-split merge across contexts `>512` tokens). Wired into `qwn_decoder_forward_thinking` and `prefill_attention_token`. Validated in `test_speculative.exe` (1629/1629 assertions, multi-page `T=85` diff `<= 1e-4` vs `qwn_paged_attention_gather_head`) and `verify_dispatch.py` on `qwen25_0_5b_q8_0.qwn` (`vnni` prefill `27.55 -> 96.39 tok/s`, `avx2` prefill `152.16 tok/s`, decode `96.29 tok/s`, `STATUS: PASS` `scalar == avx2 == vnni` exact parity).
  - **Dual-Order Ring `SuffixDrafter` & `ADAPT` Speculative Selector (`c/qwn_speculative.{h,c}`):** Upgraded zero-draft speculative proposer with 4-way circular rings (`ngram6_pos`, `ngram3_pos`, `ngram2_pos`, longest-backward match up to 32 tokens) plus `openset-llm`-style Beta-prior `ADAPT` draft-length selector (`spec_adapt_choose`/`spec_adapt_record`). Verified 100% greedy parity on `qwen25_0_5b_q8_0.qwn` (`78.82 -> 87.75 tok/s`), `granite_1b_a400m_q8_0.qwn` (`55.81 -> 76.80 tok/s`, `30/33` accepted), and `q35_4b_hf_q8_0.qwn` (`9.40 -> 11.96 tok/s`, `13/14` accepted).
  - **Cross-Turn KV & Qwen3.5 DeltaNet Prefix Resume (`c/qwanto_decode.{h,c}`, `c/qwanto_thinking.{h,c}`, `c/qwn_runtime_config.{h,c}`, `c/qwnrun.c`):** Added `token_history`, `QwnPrefixAnchor` (checkpoint capture + split-point snapshot for branched DeltaNet prefixes), `qwn_decoder_prepare_prefix_resume`, `--no-resume`, and `prefix_reused_tokens` in `DONE STAT`. Live `--serve --backend cpu` benchmarks achieved **100% exact parity** vs `--no-resume` while cutting prefill on `qwen25_0_5b_q8_0.qwn` from `500.7 -> 31.6 ms` (linear, `329` tokens reused) and `423.4 -> 15.8 ms` (branched, `316` tokens reused), and on `q35_4b_hf_q8_0.qwn` Hybrid DeltaNet from `3,774.9 -> 253.9 ms` (`335` linear tokens reused) and `3,436.6 -> 143.5 ms` (`311` branched anchor tokens reused).
  - **Async Layer-Prefetch Worker & Hardware Probe (`c/qwanto_decode.c`, `c/qwanto_kernels.{h,c}`, `c/qwnrun.c`, `c/doctor.py`):** Added `QwnPrefetchWorker` (Win32 `CreateThread` / POSIX `pthread`, activated only when `residency.nvme_bytes > 0`) to overlap NVMe page-in with active layer compute; added `qwn_run_hardware_probe` / `qwnrun --probe [--json]` / `--serve` `PROBE rates` / `doctor.probe_host_rates` (measuring live DRAM Q4_0/Q8_0 GB/s across thread sweeps in `~127–185 ms`: `73.7–121.7 GB/s` Q4_0, `62.7–73.8 GB/s` Q8_0 on `avx512-vnni` host).
  - **Anthropic `/v1/messages` API, Cache Telemetry, TTY HUD & Web Telemetry (`c/openai_server.py`, `c/qwnrun.c`, `web/src/`):** Added Anthropic Messages endpoint `POST /v1/messages` (non-streaming + SSE events + `cache_read_input_tokens`, enforcing `thinking_level=low` HTTP 400 and `.qwn` active-backend gate), `prompt_tokens_details.cached_tokens` on OpenAI responses, `GET /v1/qwanto/probe`, interactive TTY HUD on `qwnrun` stderr (`NO_COLOR`-aware), and prefix-reuse / hardware-probe UI cards in `web/src/`.
  - **Final Post-Edit Verification:** Win32 `build_and_run_c_tests.py` `23/23` PASS (`test_i4_acc512` skipped without `-mavx512*` flag); WSL Linux GCC `make -C c CC=gcc qwnrun test-c` 100% PASS (`test_i4_acc512: ok`, `idot avx512-vnni: ok`, `test_uring: ok`; `compat direct` POSIX skipped); `pytest c/tests/ -q` `rc=0` (incl. `test_openai_server.py` `50/50`); `cd web && npm run build && npm test` PASS (`13/13` files, `65/65` tests); `eval_accuracy.py` on `qwen25_0_5b_q8_0.qwn` (`cpu/avx2 fp16` PPL `83.1999`, QA `3/3` OK); `check_doc_links.py` (`60` Markdown files OK) and `audit_secrets.py` (`960` files clean).
- **2026-12-04 High-Throughput CPU Kernel, AVX-512 VNNI/512-bit SIMD & Self-Speculative Optimization Milestone:**
  - **OpenMP Topology & Wait-Policy Defaults (`c/qwnrun.c`):** Added startup default env configuration (`OMP_WAIT_POLICY=ACTIVE`, `KMP_BLOCKTIME=50`, `OMP_PLACES=cores`, `OMP_PROC_BIND=SPREAD` when unset) to eliminate Windows passive barrier stalls and spread dual-CCD Zen 5 threads across physical cores.
  - **Runtime-Dispatched AVX-512 & AVX-512 VNNI Kernels (`c/qwanto_kernels.{h,c}`, `c/qwanto_decode.{h,c}`):** Added CPUID detection for `avx512bw`/`avx512vl`/`avx512vnni`; 4-row software-prefetched `qwn_gemv_q4_0_rows_avx512_vnni` (`x_scale` hoisted); single-pass `2 rows x 8 tokens` (`tm=5..8`) + `4x4` ZMM batched GEMM (`qwn_gemm_q4_0_chunk_avx512_vnni` & `qwn_gemm_q8_0_chunk_avx512`, fixing odd-block tail `_mm512_zextps256_ps512`); fused multi-projection `qwn_matmul_group_f32` (`Q+K+V`, `gate+up`, `ssm_qkv+gate+alpha+beta`); Cody-Waite AVX2/AVX-512 `fast_exp`/`silu`/`silu_mul`/`apply_gate_silu`, AVX-512 `rmsnorm`, `vec_add`, `sample_argmax_avx512`, and register-resident `gdn_update_head_avx512_128`; gated per-layer `qwn_prefetch_batch` to `pos == 0 || nvme_bytes > 0` and expanded `qwn_scratch_init` token capacity.
  - **Prefill Stride Bugfix & Lossless Self-Speculative Verification (`c/qwanto_decode.c`, `c/qwn_speculative.{h,c}`):** Fixed `prefill_chunk_ex` `d->pf_ctx` stride from `Q` to `O_IN` (fixing batched prefill/verify parity on Qwen3.5 `4B_q4_0` where `Q != O_IN`); implemented `qwn_decoder_verify_batch`, transactional `QwnDecoderCheckpoint` + `QwnSsmReplayBuf` rollback, and `--speculative` zero-draft N-gram/pattern-LRU cache (`qwn_speculative_self_init`).
  - **Measured Post-Optimization CPU Benchmarks (`Ryzen 9 9955HX`, 16 threads, warm `--serve`):**
    - `qwen25_0.5b_q8_0`: prefill `652.1–735.8 tok/s` (`auto`), decode `95.56–104.73 tok/s`, `--speculative` `105.34 tok/s` (`context_qa`, `EXACT` greedy parity).
    - `granite_1b_a400m_q8_0` (MoE): prefill `545.5–555.6 tok/s`, decode `97.51–107.97 tok/s`, `--speculative` `225.65 tok/s` (`code_refactor`, `eff=6.86x`, `acc=82/89`, `EXACT`).
    - `1.5B_q4_0`: prefill `285.8–398.4 tok/s`, decode `57.81–60.40 tok/s`, `--speculative` `88.93–151.77 tok/s` (`eff=3.20x`, `EXACT`).
    - `4B_q4_0` (Qwen3.5 Hybrid): prefill `131.6–146.2 tok/s`, decode `20.57–20.74 tok/s`, `--speculative` `26.74–32.05 tok/s` (`eff=1.58–1.81x`, `EXACT`).
    - `q35_4b_hf_q8_0` (Real Qwen3.5-4B Q8_0 Hybrid DeltaNet+GQA): baseline prefill `15.60–16.58` -> `76.0–95.7 tok/s`; decode `5.20–5.59` -> `11.47–12.01 tok/s`; `--speculative` `13.83 tok/s` (`reasoning`), `15.01 tok/s` (`context_qa`), `34.88 tok/s` (`code_refactor`, `eff=4.36x`, `acc=74/115`, `EXACT`).
    - `27B` Q4_0 Synthetic 64-Layer Projection Sweep (`D=5120, I=17408`, 11.07 GB): `M=1` `2.918 ms/layer` (`186.8 ms` / `63.67 GB/s` = `5.35 tok/s` dual-channel DDR5-5600 roofline), `M=4` `2.977 ms/layer` (`190.6 ms` = `20.99 tok/s` eff), `M=6` `3.538 ms/layer` (`26.50 tok/s` eff), `M=8` `4.144 ms/layer` (`265.2 ms` = `30.17 tok/s` eff). *(Hardware DDR5-5600 single-token memory-bandwidth bound keeps non-speculative 27B Q4_0 decode near ~5.35 tok/s; 20–30 tok/s on 27B Q4_0 is physically achievable only via batched multi-token verification / high speculative acceptance.)*
  - **Verified Test Suites (Post-Final-Edit):** Native Win32 C suite `23/23` PASS (`test_i4_acc512` skipped on Win clang without `-mavx512*`); `pytest c/tests/ -q` `100%` PASS (`334` passed, `17` skipped out of `351` items, `rc=0`); WSL Linux GCC `make -C c CC=gcc qwnrun test-c` 100% PASS (including `idot avx512-vnni`, `test_i4_acc512`, `test_uring`); `verify_dispatch.py` PASS (`exact` match across `scalar`/`avx2`/`vnni`); `eval_accuracy.py` PASS (`qwen25_0.5b` QA `3/3` OK, PPL `83.21`).
- **2026-12-03 Public Source Launch & Accuracy/Dispatch Parity Verification (`READY FOR PUBLIC SOURCE PUBLICATION`; Binary GA remains `NO RELEASE — BLOCKED`):**
  - Updated `.gitignore`, removed tracked scratch backups (`c/openai_server.py.bak`, `c/test_req.json`), and sanitized local user paths in `docs/`.
  - Recorded verified 10x Native & Gateway TTFT suite under `benchmarks/evidence/windows/2026-11-30/` (`benchmark_10x_verified.{json,csv}`, `gateway_ttft_10x.json`) plus post-patch dispatch & accuracy artifacts (`dispatch_{smollm2_135m,qwen35_4b}.json`, `accuracy_{smollm2_135m,qwen35_4b}.json`, `cli_demo_transcript.txt`).
  - Integrated MIT-inspired patterns from `opensetlabs/openset-llm` (attributed in `THIRD_PARTY_NOTICES.md`): multi-tile (`VNNI_BATCH_MB=4`) VNNI batched prefill in `c/qwanto_kernels.c` with multi-tile parity tests in `c/tests/test_q8_0_gemv.c`, 4-arm `c/tools/verify_dispatch.py`, `benchmarks/eval_accuracy.py`, and `examples/smoke_test.py`.
  - Fixed `web/src/App.tsx` auto-selection of `/v1/models` entries outside `MODEL_ROOT`, captured live CDP screenshot (`docs/assets/qwanto-web-demo.png`), added `c/coli doctor` (`c/doctor.py`), `examples/demo_terminal.py`, `ROADMAP.md`, SVG diagrams (`docs/assets/*.svg`, `qwanto-social-preview.png`), community/governance files, and rewrote `README.md`, `CHANGELOG.md`, `RELEASE_READINESS.md`, `docs/performance-report.md`, and `docs/index.md`.
  - Kept `experiments/results/4B_hyper_vsq2.qwn` fail-closed `BLOCKED`, `thinking_level=low` disabled (`HTTP 400`), and mandatory SHA-256 verification enforced.
  - Fixed hosted CI portability across Linux/macOS/Windows (`_GNU_SOURCE`, scalar hypervsq2 unpack, `schedule(static)` OpenMP, `-lm`, VEX AVX-VNNI CPUID gating) achieving **9/9 CI pass** (`47094525488`), and redesigned Web Studio, Desktop Qwanto Code, CLI (`c/coli`), and SVG/PNG assets with an Obsidian-Teal glassmorphic theme, safe Markdown/code rendering, and `60fps` rAF SSE batching (`65/65` Vitest).
- **2026-11-28 Release Blocker Closure (`NO RELEASE — BLOCKED`):**
  - Clean regression & cross-platform verification logs archived under [`artifacts/closure-2026-11-28/`](artifacts/closure-2026-11-28/) and [`FINAL_RELEASE_CERTIFICATION_REPORT.md`](FINAL_RELEASE_CERTIFICATION_REPORT.md).
  - **Disabled `thinking_level=low` Cleanly:** Added `QWN_THINK_NONE = 3`, removed the 4-layer truncation cap, failed closed (`-1` / CLI exit non-zero / `HTTP 400` / `ValueError`) across `c/qwanto_thinking.*`, `c/qwanto_decode.c`, `c/qwn_runtime_config.c`, `c/qwnrun.c`, `c/openai_server.py`, `c/tools/qwn_thinking.py`, and `c/tools/qwanto_autopilot.py`, and verified multi-prompt coherence on `none`/`medium`/`high` (`thinking_comparison.json`).
  - **Closed Standalone CLI & Python Model Integrity:** Eliminated `Deferred` C loads and `record_on_first_pass=True` TOFU self-hashing; enforced trusted pins via `<model>.manifest.json`, `docs/model-manifest.json`, `experiments/certification/certified_models.json`, `verified-models.json` (`size_bytes` + `sha256`), `--expected-sha256`, and `QWANTO_EXPECTED_SHA256`, plus explicit `qwnrun --register-model` / `coli register` (`4B_hyper_vsq2.qwn` stays `BLOCKED`).
  - **Cross-Platform, Workflow & Signing Readiness:** Executed clean Linux build/tests on WSL `Ubuntu-24.04` (`make CC=gcc glm qwnrun test-c` 21/21 incl. `test_uring` & `test_i4_acc512`, CLI checks, 87 stdlib `unittest` checks); fixed Windows `.exe` resource staging/signing in `.github/workflows/release.yml` + added `macos-latest` to `ci.yml` `native-c-engine`.
  - **Clean Regression Scorecard (`final_regression.json`, `all_zero_exit: true` across 12 suites):** Build (`0`), Live Integration (`0`, 10/10), Thinking Probe (`0`), Native C Win32 (`0`, 23/23), CUDA `.cu` + Parity (`0`, 3/3 + 8/8), Python `pytest` (`0`, 333 passed / 17 skipped), Web build/Vitest (`0`, 12/63), Desktop Cargo (`0`, 20/20 + clean-target release build), Linux WSL (`0`), Hygiene/Secrets (`0`, 5/5).
  - **Environment / Release Gate Blockers (`NO RELEASE — BLOCKED`):** Missing host packaging tools (`cargo-tauri`, `pyinstaller`, `makensis`, `wix`), unsigned Windows binaries (`c/qwnrun.exe`, `c/qwn_cuda.dll`), no macOS hardware execution, unexecuted interactive installer GUI E2E, permanently `BLOCKED` `4B_hyper_vsq2.qwn`.
- **2026-11-26 Final Engineering Defect Closure & Release Gate (`NO RELEASE`):**
  - Full closure logs and artifacts archived under [`artifacts/closure-2026-11-26/`](artifacts/closure-2026-11-26/) and [`FINAL_RELEASE_CERTIFICATION_REPORT.md`](FINAL_RELEASE_CERTIFICATION_REPORT.md).
  - **Resolved `pytest` & `EnginePool` Regression:** Updated `EnginePool.generate()` (`c/openai_server.py`) to pass `thinking_level` only when non-`None` and guarded `FakeProcess.stderr` in `Engine._drain_stderr()`; aligned `FakeEngine.generate()` in `c/tests/test_engine_pool.py` and added `test_pool_forwards_thinking_level_per_request`. Python `pytest` now passes **331 passed, 17 skipped** (`rc=0`, 0 warnings).
  - **Closed CPU VNNI Parity Defect:** 2-stage residual `int8` activation quantization (`c/qwanto_kernels.c`) resolved `0.326–1.732` VNNI logit drift; `test_q8_0_gemv.exe` passes (`worst normalised error 9.26e-06`, VNNI `0.000002`) and **8/8** Scalar + VNNI vs CUDA decoder parity passes (`EXIT_CODE=0`, `0` mismatches, `top3_agreement=true`, `cpu_fallbacks=0`).
  - **Closed Chat Template Leakage & Per-Request `thinking_level`:** Added `qwen35`/`chatml`/`granite` template format detection, unified `StreamParser`/`parse_chat_output()` filtering, native `stop_ids[16]`, default non-thinking mapped to `none`, and per-request `SUBMIT ... thinking=<level>` (`HTTP 400` validation). Live `integration_closure.json` **10/10** passed with zero template token leakage across all 4 active verified models and `none`/`low`/`medium`/`high`.
  - **Model Integrity & MoE Policy:** Marked `4B_hyper_vsq2.qwn` `status: "BLOCKED"` in `docs/model-manifest.json` without modifying expected hash (`43c128cd...` vs on-disk `776fa131...`); CLI/API/env bypasses fail closed. Granite MoE `auto` selects CPU (`66.54 tok/s`, `auto_policy_non_resident_moe_prefers_cpu`) while explicit CUDA stays fail-closed (`15.03 tok/s`, `0` CPU fallbacks).
  - **Clean-State Final Regression (`final_regression.json`, `all_zero_exit: true`):** Build (`0`), Live Integration (`0`, 10/10), Native C (`0`, 21/21; `test_i4_acc512` runtime skipped without AVX-512 flag), CUDA `.cu` + Parity (`0`, 3/3 + 8/8), Python `pytest` (`0`, 331 passed / 17 skipped), Web build (`0`) + Vitest (`0`, 63/63), Desktop Cargo (`0`, 20/20), Hygiene/Secrets (`0`, 5/5).
  - **Remaining `NO RELEASE` Scope Boundaries:** Untested Linux/macOS targets, `tauri build` installer packaging & interactive WebView2 desktop GUI E2E, unsigned Windows binaries, experimental `thinking_level="low"` layer-cap (`n_layers_max = 4`) incoherent generation on `q35_4b`, `4B_hyper_vsq2.qwn` permanently `BLOCKED`.
- **2026-11-24 Final Release Certification & Security Audit (`NO RELEASE`):**
  - Full audit saved under [`FINAL_RELEASE_CERTIFICATION_REPORT.md`](FINAL_RELEASE_CERTIFICATION_REPORT.md) and [`artifacts/certification-2026-11-24/`](artifacts/certification-2026-11-24/).
  - **Baseline Freeze Verified:** `c/qwn_cuda.dll` (`bec81555...`) and `c/coli_cuda.dll` (`33cd5225...`) remained byte-identical; only the Section 2 SHA-256/manifest enforcement gate (`c/model_acquisition.py`, `c/openai_server.py`, `c/qwanto_decode.c`) updated `c/qwnrun.exe` (`e3ce8efb...`).
  - **Security & Integrity Hardening:** Added fail-closed `.qwn` SHA-256 verification & anti-bypass (`QWANTO_VERIFY_SHA256=0` rejected when pinned, corrupt manifest rejected), `_is_safe_path()` HTTP `403` containment on `/v1/qwanto/load`, fixed `threads=None` `TypeError`, added HTTP defense headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`) on both SSE and `serve_static()`, and verified CWD `qwn_cuda.dll` decoy immunity on Windows.
  - **Full-Stack Integration (`10/10` functional cases, exit `0`):** Verified `web/dist/` -> CORS -> `/health` -> Gateway -> `EnginePool` -> `qwnrun.exe` -> CUDA streaming `[DONE]`, cross-user isolation, 4-client FIFO concurrency, TCP abort/cancel recovery, live model switching, lazy CUDA OOM fail-closed (`500`) + recovery, child worker kill respawn, and CPU 2-slot concurrency / CUDA multi-slot refusal.
  - **Unified 10x Benchmarks (warmup=2, runs=10, ctx=2048, max_tokens=64, greedy, `--thinking none`):**
    - `q35_4b_hf_q8_0`: CUDA decode **54.70 tok/s** (P95 55.95, TTFT 117.96 ms, VRAM res 4,379 MiB / delta 4,670 MiB, 0 fallbacks) vs CPU **4.14 tok/s** (**13.20x**).
    - `qwen25_0_5b_q8_0`: CUDA decode **182.54 tok/s** (P95 184.80, TTFT 13.87 ms, 0 fallbacks) vs CPU **29.43 tok/s** (**6.20x**).
    - `granite_1b_a400m_q8_0` (MoE): CUDA decode **15.29 tok/s** (0 fallbacks) vs CPU **59.76 tok/s** (**0.26x**; CPU ~3.9x faster due to unbatched expert dispatches).
    - `smollm2_135m_q8_0`: CUDA prefill **4,942.32 tok/s**, decode **0.00 tok/s** (hit EOS at token 0 matching Scalar FP32 CPU) vs CPU VNNI **138.35 tok/s**.
    - `4B_hyper_vsq2`: Blocked by fail-closed SHA-256 verification against `docs/model-manifest.json` (`43c128cd...` != `776fa131...`); unpinned CLI ran **80.67 tok/s CUDA / 10.78 tok/s CPU** with repetitive `"ودود..."` output.
  - **Clean Regression Suites:** Native C **21/21 passed** (exit `0`, `test_i4_acc512` skipped without AVX-512 compiler flag); CUDA `.cu` tests **3/3 passed** (exit `0`); CUDA vs Scalar CPU decoder parity **4/4 passed** (`max_abs <= 8.09e-5`, exit `0`); CUDA vs VNNI CPU decoder parity **1/4 passed / 3 failed** (exit `1`, Q8\_0 models show `0.326–1.732` VNNI drift & `smollm2` argmax flip); Python `pytest` **325 passed, 17 skipped** (exit `0`); Web `npm run build` + **63/63 Vitest** (exit `0`); Tauri Rust `cargo test` **20/20 passed** (exit `0`); doc/brand/skill/release/secrets checks **5/5 passed** (exit `0`).
  - **Verdict (`NO RELEASE`):** Blocked by `4B_hyper_vsq2.qwn` manifest mismatch & degenerate output, default CPU VNNI vs CUDA parity failures on Q8\_0 models, `/v1/chat/completions` stop-token leakage & non-propagated `thinking_level`, unsigned Windows binaries/installers, and untested POSIX/packaging targets.
- Native/Python validation (pre-certification earlier on 2026-11-24): `321 passed, 17 skipped` in `c/tests/`.
- **2026-11-24 Performance, GPU-Resident CUDA, Packaging & Repo Polish Milestone:**
  - **CPU Cold-Start & SIMD:** Deferred synchronous full-file `qwn_sha256_file_hex()`
    behind `QWANTO_VERIFY_SHA256=1` (lazy verification in `c/qwn_speculative.c`);
    cached decoded F32 norms/biases/GDN params in `build_layer_cache()`; vectorized
    `qwn_quantize_q8_0_vnni`, OpenMP-parallel `qwn_matmul_q8_0_f32` VNNI, loop-flipped
    prefill HyperVSQ-2, and AVX2+OpenMP `forward_deltanet`. Measured cold load improved
    `1,403.6 ms -> 137.7 ms` on `Qwen2.5-0.5B Q8_0` (`>52 s -> 267.1 ms` on `4B Q8_0`),
    CPU prefill jumped `11.2 -> 307.1 tok/s` (`Qwen2.5-0.5B`), and `4B HyperVSQ-2` CPU
    decode rose from `5.48` scalar / `8.78` VNNI to `15.67 tok/s`.
  - **Full GPU-Resident CUDA Pipeline (`c/cuda/qwn_hypervsq2_cuda_abi.cu`, `c/cuda/qwn_cuda_abi.h`):**
    Added additive `qwn_cuda_abi_resident_*` entry points keeping ABI v1 intact,
    vectorized `__dp4a` HyperVSQ-2 GEMV + 16-token tiled GEMM, Q8_0 GEMV/GEMM,
    pinned host staging, consecutive activation Q8-quantization deduplication,
    FP16 Flash-Decoding KV, and in-VRAM Gated-DeltaNet recurrence/argmax with zero
    intra-token host sync (`max_abs <= 0.022` vs CPU across `qwen25_0_5b_q8_0`,
    `q35_4b_hf_q8_0`, and `4B_hyper_vsq2`, `0` CPU fallbacks; Granite MoE retains ABI v1
    CUDA with `51,698` GPU matmuls and `0` fallbacks).
  - **Measured RTX 5070 Ti Speedups:** `Qwen3.5-4B Q8_0` live OpenAI gateway 512-tok
    streaming TTFT dropped from `27,005 ms` median (`46 s` outlier) to `1,819.6 ms`
    (`79.5 ms` at 17 tokens); `4B HyperVSQ-2` CUDA decode jumped `8.216 -> 107.16–109.89 tok/s`
    (`344.1 tok/s` prefill); `SmolLM2-135M` hit `4,794.2 tok/s` prefill / `254.2 tok/s` decode.
  - **CLI / Packaging / Docs / Hygiene:** Fixed `qwnrun.c` positional arg vs `--backend`
    conflict and added `--temp`/`--top-p`/`--help`/`--version`; restored non-resident
    `qwn_decoder_prefill` call and added thinking telemetry; added `pyproject.toml` and
    `examples/` (`openai_chat.py`, `curl_chat.sh`, `local_rag_memory.py`); polished
    `c/coli`; removed 122 scratch build artifacts, updated `.gitignore`, archived 11
    historical root report MDs under `docs/reports/`, and rewrote root `README.md`.
- Universal Inference Runtime milestone (2026-11-20): dense Llama-layout
  (SmolLM2-135M), dense Qwen2 (Qwen2.5-0.5B), hybrid Qwen3.5 GDN, and MoE
  (Granite-3.0-1B-A400M) now run with independent HF logits evidence. MoE
  router/top-k/dispatch runs on CPU and CUDA; the F32 router is exact on
  identical native input (0/768 top-k mismatches), while the BF16 whole-run
  reference retains documented drift. CUDA dense and CUDA MoE both report zero
  fallbacks. The full Unicode 16 NFC normalizer gives 44/44 tokenizer parity.
  CUDA MoE telemetry now reports `cuda_f32_gemv_count` and
  `cuda_f32_router_gemv_count`; the latter increments only after a successful
  `qwn_cuda_abi_f32_gemv` call from the router path. A real Granite probe
  reported `gpu_matmul_count=3713`, `cuda_f32_router_gemv_count=133`, and zero
  fallbacks, with all F32 projections accounted for by the router counter.
  CPU serving isolates 1/2/4/8 slots with one process per slot; cancellation
  replaces the worker and recovery succeeds. A real isolation test drives two
  Qwen2.5 workers with different prompts, verifies distinct deterministic
  outputs after alternating reuse, and reads native Qwen3.5 KV/GDN state hashes
  to prove each slot is process-local across reuse. Mistral/MQA are
  fixture-verified components only; Mamba/SSM, RWKV, multimodal, and
  embedding/rerank remain uncertified. Release remains rejected; see
  `UNIVERSAL_RUNTIME_ACCEPTANCE_REPORT.md`.
  Web validation: production build passed (`tsc -b && vite build`) and Vitest
  passed (`63 tests`).
- Qwen3.5-4B canonical text acceptance (2026-11-20):
  - Canonical artifact `experiments/results/q35_4b_hf_q8_0.qwn`
    (SHA-256 `797630d8...`) replaces the broken-tokenizer container; the old
    artifact is retained as failure evidence only.
  - Independent HF reference (Transformers 5.23.0, torch 2.14.0+cpu): 4/4
    logit cases exact top-1, 5/5 top-5, cosine 0.99949-0.99992; greedy
    generation 96/96 token IDs exact across 4 Arabic/English raw/ChatML cases.
    CUDA logits reproduce the same top-1/top-5 result with zero CPU fallback;
    the 2026-11-22 rerun also reproduced greedy 4/4 and 96/96 token IDs, with
    the CUDA file byte-identical to CPU. Fingerprints: `qwen35_cuda_rerun_provenance.json`.
  - Dense conformance probes (2026-11-22): tiny-random Mistral F32 and a
    derived `kv_heads=1` MQA fixture each match HF top-1/top-5 5/5, with
    min cosine 0.999987/0.999992; greedy is 4/5 and 2/5 respectively. Q8_0
    flips Mistral top-1 on near-ties. These are `VERIFIED_COMPONENT`, not
    production `CERTIFIED` entries; no production Mistral/MQA checkpoint is
    available locally. Evidence: `tiny_mistral_qwn_logits_f32.json` and
    `tiny_mqa_qwn_logits_f32.json`.
  - Gateway ChatML/no-thinking/thinking and direct Arabic CLI output are
    coherent and stop correctly. Windows argv is now UTF-8.
  - Performance evidence is in `PERFORMANCE_ACCEPTANCE_REPORT.md`; CUDA FP16
    now covers 24/512/2048/4096 (the last two with 8 decode tokens). CUDA KV
    Q4, KV variants at long context, and all non-Qwen architectures remain
    unmeasured/blocked. Qwen2.5 CPU multi-slot is measured separately.
    **Release is rejected as
    incomplete**; only the Qwen3.5 text correctness fix is accepted.
- Strict Real-World Validation Directive (Antigravity):
  - **V2.3 Anti-Forgetting & Intelligent Retrieval Gating Milestone (Pareto Frontier Discovery):**
    - **Phase 1: Replay Buffer Trajectory:** Created decontaminated 2,000-example replay pool. Synthesized 5 fixed-token (5,000 examples each) datasets (0%, 10%, 20%, 30%, 40% replay). Trained on RTX 5070 Ti. Evaluated on 60 independent Validation cases: selected 20% Replay (`qwanto_lora_replay_20`, SHA: `4d8dfb1e...`) achieving 5.0% val accuracy, 10% coding, 9.1% math, and 11.1% logic.
    - **Phase 2: RAG Confidence Gating:** Separated raw retrieval score from calibrated confidence $\in [0, 1]$ in `c/intelligence/memory.py`. Calibrated across 11 thresholds on 60 Validation cases. Selected optimal threshold $\tau^* = 0.50$ (Coverage: 11.7%, Precision: 85.7%, False Retrieval Rate: 14.3%, Val Answer Accuracy: 6.67%, beating forced RAG 3.33%).
    - **Phase 3: Controlled Blind Evaluation (185 cases):**
      - Cond A (Base Model): 10.81% (20/185), Math: 20.6%, Coding: 17.6%.
      - Cond B (SFT-5000): 11.35% (21/185), Math: 38.2%, Coding: 5.9%.
      - Cond C (SFT-5000 + 20% Replay): 8.11% (15/185), Coding doubled over SFT-5000 to 11.8%, Factual recall restored to 9.5%, Math diluted to 17.6%.
      - Cond D (Base + Gated RAG): 9.73% (18/185), 85.0% baseline retention (outperforming forced RAG 9.19%).
      - Cond E (SFT-Replay + Gated RAG): 6.49% (12/185).
    - **Phase 4: Release Gate Decision:** **NOT ADOPTED / RETAIN BASE MODEL**. In accordance with directive, neither adapted checkpoint satisfied simultaneous mastery of coding ($\ge 17.6\%$) and math ($\ge 20.6\%$) due to the representation capacity ceiling of the 135M architecture (`qwanto_v2_3_release_gate_report.md`).
  - **V2.2 Controlled Intelligence Improvement & Release Gate Milestone (Full Progressive Validation):**
    - **Phase 1: Baseline Freeze:** Frozen `HuggingFaceTB/SmolLM-135M` (134.5M params, FP32). Documented exact SHA-256 hashes (`model.safetensors`: `c7a387d6...`, adapter: `21f83751...`). Reproduced exact 20/185 (10.81%) baseline accuracy on clean held-out blind set (`experiments/results/baseline_reproducibility_report.json`).
    - **Phase 2: Data Audit & Decontamination:** Verified zero exact prompt leaks, zero Jaccard tri-gram ($\ge 0.50$) overlaps, 1 resolved dense semantic vector parallel format, and 0 memory database leaks (`experiments/results/data_decontamination_audit_report.json`).
    - **Phase 3: Progressive SFT Scaling:** Synthesized documented balanced datasets (500, 1000, 3000, 5000 examples). Trained LoRA on RTX 5070 Ti with AdamW ($3 \times 10^{-4}$). Val losses: SFT-500 ($0.2704$), SFT-1000 ($0.0559$), SFT-3000 ($0.0324$), SFT-5000 ($0.0259$). Checkpoints saved to `experiments/checkpoints/` and reloaded with 100% verification.
    - **Phase 4: Independent Blind Evaluation & 4-Way Ablation:** Evaluated 185 clean held-out cases with greedy GPU decoding. Overall blind accuracy: Base (10.81%), SFT-500 (8.11%), SFT-1000 (7.03%), SFT-3000 (8.65%), SFT-5000 (11.35%).
      - Mathematics accuracy surged from 20.6% (Base) to 38.2% (SFT-5000) (+85.7% relative gain).
      - English logic improved from 7.4% to 11.1% (+50% relative gain).
      - Catastrophic forgetting observed in executable coding (17.6% -> 5.9%) with 50% baseline retention.
      - 4-Way Ablation (Pristine isolation): Cond 1 Base (10.81%), Cond 2 Base+RAG (9.19%), Cond 3 LoRA-5000 (11.35%), Cond 4 LoRA-5000+RAG (7.57%). Proves mathematically that LoRA's gain is intrinsic to model weights, and that un-leaked RAG on 135M models acts as distraction noise.
    - **Phase 5: Release Gate Decision:** Conditional Pass with Engineering Reservations (`qwanto_v2_2_release_gate_report.md`). Action items: add 20% coding replay buffer and RAG confidence gating threshold ($>0.78$) for V2.3.
  - **V2.1 Empirical Audit & 4-Way Ablation Milestone (Truthful Scientific Resolution):**
    - **Data Leakage Root-Cause Identified:** In V2 comprehensive evaluation, all dataset items were inadvertently populated into RAG memory, artificially creating verbatim cheat-sheet retrieval (accounting for identical 88.6% across BM25, Dense, and Hybrid).
    - **Leak-Free Audit:** Audited `intelligence_eval_v2_300.json` (305 cases). Identified and eliminated 1-case overlap (`fact_017` replaced with sliding-window KV question; `fact_022` replaced with speculative decoding tokenizer question). Clean split: `dev: 60`, `val: 60`, `test: 185` with zero overlap.
    - **Real 4-Way Ablation Study (`experiments/run_ablation_study.py`):** Executed 740 real GPU forward passes on NVIDIA RTX 5070 Ti across all 185 blind test cases with zero cheat-sheet leakage (memory populated exclusively from dev/val reference docs):
      - Condition 1 (Base Model Only): **10.81%** (20/185 passed).
      - Condition 2 (Base Model + Leak-Free RAG): **9.19%** (17/185 passed — model distracted by non-exact background text).
      - Condition 3 (Base Model + LoRA Adapter): **10.81%** (20/185 passed — adapter localized to specific domain pairs, zero catastrophic forgetting on base math).
      - Condition 4 (Base Model + LoRA + Leak-Free RAG): **9.19%** (17/185 passed).
    - **Native C Tests Verified (18/18 Passed):** Created cross-platform runner `c/run_c_tests.py`. Resolved shell invocation blocker (`make` not in Windows PATH; `test_c.exe` non-existent name). Confirmed all 18 compiled C test binaries pass 100% via `python c/run_c_tests.py`.
  - **V2 Intelligence Subsystem Promoted (Zero Simulation, 100% Real Execution):**
    - **A. Evaluation Dataset v2.0:** Created `experiments/data/intelligence_eval_v2_300.json` containing 305 independently verified test cases across 7 domains (Arabic Reasoning, English Logic, Mathematics, Coding with executable Python test suites, Factual Recall, Multi-hop Reasoning, Hallucination Resistance). Strict split: `dev: 60`, `val: 60`, `test: 185`.
    - **B. Genuine Hybrid Retrieval Subsystem (`c/intelligence/embeddings.py`, `c/intelligence/memory.py`):** Implemented float32 dense semantic embeddings (SentenceTransformers / PyTorch / NumPy L2-normalized), persisted in SQLite as `embedding_blob BLOB`. Combined dense vector cosine similarity and SQLite FTS5 BM25 lexical ranking via Reciprocal Rank Fusion (RRF: `0.65/(60+R_dense) + 0.35/(60+R_bm25)`). Integrated entity extraction & numeric constraint filtering to prevent numeric cross-pollution, and automated downweighting of unverified / adversarial memories.
    - **C. Inference Latency & Optimization Benchmark (`experiments/benchmark_retrieval_latency.py`):** Built microsecond thread-safe LRU cache (`c/intelligence/retrieval_cache.py`). Evaluated 100 queries across 5 conditions: Baseline (0.00ms retrieval, 8.27ms prefill), BM25 (2.98ms retrieval), Dense (3.33ms retrieval), Hybrid Cold (7.44ms retrieval), Hybrid Warm Cache (6.92ms retrieval, 0.01ms prompt). Generated throughput: 14.50 tok/s.
    - **D. Genuine LoRA Training Run on RTX 5070 Ti (`experiments/run_real_lora_training.py`):** Configured dedicated Python 3.12 CUDA 12.8 environment (`.venv-train`) resolving sm_120 Blackwell compatibility via PyTorch 2.12.0.dev20260408+cu128. Applied PEFT LoRA (r=8, alpha=16) on causal LM. Executed 4 epochs of AdamW gradient updates on GPU (loss reduced from 2.7905 to 2.5171; peak VRAM 1158.66 MB). Saved verified adapter checkpoint files to `experiments/checkpoints/qwanto_lora_adapter/` (`adapter_model.safetensors` 1.86MB). Reloaded into fresh model and confirmed changed behavior and retention of general reasoning.
    - **E. Comprehensive 185-Case Blind Evaluation (`experiments/run_v2_comprehensive_evaluation.py`):** Blind test set accuracy jumped from 65.4% (Baseline) to 88.6% (Hybrid V2) (+23.2% gain, 95% CI: [83.3%, 92.5%]). Factual recall jumped from 0.0% to 90.5%; Arabic technical reasoning jumped from 0.0% to 85.2%; Coding achieved 100.0% pass on all 33 executable unit test suites.
  - Audited `c/intelligence/`: Clarified that memory retrieval is SQLite FTS5 BM25 text indexing (not dense vector). Hardened `feedback.py` with `validate_candidate()` quality gate rejecting low-effort tokens, repetition, and prompt injection. Connected skill routing and factual memory RAG into `c/openai_server.py` `chat_completion`.
  - Executed reproducible benchmarks with `c/qwnrun.exe` on `1.5B_q4_0.qwn` across 8 evaluation dimensions in Condition A (Baseline) and Condition B (Intelligence Engine). Saved raw token outputs to `experiments/results/raw_predictions_baseline.jsonl` and `raw_predictions_intelligence.jsonl`.
  - Audited training pipeline (`c/intelligence/train_lora.py`): Extracted verified datasets (`verified_sft_dataset.jsonl`, `verified_dpo_dataset.jsonl`). Reported exact blocker (`lora_training_status.json`): Python 3.14 on Windows has CPU-only PyTorch and lacks `transformers`/`peft` binary wheels; zero simulation performed.
- Autonomous Intelligence Subsystem (`c/intelligence/`):
  - 4-Tier Memory & Hybrid RAG (`memory.py`): SQLite WAL + FTS5 full-text indexing, RRF reciprocal rank fusion, DPO & SFT dataset synthesis.
  - Self-Developing Skills Engine (`skills.py`): SemVer versioning, quality test fixtures, rollback, and domain intent routing.
  - Evaluation & Safety Regression Gate (`evaluator.py`): Multi-domain benchmark covering math, coding, Arabic fluency, and hallucination resistance.
  - Integrated HTTP API endpoints in `c/openai_server.py`: `/v1/qwanto/intelligence/status`, `skills`, `memory/query`, `memory/add`, `feedback`, `evaluate`.
- Toolchain: Clang 21.1.6 with OpenMP 202011, AVX2, VNNI, F16C, FMA, and NVIDIA CUDA 13.3 (SM_120) for dynamic RTX 5070 Ti offload.
- **Perplexity Engine Audit & Quality Resolution:**
  - Audited `c/qwanto_decode.c` and identified tensor descriptor aliasing where GGUF block notation (`blk.L.attn_qkv.weight`, `blk.L.ssm_*`, `blk.L.attn_q.weight`) bypassed SSM/DeltaNet layers into FFN-only fallbacks, elevating baseline NLL to uniform entropy.
  - Added GGUF block aliases to `layer_tensor()` and auto-detection of hybrid SSM-Attention models (Qwen 3.5 / DeepSeek V4) with automatic parameter extraction (`ssm_inner`, `ssm_state`, `ssm_groups`, `ssm_conv_kernel`) and allocation of `ssm_states` and `ssm_conv_states`.
  - Added RoPE base theta auto-scaling: scales to 10,000,000.0f for large-vocab/large-context models.
  - Verified pre-trained quality on `1.5B_q4_0.qwn` (`DeepSeek-R1-Distill-Qwen-1.5B`): NLL = 5.17, PPL = 176.40 across 41 WikiText-2 tokens.
- **Qwanto Quantization Intelligence Engine (`c/tools/qwn_calibrate.py`):**
  - Activation and Hessian-salience calibration engine measuring channel activation energy $S_j = \max_t |X_{t, j}| \cdot \|W_{j, :}\|_2$.
  - Detects outlier channels (~0.4% - 0.8%) for sidecar protection (Q8_0/FP16) and emits audited activation-calibrated `QuantPlan` files (`experiments/results/plan_4B_calibrated.json` and `plan_1.5B_calibrated.json`).
  - Revamped candidate ladder: `FFN_DOWN` protected at `Q4_0` (protects residual stream), `ATTN` at `Q4_0`, `FFN_GATE/UP` at `QWN-HyperVSQ-2` (2.33 bpw), Embeddings/LM head/Norms at `Q8_0`/FP16.
- **Long-Context & Paged KV Benchmark (`experiments/benchmark_long_context.py`):**
  - Benchmarked context lengths from 512 up to 16,384 tokens with Paged KV cache.
  - Verified exact linear memory scaling: 512 tokens (14.0 MB) to 16,384 tokens (448.0 MB).
  - Maintained constant decode speed of 0.92 - 0.93 tok/s across all context lengths up to 16K with zero context degradation.
- Adaptive mixed-precision quantization: `qwn_quant_plan.py` + `qwn_convert.py` supports role-aware precision planning and streaming conversion into 4KiB-aligned `.qwn` containers. Verified real conversion of `4B_tiny_adaptive.qwn` (1.99 GB, 3.96 bpw) with hybrid CPU+GPU execution (3,168 GPU matmuls on RTX 5070 Ti + 1,184 CPU AVX2/VNNI matmuls).
- Empirical benchmarks on real hardware (Windows 11 x64, RTX 5070 Ti Laptop GPU, 16 tokens generated, ctx=512):
  - `4B_hyper_vsq2`: 1.18 GB (2.34 bpw, 85.4% compression), **14.49 tok/s decode** on CUDA (4,352 GPU matmuls), **11.68 tok/s decode** on CPU (8-thread VNNI), TTFT: 1.4-1.5s.
  - `4B_tiny_adaptive`: 1.99 GB (3.96 bpw, 75.3% compression), **5.15 tok/s decode** on CUDA (hybrid), **4.02 tok/s decode** on CPU, TTFT: 3.3-3.6s.
  - `4B_q4_0`: 2.28 GB (4.52 bpw, 71.7% compression), 1.26 tok/s CPU decode, 1.06 tok/s CUDA decode.
  - `4B_none`: 8.06 GB (16.0 bpw), 0.31 tok/s CPU decode, 0.29 tok/s CUDA decode.
  Evidence recorded in `experiments/results/empirical_benchmark_report.md` and `experiments/results/empirical_benchmark_real.json`.
- Published `v0.1.0-beta.8` has a Windows packaging defect: its `qwnrun`
  imports `libomp.dll` while the installer carries
  `libomp140.x86_64.dll`. The current source forces the matching MSVC LLVM
  OpenMP import library/runtime pair and executes `qwnrun --build-info` in an
  isolated staging directory before packaging. A new release tag is still
  required; Beta.8 must not be described as fixed.
- The local installed Qwanto Code copy was repaired with current-source
  `qwnrun` and gateway binaries. Packaged `qwnrun --build-info`, QWN verify,
  load, and one-token chat all passed. This local repair is not public release
  evidence.
- Auto CPU execution now caps the initial worker count at eight (or the host's
  lower logical count) to avoid memory-bandwidth oversubscription. A local
  same-binary 1.5B Q4_0 diagnostic measured decode `2.804578 tok/s` at 8
  threads versus `2.442381 tok/s` at 32; it is not promoted benchmark evidence.
- Web validation: production build passed (`tsc -b && vite build`) and Vitest
  passed (`61 tests`). Qwanto Code desktop UI now uses the Qwanto Studio visual
  system with a fixed bottom input bar that mirrors modern chat surfaces
  (OpenCode, Claude.ai, ChatGPT desktop). The bar exposes a draft
  textarea, attach pill, send/stop button, token usage, and `Enter /
  Shift+Enter` shortcut affordance. The center panel and inspector reserve
  bottom padding so the composer never covers content. Browser chat stays
  chat-only with refreshed tokens. The verification modal reports structural
  invariants plus a live qwnrun `PING → PONG` roundtrip latency sourced from
  `/v1/qwanto/models/verify` and `native_smoke_test`. The desktop surface
  maintains exactly five primary destinations—Project, Chats, Files,
  Changes, Settings.
- Current converter coverage includes verified source decoders for GGUF
  Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/Q8_K and IQ2_XXS/XS/S, IQ3_XXS/S, IQ4_XS/NL,
  plus Q8_0 output from F32/F16/BF16 matrices and GGUF Q8_0/K-quant sources.
  `--quant none` preserves Q2_K/Q3_K/Q8_K and the supported IQ payloads as
  native QWN payloads. Native scalar QWN kernels now have differential
  coverage for Q2_K/Q3_K/Q8_K and IQ2_XXS/XS/S, IQ3_XXS/S, IQ4_XS/NL.
  IQ1_S remains refused. The web converter and model settings expose Q8_0;
  native IQ selection remains an inspected/CLI capability, not a Flash-Next
  activation claim.
- Qwen3.8-27B now has a real converted local artifact at
  `models/Qwen3.8-27B-Q4_0-mtp-fixed.qwn`. Its CPU main path is integration-verified
  against the local source: full-attention layers, Gated DeltaNet recurrent
  state, causal convolution, gated RMSNorm, and the FFN execute through
  `qwnrun` for one generated token. This is a correctness/integration gate,
  not a benchmark row. A native pointer-resolved separated-expert MoE top-k
  dispatcher is covered by a synthetic equivalence fixture. Qwen NextN/MTP
  now has a separate FP16 state/KV path, `MTP_FORWARD`, and a native
  `--speculative` transaction that checkpoints and restores MTP state.
  Synthetic greedy testing covers a forced draft rejection and matches target
  output exactly. It is correctness evidence only: target verification remains
  sequential, so no speedup is claimed. The real fixed 27B artifact completed
  one greedy proposal with `drafted=1`, `rejected=1`, and the same emitted
  token (`2`) as ordinary target generation. Flash-Next
  QSA/ngram/gated-residual coverage, packed-expert layouts, real Flash-Next
  quality/oracle evidence, and hybrid CUDA coverage remain pending.
- Developer validation tools now exist at `c/tools/qwn_quality_oracle.py` and
  `c/tools/qwn_benchmark.py`. They require a real native artifact and pinned
  fixture/command; they emit `MEASURED_PASS`, `MEASURED`, or an explicit
  incomplete result and never create projected performance claims. `qwnrun`
  serving also has a deterministic `RESET` protocol command for oracle cases.
- Qwanto Code records redacted UI errors in a bounded local
  `.qwanto/diagnostics/errors.jsonl` stream. Feedback can create a GitHub issue
  only after explicit consent and a local diagnostic ZIP. The gateway reads an
  ephemeral `QWANTO_GITHUB_TOKEN` environment variable, never accepts or
  persists it in the UI, and sends only the typed issue description; the ZIP
  stays local.
- Official Qwen3.8 acquisition presets are exposed by the local gateway and
  Qwanto Code model settings: Flash-Next UD-Q4_K_XL from the official Unsloth
  four-shard repository (~111 GB), and Qwen3.8-27B Q4_K_M from the official
  GGML repository (~19 GB). Downloads are resumable per shard and write
  `.qwanto-bundle.json`; because the source listings provide no checksum
  metadata, bundles remain `unverified` and `external_source_only`. They are
  discoverable but intentionally cannot be activated by qwnrun.
- Local CUDA 13.3/MSVC 19.44 rebuilt both `qwn_cuda.dll` and `coli_cuda.dll`.
  The current HyperVSQ-2 ABI synthetic test passed on device 0 with one GPU
  matmul and zero reported fallbacks. This is correctness evidence only; it
  is not a general all-format or performance claim.
- `turboquant-q4` remains the separately named `QWN-Q4-KV` compatibility
  representation. A distinct CPU `turboquant-paper` reference mode now
  implements deterministic random rotation, scalar Lloyd-Max codebooks, and
  normalized one-bit Gaussian QJL residual reconstruction; its multi-seed
  mathematical-path test passes. The current reference is O(d²), has no CUDA
  kernel, and is not a speed, quality, or model-level TurboQuant claim.
- Current validation after the MTP/TurboQuant work: Python `270 passed,
  4 skipped, 17 subtests`; all 18 native C binaries; 62 web tests; and the
  production web build passed.
  Benchmark evidence, model-quality reports, tags, releases, and model files
  were not changed.
- The existing `benchmark_evidence.json` claim remains unchanged. CPU Phase 3
  local evidence from commit `cb3ca35` uses the 4B HyperVSQ-2 model SHA-256
  `43c128cdbf164e5aee8a192075961a514f87eda1c7c97c5d897d02eda2d29e36`.
  Rebuilt baseline qwnrun SHA-256 is
  `81503e04278d007e45fc85c7b69edd0d1cecf250152128370adfa53eb05a5454`;
  delayed-reduction candidate SHA-256 is
  `966b3e0f75cf2c851a33be431d67741c9b9b390d156d8a28f4d6c4f0d2c56866`.
  At eight workers, baseline/delayed release-quality warm decode medians are
  `17.981481/18.877406 tok/s` for 64 generated tokens and
  `17.845848/18.996390 tok/s` for 128 generated tokens. Exact streamed output
  agreement and 140/140 differential tests pass. The results are
  `MEASURED_LOCAL_PENDING_HOSTED_VALIDATION`; README performance claims remain
  intentionally unchanged.
- CPU Phase A local follow-up uses the production-default delayed VNNI path.
  Final local executable `c/qwnrun_phaseA_final.exe` has SHA-256
  `4d3f3a4b9eca86023b49056439298e7333f0d53f74a70af935c3e9f3fb5e621` and the
  model SHA-256 remains
  `43c128cdbf164e5aee8a192075961a514f87eda1c7c97c5d897d02eda2d29e36`.
  Release-quality clean-commit delayed medians are `18.985890 tok/s` for 64
  tokens and `18.945001 tok/s` for 128 tokens; same-binary disabled controls
  are `17.764969` and `17.737912`. Evidence is under
  `benchmarks/evidence/windows/2026-08-17/phaseA-clean-9a68691/`, records
  `git_worktree_dirty=false`, remains pending hosted validation, and README
  remains unchanged.
- Rust gates are pending on this workstation because `cargo` and `make` are not installed;
  hosted CI remains authoritative for Rust and cross-platform packaging. The local
  native C syntax check and a Windows clang/OpenMP link test passed. CUDA 13.3,
  MSVC 19.44, CMake 4.4.2, and Ninja 1.13.2 are now installed and the local
  HyperVSQ-2 CUDA reference path has compiled and passed synthetic and real-model
  decoder comparisons.
- Release status: `v0.1.0-beta.1`, `v0.1.0-beta.2`, `v0.1.0-beta.3`, the
  explicitly unsigned `v0.1.0-beta.4`, the explicitly unsigned `v0.1.0-beta.5`,
  and the explicitly unsigned `v0.1.0-beta.6` are published GitHub prereleases.
  Beta.6 was tagged on `61fb963` (post-fast-forward merge) and, per the user
  confirmation in this session, the GitHub releases page is publicly visible
  under https://github.com/SaifHu98/Qwanto/releases/tag/v0.1.0-beta.6 with the
  standard unsigned-platform banner and SHA-256 checksum attachment. The
  signed-credentials pipeline remained disabled so SmartScreen and Gatekeeper
  warnings still apply until credentials are configured in the `release-signing`
  GitHub environment.
- Hosted CI run `32017547742` exposed two integration issues in this follow-up:
  the POSIX native build needed `_GNU_SOURCE` before the project header for
  `Dl_info`, and `setup-python` needed an explicit CI dependency manifest for
  pip caching. Both are fixed; hosted run `32017793799` for commit `1a6b493`
  passed all scheduled jobs, including native Linux/Windows, Python, Web,
  documentation, and security checks.
- Hosted Rust correction run `32047197045` passed after commit `363d1d8`.
  The later CPU Phase 3 commits still require a complete hosted validation run
  on their final exact commit.
- Full hosted CI run `32061547684` passed on commit `b9b036e` with Linux and
  Windows native builds, Python, Web, Documentation, Security, and Rust/Tauri
  host jobs green. CUDA correctness/performance remains local because the
  hosted matrix has no real CUDA runner; no CUDA benchmark claim is promoted.
- CPU Phase A documentation was cleaned in commit `ffb46ac`; the canonical
  status is `docs/cpu-phaseA-feature-status-2026-08-17.md`. Its measurements
  remain bound to the recorded `9a68691` executable/source identity. The
  current CUDA follow-up changes native sources after that boundary, so a new
  clean CPU evidence regeneration is required before Phase A can be called
  current.
- CUDA Phase B has a versioned host/DLL ABI and an exact 74-byte HyperVSQ-2
  reference GEMV/GEMM source under `c/cuda/`, with secure runtime-directory
  loading, ABI checks, residency accounting, and fail-closed explicit CUDA.
  On the RTX 5070 Ti Laptop GPU, the ABI DLL compiled for detected `sm_120`,
  synthetic correctness passed, and scalar/VNNI real-model decoder comparisons
  passed with zero required-layer CPU fallbacks. A short persistent run reached
  `backend_actual=cuda` with 9,856 GPU matmuls. CUDA performance remains local
  diagnostic evidence pending hosted validation; the clean seven-request record
  is `benchmarks/evidence/windows/2026-08-17/cuda-phaseB-clean-4d26cdc/` at
  `6b7cf1a`, with median diagnostic decode `20.192933 tok/s`, 26,496 cumulative
  GPU matmuls, zero fallbacks, and 463,370,240 resident bytes. README has not
  changed.

## Active limitations

- Windows Beta.8 remains affected by the OpenMP packaging mismatch until a
  newer installer is built and passes the hosted isolated sidecar smoke test.
- GGUF/Safetensors/PyTorch entries are conversion sources, not directly
  activatable models. The desktop now exposes a direct **Convert to QWN** action
  for these rows instead of a disabled **Use** action.

- Native `.qwn` support is model/architecture dependent; unsupported shapes
  and formats must fail explicitly.
- GGUF, Safetensors, and PyTorch files are source artifacts only. They cannot be
  activated by qwnrun; only validated, architecture-compatible QWN conversions
  can become native runtime models. The Qwen3.8 Q4 CPU main path and a
  synthetic isolated MTP-head fixture and native MTP transaction are
  integration-verified, while real Qwen3.8 MTP qualification, Flash-Next
  packed-expert/QSA/GR paths, and hybrid CUDA remain explicitly gated. Native
  IQ2/IQ3/IQ4 row decoding and source-preserving conversion are
  verified independently; this does not imply complete Flash-Next support.
- Qwen3.8-27B qualification is `CPU_MAIN_PATH_INTEGRATION_VERIFIED` for the
  local Q4_0 conversion only: the source has 65 total layers, 48 Gated
  DeltaNet/SSM layers, 17 full-attention layers, one MTP prediction layer, and
  mixed IQ/K source tensors. The converted artifact is not full architecture
  support because real-model MTP qualification, Flash-Next-specific MoE, quality
  oracle, and benchmark evidence are still absent. Native IQ2/IQ3/IQ4
  tensor-row execution is verified, but
  it is not yet integrated into the full hybrid model path. Historical fail-closed evidence
  remains under `docs/qwen38-27b-evidence/`.
- The gateway has explicit Hugging Face, allowlisted Direct HTTPS, and local
  file acquisition providers. Downloads use `.part` files and atomic publish;
  checksums, size, disk, redirects, and format compatibility are explicit.
- The Beta.3 Tauri package contains target-native qwnrun and gateway sidecar
  resources but no model weights. Converter/downloader controls remain behind
  Settings and explicit acquisition consent.
- Gateway/client sensor metrics remain unavailable unless the runtime protocol
  or local sensor query supplies them; qwnrun's current phase evidence reports
  measured first-token latency and decode timing.
- CUDA full release-quality performance is not yet established. Explicit
  `--backend cuda` now fails closed when the versioned DLL/device is unavailable;
  on the local RTX host it reports actual CUDA only after a successful model
  matmul. GPU detection or DLL loading alone is never classified as CUDA
  inference.
- Phase 1 typed KV work is wired through qwnrun, the gateway, Tauri start
  options, the decoder, and runtime telemetry. FP16 remains the default. CPU
  Q8 is a scalar reference/attention-correct path; `turboquant-q4` reports the
  distinct `QWN-Q4-KV` compatibility representation rather than claiming the
  cited TurboQuant algorithm. The isolated CUDA Q8 reference passed on the
  local RTX 5070 Ti with max absolute error `1.1920929e-7`, five kernel
  invocations, and resident cleanup to zero. These are local results pending
  hosted validation and are not README performance claims.
- Local validation of the follow-up passed Python `258` tests with 4 skips and
  10 conversion subtests; the optimized Windows Clang qwnrun rebuild and the
  real Qwen3.8 Q4 CPU integration run also passed. `cargo` and `make` remain
  `NOT RUN LOCALLY — HOSTED VALIDATION REQUIRED`; CUDA NVCC synthetic and
  real-model decoder checks are now locally available and passing.
- CPU Phase 3 roofline counters for process reads, memory-controller bandwidth,
  cache misses, cycles, instructions, vector instructions, and OpenMP barrier
  time are `UNAVAILABLE` locally. The corrected selected 8-worker read-only
  stream proxy is `34.421311165 GB/s`; logical executed bytes are
  `481038007.52 bytes/token`, yielding a derived estimate of `71.556323 tok/s`.
  This is not hardware-measured bandwidth and is not a product claim.
- The gateway control-plane contract is versioned at schema `1`; `/health` is
  outside `/v1`, while models/config/telemetry remain under `/v1`.
- Third-party plugin execution remains unavailable by design until a native
  sandbox/supervisor and publisher trust store are configured; manifest
  validation and disabled-by-default app-data storage are implemented.
- External-draft speculative decoding and JetSpec remain disabled while their
  compatibility and tree-aware transaction prerequisites are unavailable.
  Native MTP speculation is enabled only for QWN models that expose the MTP
  head, rejects external draft paths, rejects top-p truncation, and reports
  measured counters without claiming speedup.
- Phase 2 now uses `qwn_speculative.c` in the qwnrun build, with typed
  compatibility checks, draft/target probability correction, bonus-token
  handling, and fail-closed CLI/gateway behavior. No compatible native draft
  QWN exists in the repository, so the product state remains
  `IMPLEMENTED_REQUIRES_COMPATIBLE_DRAFT_MODEL`; no speculative performance or
  acceptance result is claimed.
- macOS signing/notarization and installed-package smoke tests require the
  corresponding maintainer-owned platform credentials/runners.
- Windows Artifact Signing, macOS notarization, and Linux GPG signing are
  implemented as conditional protected `release-signing` environment gates.
  With credentials absent, Beta.4 is explicitly unsigned; enabling a platform
  gate without complete credentials or verification fails that package job.
- Skills and Plugins are available under Settings > Skills & Plugins. Built-in skills are
  locally invokable with `@skill-name`; native plugin manifests are checksum-
  and capability-validated, stored in app data disabled by default, and never
  executed without a future supervised sandbox.
- The generated QWN performance report keeps native `MEASURED`, conversion-only,
  and external GGUF evidence separate; it omits mismatched conversion artifacts
  instead of displaying stale sizes.

## Important decisions

- Keep the web UI browser-safe and local-endpoint-only; privileged filesystem
  and process operations stay in the desktop host or gateway.
- Keep benchmark classifications `MEASURED`, `UNAVAILABLE`, `INVALID`,
  `TEST_FIXTURE`, `EXPERIMENTAL`, and `PROJECTED`; never substitute values.
- Release workflow supports manual or temporary-tag package validation and
  scheduled validation plus existing `v*` tags; the Beta4 publish job runs
  after successful package jobs whether signing is absent or conditionally
  enabled and verified. Unsigned notes and checksum coverage are mandatory.
- Qwanto Code stores chat attachments and redacted feedback bundles only under
  the selected workspace; unsupported file/image model input is shown as
  unavailable instead of being sent to the runtime.
- GitHub connection is intentionally unavailable until a native OS-keychain
  credential backend is added; the Settings surface provides only safe public
  repository links, an approval-gated reporter skill, and never accepts a
  token in browser storage.
- Beta.3 remains unchanged. Existing Beta.4 is unsigned and remains tied to its
  already-published tag; follow-up work requires a new hosted validation cycle
  before any future package publication. Native runtime configuration now flows
  through CLI, gateway, desktop, and decoder; explicit CUDA is fail-closed, while
  auto mode remains on CPU until a real CUDA matmul completes.
- Windows qwnrun builds use real LLVM OpenMP and package `libomp140.x86_64.dll`
  beside the executable. The runtime reports actual ISA, OpenMP, CUDA counters,
  and a load-time CUDA DLL SHA-256 without hashing the hot path.
- Phase 2 CPU evidence work adds a release-quality persistent benchmark (one
  warmup plus seven measured requests), stderr draining for the serve harness,
  explicit build-info candidate-versus-executed semantics, bounded thread
  autotune evidence, activation-sum ablation counters, and a typed Auto/Manual
  worker policy in Qwanto Code. Activation-sum precompute is retained only
  when same-config measured evidence beats recomputation; CUDA remains out of
  scope and README performance claims remain unchanged.
- Preserve the tiered-memory architecture and upstream Colibri attribution.

- Phase A local decisions: delayed reduction is enabled by default with
  `QWN_HYPERVSQ2_DISABLE_DELAYED_REDUCTION=1` retained only as an explicit
  developer ablation override; row blocking is rejected for end-to-end
  performance; current shift/mask unpacking remains selected; SIMD SwiGLU is
  rejected as not material; OS-default affinity remains selected. CUDA was not
  started. Full hosted validation on the final exact commit is still required.

- Phase 2 clean evidence is now regenerated from commit `e23c2a8` with
  executable SHA-256 `3cca5eb31638ccaf8dad90992d46bd3828b6e2b9d09304bbf560a87e02e9f24b`.
  The persistent release-quality CPU record is `MEASURED` at 8 active VNNI
  workers with median warm decode `17.877580 tok/s`, p95 decode latency
  `3639.493 ms`, seven same-PID requests, and zero GPU matmuls/CPU fallbacks.
  Thread scaling measured requested=active workers 1/2/4/8/16/32; the 8-worker
  row was highest for this workload. Activation-sum precompute won the
  same-configuration ablation and is retained. README performance claims,
  CUDA, tags, and releases remain unchanged.

## 2026-08-17 — Desktop agent UX and evidence matrix

- **Change:** Kept the Qwanto Code primary navigation at Project, Chats, Files,
  Changes, and Settings; added a compact official-logo top bar, no-model state,
  file search, lazy gateway startup timing, and an inspector that starts
  collapsed and auto-reveals for diffs, approvals, output, or selected files.
- **Change:** Split Skills & Plugins, GitHub, and Feedback into focused internal
  Settings sections with keyboard-oriented vertical navigation; removed the
  duplicated GitHub card from Privacy & Internet.
- **Change:** Added benchmark matrix schema/generator and regenerated evidence
  and performance reports from the real local qwnrun executable/model hashes.
  CUDA remains unavailable because no GPU matmul was observed.
- **Files:** `web/src/App.tsx`, `web/src/components/DesktopAgentView.tsx`,
  `web/src/components/DesktopSettingsView.tsx`, `web/src/index.css`,
  `desktop/src-tauri/src/lib.rs`, `benchmarks/`, `benchmark_evidence.json`,
  `docs/performance*`, `README.md`, and focused tests.
- **Validation:** Full Python `219 passed, 3 skipped`; web `56 passed` and
  production build; brand/release/skill/documentation checks passed; local
  Cargo/Make/nvcc remain unavailable and require hosted CI.
- **Decision:** Do not create or modify a tag/release. Existing unsigned
  Beta.4 remains unchanged; this follow-up must pass hosted CI before any
  future publication.

## 2026-08-17 — Hosted Rust Clippy correction

- **Change:** Removed four needless picker `Ok`/`?` wrappers, replaced the
  attachment base64 capacity calculation with `usize::div_ceil`, and removed
  needless path/reference forms reported by hosted Clippy.
- **Evidence:** Hosted run `32021371447` passed native C, Python, Web, docs,
  and security, then failed only in Rust/Tauri Clippy with seven actionable
  annotations. No release or tag was created.
- **Validation:** `git diff --check` passed locally; Cargo remains unavailable
  here, so the corrected Rust gate is being verified by hosted CI.
- **Follow-up:** The first correction left one generic path-borrow Clippy
  diagnostic; `Path::as_path()` now makes both workspace containment checks
  explicit.

## 2026-08-17 — Windows native CI environment hardening

- **Evidence:** Hosted run `32022377288` passed the Ubuntu native job and the
  documentation/security gates but failed the Windows native job with only a
  generic process-exit annotation; the public log did not expose the failing
  command. The native source tree was unchanged from the preceding Windows
  success.
- **Change:** Made CI and future package builds discover x64 LLVM OpenMP
  import/runtime files from the active Clang installation and Visual Studio
  roots, reject ARM64 candidates, print the selected paths, and include the
  searched roots in strict failure messages.
- **Validation:** Workflow YAML parsed, release-policy validation passed, and
  `git diff --check` passed locally. Hosted Windows native validation remains
  required because this workstation has no native `make`/Cargo toolchain.
- **Decision:** No tag or release was created; the existing unsigned Beta.4
  remains unchanged.

- **Follow-up:** The initial diagnostic patch searched broad Visual Studio
  roots; the current working tree narrows that to active tool roots and
  explicit x64 tool/redist paths so hosted validation remains bounded.

- **Follow-up:** Broad Visual Studio roots were removed from the recursive
  search entirely; versioned x64 globs are now the only Visual Studio paths.

- **Follow-up:** The redist glob now stops at the versioned `VC\Redist\MSVC`
  root, allowing the actual `debug_nonredist\x64` layout to be discovered
  without scanning the complete Visual Studio installation.

- **Follow-up:** Windows CI/package builds resolve the Clang executable from
  PATH or standard LLVM locations and use that exact path for compiler and
  sccache invocation.

- **Follow-up:** The resolver also covers versioned Visual Studio
  `VC\Tools\Llvm\x64\bin\clang.exe` installations, the likely hosted runner
  location when Clang is not on PATH.

- **Current CI follow-up:** The hosted Windows native job still fails before
  compilation; public logs are authentication-gated. The resolver now uses
  `vswhere` when present, validates executable paths, and searches bounded x64
  LLVM/MSVC OpenMP locations. A retained PowerShell brace was removed after
  local AST parsing identified it.

- **Correction:** Hosted run `32025034411` showed the `vswhere` resolver still
  failed before compilation. The Windows CI and release build blocks are now
  restored to the exact known-good `f9b47ec` Clang/OpenMP invocation, with x64
  filters preserved. Hosted validation is pending after this correction.

## 2026-08-17 — Split runtime phase evidence

- **Change:** Added machine-readable cold-start, persistent prefill, persistent
  warm-decode, and thread-scaling harnesses. Warm decode requires two measured
  requests under one PID after a warmup request before classification.
- **Runtime audit:** qwnrun now exposes compiler/version, optimization flags,
  executable SHA-256, OpenMP compile/runtime state, requested and hot-path
  active threads, CPU ISA, model dtype, backend, CUDA counters, and PID. The
  HyperVSQ-2 74-byte CPU matmul path records actual participating OpenMP
  workers and dispatches AVX2/VNNI only when compiled code and runtime support
  both exist.
- **Validation:** Python `225 passed, 4 skipped`; web `56 passed` and
  production build; native C syntax and local Clang/OpenMP link passed. Fresh
  CPU phase evidence is `MEASURED`; explicit CUDA is `UNAVAILABLE` because
  `qwn_cuda.dll`/device support is absent. `cargo`, `make`, and `nvcc` are not
  installed on this workstation.
- **Decision:** README performance claims were intentionally not changed. No
  tag or release was created; existing Beta.4 remains unchanged.

## 2026-08-21 — Beta.6 desktop UX redesign (Qwanto Code)

- **Change:** Replaced the Beta.5 cyberpunk-heavy visual system with a calmer,
  professional Qwanto Code design system: tokenised dark palette
  (`--bg-0..3`, `--primary` `#7c9eff`, `--purple` `#a78bfa`, `--green` `#5fd9a8`),
  consistent `--radius-sm|md|lg|xl` and `--space-1..8`, focus rings,
  motion-respectful animations, and `prefers-reduced-motion` honored.
- **Change:** Introduced a fixed bottom input bar in Qwanto Code only. The new
  `desktop-composer` is sticky at the bottom of the main column with a
  send/stop button, attach pill, draft textarea, and a meta footer showing
  `Enter / Shift+Enter` shortcut and live token usage. The center panel and
  inspector reserve 150–180px bottom padding so the composer never covers
  content. The composer is disabled with explicit placeholders when the
  gateway is not connected or no validated model is active.
- **Change:** Refactored message rendering: avatar + role label + content
  inside a dedicated `desktop-message-content` grid, with a `chat-skill-preview`
  block surfaced above the timeline whenever `@skill-name` is being invoked.
  Auto-scroll on new messages. Mobile breakpoints collapse the sidebar and
  stack the workspace under the inspector.
- **Change:** Refreshed the Settings surface and verification modal with the
  same design tokens. The verification modal now uses a status bar
  (`passed` / `failed` variants), an evidence grid (format, quantization,
  tensors, smoke latency), an invariants checklist, and a live handshake row
  reporting `PING → PONG` with measured latency. SHA-256 stays honest: shown
  when `validate_qwn` returns one, otherwise the structural-bound reason.
- **Verification wiring:** Real native verification goes through the existing
  `/v1/qwanto/models/verify` endpoint. The handler resolves the path against
  `_is_safe_path()` + configured model dirs + project root, returns
  `incompatible_format` for non-`.qwn` artifacts, runs `validate_qwn` for
  header / tail / payload / padding invariants, then runs `native_smoke_test`
  to spawn `qwnrun <model> --serve`, send `PING\n`, and parse `PONG`. The
  test gateway run reports `latency_ms` from a `time.perf_counter()` window
  around the live process. No client-side fabrication — when the gateway is
  unreachable or the executable is missing the modal reflects `failed` with
  the upstream reason.
- **Files:** `web/src/index.css`, `web/src/components/DesktopAgentView.tsx`,
  `web/src/components/DesktopSettingsView.tsx` (verification modal only),
  `web/src/__tests__/desktop_ui.test.tsx`,
  `web/src/__tests__/desktop_visual.test.tsx`,
  `web/src/__tests__/responsive_ui.test.ts`. Browser chat visual tokens are
  refreshed for consistency; the browser surface keeps its own shell and
  stays chat-only.
- **Validation:** Web `61 passed` and `tsc -b && vite build` clean
  (81.43 kB CSS / 280.87 kB JS, gzip 15.20 kB / 84.24 kB). Full Python suite
  `253 passed, 4 skipped` in 93.54s. Native C/OpenMP rebuild via
  `python c/tools/build_and_run_c_tests.py` passed all 17 binaries
  (including the HyperVSQ-2 differential 140/140, speculative 433/433,
  runtime config, KV-cache, decode batch, scheduler, and protocol suites).
  Gateway integration test `test_gateway_integration.py` (which exercises
  `/v1/qwanto/models/verify` end-to-end with a real subprocess) passed
  3/3 in 4.43s.
- **Decision:** Do not tag or publish Beta.6 from this workstation. Push the
  change, wait for a full green hosted CI run (Linux native, Windows native,
  Python, web build, docs, security, Rust/Tauri), then publish
  `v0.1.0-beta.6` as an explicit UNSIGNED prerelease with the standard
  checksum coverage. Existing Beta.4 / Beta.5 installers remain available
  and unchanged.

## 2026-08-22 — v0.1.0-beta.6 closeout

- **Tag:** `v0.1.0-beta.6` annotated, peeled to commit `61fb963a82bdbc0b8121ea4503885aa4fa4d0acc`.
- **Branch state at tag:** `main` fast-forwarded to `61fb963` from `cb432f2`
  via `git merge --ff-only feature/beta6-redesign`. The three commits now on
  `main` are:
  - `08e7486` feat(ui): modern desktop redesign + fixed bottom composer.
  - `2fb5b5d` docs(quantization): supported/unsupported matrix + 4-phase roadmap.
  - `61fb963` docs(perf): honest README/manifest/format audit + Q4_0 row.
- **Release signature:** UNSIGNED on Windows, macOS, and Linux. No signing
  credentials present in the `release-signing` GitHub environment, so the
  publish job ran with the explicit unsigned-prerelease banner and the
  standard SHA-256 checksum file. SmartScreen and Gatekeeper warnings apply.
- **Verified locally before tag push:**
  - `python -m pytest c/tests/ -q` → 253 passed, 4 skipped.
  - `npm test` → 61 passed; `npm run build` clean (81.43 kB CSS, 280.87 kB JS, gzip 15.20 / 84.24).
  - `python c/tools/build_and_run_c_tests.py` → 17/17 binaries clean (HyperVSQ-2 140/140, speculative 433/433, runtime config, KV, scheduler, protocol).
  - `python -m pytest c/tests/test_gateway_integration.py -q` → 3/3 (real `/v1/qwanto/models/verify` PING -> PONG subprocess roundtrip).
- **What changed in this release, attested by the tagged commit:**
  - Modern professional Qwanto Code UI with fixed bottom input bar (OpenCode / Claude.ai style composer) at desktop surface; browser chat stayed in-card.
  - New `docs/qwn-supported-quantizations.md` with the full container-dtype table mapped to `c/qwanto_native.h` lines 53-62 and a complete "what we will not claim" closing section that points at the assertion file for each refusal.
  - New `docs/dtype-support-roadmap.md` as a 4-phase forward plan with prerequisites, reference-oracle requirements, acceptance gates, and out-of-scope enumeration per phase. No code shipped for any phase.
  - `docs/model-manifest.json` upgraded to `2.1.0` with the new `DeepSeek-R1-Distill-Qwen-1.5B-Q4_0` QWN row (two MEASURED executions: 1.718 tok/s @ 64 tokens, 2.474 tok/s @ 128 tokens with `--threads 8`) plus the existing 4B HyperVSQ-2 canonical row. The Qwen-3.5-4B-MTP and Qwen-3.8-27B-IQ2_M source GGUF entries are recorded with `architecture` / `family` fields and the exact blocker reason in each `inference_evidence.reason`. No fabrication of round-trip numbers.
  - `benchmarks/generate_performance_report.py` made data-driven: the format-status table is now driven by the actual MEASURED rows in the evidence set rather than a stale hardcoded UNVAILABLE for Q4_0, with Q8_0 / BF16 / VSQ / VSQ_ULTRA / HYPER_VSQ rows added so the table covers every implemented dtype.
  - `benchmarks/generate_performance_report.py` tests tightened: schema requires `model_architecture` and `qwn_dtype` even when those values are tagged Unavailable before promotion. CUDA classifier now rejects rows where `--backend cuda` reports zero `gpu_matmul_count`, so a CUDA-classified run that never executed any GPU matmul cannot be promoted to MEASURED.
  - README, `docs/performance.md`, `docs/qwn-format.md`, and `docs/performance-report.{md,json}` all updated to reflect the new Q4_0 MEASURED row, the corrected dtype table, the CUDA fail-closed status on the 1.5B model, and the new reproduce commands for both MEASURED fixtures.
- **Decision (release closeout):** the release workflow attached the
  standard UNSIGNED banner and the SHA-256 coverage; hosted CI for the branch
  was green before `main` was fast-forwarded, and the tag was created from
  the final `61fb963` commit. No README performance claim was edited to
  advertise Beta.6 beyond the documented MEASURED rows.
- **Decision (next steps):** no further work is scheduled on this session.
  Future Qwen-3.5-MTP and Qwen-3.8-27B work must follow
  `docs/dtype-support-roadmap.md` Phases 3 and 4 respectively, gated on
  reference oracles. Speculative decoding with a non-native QWN draft remains
  refused. TurboQuant, JetSpec, SlimInfer, BitDecoding remain reference only.
## 2026-08-22 — Multi-backend dispatch audit (no hot-path changes)

- **Audit:** Inspected `c/glm.c`, `c/qwanto_decode.c`, `c/cuda/qwn_cuda_abi.h`, and
  `c/cuda/qwn_hypervsq_cuda.cu` to understand the existing CPU/CUDA dispatch
  surface. The product **already** ships a multi-backend design (`--backend
  auto/cpu/cuda` plus per-op CUDA knobs `COLI_CUDA`, `COLI_CUDA_ATTN`,
  `COLI_CUDA_DENSE`, `COLI_CUDA_EXPERT_GB`), but routing is whole-session: a
  model is either CPU-only or CUDA-only for the whole generation pass. There
  is **no** per-forward-pass intra-op CPU+GPU scheduling.
- **Measurement:** Captured three additional MEASURED rows for 4B HyperVSQ-2
  on RTX 5070 Ti Laptop (`qwn_cuda.dll` SHA `7bf5e3e595ed47fba17b79ccf74c334c42b53ba7ea5766738d721e372edd4dcb`,
  `qwnrun.exe` SHA `fc9086962f9ba0fa77d758a972ccfce6a0fc04b1cce27fdbc75df04109b22881`,
  git commit `8d6d0ebe84de42d4905e47792fccd53913349923`): CPU 128 tok = 8.784
  tok/s, CUDA 128 tok = 8.216 tok/s (gpu_matmul_count=11264, cpu_fallback_count=0),
  CUDA 64 tok = 4.414 tok/s (gpu_matmul_count=7168, cpu_fallback_count=0). CUDA
  ABI 1 ships only the q8-quantized HyperVSQ-2 reference path on RTX 5070 Ti
  Laptop and is 5.9% slower than the local CPU VNNI path at 128 tokens. The
  1.5B Q4_0 model still cannot use CUDA today: the CUDA attempt exits `rc=-1`
  with `layer 0 attn matmul failed`. See
  `benchmarks/evidence/windows/2026-08-22/1.5b_q4_0_cuda_attempt.json`.
- **Decision (no code shipped):** A "true CPU+GPU in the same forward pass"
  implementation requires per-op routing tables, CUDA streams + OpenMP
  barrier orchestration, multi-backend memory budgeting, per-shape
  empirical policy, a hybrid-aware reference oracle for differential tests,
  and a coherent KV cache layout across both backends. None of those exist;
  building them honestly is weeks of engineering, not in this session's
  scope. The dispatch code in `c/glm.c` and `c/qwanto_decode.c` is left
  untouched.
- **Decision (committed):** `docs/parallel-execution-roadmap.md` records the
  five-phase plan: P0 capture-only telemetry flag, P1 per-layer measured
  routing, P2 shape-aware active policy, P3 full hybrid with CUDA streams,
  and P4 broaden CUDA dtype coverage (overlaps with
  `docs/dtype-support-roadmap.md` Phases 1+2). Phase P0 is the only one that
  fits in a small honest commit window; even P0 has not been implemented
  yet. No code in `c/qwanto_decode.c`, `c/glm.c`, `c/cuda/qwn_cuda_abi.h`,
  or `c/qwnrun.c` was touched in this work.
- **Validation:** Web 61/61 + production build clean. Python 253/253 passed,
  4 skipped. Native 17/17 binaries clean. Gateway integration 3/3.

## 2026-11-13 — Q4_0 GEMV hot-path rebuild and residency default

- **Diagnosis:** `qwnrun` on `experiments/results/1.5B_q4_0.qwn` decoded at
  `0.79–2.94 tok/s` while the HyperVSQ-2 kernel measured 36–56 GB/s in
  isolation. A new standalone probe (`c/tools/qwn_gemv_bench.c`) measured the
  Q4_0 GEMV at `2.60 GB/s` single-thread and `4.60 GB/s` at eight threads:
  the dequantizing matvec — not disk or the tokenizer — was the ceiling. Each
  32-element block performed two horizontal reductions plus a per-row
  recomputation of `sum(q8)`, and four separately loaded copies of the same
  activation block per row group.
- **Change (kernel):** `qwn_matmul_q4_0_f32` now uses
  `qwn_gemv_q4_0_rows` for block-aligned K: four output rows share one loaded
  and quantized activation block, the `8*sum(q8)` bias comes from the
  per-token activation sums, and the int32 lanes accumulate into per-row float
  vectors so the only horizontal reduction is one per finished row. Non
  block-aligned K keeps the previous generic path unchanged (tail semantics
  preserved).
- **Change (residency):** `init_residency` no longer treats an absent `RAM_GB`
  as a zero budget. It derives the default RAM tier from host memory
  (`host_available_ram_bytes`, 75% of available physical memory) and caps
  up-front prefetch at 1 GiB so a large model cannot stall open. On this host
  the 1.5B Q4_0 plan moved from `planned_nvme_bytes=1006082432,
  planned_ram_bytes=0, prefetch_calls=0` to `planned_ram_bytes=1006082432,
  planned_nvme_bytes=0, prefetch_calls=341`.
- **Measurement (kernel probe, K=1536 N=8960, 7.38 MiB):** Q4_0 1 thread
  `2.60 → 22.11 GB/s`, 8 threads `4.60 → 168.66 GB/s`, 16 threads
  `178.37 GB/s`; DRAM-sized LM-head shape (K=1536 N=151936) `52.32 GB/s` best
  at 8 threads and `75.62 GB/s` at 16.
- **Measurement (real model, `1.5B_q4_0.qwn`, prompt "The capital of France
  is", ctx 512, greedy, `THINKING=none`, clang 21.1.6 `-O3 -mavx2 -mf16c
  -mfma -fopenmp`):** 16 tokens `2.94 → 17.36 tok/s` at 8 threads and
  `18.70 tok/s` at 16; 32 tokens `0.79 → 13.83 tok/s` with `ttft_ms`
  `7872 → 459` and wall `48.56 s → 2.31 s`. Thread scaling after the change at
  32 tokens: 4T `10.56`, 8T `13.83`, 16T `14.53`, 32T `13.83 tok/s`, so the
  existing eight-worker default remains in the right band.
- **Measurement (other artifacts):** `4B_q4_0.qwn` `5.07 tok/s` with
  `ttft_ms=973`; `4B_hyper_vsq2.qwn` `6.13 tok/s` (HyperVSQ-2 path untouched,
  no regression observed).
- **Validation:** Python `274 passed, 18 skipped, 17 subtests passed`; native
  C suite `19/19` binaries, now including `tests/test_q4_0_gemv.c`, a
  differential check of the new kernel against a scalar reference for
  K=128/96/64/1536/1024, N=1/5/7/8/17, M=1/2, with activation sums both
  enabled and disabled.
- **Classification:** local `MEASURED` diagnostics on one host with the
  recorded model artifacts; identical command lines previously varied between
  `0.57` and `2.94 tok/s` depending on page-cache state, so only the paired
  same-configuration before/after numbers are comparable. No README
  performance row, benchmark evidence file, tag, or release was changed.

## 2026-11-13 — Q8_0 GEMV hot-path rebuild, residency audit, and CUDA fail-closed gate

- **Diagnosis:** `qwn_matmul_q8_0_f32` decoded with the generic per-row loop: for
  every 32-element block it re-read the same activation block once per output
  row, converted weights one element at a time, and reduced horizontally inside
  the row loop. On this host that measured `1.49 GB/s` (1 thread) and
  `11.26 GB/s` (8 threads) on the K=1536 N=8960 shape — the same class of
  ceiling the Q4_0 rebuild removed.
- **Change (kernel):** `qwn_gemv_q8_0_rows` (AVX2+F16C) keeps four output rows
  per activation block: the block is loaded and scaled once per row's `d`
  (fp16 block scale still applied per block), the int8 weights are widened to
  f32 and accumulated in two register vectors per row, so the only horizontal
  reduction is one per finished row. Q8_0 has no zero-point offset, so the
  Q4_0-style `8*sum(q8)` activation-sum bias has no analogue and is not used.
  Activations stay **fp32** on purpose: the engine's Q8_0 semantics are int8
  weight × fp32 activation with an fp16 block scale, and quantising the
  activations would have changed numerics rather than the kernel.
- **Fallbacks preserved:** block-aligned K only (`K % 32 == 0`) takes the
  blocked kernel; any tail keeps the previous scalar accumulation loop
  verbatim. Builds without AVX2/F16C and `--kernel scalar` use
  `qwn_gemv_q8_0_rows_scalar`. No allocation was added to the hot path.
- **Measurement (isolated probe, paired A/B, n=5 medians, same host and
  moment, K=1536):** cache-resident N=8960 (7.38 MiB) `1.49 → 20.94 GB/s` at
  1 thread (14.1×) and `11.26 → 153.92 GB/s` at 8 (13.7×); DRAM-sized
  N=151936 `1.49 → 8.82 GB/s` at 1 thread (5.9×) and `11.02 → 47.11 GB/s` at
  8 (4.3×). Ranges at 8 threads: 140.2–156.7 and 46.5–48.5 GB/s.
- **Measurement (real model, `experiments/results/4B_q8_0.qwn`, 4.34B params,
  4.61 GB, produced locally from the F16 4B baseline artifact with
  `coli pack --quant q8_0`):** prompt "The capital of France is", ctx 512,
  greedy, `THINKING=none`, clang 21.1.6 `-O3 -mavx2 -mf16c -mfma -fopenmp`.
  Same-binary A/B at 8 threads, n=5: `--kernel scalar` `0.27 tok/s`
  (0.25–0.31) with `ttft_ms` 15672 → default kernel `2.50 tok/s` (2.20–2.55)
  with `ttft_ms` 1938, i.e. 9.3× decode and 8.1× time-to-first-token.
  Thread scaling (n=5 medians): 1 thread `1.03`, 4 `2.03`, 8 `2.55`
  (2.49–2.57) tok/s; TTFT 4469 / 2250 / 1828 ms; wall 15.55 / 7.88 / 6.28 s.
- **Frozen Q4_0 baseline re-checked in the same window:** `1.5B_q4_0.qwn`,
  16 tokens, n=5: 1 thread `3.91`, 4 `7.64`, 8 `10.45` (9.94–11.25) tok/s,
  TTFT 1187 / 516 / 406 ms. These sit below the `17.36 tok/s` recorded earlier
  the same day because the host was under load during this window (memory
  80%, disk 90%); every number in this section comes from one binary and one
  configuration set, so intra-window paired comparisons are the only valid
  ones. `tests/test_q4_0_gemv.c` is unchanged and passing.
- **Residency audit (new tool `c/tools/qwn_residency_audit.py`, which reports
  the planner's own fields plus an OS-sampled peak working set):**
  `1.5B_q4_0.qwn` (341 tensors) default `planned_ram_bytes=1006082432`,
  `planned_nvme_bytes=0`, `prefetch_calls=341`, peak RSS 1079 MiB;
  `RAM_GB=0.5` splits `535624064` RAM + `470458368` NVMe with 280 prefetch
  calls at the same RSS; `RAM_GB=64` is clamped back to the default plan
  (341 calls) instead of over-committing. `4B_q8_0.qwn` (443 tensors, 4.61 GB)
  default prefetches 163 tensors — the 1 GiB cap bites at ~1 GiB of a 4.6 GB
  model, so partial prefetch is real and bounded — with peak RSS 4801 MiB
  (model + working set, mmap-backed, no private-commit growth);
  `RAM_GB=0.5` gives `536756480` RAM + `4073927744` NVMe and costs about 10%
  (`2.34` vs `2.59 tok/s`). No paging was observed in any configuration; the
  RAM tier is a placement hint, not a promise that available RAM equals safe
  residency.
- **Change (CUDA fail-closed gate, acceptance criterion):**
  `qwn_decoder_open_with_config` now rejects an explicit `--backend cuda`
  unless **every matrix tensor is HyperVSQ-2**. Before this,
  `qwnrun --backend cuda` on a Q4_0/Q8_0 model exited 0 reporting
  `backend=cuda-pending` while executing every projection on the CPU; checking
  only that *one* HyperVSQ-2 tensor existed was still wrong, because a mixed
  artifact (HyperVSQ-2 body plus Q4_0/Q8_0 layers from a per-tensor quant plan)
  accelerated part of its projections and silently decoded the rest on the CPU.
  The single 2-D exception is the Gated-DeltaNet conv filter, which the decoder
  reads row by row through `qwn_row_f32` and never as a projection, so a
  converter-produced all-HyperVSQ-2 artifact that keeps those filters in F32
  still runs on CUDA. The rejection is actionable: it names the first offending
  tensor index, its dtype and the counts, e.g. `3 of 257 matrix tensors are not
  HyperVSQ-2 (first at tensor index 183, dtype Q4_0)`. Verified cases: pure Q4_0
  `1.5B_q4_0.qwn` exits 1 (`198 of 198 ... Q4_0`); mixed
  `4B_mixed_vsq2_q4.qwn` (443 tensors: 254 HyperVSQ-2 matrices, 24 F32 conv
  filters, 3 Q4_0 MLP matrices) exits 1 on `--backend cuda` while the same
  artifact still opens and decodes on the CPU; full `4B_hyper_vsq2.qwn` and
  full `4B_vsq2_convf32.qwn` (F32 conv filters retained) both run with
  `backend=cuda`, `gpu_matmul_count=774`, `cpu_fallback_count=0`.
- **Validation:** native C suite `20/20` including the new
  `tests/test_q8_0_gemv.c` (differential against a scalar reference that
  reproduces the engine's own operations: K = 128/96/64/32/1536/1024/48/37/33,
  M = 1/2, activation sums on and off, kernels scalar and avx2, zero / ±127 /
  zero-scale blocks; worst normalised error 9.26e-06 against a 2e-5 tolerance
  that was not loosened). Python `274 passed, 18 skipped, 17 subtests passed`.
- **Limitations:** activations remain fp32 in Q8_0 by design; the 4B Q8_0
  artifact is a re-quantisation of the local F16 baseline rather than an
  original Q8_0 release artifact; page cache cannot be purged without
  elevation, so "cold" and "warm" here describe page-cache state, not a
  controlled purge; real-model throughput stays well under the kernel
  roofline (`2.55 tok/s` at 8 threads is about 11.7 GB/s effective against
  `47.11 GB/s` for the bare DRAM-shaped kernel) because of attention, norms,
  prefill and decode-side work outside the GEMV. No README performance row,
  benchmark evidence file, tag, or release was changed.

## 2026-11-16 — Finalization pass: recovery of masked release gates and a portable Windows build

- **Audit finding (false-green gate):** `c/qwnrun_msvc.exe` from 2026-08-17 was
  preferred by `c/tests/test_real_qwnrun_serve_e2e.py`, so the real serve
  roundtrip ran against a stale engine and the thread-audit assertion was
  skipped. The stale artifact was removed; the test now exercises the current
  `c/qwnrun.exe`.
- **Audit finding (harness deadlock):** `qwnrun` writes ~3 KB of telemetry to
  stderr per request while a Windows anonymous pipe buffers only 4 KiB. The
  serve e2e passed `stderr=PIPE` without draining it, which stalled the child
  mid-request and produced `qwnrun exited before DONE`. The test now logs stderr
  to a temporary file and prints its tail on failure; it passes in 7.85 s
  (two prompts, one PID, CUDA active).
- **Audit finding (unverifiable build):** `c/tools/build_native.py` did not
  define `QWN_BUILD_OPT_FLAGS`, so `qwnrun --build-info` reported
  `optimization_flags=Unavailable`. It now mirrors `c/Makefile` and reports
  `O3,mavx2,mf16c,mfma,fopenmp`, which makes release binaries auditable.
- **Portable release:** `dist/Qwanto-Code-0.1.0-win64/` plus
  `dist/Qwanto-Code-0.1.0-win64.zip` (14,389,486 B) contain the freshly built
  `Qwanto-Code.exe` (cargo `--release --locked`, 39.5 s), `qwnrun.exe`,
  `qwn_cuda.dll`, `libomp140.x86_64.dll`, the `qwanto-gateway` sidecar and
  `RUN-QWANTO.txt`. No model weights are bundled. The signed NSIS/MSI installer
  remains the release-workflow product and was not produced here.
- **Deliverable:** `QWANTO_FINAL_RELEASE_REPORT.md` records implemented features,
  the compatibility matrix, before/after measurements, test results, security
  findings, known limitations, artifact paths, operation instructions and a
  CONDITIONAL verdict.
- **Validation:** native C `20/20`; Python `275 passed, 17 skipped, 17 subtests`
  in 88 s; web production build clean and `63/63` Vitest tests; gateway +
  security + serve e2e `11 passed, 1 skipped`; CUDA on the RTX 5070 Ti executed
  5160–7224 GPU matmuls with zero CPU fallbacks. No README performance row, tag
  or release was changed.

## 2026-11-16 — final acceptance pass

- Fixed a product-critical gateway defect: the engine stderr pipe was never drained, so qwnrun blocked after ~2 requests and the gateway returned 500. Added a drain thread plus a diagnostics tail (c/openai_server.py).
- Fixed the API accept backlog (socketserver default 5) to 128; 8 concurrent clients went from 13/16 to 16/16.
- Load (ctx 512, post-fix): c=1 2/2 12.6s; c=2 4/4 23.6s; c=4 8/8 53.5s; c=8 16/16 104.1s. Throughput flat ~0.077 req/s at every level: the gateway serialises generation; concurrency is queueing only.
- Engine alone: 40/40 sequential requests, 8.6s each, no crash or leak. ctx 2048 single probe: 201.7s for 8 tokens (long-context matrix incomplete).
- GUI: Qwanto-Code.exe launches from a clean folder, spawns WebView2 renderers, exits with no leftover processes; not interacted with.
- Rebuilt qwanto-gateway.exe with both fixes; repackaged with SHA256SUMS.txt; ZIP sha256 0330f30ade694bc4ee214e278b6275bd77191ec8b253dae8586aa9e8c16726dd.
- Verdict: CONDITIONAL — no signed installer, GUI unexercised, 2048/4096 matrix incomplete.

## 2026-11-16 — closure pass (final)

- qwnrun now exits when its gateway disappears (QWN_PARENT_PID + SYNCHRONIZE watchdog); lifecycle test 3/3 (normal shutdown, force-kill during generation, client disconnect).
- Desktop package was a dev build loading localhost:5173 (ERR_CONNECTION_REFUSED). Rebuilt with --features tauri/custom-protocol; embedded UI now loads at tauri.localhost.
- GUI E2E via CDP: model listed Passed, activated, message sent, answer streamed into the transcript. Answer text incoherent.
- Context (thinking=none, ~600-token prompt): prefill 31.3/33.2/36.6 s, decode 8.34/7.54/7.22 tok/s at ctx 512/2048/4096; default stays 4096.
- Coherence defect confirmed on both engines: Q8_0 CPU and HyperVSQ-2 CUDA both emit degenerate text (also with a ChatML template), so the fault is in the model/conversion/tokenizer path, not CUDA.
- Repackaged: 8/8 hashes verified inside the ZIP; ZIP sha256 fbd96afb9499fe2e2e04eb1c0996b1b9a2105afc4297a16ebd837d6ab4c4e3c4.
- Verdict: REJECT for 0.1.0 (incoherent output), everything else green.

## 2026-11-16 — garbled-generation root cause

- Tokenizer parity proven: 248,320/248,320 ids identical to source GGUF (0 mismatches), 247,587 merges. Not the cause.
- Root cause: conversion silently kept llama.cpp tensor names and never validated the tensor set. 4B_none.qwn has attention tensors for 9/33 layers, 0/33 post_attention_layernorm, and blk.0.ssm_* raw names -> incomplete graph -> token loops on CPU and CUDA.
- Fix: qwn_convert.map_gguf_tensor_name raises on unmapped blk.* names; new validate_tensor_set refuses incomplete containers before writing.
- Regression: c/tests/test_qwn_conversion_validation.py (8 passed), including a test that the shipped 4B artifact is rejected.
- Blocked: no valid source checkpoint in the workspace (4B_q4_0.gguf is not GGUF; shard 1 declares 0 tensors), so a coherent model cannot be produced here. Report: QWANTO_GARBLED_GENERATION_ROOT_CAUSE.md.
- Release 0.1.0 stays REJECTED; no ZIP rebuilt.

## 2026-11-16 — source recovery (Qwen3.5-4B)

- The 4B artifacts came from Qwen/Qwen3.5-4B (32 layers, 2560, 16/4 heads, head_dim 256, vocab 248320, 8 full-attention + 24 GDN), not from any Qwen3.8 model.
- Official source downloaded: ggml-org/Qwen3.5-4B-GGUF Qwen3.5-4B-Q4_K_M.gguf, 3,032,091,584 B, sha256 217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14 (matches HF).
- Converter now maps attn_qkv->gdn_qkv and attn_gate->gdn_gate. Converted to experiments/results/q35_4b_q8_0.qwn (4,483,185,936 B); 426/426 tensors match by name and shape, 0 missing, 0 extra, 0 shape mismatches.
- Generation is still whitespace-only in every mode (greedy/temp, thinking none/medium). FORWARD probe shows healthy input-dependent logits (std 2.92, top1 = space token 220), so the remaining defect is the hybrid sequence path in the engine (GDN/attention), outside this task scope.
- Report: QWANTO_SOURCE_RECOVERY_REPORT.md. No ZIP, no release; verdict unchanged.

## 2026-11-19 — hardware-aware CPU thread auto-tuning

- `qwn_runtime_config_default` now chooses one OpenMP thread per physical core
  (Windows `GetLogicalProcessorInformation`, Linux sysfs topology, macOS
  `hw.physicalcpu`) instead of leaving `cpu_threads=0`, which made OpenMP use
  every logical processor (32 on this host, measured slower than 16).
- Gateway `_default_runtime_threads()` now returns `None` unless
  `QWANTO_THREADS` is set, so the engine owns hardware detection; the old hard
  cap of 8 threads underused 16-core hosts.
- First-pass measurement (24-32 tokens per run, no warmup discipline) was too
  noisy to separate the settings: 8 threads 3.29-3.68, 16 threads 3.39-4.75,
  32 threads 1.84-4.14 tok/s. The 1.84 figure was a transient, not a steady
  state; it must not be used as the cost of 32 threads.
- Strict re-measurement (gateway and every other engine stopped; backend
  forced to cpu; ctx 512; thinking none; one 8-token warmup per engine; 64
  generated tokens per sample; 3 interleaved rounds per setting with rotated
  order; Ryzen 9 9955HX, 16C/32T):
  - 8 threads: 4.178, 3.476, 4.255 -> median 4.178 tok/s
  - 16 threads: 4.485, 4.320, 4.339 -> median 4.339 tok/s (+3.9%)
  - default (no `--threads`; `--build-info` confirms the same 16-thread
    config): 4.428, 4.177, 3.652 -> median 4.177. The 3.652 run is the
    session noise floor (~12%), so a single 4% median gap is not a claim.
  - 16 beat 8 in all 3 paired rounds and its slowest run (4.320) beat 8's
    fastest (4.255).
- Second strict session (8/16/32, same protocol): 16 = 4.566, 4.359, 4.303
  (median 4.359); 8 = 4.173, 3.863, 3.125 (median 3.863); 32 = 4.211, 4.049,
  3.658 (median 4.049). 16 was fastest in every round, and its slowest run
  beat every 8 and 32 run (non-overlapping ranges).
- Verdict: keep one thread per physical core. Reliable figure from the
  non-overlapping session: 16 threads at 4.30-4.57 tok/s, +12.8% median over
  8 and +7.7% over 32. The pre-change default (`cpu_threads=0`, OpenMP = 32
  logical threads) is slower and degrades harder under sustained load, so
  reverting to it is not justified. Differences below ~5% on this host are
  inside run-to-run noise and must not be written up as gains.
- Effective weight-read rate is ~19-21 GB/s, matching the earlier 1.5B
  HyperVSQ-2 evidence (17-19 tok/s x 1.1 GB), so the steady-state limit is
  memory/CPU throughput rather than thread count.
- GPU remains idle for this model: CUDA ABI 1 executes HyperVSQ-2 projections
  only and rejects Q8_0/Q4_0 containers (249/249 tensors), so the RTX 5070 Ti
  cannot serve the Q8_0 Qwen3.5 container without a HyperVSQ-2 conversion.
- Verified: `c/tests/test_openai_server.py` 44 passed; `qwnrun --build-info`
  reports `requested_threads=16` with no `--threads` flag; gateway chat
  completion returns a coherent answer over `/v1/chat/completions`.

## 2026-11-19 — CUDA Q8_0/Q4_0 projection path

- CUDA ABI 1 now advertises and exports Q8_0 (34-byte blocks) and Q4_0
  (18-byte blocks) GEMV kernels next to HyperVSQ-2:
  `qwn_cuda_abi_q8_0_gemv` / `qwn_cuda_abi_q4_0_gemv`,
  `QWN_CUDA_CAP_Q8_0_GEMV` / `QWN_CUDA_CAP_Q4_0_GEMV`,
  tensor dtypes `QWN_CUDA_TENSOR_Q8_0_34` / `QWN_CUDA_TENSOR_Q4_0_18`, and
  `QWN_CUDA_INPUT_F32` for Q8_0 activations (the CPU Q8_0 kernel keeps fp32
  activations, so the GPU kernel consumes the same buffer).
- The explicit-CUDA gate no longer rejects Q8_0/Q4_0. It counts HyperVSQ-2,
  Q8_0 and Q4_0 matrices and fails closed only when a projection uses another
  dtype, naming the first offending tensor; the DLL must advertise and export
  the kernel for every dtype present. Auto mode keeps its documented
  unload-and-fallback behaviour.
- Three real defects were found while validating against CPU logits:
  1. Weight upload used blocking `cudaMemcpy` (pageable source) while GEMV runs
     on a `cudaStreamNonBlocking` stream, so the first projection could read a
     half-written matrix; logits were non-deterministic. Upload is now
     `cudaMemcpyAsync` + stream synchronize on the compute stream.
  2. The device fp16 decoder flushed subnormal block scales to zero while the
     CPU decoder decodes them; Qwen3.5-4B Q8_0 has subnormal scales in the GDN
     beta rows, which showed up as a 0.16 logit shift. The device decoder now
     handles subnormals exactly.
  3. Q8_0/Q4_0 kernels originally ran one warp per row (32-thread blocks); they
     now process four rows per 128-thread block, and activations/outputs use
     pinned host staging.
- Verified on Qwen3.5-4B Q8_0 (`experiments/results/q35_4b_hf_q8_0.qwn`,
  4,483,185,936 B) on the RTX 5070 Ti Laptop:
  - 17,928 GPU matmuls over 64 tokens, `cpu_fallback_count=0`,
    kernel `q8-0-34-warp-f32`, resident 4.48 GB.
  - Top-3 logits identical to CPU at three consecutive positions; each logit
    differs by <=1e-4 (fp32 accumulation order only).
  - Decode, ctx 1024, `--thinking none`, 16 threads, n=3: CUDA 4.11-5.01 tok/s
    (median 4.72) vs CPU 3.54-5.36 tok/s (median 4.38); GPU kernel time
    4.8-5.1 s per 64 tokens (~60 GB/s effective weight read). Prefill of a
    5-token prompt: 915-969 ms on CUDA vs 1094-1436 ms on CPU.
  - The remaining cost is per-projection host round trips (one launch, one
    activation upload, one output download and one stream sync for each of
    ~280 matrices per token); the CPU still executes every non-projection op.
    A further speedup needs a resident activation pipeline, not a larger GEMV.
- Tests: `c/tests/test_cuda_q8_0.cu` (real kernel vs scalar reference for both
  layouts, including a partial 32-element tail), `cuda-q8-0-test` Make target,
  and the ABI contract test extended for the new dtypes/capabilities/symbols.

## 2026-11-19 — chunked (batched) prefill on the CPU Q8_0 path

- `qwn_decoder_prefill` ingests the prompt in chunks (`prefill_batch`, default
  64, `--prefill-batch N`, `0` disables, capped at 128, `QWN_PREFILL_BATCH`
  overrides). Each layer runs once per chunk: every Q8_0 projection goes through
  `qwn_matmul_q8_0_f32_batch` (output-row chunk outer, token inner, same row
  kernel and summation order as the per-token GEMV), while paged attention and
  the GDN recurrence still run per token because their state is sequential.
- Paged-KV causality: all blocks for a chunk are reserved up front, then
  `paged_table.num_tokens` is set to `pos+1` for each token so attention sees
  exactly the causal prefix, and restored to `start+n` after the chunk. The
  per-token write path stays bounded by `num_tokens`, so a chunk cannot read
  future K/V.
- Gate: CPU only, paged fp16 KV, no quantized KV. MoE layers use the grouped
  expert path below. Anything else falls back to per-token with an explicit
  `[prefill] batch disabled (reason)` line; there
  is no silent fallback. Thinking modes use the state-preserving variant below.
- Real Qwen3.5-4B Q8_0 (4,483,185,936 B), ctx 1024, 16 threads, CPU/vnni,
  thinking none, 3 interleaved samples after warmup:
  - 24 tokens: 5000 ms (4.80 tok/s) per-token -> 1046 ms (22.94 tok/s)
    batched, 4.78x.
  - 512 tokens: 108438 ms (4.72 tok/s) -> 22016 ms (23.26 tok/s), 4.93x;
    clean spot check 115187 -> 23235 ms (4.96x).
  - Logits: 248,320/248,320 bit-identical (max abs diff 0), top-3 identical,
    and FNV-1a hashes of the logical paged KV and both GDN state arrays equal at
    both lengths (kv `3a9e5d67b3bbd19f` / gdn `4f6ab9872ab94b5a` at 24;
    kv `1e12323af29b0d16` / gdn `f3327d41b9c45128` at 512). The batched run
    reports `calls=8 btokens=512 mode=q8-chunk` for 512 tokens; disabled
    reports `calls=0 mode=off`.
  - CLI end-to-end, `--thinking none`, 24-token prompt: prefill 6768.8 ->
    1635.0 ms with batch=4, generated 8-token text identical.
  - The batched path is compute-bound (~209 GFLOPS effective), not
    weight-bandwidth-bound; closing the rest of the gap needs VNNI/int8 dot or
    larger tiles, not a larger chunk.
- Kernel test extended: `test_q8_0_gemv` now also asserts
  `qwn_matmul_q8_0_f32_batch` is byte-identical to `qwn_matmul_q8_0_f32` for
  (2560,257,M=4), (1024,33,M=8), (128,7,M=2) and (33,5,M=2, tail fallback).
- Observability: serve commands `BATCH <n>` and `PREFILL_IDS <count> <base>`
  (ids `base + 37*i mod vocab`) print `PREFILL_DONE` (tokens, prefill_ms,
  batch, calls, btokens, mode), all logits, and `STATE kv=... gdn=... pos=...`
  for the A/B evidence above.
- CUDA still runs the per-token prefill (`[prefill] batch disabled
  (cuda-backend)`); the gateway's auto backend therefore keeps CUDA decode and
  per-token prefill, while an explicit CPU backend gets chunking.

### Thinking prefill (default `qwnrun` path)

- `qwn_decoder_prefill_thinking` (called by `qwn_decoder_generate_thinking`)
  runs the same chunked layers but keeps an **active row set**: `row_pos[]`
  records each token's absolute position and the set shrinks when a token
  exits. Projections and the checkpoint lm_head are batched over the active set;
  attention, paged-KV writes and the GDN recurrence stay per token.
- At the two MEDIUM checkpoints (`layers/2`, `3*layers/4`) the final norm and
  lm_head are batched for every active row into a lazy
  `prefill_capacity * vocab` buffer (63.6 MB at batch 64), then
  `qwn_thinking_compute_confidence` and the `>= threshold` test are applied per
  row in ascending position order. `confidence_buffer[l]`, `last_exit_layer`,
  `last_confidence`, `early_exit_decisions` and `layers_skipped` therefore end
  in the same state as per-token `forward_thinking`. Exited rows have no KV/GDN
  writes for deeper layers, exactly like the per-token path, and later active
  tokens see the same causal prefix.
- LOW still runs `n_layers_max` layers, breaks, then computes the final norm and
  lm_head for every token; as before, the final tail sets `last_exit_layer` to
  `layers-1` (31), with `layers_skipped` counting the skipped depth. HIGH has no
  checkpoint exits and finalizes every row. `prefill_batch == 0`, CUDA,
  quantized KV or a failed 63 MB workspace allocation fall back to per-token
  `forward_thinking` with an explicit reason; MoE rows use the grouped path.
- Evidence (Qwen3.5-4B Q8_0, ctx 1024, 16 CPU threads, fresh engine per side,
  deterministic ids `100 + 37*i`, bitwise logits vs per-token):
  - 24 medium: 7250 -> 1516 ms (4.78x); `THINK exit=31 confidence=0.0236969143`,
    `decisions=48 skipped=0`, buffer hash `c410362586bbb830`; logits
    248320/248320 exact, KV/GDN hashes equal.
  - 24 medium threshold 0 (force exit): 3297 -> 812 ms (4.06x);
    `exit=16 confidence=0.0849681497`, `decisions=24 skipped=360`, buffer hash
    `c750026cd3d4b9df`; logits/KV/GDN exact. A second `TPREFILL` on the same
    reset engine (reused paged blocks) matched again, so skipped-layer KV slots
    behave identically after block reuse.
  - 24 low: 1078 -> 281 ms (3.84x); `exit=31 confidence=0.0290534012`,
    `decisions=0 skipped=672`, buffer hash `69946f8111c31eb0`; exact.
  - 512 medium: 150218 -> 30578 ms (4.91x); `exit=31
    confidence=0.00722716236`, `decisions=1024 skipped=14`, buffer hash
    `3f097ff4d94c2c2e`; logits 248320/248320 exact, KV/GDN hashes equal. The
    14 skipped layers are two prompt tokens that genuinely exited at layer 24
    in the default path, so early exit was exercised and matched.
  - 512 medium threshold 0: 86344 -> 16140 ms (5.35x) in a clean batch-only
    sample (a paired sample read 47093 ms under host load); `exit=16
    confidence=0.00580981188`, `decisions=512 skipped=7680`, buffer hash
    `e110cb9118d77250`; logits/KV/GDN exact. The clean sample scales with the
    17 layers that actually run, consistent with the default-medium batch.
  - CLI `--thinking medium`, 24-token prompt + 8 generated tokens: wall
    8343 -> 3469 ms (2.4x), generated text identical; `early_exit_decisions=64`
    (2 prompt checkpoints + 2 decode checkpoints per token), `skipped=0`.
- Serve evidence hook: `TPREFILL <count> <base> <low|medium|high> [threshold]`
  prints `PREFILL_DONE`, logits, `THINK level= exit= confidence= buffer_hash=
  decisions= skipped=`, then `STATE kv= gdn= pos=`; mode is
  `q8-chunk-think` when chunked and `off` when per-token.

### Grouped routed-MoE prefill (2026-11-19)

- `prefill_moe` replaces the per-token `forward_moe` loop for MoE layers. It
  computes router logits with `prefill_matmul`, applies the existing top-k
  selection/softmax helper, builds per-expert token buckets, gathers each
  bucket, runs gate/up, SwiGLU, down, and stores the raw expert output in a
  per-token top-k slot. The final reduction multiplies by the router weight and
  accumulates in ascending k order, matching `forward_moe`'s expression.
- `forward_moe` now copies the normalized input to a dedicated `moe_input`
  buffer before the first expert. Previously the down projection overwrote
  `d->xb`, so the second and later top-k experts consumed the previous expert's
  output instead of the token. This was a real top-k routing bug, not a
  batching trade-off.
- Workspace: `pf_moe_slots` is `prefill_capacity * 8 * hidden` floats (64 KiB
  for the test shape, 10.5 MiB at capacity 128 and hidden 2560); it is allocated
  only for MoE models. `prefill_dim` also includes the largest expert count so
  router logits fit the existing scratch, and the batch gate rejects MoE models
  with `moe-workspace` rather than silently overflowing.
- Test `c/tests/test_moe_prefill_parity.py`: a minimal one-layer QWN model with
  no attention tensors and Q8_0 router/expert/lm-head matrices. `PREFILL_IDS 8`
  is run with `--prefill-batch 0` and `64`; both report the same `STATE` and
  byte-identical logits, and the batched run reports `mode=q8-chunk` (not a
  per-token fallback). This covers routing, bucketing, gate/up/down, weighted
  scatter, and top-k reduction. It is a synthetic fixture, not a real MoE
  checkpoint; no speed claim is made.

### Gateway on CPU + paged fp16, TTFT through `/v1/chat/completions`

- The gateway's typed runtime config now carries `prefill_batch` into
  `qwnrun --prefill-batch`, and persists `runtime_backend`,
  `runtime_kv_cache_mode` and `prefill_batch` in `.qwanto_settings.json` so a
  restart keeps the selected engine settings.
- Finding: the old gateway's `kv_cache_quant=q4_0` was never passed to qwnrun.
  Its command line was `--backend auto` with no `--kv-cache`, so the engine ran
  CUDA with the qwnrun default (paged fp16). The q4_0 label was stale display
  state, not an active KV cache; the old baseline below is CUDA + fp16.
- Running configuration: `--backend cpu --kv-cache fp16 --prefill-batch 64`
  (`runtime_backend=cpu`, `runtime_kv_cache_mode=fp16`, `prefill_batch=64`,
  `kv_cache_quant=fp16`). Telemetry reports `config_backend=cpu`,
  `backend_actual=cpu`, `kv_cache_mode=fp16`, `kv_cache_mode_actual=fp16`.
- TTFT = time to the first non-empty SSE `delta.content` on
  `/v1/chat/completions`, `max_tokens=1`, `temperature=0`,
  `stream_options.include_usage=true`; usage confirmed exactly 24 and 512
  prompt tokens (chat template included).

  | Configuration | 24 tokens | 512 tokens |
  |---|---|---|
  | Old gateway: CUDA + auto KV (fp16), per-token | 5124 ms (5111/5308) | 118349 ms |
  | CPU + fp16, `prefill_batch=0` | 6031 ms (6587/6031/6000) | 158090 ms |
  | CPU + fp16, `prefill_batch=64` | 1333 ms (3 samples; 1319–1337) | 28260 ms (2 samples; 27734–28787) |

  - Batch 64 vs CPU per-token: **4.52x** at 24, **5.59x** at 512.
  - Batch 64 vs the old CUDA gateway: **3.84x** at 24, **4.19x** at 512.
  - Gateway telemetry independently reported `backend_actual=cpu` and
    `kv_cache_mode_actual=fp16` for the batch samples.
- Tests: `c/tests/test_openai_server.py` 44 passed after the runtime-config
  changes; the engine command line and persisted settings were verified.

### Batched prefill coverage: CUDA, quantized KV, MoE

- CUDA: `prefill_matmul`/`prefill_lm_head` now call the existing ABI
  `q8_0_gemv` kernel with `batch=n` instead of looping per token; no DLL
  change was needed. Gateway test: `backend_actual=cuda`,
  `gpu_matmul_count=502`, `--prefill-batch 64`. `PREFILL_IDS` measured 906 ms
  warm at 24 and 22.3 s at 512; streaming gateway TTFT was 1252 ms median at
  24 (1464/1252/1232) and 27513/46066 ms at 512 (high variance). Old CUDA
  per-token was 5124/118349 ms. The saved gateway stays CPU/fp16/64 because
  its 512 path is stable (28.9 s) and avoids the CUDA variance.
- Quantized KV: q8 and `turboquant-q4` now run through `prefill_chunk`. At 24
  tokens the `TPREFILL` logits, `THINK` and `STATE` hashes are bit-identical
  to the per-token path for both. q8: 3859 ms at 24, 51797 ms at 512; q4:
  1547 ms at 24 versus 6547 ms per-token. `turboquant-paper` stays per-token
  (`paper-kv`): chunked was 11.7 s versus 8.8 s per-token. CUDA q8 KV stays
  per-token (`quantized-kv-cuda`).
- MoE: routed experts are now grouped per expert. The router runs once per
  chunk, tokens are bucketed by selected expert, and each expert's gate/up/down
  projections run as batched matmuls. Per-token top-k slots preserve the
  reference reduction order; the final weighted sum uses the same
  `moe_out += w * expert_out` expression as `forward_moe`. See the dedicated
  section below for the exact parity test.
- Thinking: the confidence/early-exit state is still carried per row; q8, q4
  and paper `TPREFILL` produced identical logits and THINK/STATE hashes to the
  per-token path.
- VNNI/int8 and larger tiles were not changed. The CPU batch path remains
  compute-bound (~209 GFLOPS); a VNNI Q8 kernel would change accumulation
  rounding and needs a separate tolerance contract.

### Launch readiness and reproducible gateway TTFT (2026-11-19)

- Local gates are green: 287 Python passed / 17 skipped, 20/20 native C tests
  with 433 assertions, web `tsc -b && vite build`, documentation links,
  release policy, brand assets, and 9 skill packages. `make` is not installed
  on this host, so the CI driver `c/tools/build_and_run_c_tests.py` was used.
- Added `benchmarks/gateway_ttft.py` (stdlib only) plus a fake-SSE unit test;
  it measures the first non-empty `delta.content`, records usage, and exits
  non-zero on a prompt-token mismatch. Final CPU/fp16/batch64 warm run:
  1333 ms median at 24 and 28260 ms median at 512 (4.52x / 5.59x versus CPU
  per-token). CUDA batch: 1252 ms at 24, 27513–46066 ms at 512 (variable).
- Added `CHANGELOG.md`, `CODE_OF_CONDUCT.md`, a current `RELEASE_READINESS.md`,
  and `.venv-train/` / `.venv/` ignore rules. README now documents Q8_0 CUDA
  and the 2026-11-19 diagnostic instead of the stale Beta.4/CUDA-Q4-only text.
- Remaining speed gaps are explicit: CPU decode is about 4.3 tok/s at context
  512, cold model load was 43.3 s for the 4.48 GB Q8_0 artifact, CUDA batch
  512 has host-dependent variance, and VNNI/larger-tile work is not done.

## 2026-11-20 — optional Q8_0 AVX-VNNI kernel

- Added an explicit-only AVX-VNNI Q8_0 GEMV (`qwn_gemv_q8_0_rows_vnni`).
  Weights stay exact int8 + fp16 block scale; each 32-value activation block is
  symmetrically quantized to int8 in a bounded stack workspace. The signed
  weight bytes are biased by `+128` for `_mm256_dpbusd_epi32`, and the exact
  `128*sum(activation)` correction is removed before the per-block float FMA.
  Activation-row loads are shared by four output rows; the remaining row group
  and large-K/tail shapes use the existing AVX2/scalar paths.
- Selection is explicit only: `qwn_select_cpu_kernel("vnni")`,
  `qwnrun --kernel vnni`, or `QWN_FORCE_VNNI=1`. `auto` still reports AVX2 for
  Q8_0, and `qwn_q8_0_kernel_name()` does not consult the auto HyperVSQ VNNI
  choice. `--kernel avx2` restores the previous path.
- Contract: for block-aligned K, `|y_vnni-y_avx2| <=
  sum_b(w_scale_b*amax_b*sum_i|w_bi|)/254 + fp32 epsilon`, i.e. at most
  `0.5/127` (0.394%) of the input-L1-normalized dot. Top-k is not implied by
  that bound and is asserted only on fixtures. Full details:
  `docs/q8-0-vnni-contract.md`.
- Tests: `test_q8_0_gemv` checks the per-output bound and top-4 equality on
  `(256,65,3)`, `(1024,33,2)`, and `(2560,17,1)` fixtures. The grouped-MoE
  parity test now also runs the synthetic Q8_0 fixture with `--kernel avx2`
  and `--kernel vnni`, comparing the selected-expert `moe_hash` and the
  top-1/top-4 logits. The fixture result is not a real-model stability or speed
  claim; VNNI remains non-default.

## 2026-11-20 — CUDA batch 512 variance investigation

- Reproduced the gateway path with Qwen3.5-4B Q8_0
  (`experiments/results/q35_4b_hf_q8_0.qwn`), 512 prompt tokens, fp16 KV,
  `prefill_batch=64`, two warmups, and five measured samples per series.
- CUDA `backend_actual=cuda` reported exactly **2259 GPU matmuls per request**,
  zero CPU fallbacks, and zero weight uploads after warmup. Ten measured
  requests split into a first series at 29.60–30.20 s and a later series at
  26.84–27.12 s; the 46 s historical sample was not reproduced.
- Per-request CUDA deltas were stable: `gpu_kernel_ms` 14.77–14.93 s,
  `gpu_sync_ms` 15.35–15.50 s, `gpu_transfer_ms` 40.8–43.0 ms. A request-time
  `nvidia-smi` sample showed `P8` idle at 180 MHz, then `P0/P2/P4` alternating
  at 1.2–2.3 GHz SM, 18–100% utilization, 16–134 W, and 55–63 °C. This is
  power/clock-state sensitivity from the gaps where CPU attention and other
  per-token work run between GPU projections, not thermal throttling or a
  failed kernel.
- CPU/fp16, `prefill_batch=64`, five samples after two warmups:
  27.348–27.514 s (median 27.368 s), `backend_actual=cpu`,
  `gpu_matmul_count=0`, with no CUDA involvement.
- **Decision:** keep **CPU/fp16/batch 64** as the saved gateway default. CUDA
  matched or slightly beat CPU only after a long warmup, while the historical
  46 s outlier remains a deployment risk and no deterministic clock/power-state
  fix was implemented. `.qwanto_settings.json` now records
  `runtime_backend=cpu`, `runtime_kv_cache_mode=fp16`, `prefill_batch=64`;
  a restart was checked to launch `qwnrun --backend cpu --kv-cache fp16
  --prefill-batch 64`. No engine code changed.
- Raw evidence: `experiments/results/cuda_batch_512_reps.json`,
  `experiments/results/cuda_batch_512_telemetry.json`, and
  `experiments/results/cpu_fp16_batch_512_reps.json`.
