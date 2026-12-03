# Changelog

All notable changes to Qwanto are documented here. Earlier beta history is
available in the GitHub Releases page. This project follows
[Semantic Versioning](https://semver.org/) and the
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) format.

## [Unreleased]

### Added

- **Full GPU-resident CUDA execution (`qwn_cuda_abi_resident_*`)**: Runs dense (`SmolLM2`, `Qwen2.5`) and hybrid Gated-DeltaNet + GQA (`Qwen3.5-4B` in both `Q8_0` and `HyperVSQ-2`) end-to-end inside VRAM with an FP16 Flash-Decoding KV cache, GPU argmax, and zero intra-token CPU synchronization (`max_abs <= 0.022` parity vs CPU, `0` CPU fallbacks).
- **Vectorized CUDA Kernels (`sm_120` / `sm_89`)**: Added `__dp4a`-accelerated 4-warp/block `hypervsq2_gemv_q8`, 16-token tiled `hypervsq2_gemm_q8_tiled`, `q8_0_gemv_f32` / 8-token tiled GEMM, `__dp4a` `q4_0_gemv_q8`, pinned staging buffers, and consecutive activation Q8-quantization deduplication (`4B HyperVSQ-2` decode reaches `109.9 tok/s`, prefill `344.1 tok/s`).
- **CLI & Packaging Polish**: Added `--temp` / `--temperature`, `--top-p`, `--help` / `-h`, and `--version` / `-v` to `qwnrun` and `qwn_runtime_config`; added root `pyproject.toml`, `examples/openai_chat.py`, `examples/curl_chat.sh`, and `examples/local_rag_memory.py`; updated `c/coli` defaults/banner.
- Optional AVX-VNNI Q8_0 GEMV. It is explicitly selected with `--kernel vnni`
  (or `QWN_FORCE_VNNI=1`), quantizes each 32-value activation block to int8,
  and never replaces the default AVX2 fp32-activation path automatically. The
  `0.5/127` input-L1-normalized error contract is documented in
  [`docs/q8-0-vnni-contract.md`](docs/q8-0-vnni-contract.md); fixture top-k is
  checked separately because the numeric bound alone does not guarantee it.
- Batched prefill on CUDA for Q8_0 projections and full GPU-resident prefill. Live OpenAI `/v1/chat/completions` streaming gateway TTFT on `Qwen3.5-4B Q8_0` (RTX 5070 Ti CUDA) dropped from `27,005 ms` median (`46 s` outlier) to `1,819.6 ms` at 512 prompt tokens (`79.5 ms` at 17 tokens).
- Batched prefill for q8 and `turboquant-q4` KV caches.
- Grouped routed-MoE prefill verified on `Granite-3.0-1B-A400M` (`51,698` GPU matmuls, `0` CPU fallbacks, `101.4 tok/s` prefill).
- `benchmarks/gateway_ttft.py`, `CODE_OF_CONDUCT.md`, and this changelog.

### Fixed

- **10x–194x Faster Cold Startup**: ## [Unreleased]

### Security & Verification
- Enforced mandatory fail-closed SHA-256 verification before model load (`qwnrun`, `c/openai_server.py`, `c/model_acquisition.py`, `c/coli doctor`) and removed silent integrity bypasses. Kept `experiments/results/4B_hyper_vsq2.qwn` `BLOCKED` pending re-artifacting against manifest SHA-256.
- Kept `thinking_level=low` disabled fail-closed (`HTTP 400`) rather than exposing layer-truncated incoherent output.
- Added `c/tools/verify_dispatch.py` (4-arm `scalar`/`avx2`/`vnni`/`cuda` greedy output identity and `cpu_fallback_count == 0` guard) and `benchmarks/eval_accuracy.py` (perplexity, KV-cache `fp16`/`q8`/`turboquant-q4` fidelity, deterministic QA parity, and passkey recall).
- Added multi-tile (`VNNI_BATCH_MB=4`) VNNI batched prefill kernel in `c/qwanto_kernels.c` with multi-tile parity coverage in `c/tests/test_q8_0_gemv.c`.

### Developer Experience, Web UI & Open-Source Polish
- Fixed `web/src/App.tsx` model selection so running `openai_server.py --model <path>` outside `MODEL_ROOT` automatically selects the active `/v1/models` entry instead of disabling the browser composer.
- Added `python c/coli doctor` diagnostic command, `examples/demo_terminal.py`, `examples/smoke_test.py`, `examples/openai_chat.py`, `examples/curl_chat.sh`, `examples/local_rag_memory.py`, `Dockerfile`, `flake.nix`, and `config.env.example`.
- Added GitHub issue/PR templates, `SECURITY.md`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SUPPORT.md`, `THIRD_PARTY_NOTICES.md`, `CITATION.cff`, `ROADMAP.md`, SVG diagrams, and live Web UI screenshot.
- Note: Historical prototype entries referencing deferred SHA-256 verification (`QWANTO_VERIFY_SHA256=1`) have been superseded by mandatory fail-closed verification above. (with lazy hashing on speculative cache checks) and cached decoded F32 norms, biases, and GDN vectors during model open (`Qwen2.5-0.5B` open: `1,403.6 ms → 137.7 ms`; `4B Q8_0` open: `>52 s → 267.1 ms`).
- **CPU SIMD Speedups**: Vectorized `qwn_quantize_q8_0_vnni`, parallelized `qwn_matmul_q8_0_f32` VNNI, flipped `M > 1` HyperVSQ-2 loop order, and vectorized `forward_deltanet` with AVX2 + OpenMP (`Qwen2.5-0.5B` CPU prefill: `11.20 → 307.1 tok/s`; `4B HyperVSQ-2` CPU decode: `5.48 → 15.67 tok/s`).
- **Positional CLI Parsing Bug**: Fixed `qwnrun.c` misparsing `--backend cpu` as positional `ctx_size = 0`, restored missing fallback `qwn_decoder_prefill` call in `qwn_decoder_generate`, and wired resident thinking prefill/decode/early-exit telemetry cleanly.
- Gateway persistence, stale `kv_cache_quant` display, and `forward_moe` buffer overwrite bugs.
- Archived historical root engineering reports under `docs/reports/` and excluded `.venv*` dirs from `c/tools/audit_secrets.py`.

## [0.1.0-beta.8] - 2026-08-28

### Added

- Native MTP and model-audit evidence.
- Beta.8 packaging and publication status.

[Unreleased]: https://github.com/SaifHu98/Qwanto/compare/v0.1.0-beta.8...HEAD
[0.1.0-beta.8]: https://github.com/SaifHu98/Qwanto/releases/tag/v0.1.0-beta.8
