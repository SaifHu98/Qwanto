# Qwanto Architecture

Qwanto Native combines a zero-dependency C11/CUDA native runtime, a local OpenAI-compatible gateway, one shared React UI (`web/`), and an optional Tauri v2 desktop wrapper (`desktop/`).

![Qwanto Native System Architecture](assets/qwanto-architecture.svg)

## Runtime Layers

1. **Native Engine (`c/qwnrun.c`, `c/qwanto_decode.c`)**
   Opens validated `.qwn` containers (`4 KiB` header, `4 KiB`-aligned / `64 B`-padded payloads) after mandatory fail-closed SHA-256 verification. Runs one-shot CLI generation or persistent `--serve` framed stdin/stdout sessions without per-token heap allocation or string formatting in the decode hot path.
2. **CUDA Resident & Tiered CPU Backends (`c/cuda/qwn_hypervsq2_cuda_abi.cu`, `c/qwanto_kernels.c`)**
   - **CUDA Resident Stream (`qwn_cuda.dll` / ABI v1):** Executes embeddings, RMSNorm, RoPE, FP16 Flash-Decoding KV cache, Gated-DeltaNet recurrence, SwiGLU, projections (`Q8_0`, `HyperVSQ-2`, `Q4_0`, F32 MoE router), and greedy argmax inside one non-blocking stream.
   - **Tiered Memory & CPU SIMD Fallback (`VRAM → RAM → NVMe mmap`):** Preserves [Colibri](https://github.com/s4l4x/colibri)'s layer-ahead prefetch hierarchy (`madvise` / `PrefetchVirtualMemory`), paired with AVX2, opt-in AVX-VNNI (`--kernel vnni`), FMA, and OpenMP across host cores.
3. **Local OpenAI Gateway (`c/openai_server.py`)**
   Binds `127.0.0.1` by default, enforces `_is_safe_path()` containment, constant-time `QWANTO_API_KEY` auth, HTTP security headers, and serves `web/dist` when present.
4. **Shared UI & Desktop Host (`web/`, `desktop/src-tauri/`)**
   Browser **Qwanto Web** stays strictly HTTP chat-only. **Qwanto Code** packages the exact same `web/dist` inside Tauri v2 with Rust workspace canonicalization and single-use approval tokens for filesystem/git/command tools.

![Validated QWN Container and Tiered Memory Hierarchy](assets/qwanto-tiered-memory.svg)

## Support Status

| Surface | Status | Evidence / Boundary |
| --- | --- | --- |
| Native C11 engine & tests (`qwnrun`) | **Verified (Windows + Linux WSL)** | Locally tested (`23/23` Win32 C suites, `21/21` Linux GCC suites); `macos-latest` configured in `.github/workflows/ci.yml` (unexecuted locally) |
| CUDA Resident Backend (`qwn_cuda.dll`) | **Verified (`sm_120` Windows host)** | `3/3` `.cu` tests + `8/8` Scalar & VNNI vs CUDA parity (`0` mismatches) + 10x benchmarks |
| Local OpenAI `/v1` Gateway | **Verified** | `c/tests/` Python suite + live E2E streaming & cancellation checks |
| Browser Console (**Qwanto Web**) | **Verified Build & Unit Tests** | `web/` `tsc -b && vite build` + `63/63` Vitest unit tests |
| Desktop Agent Host (**Qwanto Code**) | **Verified Rust Tests / Blocked Installer Local** | `20/20` `cargo test` & release bin build; local NSIS/MSI/DMG/AppImage installers require hosted CI or local `cargo-tauri`/`makensis`/`pyinstaller` |
| macOS Native / Metal / DMG | **CI-Configured / Unverified Locally** | Workflow defined in `.github/workflows/ci.yml` & `release.yml`; requires Apple hardware/runner |
