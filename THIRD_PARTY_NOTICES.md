# Third-Party Notices & Attributions

Qwanto Native is licensed under the [Apache License, Version 2.0](LICENSE).
It builds upon and redistributes interfaces/data derived from the following upstream work and open-source ecosystems:

## Core Architecture Heritage

- **Colibri** (`https://github.com/s4l4x/colibri` / `https://github.com/JustVugg/colibri`)
  Qwanto's tiered memory architecture (VRAM → host RAM → NVMe mmap with layer-ahead prefetching), POSIX/Win32 I/O compatibility (`c/compat.h`), and the GLM-5.2 MoE CLI/loader origin (`c/glm.c`, `c/coli`, `c/tier.h`, `c/uring.h`) build upon the Colibri unified inference engine under Apache-2.0.

## Container & Quantization Table References

- **GGML / llama.cpp IQ Grid & Superblock Specifications** (`c/ggml_iq_grids.h`, `c/tools/ggml_iq_grids.py`, IQ2/IQ3/IQ4/K-quant readers in `c/tools/qwn_convert.py` and `c/qwanto_kernels.c`)
  Canonical GGML quantization grid lookup tables and block layout decoding specifications follow the MIT-licensed GGML / llama.cpp reference definitions.

## Optional Platform Runtimes (Not Committed to Git)

When built or packaged locally or via CI workflows (automatic downloads remain disabled by default unless explicitly enabled via `QWANTO_ALLOW_EXTERNAL_RUNTIME=1` / `--allow-external-runtime`):

- **llama.cpp GGUF Tiered Backend (`ggml-org/llama.cpp`, `MIT License`):**
  Pinned release tag **`b13032`** (`commit 845648f8a`, `1.1.1-dev`) for optional `.gguf` and `qwen4exp` tiered execution (`c/llama-server.exe`, `c/llama.dll`, `c/ggml.dll`, `c/ggml-cuda.dll`). Downloads verify GitHub release SHA-256 digests before extraction (`_download_verified_zip_asset`). Qualified Windows CUDA 12.4 binary SHA-256 checksums:
  - `llama-server.exe`: `89CF6C57EC784E1B214DE8BA8C0AA680F6DD6956488E94A9871D39DAB1D887BF`
  - `llama.dll`: `003D86C9D40D9FB344D46DE8265FD2AD64DBE2DD9E3661E1A0970E4C72675171`
  - `ggml.dll`: `11E9C25DBB84B9630C3741956D23EBE25C9DBAF2D4D77BDC3BD247750283C644`
  - `ggml-cuda.dll`: `C42ECA5AB11326F3DA925CD5E72BE68AFEBB9512D56B6EDE691878B724F45C1D`
- **NVIDIA CUDA 12.4 Runtime Redistributables (`NVIDIA CUDA Toolkit EULA`):**
  Bundled alongside the optional `llama.cpp` CUDA 12.4 archive (`cudart-llama-bin-win-cuda-12.4-x64.zip`, `cudart64_12.dll` / `cublas64_12.dll` / `cublasLt64_12.dll`):
  - `cudart64_12.dll`: `D28E42265DA7462162A54DA6B7A99EA4FA2CAF8139D862BB500DB875D0B32DFC`
  - `cublas64_12.dll`: `E40202FE4223C1CD2D2DCE7BEEC59E1ED61C7801BD827309183BE9B50E358F4C`
  - `cublasLt64_12.dll`: `2A896460BEF60ED57EF32B0875812F355A6984E671D638BB632F5E8C1D7A831F`
- **LLVM OpenMP Runtime (`libomp140.x86_64.dll` on Windows / `libomp` on macOS & Linux):**
  Linked dynamically from the host Visual Studio / LLVM / GCC toolchain for OpenMP thread-pool parallelism. Subject to LLVM Apache-2.0 with LLVM-exception (or MSVC Redistributable terms when staged from Visual Studio Build Tools on Windows).
- **NVIDIA CUDA Toolkit (`libcudart`, `nvcc`):**
  Optional GPU backend (`c/qwn_cuda.dll`, `c/coli_cuda.dll`, compiled via `c/build_cuda.bat` or `make qwn-cuda-dll`). Loaded dynamically when present on the user's host; subject to the NVIDIA CUDA Toolkit EULA.

## Frontend & Desktop Ecosystems

- **Qwanto Web (`web/`):** React 18, Vite, Tailwind CSS, Lucide Icons, `clsx`, `class-variance-authority`, `tailwind-merge`, TypeScript, and Vitest (MIT / ISC / Apache-2.0 permissive licenses; see `web/package.json`).
- **Qwanto Code (`desktop/`):** Tauri v2, `tauri-plugin-dialog`, `serde`, `serde_json`, `sha2` (MIT / Apache-2.0 dual-licensed Rust crates; see `desktop/src-tauri/Cargo.toml` and `desktop/src-tauri/Cargo.lock`).

## Pattern & Verification Inspirations

- **opensetlabs/openset-llm** (`MIT License`, <https://github.com/opensetlabs/openset-llm>): Inspired Qwanto's `c/tools/verify_dispatch.py` 4-arm parity verification harness (`scalar` / `avx2` / `vnni` / `cuda`), `benchmarks/eval_accuracy.py` perplexity + deterministic QA + passkey recall structure, `examples/smoke_test.py` 3-step gateway smoke test, multi-tile VNNI activation-quantization batch tiling (`VNNI_BATCH_MB=4`) in `c/qwanto_kernels.c`, single-pass online-softmax GQA Flash-Attention (`qwn_paged_attention_flash_all` in `c/qwn_paged_kv.c`), `ADAPT` Beta-prior throughput-cost speculative selector (`c/qwn_speculative.{h,c}`), and cross-turn KV/SSM Prefix Resume (`c/qwanto_decode.{h,c}`).
- **jesdga95/basalt** (`MIT License`, <https://github.com/jesdga95/basalt>): Inspired Qwanto's dual-order 4-way circular ring `SuffixDrafter` (`ngram6_pos`/`ngram3_pos`/`ngram2_pos` longest-suffix matcher in `c/qwn_speculative.{h,c}`), anchor-checkpointed `QwnPrefixAnchor` prefix reuse (`c/qwanto_decode.{h,c}`), Anthropic Messages API `POST /v1/messages` + SSE adapter (`c/openai_server.py`), and `qwn_run_hardware_probe` / `--probe` / `PROBE rates` hardware DRAM GEMV introspection (`c/qwanto_kernels.{h,c}`, `c/qwnrun.c`, `c/doctor.py`).
- **lyogavin/airllm** (`Apache-2.0 License`, <https://github.com/lyogavin/airllm>): Inspired Qwanto's background asynchronous layer-prefetch worker (`QwnPrefetchWorker` in `c/qwanto_decode.c`) that overlaps NVMe-spilled layer page-in with active layer compute when `residency.nvme_bytes > 0`.
- **niko1221/strata** (`MIT License`, <https://github.com/niko1221/strata>): Inspired Qwanto's TTY telemetry HUD in `c/qwnrun.c` (`NO_COLOR`-safe ANSI summary when `stderr` is an interactive TTY) and live prefix-reuse + hardware-probe telemetry surfacing in `web/src/`.

All code in Qwanto was authored natively for Qwanto's `.qwn` runtime and ABI contracts under Apache-2.0.
