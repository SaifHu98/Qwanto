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

When built or packaged locally or via CI workflows:

- **LLVM OpenMP Runtime (`libomp140.x86_64.dll` on Windows / `libomp` on macOS & Linux):**
  Linked dynamically from the host Visual Studio / LLVM / GCC toolchain for OpenMP thread-pool parallelism. Subject to LLVM Apache-2.0 with LLVM-exception (or MSVC Redistributable terms when staged from Visual Studio Build Tools on Windows).
- **NVIDIA CUDA Toolkit (`libcudart`, `nvcc`):**
  Optional GPU backend (`c/qwn_cuda.dll`, `c/coli_cuda.dll`, compiled via `c/build_cuda.bat` or `make qwn-cuda-dll`). Loaded dynamically when present on the user's host; subject to the NVIDIA CUDA Toolkit EULA.

## Frontend & Desktop Ecosystems

- **Qwanto Web (`web/`):** React 18, Vite, Tailwind CSS, Lucide Icons, `clsx`, `class-variance-authority`, `tailwind-merge`, TypeScript, and Vitest (MIT / ISC / Apache-2.0 permissive licenses; see `web/package.json`).
- **Qwanto Code (`desktop/`):** Tauri v2, `tauri-plugin-dialog`, `serde`, `serde_json`, `sha2` (MIT / Apache-2.0 dual-licensed Rust crates; see `desktop/src-tauri/Cargo.toml` and `desktop/src-tauri/Cargo.lock`).

## Pattern & Verification Inspirations

- **opensetlabs/openset-llm** (`MIT License`, <https://github.com/opensetlabs/openset-llm>): Inspired Qwanto's `c/tools/verify_dispatch.py` 4-arm parity verification harness (`scalar` / `avx2` / `vnni` / `cuda`), `benchmarks/eval_accuracy.py` perplexity + deterministic QA + passkey recall structure, `examples/smoke_test.py` 3-step gateway smoke test, and the multi-token VNNI activation-quantization batch tiling optimization (`VNNI_BATCH_MB=4`) in `c/qwanto_kernels.c`. All code in Qwanto was authored natively for Qwanto's `.qwn` runtime and ABI contracts under Apache-2.0.
