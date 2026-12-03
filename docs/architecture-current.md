# Architecture Map: Legacy GLM / Colibri vs. Qwanto Native

This note maps the original Colibri MoE execution pipeline (`c/glm.c`) alongside the unified Qwanto Native `.qwn` runtime (`c/qwnrun.c`, `c/qwanto_decode.c`).

## 1. Original Tiered MoE Subsystem (`c/glm.c`, `c/tier.h`, `c/compat.h`)

- **Shard Mapping:** Maps partitioned safetensors expert shards via POSIX `mmap` or Win32 `compat_mmap` (`c/compat.h`).
- **Expert Routing & LRU Cache:** Sigmoid/top-k routing with `routed_scaling_factor` and shared experts; LRU `ESlot` host RAM pool sized cleanly by physical memory budget (`cap_for_ram`) plus warm usage pinning.
- **Storage I/O & Async Prefetch:** POSIX `pread` / `io_uring` (`c/uring.h`) and Windows `OVERLAPPED` reads (`ReadFile`) paired with background prefetch hints (`madvise` / `PrefetchVirtualMemory`).
- **Speculative MTP (`DRAFT=n`) & GBNF Grammar:** Multi-token prediction and grammar masking paths under `c/glm.c` (separate from `.qwn` main decoding; QWN MTP remains experimental).

## 2. Qwanto Native Container Runtime (`c/qwnrun.c`, `c/qwanto_decode.c`)

- **Container Validation & SHA-256 Gate:** Opens `QWANTO_NATIVE_V1` (`4 KiB` header, `4 KiB`-aligned payloads) only after mandatory SHA-256 verification matches a pinned manifest, registry, or `--expected-sha256`.
- **Supported Production Execution Paths:** Dense (`Llama`/`SmolLM2`/`Qwen2.5`), Hybrid Linear Attention (`Qwen3.5` 3:1 Gated-DeltaNet + GQA), and Routed MoE (`Granite-3.0-1B-A400M`).
- **CUDA Versioned ABI v1 (`c/cuda/qwn_hypervsq2_cuda_abi.cu`):** Dynamic runtime load via `qwn_cuda.dll`, providing GPU-resident decode/prefill kernels (`Q8_0`, `HyperVSQ-2`, `Q4_0`, FP16 Flash-KV, GDN recurrence, F32 router).
- **Gateway (`c/openai_server.py`):** Thread-safe scheduler managing persistent `qwnrun --serve` workers over framed stdin/stdout and streaming OpenAI `/v1/chat/completions` SSE deltas with tool-call parsing.
