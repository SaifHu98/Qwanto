# QWN Container & Conversion: Supported and Unsupported Quantization Formats

This document is the audited reference for every container quantization format that `qwnrun` and `c/tools/qwn_convert.py` accept or reject. It is derived directly from `c/qwanto_native.h`, `c/qwanto_kernels.c`, `c/qwanto_decode.c`, `c/cuda/qwn_hypervsq2_cuda_abi.cu`, and `c/tools/qwn_convert.py`.

---

## 1. Container Dtype IDs (`.qwn` Vocabulary)

Defined in `c/qwanto_native.h` (`QWN_DT_*`). Unknown IDs fail closed before inference (`unsupported_dtype`).

| ID | Name | Storage per block | Block | CPU Kernels | CUDA ABI v1 Support |
| ---: | --- | ---: | ---: | --- | --- |
| `0` | `F32` | 4 B / elem | — | `qwn_dequant_to_f32` / F32 matvec | Yes (`f32_gemv_f32`, e.g. MoE router, norms) |
| `1` | `F16` | 2 B / elem | — | Upcast / F16 vector path | Yes (`k_embed_lookup`) |
| `2` | `Q4_0` | 18 B / 32 | 32 | Scalar / AVX2 `dot_q4_q8_block` | Yes (`q4_0_gemv_q8`, `__dp4a`) |
| `3` | `Q8_0` | 34 B / 32 | 32 | AVX2 (`fp32` act) & opt-in AVX-VNNI (`int8` act) | Yes (`q8_0_gemv_f32` & `q8_0_gemm_f32_tiled`, resident + batched) |
| `4` | `BF16` | 2 B / elem | — | Upcast to F32 | Yes (`k_embed_lookup`) |
| `5` | `BYTES` | 1 B / elem | — | Embedded `__qwn.config` / `__qwn.tokenizer` | Host metadata |
| `6` | `VSQ` | 36 B / 64 | 64 | Scalar / AVX2 / VNNI (experimental) | None |
| `7` | `VSQ_ULTRA` | 70 B / 128 | 128 | Scalar / AVX2 / VNNI (experimental) | None |
| `8` | `HYPER_VSQ` | 138 B / 256 | 256 | Scalar / AVX2 / VNNI (experimental) | None |
| `9` | `HYPER_VSQ2` | 74 B / 256 | 256 | Scalar / AVX2 / AVX-VNNI delayed reduction | Yes (`hypervsq2_gemv_q8` & `hypervsq2_gemm_q8_tiled`) |
| `10` | `Q2_K` | 84 B / 256 | 256 | Scalar row decoder | CPU only |
| `11` | `Q3_K` | 110 B / 256 | 256 | Scalar row decoder | CPU only |
| `12` | `Q8_K` | 292 B / 256 | 256 | Scalar row decoder | CPU only |
| `13` | `IQ2_XXS` | 66 B / 256 | 256 | Canonical GGML grid/sign row decoder | CPU only |
| `14` | `IQ2_XS` | 74 B / 256 | 256 | Canonical GGML grid/sign row decoder | CPU only |
| `15` | `IQ3_XXS` | 98 B / 256 | 256 | Canonical GGML grid/sign row decoder | CPU only |
| `16` | `IQ3_S` | 110 B / 256 | 256 | Canonical GGML grid/sign row decoder | CPU only |
| `17` | `IQ2_S` | 82 B / 256 | 256 | Canonical GGML grid/sign row decoder | CPU only |
| `18` | `IQ4_NL` | 18 B / 32 | 32 | Canonical GGML codebook row decoder | CPU only |
| `19` | `IQ4_XS` | 136 B / 256 | 256 | Canonical GGML scale/codebook decoder | CPU only |

---

## 2. Architecture Support Matrix

| Architecture Family | Execution Status | Evidence Boundary |
| --- | --- | --- |
| **Dense Transformers** (`SmolLM2` / `Llama`, `Qwen2` / `Qwen2.5`, `Mistral` / `MQA`) | **Verified** | CPU AVX2/VNNI + full GPU-resident CUDA (`0` CPU fallbacks, `0` logit mismatches vs CPU) |
| **Hybrid Linear Attention** (`Qwen3.5` 3:1 Gated-DeltaNet + GQA) | **Verified (`Q8_0`)** | CPU AVX2/VNNI + full GPU-resident CUDA (`SmolLM2`/`Qwen2.5`/`Qwen3.5-4B` certified in `experiments/certification/certified_models.json`) |
| **Routed MoE** (`Granite-3.0-1B-A400M` 32E top-8; `GLM-5.2` via `c/glm.c`) | **Verified (`Granite Q8_0`)** | `Granite` verified on CPU & CUDA ABI-1 (`f32_gemv_f32` router + `q8_0` experts, `0` CPU fallbacks). `GLM-5.2` uses `c/glm.c` safetensors tiering |
| **Hybrid Qwen3.5 + MTP / Qwen3.8-27B** | **Partial / Blocked** | `qwnrun` MTP prediction path & full Qwen3.8 end-to-end quality promotion remain uncertified (`docs/qwen38-27b-qualification.md`) |

---

## 3. GGUF & Converter Input Matrix

`c/tools/qwn_convert.py` accepts `Safetensors`, `GGUF` (`F32`, `F16`, `Q4_0`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K` read-only, `Q5_K` read-only, `Q6_K` read-only, `Q8_K`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`), and supported PyTorch checkpoints. Unsupported dtypes (`Q4_1`, `Q5_0`, `Q5_1`, `Q8_1`, `IQ1_S`) fail closed before emitting any output.

`Q4_K`, `Q5_K`, and `Q6_K` exist as GGUF source readers (dequantized to F32 during conversion into `--quant q8_0|q4_0|hyper_vsq2`); there is no native `.qwn` Q4_K/Q5_K/Q6_K runtime dtype.

---

## 4. KV Cache & Thinking Level Contracts

- **KV Cache Modes:** `fp16` (CUDA resident & CPU default), `q8` (symmetric int8 KV), `turboquant-q4` (`QWN-Q4-KV` asymmetric 4-bit KV, group size 64 — note distinct telemetry name to avoid implying identity with external papers).
- **Thinking Levels:** `none` (default), `medium`, and `high`. Legacy `low` (`fast`, `0`, `reasoning_effort=low|minimal`) is disabled fail-closed because partial-layer truncation corrupted output coherence.

---

## 5. Explicit Non-Claims & Quarantined Artifacts

- **`experiments/results/4B_hyper_vsq2.qwn` (`BLOCKED`):** The on-disk 1.27 GB artifact (`SHA-256 776fa131...`) fails verification against its historical certified manifest (`43c128cd...`) and contains corrupted tensor descriptors; `qwnrun`, `c/coli`, and `c/openai_server.py` reject it fail-closed.
- **No Native `.qwn` MTP Speedup Claim:** `c/qwn_speculative.c` passes 433/433 boundary unit tests, but missing/uncertified draft tensors fail closed without claiming speculative speedup on QWN models.
- **`TWLA` / `LittleBit-2` / `JetSpec` / `SlimInfer` / `BitDecoding` / `PQuant`:** Experimental/reference C modules compiled into `qwnrun` for unit tests only — not active `.qwn` container dtypes and not performance claims.
- **No Installer / macOS Verification Claim Locally:** Local packaging requires CI runners or `cargo-tauri`/`makensis`/`pyinstaller`; macOS builds run in hosted CI only.
