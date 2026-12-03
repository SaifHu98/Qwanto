# `.qwn` container format

`.qwn` is the native transformer container consumed by `qwnrun`.
`c/qwn_container.h`, `c/qwn_container.c`, and `c/tools/qwn_convert.py` are the
implementation references; this document records the invariants that the runtime
relies on.

## Layout

| Region | Rule |
| --- | --- |
| Header | Exactly `4096` bytes (`QWANTO_NATIVE_V1`, version `1`) |
| Header fields | Little-endian magic, version, arch code, tensor count, inline count, params, arch dims, payload byte count |
| Descriptor table | Fixed `136`-byte `QwnTensorEntry` records (`64`-byte name, dtype, ndims, shape, offset, size) |
| Payload | Tensor blocks aligned to `4096`-byte boundaries and `64`-byte padded |
| Tail | Final `32`-byte tail descriptor record + `8`-byte tail offset in the last 8 bytes of the file |

Accepted container magic values are `QWANTO_NATIVE_V1` (and legacy `QWN2`, `COLI`, `QWN1` header checks where applicable).
The native decoder validates SHA-256 integrity, header bounds, tensor count, descriptor bounds, and payload bounds before accessing any weight tensor. The maximum descriptor count is bounded by `QWN_MAX_TENSORS` in `c/qwn_container.h`.

## Dtypes

The dtype enum is defined by `c/qwanto_native.h` (`QWN_DT_*`). Anything outside this vocabulary is refused fail-closed (`unsupported_dtype`).

| ID | Name | Storage / Block | Implemented? | Notes |
| ---: | --- | ---: | --- | --- |
| `0` | `F32` | — | Yes | LayerNorm, biases, MoE router, CUDA `f32_gemv_f32` |
| `1` | `F16` | — | Yes | Half-precision embeddings and vector path |
| `2` | `Q4_0` | 18 / 32 | Yes | CPU scalar/AVX2 + CUDA `q4_0_gemv_q8` (`__dp4a`) |
| `3` | `Q8_0` | 34 / 32 | Yes | CPU AVX2 / opt-in VNNI + CUDA `q8_0_gemv_f32` / tiled GEMM |
| `4` | `BF16` | — | Yes | Embeddings & upcast-to-F32 path |
| `5` | `BYTES` | 1 / byte | Yes | Embedded `__qwn.config` and `__qwn.tokenizer` payloads |
| `6` | `VSQ` | 36 / 64 | Experimental | Local CPU reference path |
| `7` | `VSQ_ULTRA` | 70 / 128 | Experimental | Local CPU reference path |
| `8` | `HYPER_VSQ` | 138 / 256 | Experimental | Earlier-gen HyperVSQ; distinct from HyperVSQ-2 |
| `9` | `HYPER_VSQ2` | 74 / 256 | Yes | CPU AVX-VNNI delayed reduction + CUDA `__dp4a` resident/tiled kernels (checked-in 4B file on repo host is quarantined `BLOCKED`) |
| `10` | `Q2_K` | 84 / 256 | Yes | Native CPU scalar row decoder |
| `11` | `Q3_K` | 110 / 256 | Yes | Native CPU scalar row decoder |
| `12` | `Q8_K` | 292 / 256 | Yes | Native CPU scalar row decoder |
| `13` | `IQ2_XXS` | 66 / 256 | Yes | Canonical GGML grid/sign CPU decoder |
| `14` | `IQ2_XS` | 74 / 256 | Yes | Canonical GGML grid/sign CPU decoder |
| `15` | `IQ3_XXS` | 98 / 256 | Yes | Canonical GGML grid/sign CPU decoder |
| `16` | `IQ3_S` | 110 / 256 | Yes | Canonical GGML grid/sign CPU decoder |
| `17` | `IQ2_S` | 82 / 256 | Yes | Canonical GGML grid/sign CPU decoder |
| `18` | `IQ4_NL` | 18 / 32 | Yes | Canonical GGML codebook CPU decoder |
| `19` | `IQ4_XS` | 136 / 256 | Yes | Canonical GGML scale/codebook CPU decoder |

`TWLA`, `LittleBit-2`, `TurboQuant`, `JetSpec`, `SlimInfer`, and `BitDecoding` exist as decoder/module implementations under `c/qwanto_*.c`, not container weight dtype IDs. See [`qwn-supported-quantizations.md`](qwn-supported-quantizations.md) for the complete support matrix and explicit non-claims.

## Runtime Relationship

`qwnrun` verifies SHA-256 integrity fail-closed, validates container descriptors, memory-maps payloads, and executes either GPU-resident CUDA kernels or the tiered `VRAM → RAM → NVMe mmap` CPU fallback. Installers never bundle `.qwn`, `.gguf`, or `.safetensors` weights.
