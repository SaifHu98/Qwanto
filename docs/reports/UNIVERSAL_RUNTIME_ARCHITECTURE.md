# Qwanto Universal Inference Runtime — Architecture

**Status date:** 2026-11-20
**Scope:** the native `.qwn` runtime, its architecture registry, its conversion
path, and the certification harness. This document describes what exists in the
repository. It does not upgrade an entry to supported status; that is decided
only by `ARCHITECTURE_SUPPORT_MATRIX.md` and the evidence it cites.

## 1. Non-negotiable rules

1. **No support claim without a real checkpoint.** A code path, a tensor-name
   pattern, or a passing unit test is classification evidence, not support
   evidence.
2. **No simulated results.** Every number in the compatibility report comes
   from an executed process writing a result artifact.
3. **No silent fallback.** If a requested backend cannot execute a tensor
   dtype, the load fails with a non-zero exit and names the unsupported
   tensors. It does not run part of the model on the CPU and report CUDA.
4. **No change to an approved path without regression.** Dense and hybrid
   logits, greedy tokens, tokenizer parity, and the native C suites are re-run
   after runtime changes.
5. **Classification and certification are separate.** The registry may
   recognize an architecture immediately; the catalog remains
   `NOT_CERTIFIED` until checkpoint, reference, and metrics exist.

## 2. Components

| Layer | File(s) | Responsibility |
|---|---|---|
| Architecture registry | `c/tools/qwn_arch_registry.py` | Reads `config.json`, classifies the model family, builds an expected tensor graph, records unsupported features. No execution. |
| Converters | `c/tools/qwn_hf_generic.py`, `c/tools/qwn_hf_qwen35.py` | Map checkpoint tensors into the `.qwn` layout, apply algebraically exact folding, quantize weights, embed config and tokenizer. |
| Container | `c/qwnrun.c`, `c/qwn_loader.*` | `_header` + `__qwn.config` + `__qwn.tokenizer` + quantized tensors. |
| Runtime catalog | `c/tools/qwn_runtime_catalog.py` | Machine-readable support status, checkpoint SHA-256, reference and metrics paths. Enforces that `CERTIFIED` has a checkpoint and evidence. |
| Native execution | `c/qwanto_decode.c`, `c/qwn_cuda.*` | Dense attention/SwiGLU, hybrid GDN, MoE router/top-k/dispatch, paged KV, CPU and CUDA kernels. |
| Certification harness | `experiments/hf_generic_reference.py`, `experiments/qwn_generic_logits.py`, `experiments/hf_moe_router.py`, `experiments/qwn_cuda_telemetry.py`, `experiments/qwn_tokenizer_parity.py` | Independent Transformers reference, native logits/greedy comparison, MoE routing capture, backend telemetry, tokenizer comparison. |
| Regression gate | `c/tests/test_architecture_registry_v3.py`, `test_architecture_catalog.py`, `test_certified_regression.py`, `test_universal_engine_v2.py` | Registry classification, catalog invariants, pinned artifact SHAs/thresholds, tokenizer evidence, universal-engine behavior. |

## 3. Registry: classification, not certification

`qwn_arch_registry.py` answers *what is this checkpoint?* It recognizes:

- dense Llama-layout decoders (MHA/GQA, SwiGLU, tied or untied embeddings);
- dense Qwen2/Qwen2.5 decoders (QKV biases, GQA);
- Mistral-layout decoders (same dense graph, sliding-window metadata);
- Qwen3.5 hybrid decoders (24 Gated DeltaNet layers + 8 full-attention
  layers, conv and recurrent state);
- Granite MoE decoders (stacked expert tensors, router, top-k);
- Mamba/SSM, RWKV, multimodal VLM, embedding/reranker, and MQA declarations.

A registration result carries constraints, for example: “vision tower is not
executed”, “no WKV kernel”, “router dtype must remain F32”. These constraints
flow into the converter and the runtime; they are not advisory comments.

## 4. Container contract

A `.qwn` file contains:

- a fixed header with magic, version, config/tokenizer offsets and lengths;
- `__qwn.config`: architecture key, layer topology, hidden/intermediate sizes,
  head counts, KV head counts, RoPE parameters, normalization epsilon, MoE
  expert count/top-k, hybrid layer schedule, EOS ids, quantization profile;
- `__qwn.tokenizer`: vocab, merges, added tokens, and an explicit
  `pre_tokenizer` profile;
- quantized tensors in the runtime's projection layout.

The `pre_tokenizer` profile is required because the three shipped tokenizer
families do not split text the same way:

| Profile | Used by | Split behavior |
|---|---|---|
| `qwen35` | Qwen3.5 | letters + combining marks, single digits, punctuation absorbs trailing newlines |
| `qwen2` | Qwen2.5 | letters only (marks split), single digits, punctuation absorbs trailing newlines |
| `gpt2` | SmolLM2, Granite | GPT-2 ByteLevel regex; whitespace keeps its final space for the next word; optional per-digit pre-split |

Legacy containers without the profile default to `qwen35`, which preserves the
previously certified Qwen3.5 artifact. The profile is written by both
converters from the real `tokenizer.json`, not guessed from vocabulary size.

### NFC normalization

`c/tools/gen_nfc.py` generates full Unicode 16 canonical decomposition,
composition, and canonical-combining-class tables into `c/tok_nfc.h`.
`c/tok.h` applies canonical ordering, Hangul composition, and recursive
composition before pre-tokenization. This is a complete normalizer, not a
Latin-only exception. All four certified tokenizers now match HF on 11/11
cases (44/44 total), including `nfc_decomposed`, `combining_marks`, and
multilingual probes.

## 5. Execution paths

### 5.1 Dense decoder

Used by SmolLM2 (Llama layout) and Qwen2.5. Per layer: RMSNorm, QKV projection
(with biases when present), RoPE, grouped-query attention over the paged KV
cache, output projection, residual, RMSNorm, SwiGLU (`gate`, `up`, `down`),
residual. Final norm and LM head produce logits.

### 5.2 Hybrid Qwen3.5

32 layers alternate Gated DeltaNet and full attention according to the
checkpoint's `layer_types`. GDN maintains convolution and recurrent state in
addition to paged KV for full-attention layers. The runtime dispatches per
layer from the embedded schedule; it does not assume a uniform stack.

### 5.3 MoE Granite

Each MoE layer computes router logits in F32, selects top-k experts, and
dispatches each token to its selected SwiGLU experts. The converter expands
Granite's stacked expert tensors into per-expert projections and folds the
checkpoint multipliers into the weights with exact algebra:

- `q_proj` × 0.125
- `o_proj` and `down_proj` × 0.22
- embeddings × 12
- final norm × 1/72

The router is deliberately kept F32 to avoid changing expert selection. CUDA
implements an exact F32 GEMV (`QWN_CUDA_TENSOR_F32_4` /
`qwn_cuda_abi_f32_gemv`) rather than narrowing it to Q8_0 or BF16. One real
Granite request reported 8,403 GPU matmuls, 0 CPU fallbacks, and 0 unsupported
projections. An older DLL without the F32 symbol still fails explicitly.

## 6. Backend dispatch and fail-closed validation

- CPU is the reference backend for every certified artifact.
- CUDA is used only when every projection dtype is in the ABI's supported set
  (`HyperVSQ-2`, `Q8_0`, `Q4_0`, `F32`). Otherwise the runtime reports the count and
  first offending tensor and exits non-zero.
- Telemetry distinguishes `backend_requested` from `backend_actual`, reports
  `gpu_matmul_count`, `gpu_kernel_launch_count`, `cpu_fallback_count`, and the
  F32-specific `cuda_f32_gemv_count` / `cuda_f32_router_gemv_count`.
  A successful CUDA certification requires `gpu_matmul_count > 0` and
  `cpu_fallback_count == 0`; the router counter additionally proves the MoE
  router ran through `qwn_cuda_abi_f32_gemv`, not just through any GPU matmul.
- A requested CUDA KV quantization with no kernel is an error, not a CPU
  substitute.

## 7. State, slots, and cancellation

`EnginePool` starts one independent `qwnrun` process per slot, each with
`kv_slots=1`. Decoder, paged KV, and GDN/conv state therefore cannot be shared
between slots. A client disconnect calls `abort()`, terminates that worker,
and spawns a replacement before the next request. The CPU matrix covers
1/2/4/8 clients. CUDA multi-slot is explicitly refused because it would
duplicate the weights in VRAM; CUDA remains a single-slot product path.

## 8. Certification protocol

For each candidate architecture:

1. Convert the real checkpoint with the generic or Qwen3.5 converter.
2. Record the artifact SHA-256 and the source checkpoint identity.
3. Produce an independent HF reference with `experiments/hf_generic_reference.py`
   (BF16/FP32 CPU, same token ids).
4. Run `experiments/qwn_generic_logits.py` for logits and greedy tokens.
5. For MoE, additionally capture router logits/top-k with
   `experiments/hf_moe_router.py` and native prefill telemetry.
6. For CUDA, run the telemetry probe and record actual backend/fallback counts.
7. Add the entry to `certified_models.json` and the catalog only when the
   reference and metrics files exist and the thresholds hold.
8. Add or update a regression test so the artifact SHA, thresholds, and
   tokenizer evidence cannot drift silently.

## 9. Adding a new architecture

A new family is complete only when all of the following exist:

- a registry adapter that parses its config and validates its tensor graph;
- a converter with explicit tensor mapping and no implicit renames;
- a native execution path for its attention/state/MLP semantics;
- a real checkpoint that fits the host;
- an independent reference and a metrics artifact;
- CPU (and, if claimed, CUDA) execution with fail-closed dtype validation;
- regression tests for classification, catalog invariants, and evidence.

Until then the catalog entry stays `NOT_CERTIFIED` with a named gap.

## 10. Known limits

- No Mistral checkpoint was executed; shared dense code is not Mistral
  evidence.
- No MQA checkpoint was executed.
- No selective-scan/Mamba kernel and no converted Mamba checkpoint.
- No WKV/RWKV kernel and no converted RWKV checkpoint.
- No vision tower, image preprocessing, or multimodal decoding.
- No pooling/classification head for embeddings/rerankers.
- No CUDA multi-slot support; the pool requires CPU for `slots > 1`.
- No multi-hour memory-leak soak at 1/2/4/8 slots.
