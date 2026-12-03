# Qwanto Architecture Support Matrix

**Status date:** 2026-11-22
**Rule:** an architecture is **CERTIFIED** only with a real checkpoint, an
executed native run, an independent reference comparison, and a stored metrics
artifact. Classification alone never upgrades status. No commit, tag, push, or
release was made.

## Host and test envelope

| Item | Value |
|---|---|
| OS | Windows 11 (10.0.26300) |
| CPU | local x86-64, AVX2/FMA/VNNI, OpenMP, 16 inference threads |
| System RAM | ~31 GB |
| GPU | NVIDIA GeForce RTX 5070 Ti Laptop GPU, 11.91 GB, CUDA SM89 |
| Python reference | PyTorch 2.14.0+cpu, Transformers 5.23.0 |
| Native compiler | clang 21.1.6 |
| Model storage | local `models/` checkpoints and `experiments/results/*.qwn` |

## Status legend

| Status | Meaning |
|---|---|
| **CERTIFIED** | Real checkpoint executed end-to-end; independent HF reference matched top-1 logits and greedy behavior at the recorded thresholds; artifacts stored. |
| **CERTIFIED COMPONENT** | The mechanism is certified only inside a larger certified model, not as a standalone architecture. |
| **VERIFIED COMPONENT** | Real tensors execute and match an independent top-1 reference on a conformance fixture; no production checkpoint or complete greedy claim. |
| **NOT CERTIFIED** | Registry/converter/code path may exist, but no qualifying checkpoint + reference run was completed. |
| **BLOCKED** | A real checkpoint exists locally but cannot be executed on this host or ABI. |
| **UNSUPPORTED** | No execution path and no verified checkpoint. |

## Matrix

| Architecture / key | Status | Real checkpoint | Native run | Independent reference | CPU | CUDA | Evidence / exact gap |
|---|---|---|---|---|---|---|---|
| **Dense Llama layout** (`dense_llama_layout`) | **CERTIFIED** | SmolLM2-135M-Instruct | Yes | HF logits, 5 cases | Yes | Shared dense path (Qwen2.5 evidence) | Top-1 5/5, top-5 5/5, min cosine 0.999701, greedy 3/5 exact (all share HF prefix). |
| **Dense Qwen2** (`dense_qwen2`) | **CERTIFIED** | Qwen2.5-0.5B-Instruct | Yes | HF logits, 5 cases | Yes | Yes | Top-1 5/5, top-5 5/5, min cosine 0.998231, greedy 4/5 exact. CUDA reproduces CPU top-1/top-5 and cosine with `cpu_fallback_count=0`. |
| **Dense Mistral layout** (`dense_mistral_layout`) | **VERIFIED COMPONENT** | `tiny-random-MistralForCausalLM` F32 fixture | Yes | HF F32, 5 cases | Yes (F32) | — | Top-1 5/5, top-5 5/5, min cosine 0.999987; greedy 4/5. Q8 flips top-1 on near-ties. No production Mistral checkpoint; not CERTIFIED. |
| **GQA** | **CERTIFIED COMPONENT** | Qwen2.5, SmolLM2, Qwen3.5, Granite | Yes | HF logits | Yes | Yes (all four) | Certified only inside the four checkpoints; not a standalone claim. |
| **MQA** (`mqa`) | **VERIFIED COMPONENT** | Derived `kv_heads=1` fixture from tiny Mistral | Yes | HF F32, 5 cases | Yes (F32) | — | Top-1 5/5, top-5 5/5, min cosine 0.999992; greedy 2/5. Shape path only; no production MQA checkpoint. |
| **Hybrid attention + GDN** (`hybrid_qwen35_gdn`) | **CERTIFIED** | Qwen3.5-4B, 24 GDN + 8 attention layers | Yes | HF logits + greedy | Yes | Yes | Top-1 4/4, top-5 4/4, cosine 0.99949–0.99992, CPU/CUDA greedy 96/96 ids. Text only. |
| **MoE** (`moe_granite`) | **CERTIFIED (CPU + CUDA)** | Granite-3.0-1B-A400M, 32 experts, top-8 | Yes | HF logits, 5 cases | Yes | **Yes** | CPU and CUDA top-1 5/5, top-5 4/5, greedy 5/5. F32 router exact on identical input; BF16 whole-run drift documented, not claimed as exact. |
| **Mamba / SSM** (`mamba_ssm`) | NOT CERTIFIED | None converted | No | No | — | — | No selective-scan kernel, no converted checkpoint. GDN is a different recurrence. |
| **RWKV** (`rwkv`) | NOT CERTIFIED | None converted | No | No | — | — | Detection exists; no WKV kernel or execution. |
| **Multimodal VLM** (`multimodal_vlm`) | NOT CERTIFIED | Qwen3.5 config declares vision | Text path only | Text logits only | Text only | Text only | Vision tower, image preprocessing, and multimodal decoding were not executed. |
| **Embedding / rerank** (`embedding_rerank`) | NOT CERTIFIED | None | No | No | — | — | No pooling/normalization or classification head. |
| **ChatML / thinking gate** (behavioral) | **CERTIFIED (behavioral)** | Qwen3.5-4B | Gateway runs | HF tokenizer/logits + manual inspection | Yes | Yes | Not a separate architecture. Coherent Arabic/English output and correct stopping. |

## Quantization and backend coverage

| Path | Status | Evidence | Notes |
|---|---|---|---|
| Q8_0 weights, CPU, KV FP16 | **CERTIFIED** | All four checkpoint metrics | Reference path. |
| Q8_0 weights, CUDA, KV FP16 (dense) | **CERTIFIED** | `qwen25_qwn_logits_cuda.json`, `qwen25_cuda_telemetry.json` | `backend_actual=cuda`, 342 GPU matmuls, 0 fallbacks. |
| Q8_0 weights, CUDA, KV FP16 (hybrid) | **CERTIFIED** | `qwen35_logits_metrics_cuda.json`, `qwen35_qwn_greedy_forward_cuda.json` | 4/4 top-1, 4/4 top-5, 4/4 greedy (96/96 ids, byte-identical to CPU); current fingerprints in `qwen35_cuda_rerun_provenance.json`. |
| Q8_0 weights, CUDA, KV FP16 (MoE) | **CERTIFIED** | `granite_qwn_logits_cuda.json`, `granite_cuda_telemetry.json` | 5/5 top-1, 5/5 greedy; 8,403 GPU matmuls, 0 CPU fallbacks, 0 unsupported projections. F32 router GEMV. |
| Q8_0 weights, CPU, KV Q8 / Q4 | Measured, not certified | `qwen35_kv_perf.json` | Executes; no logits reference comparison. |
| CUDA KV Q8 / Q4 | Measured / unavailable | `qwen35_kv_perf.json` | CUDA Q4 KV kernel is explicitly unavailable. |
| Q4_0 weights | Conversion supported, not certified | — | No reference logits run in this acceptance. |

## MoE detail

- Router logits are computed in F32; top-8 of 32 experts are selected per
  token per MoE layer.
- Prefill telemetry: 24 MoE calls, 768 token routes, 686 expert groups over the
  32-token probe.
- Prefill logits: top-1 and top-5 match HF, cosine 0.99990245.
- Full-sequence decode: 5/5 top-1, 4/5 top-5, min cosine 0.996957, 5/5 greedy
  exact.
- F32 router on the same native input: **0/768 top-k mismatches**, max abs
  2.384e-06. This is the router-correctness proof.
- BF16 router on the same input: 32/768 differences, maximum boundary margin
  0.001953. These are near-ties and are recorded separately.
- BF16 whole-run still has seven wider-margin route rows caused by upstream
  hidden-state drift (min input cosine 0.907). **Exact BF16 expert-id parity is
  not claimed.**
- CUDA uses an exact F32 GEMV kernel (`QWN_CUDA_TENSOR_F32_4`), not a dtype
  conversion. One real request reported 8,403 GPU matmuls and zero fallbacks.

## Bottom line

- **Four runtime entries are certified:** dense Llama layout, dense Qwen2,
  hybrid Qwen3.5 GDN, and CPU MoE Granite. They correspond to four real
  checkpoints (SmolLM2-135M, Qwen2.5-0.5B, Qwen3.5-4B, Granite-1B-A400M).
- **Two dense components are fixture-verified only:** Mistral and MQA match
  top-1/top-5 on tiny F32 fixtures, but have no production checkpoint and do
  not claim complete greedy identity.
- **Four entries remain uncertified:** Mamba/SSM, RWKV, multimodal VLM, and
  embedding/rerank.
- **CUDA MoE is certified** with an exact F32 router path and zero CPU
  fallbacks.
- **Tokenizer parity is 44/44 probes** after the full Unicode 16 NFC
  implementation.
- **CPU multi-slot is certified for 1/2/4/8**: one process per slot, no shared
  KV/GDN state, cancellation replaces the worker and recovery succeeds. CUDA
  multi-slot is explicitly refused because it would duplicate weights in VRAM.
