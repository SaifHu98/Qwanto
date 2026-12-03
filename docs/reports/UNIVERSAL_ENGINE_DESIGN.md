# Qwanto Universal Inference Engine — Design

- **Status:** implemented foundation + one certified architecture (Qwen3.5-4B).
- **Principle:** correctness before coverage. An architecture is only `SUPPORTED`
  after a real reference comparison; registry membership alone proves nothing.

## 1. The six separated layers

| Layer | Responsibility | Current implementation |
| --- | --- | --- |
| Model Architecture | Identify the family from metadata + tensor signatures | `c/tools/qwn_arch_registry.py` (`ArchRegistry`, adapters) |
| Model Configuration | Normalize HF/GGUF config into one dimension model | `c/tools/qwn_model_ir.py` (`ModelDims`), C `QwnConfig` |
| Tensor Mapping | Name/shape/role mapping and required-tensor contract | `c/tools/qwn_roles.py`, `c/tools/qwn_hf_qwen35.py` |
| Layer Execution | Reusable math kernels, no architecture names | `c/qwanto_kernels.c`, `c/qwanto_decode.c` |
| Quantization Format | Block layout, dtype ids, dequant/matmul dispatch | `c/tools/qwn_bpw_truth.py`, `c/qwanto_kernels.c`, `c/tools/qwn_convert.py` |
| Runtime Backend | CPU/CUDA selection, threading, memory residency | `c/qwnrun.c`, `c/qwanto_decode.c`, CUDA ABI in `c/` |

The registry never selects a quantizer or a kernel; it only produces an
architecture identity, a graph (roles + dimensions), a cache layout and
hard constraints. Execution reads the graph, never the model name.

## 2. Architecture registry

`ArchRegistry.detect()` runs every adapter and returns scored evidence. The
winner is the highest score, ties broken by adapter priority; `UnknownAdapter`
is always last. Detection uses:

1. `architectures` / `general.architecture` metadata,
2. `model_type`,
3. tensor-name signatures as a weaker fallback (capped at 0.70–0.80).

Built-in adapters:

- `DenseTransformerAdapter` — Llama/Qwen/Mistral/Gemma/Phi and compatible.
- `MoEAdapter` — routed + shared experts, router constraints.
- `MambaAdapter` / `HybridSSMAdapter` — SSM and hybrid attention/SSM,
  including `qwen3_5` / `Qwen3_5ForConditionalGeneration`
  (detected through `linear_attn` + `self_attn` tensor signatures).
- `UnknownAdapter` — conservative fallback; refuses aggressive quantization.

A confidence below 0.90 disables aggressive Q2 plans. The registry does **not**
grant runtime support: it only classifies. Runtime availability is a separate
matrix entry (`ARCHITECTURE_SUPPORT_MATRIX.md`).

## 3. Tensor contract

Every tensor node carries `name`, `shape`, `dtype`, `role`, `layer`, `expert`
and a confidence. Required-tensor validation is family-specific:

- dense: embedding, per-layer attention q/k/v/o, MLP gate/up/down, norms;
- Qwen3.5: additionally `linear_attn.{in_proj_qkv,in_proj_z,in_proj_a,
  in_proj_b,A_log,dt_bias,conv1d,norm,out_proj}` on linear layers;
- MoE: router plus expert tensors;
- SSM: A/D/dt, conv and state tensors.

Loading fails closed: a missing or shape-incompatible required tensor aborts
the load. There is no silent substitution of a different architecture path.
Tied weights (embedding = LM head) are detected explicitly, not guessed at
runtime.

## 4. Execution engine

Operations are architecture-agnostic and selected by tensor role:

- RMSNorm (plain and gated), RoPE (partial rotary supported),
  GQA attention, attention output gate (sigmoid), SwiGLU MLP;
- MoE routing / top-k / shared experts;
- Gated Delta Net: causal depthwise conv + SiLU, L2-normalized q/k,
  `beta=sigmoid(b)`, decay `exp(-exp(A_log)*softplus(a+dt_bias))`,
  delta-rule state update, per-head gated RMSNorm, output projection;
- KV cache (FP16/Q8 paged) and recurrent/conv state cache;
- prefill and single-token decode.

The C decoder contains no `if (model == "...")` branch for the certified
path; Qwen3.5 behavior is expressed through tensor presence and config flags
produced by the mapping layer.

## 5. Formats

- **QWN** is the native execution container (memory-mappable, role-tagged,
  quantized blocks, embedded config/tokenizer).
- **GGUF** and **safetensors** are read by the conversion/planning tools
  (`qwn_convert.py`, `qwn_hf_qwen35.py`, `qwn_loader.py`).
- Direct execution of GGUF/safetensors without conversion is **not**
  implemented; conversion is currently mandatory for the native runtime.
  This is a known gap, not a claimed feature.

A QWN file must carry `__qwn.config` and `__qwn.tokenizer`; the loader
validates both before allocating state.

## 6. Quantization

Formats have explicit block geometry and dtype ids (`qwn_bpw_truth.py`):
F32/F16/BF16, Q4_0, Q4_K/Q5_K/Q6_K, Q8_0, VSQ/HyperVSQ-2.
Quantization is a separate stage; kernels dispatch on dtype, not on model.
Only Q8_0 has been certified against a BF16 reference on this host
(Qwen3.5-4B). Other formats may load but carry no accuracy claim.

## 7. Cache and execution modes

- Full-attention layers: KV cache, paged/Q8 variants.
- GDN layers: per-layer conv state and recurrent state `[heads, k_dim, v_dim]`.
- State is reset on request boundaries and preserved across decode steps.
- The same forward path serves prefill and decode; there is no separate
  approximate decode kernel.

## 8. Failure policy

- Missing/extra/unknown required tensors → load error.
- Shape/dtype mismatch on a required tensor → load error.
- A layer returning failure aborts the request; no fallback to another
  architecture or to an approximate path.
- CUDA requested but unavailable/failed → explicit error, not silent CPU
  substitution when the backend was pinned.
- Diagnostics are written to stderr and request status, not swallowed.

## 9. Certification protocol (what SUPPORTED means)

For each architecture, in order:

1. Convert from the official BF16/F16 checkpoint with the explicit mapping.
2. Compare every tensor (cosine ≥ 0.999 expected for quantized weights).
3. Compare layer hidden states against the reference implementation at
   several positions.
4. Compare top-k logits for a fixed token sequence.
5. Greedy-decode English and (when applicable) Arabic prompts.
6. Exercise context growth, cache reuse and long-running decode.
7. Only then mark `SUPPORTED`, naming backend, quantization and context.

## 10. Certified case study — Qwen3.5-4B

- Source: `models/Qwen3.5-4B` (BF16, `Qwen3_5ForConditionalGeneration`,
  `qwen3_5_text`, 32 layers, 8 full-attention + 24 GDN).
- Converter: `c/tools/qwn_hf_qwen35.py`.
  Key mappings: native HF head order (no GGUF permutation), `gdn_a=-exp(A_log)`,
  `conv1d` flattened to `[channels, kernel]`, zero-centered RMSNorm weights
  stored as `1+w`, tokenizer overridden to stay under the loader limit.
- Artifact: `experiments/results/q35_4b_hf_q8_0.qwn` (4,483,185,936 bytes).
- Reference: HF `transformers` 5.23.0, same checkpoint, FP32 layer replay +
  full-model BF16 run.
- Result: all 32 layer outputs cos ≥ 0.9994 (final post-norm 0.99991);
  top-3 logits identical to HF at all five reference positions
  (`[760,6511,314,9338,369]` → `2614, 314, 279, 369, 11751`).
  Ranks 4–5 differ at some positions, consistent with Q8_0 error.
- Greedy text: `The capital of France is` → ` Paris`; `2+2=` → `4`;
  Arabic prompt → `عاصمة فرنسا هي باريس (Paris`. Longer free generation
  drifts into quiz-style text; this is reported, not hidden.

## 11. Extending to a new architecture

1. Add an adapter in `qwn_arch_registry.py` with detection evidence and
   hard constraints.
2. Add role mappings and required-tensor signatures in `qwn_roles.py`.
3. Add a converter that writes QWN with explicit name/shape transforms.
4. Add execution primitives only if the architecture needs a new op;
   never fork the decoder per model.
5. Add a reference test with real logits before touching the support matrix.
6. Record backend, quantization, context and known limitations in
   `ARCHITECTURE_SUPPORT_MATRIX.md`.

## 12. Known gaps

- Only Qwen3.5-4B Q8_0/CPU is certified end to end.
- Dense Llama/Qwen/Mistral/Gemma/Phi paths exist but were not re-certified
  against BF16 references in this pass.
- MoE, Mamba/Mamba2, Jamba, RWKV, multimodal and embedding/reranker
  execution are not implemented to certification level.
- CUDA has not executed a single matmul in the certified run; GPU parity is
  unproven.
- Direct GGUF/safetensors execution and on-the-fly conversion are absent.
- Long-context (≥4K) behavior of the GDN state cache was not re-measured
  after the mapping fix.
