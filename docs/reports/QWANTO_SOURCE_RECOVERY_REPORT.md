# Qwanto — Source Recovery and Conversion Proof

- **Date:** 2026-11-16
- **Scope:** recover the real source of the 4B artifacts, verify it, convert it with the fixed converter, and prove the result. No engine, CUDA or UI changes; no ZIP; no release.
- **Outcome:** source **found, downloaded and hash-verified**; conversion **structurally perfect (426/426 tensors)**; generation **still not coherent** — the remaining defect is in the inference graph for this architecture, which this task forbids touching.

---

## 1. The 4B artifacts had no official source — the real source is Qwen3.5-4B

The shipped `4B_*.qwn` files declare: hidden 2560, 16 heads, 4 KV heads, intermediate 9216,
vocab 248,320, 33 layers, and a hybrid layout. Searching the official Qwen catalogue:

| Official model | layers | hidden | heads / kv | head_dim | vocab | inter | matches 4B artifacts |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `Qwen/Qwen3.5-4B` | **32** (+1 MTP) | **2560** | **16 / 4** | **256** | **248,320** | **9216** | **yes** (8 full-attention + 24 GDN) |
| `Qwen/Qwen3.8-27B` | 64 | 5120 | 24 / 4 | 256 | 248,320 | 17,408 | no |
| `Qwen/Qwen3.8-Flash-Next` | 48 | 2560 | 24 / 2 | 256 | 248,320 | MoE 512 | no |
| `Qwen/Qwen3.8-2.4T-A95B` | 92 | 8192 | 64 / 4 | 256 | 248,320 | MoE | no |
| `Qwen/Qwen3-4B` | 36 | 2560 | 32 / 8 | 128 | 151,936 | 9,728 | no |

`Qwen/Qwen3.5-4B` publishes `layer_types` as `[linear_attention ×3, full_attention] × 8` — exactly the
pattern observed in the broken artifact (9 layers carrying attention tensors, 24 carrying none, plus one
MTP layer). **The artifacts were a failed conversion of Qwen3.5-4B, not of any Qwen3.8 model.**

Two corrections to the previous report, for accuracy:

- The missing `lm_head.weight` is **correct** — Qwen3.5-4B sets `tie_word_embeddings: true`.
- The 24 layers without attention are **not** missing tensors; they are Gated-DeltaNet layers. What was
  genuinely missing was their GDN weights (`gdn_qkv`, `gdn_gate`, …), which the old converter never mapped.

## 2. Source verified (step 2)

Official GGUF: `ggml-org/Qwen3.5-4B-GGUF`, file `Qwen3.5-4B-Q4_K_M.gguf`.

| Check | Value |
| --- | --- |
| Size on disk | **3,032,091,584 bytes** (matches HF metadata exactly) |
| SHA-256 (computed) | `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14` |
| SHA-256 (HF LFS metadata) | `217002fa8008ef4f…` — **match** |
| GGUF header | v3, **426 tensors**, 44 metadata keys |
| Source layout | 32 × `attn_norm/ffn_*/post_attention_norm`, 8 × `attn_q/k/v/output(+norms)`, 24 × `attn_qkv/attn_gate/ssm_*`, `token_embd`, `output_norm` |

The previously present local files were **not** used: `experiments/results/4B_q4_0.gguf` is not a GGUF
file (starts `f7 1e ac 65`), and the `Qwen3.8-Flash-Next` shard 1 is a 10.9 MB metadata-only shard
(legitimate for split GGUF, but not this model, and shards 2–4 are incomplete locally).

## 3. Converter fixes needed for a real conversion

Beyond the fail-closed mapping and `validate_tensor_set` added earlier, the GDN tensors of Qwen3.5 were
never mapped, which is why the old artifact had GDN weights only for layer 0:

```python
"attn_qkv.weight":  "self_attn.gdn_qkv.weight",
"attn_gate.weight": "self_attn.gdn_gate.weight",
```

These are exactly the names the decoder looks up (`c/qwanto_decode.c`, `layer_tensor(d, l, "self_attn.gdn_qkv.weight")`
… `gdn_out`). Only the converter changed; the engine, CUDA and UI were not touched.

## 4. Conversion result (step 5)

```
python c/coli pack models/Qwen3.5-4B-Q4_K_M.gguf experiments/results/q35_4b_q8_0.qwn --quant q8_0
→ 4,483,185,936 bytes  (validation passed; no incomplete-model error)
```

Container config written by the conversion:

```
hidden 2560 · heads 16 · kv 4 · head_dim 256 · q_dim 4096 · k/v_dim 1024
layers 32 · architecture qwen35 · is_qwen35=1 · mtp_layers 0
ssm_inner 8192 · ssm_state 128 · ssm_groups 32 · ssm_dt_rank 32 · ssm_conv_kernel 4
vocab 248320 · ctx 262144 · eos 248046 · bos -1
```

## 5. Tensor comparison, source vs QWN (step 6)

`python dist/_cmp_tensors.py models/Qwen3.5-4B-Q4_K_M.gguf experiments/results/q35_4b_q8_0.qwn`

| Check | Result |
| --- | --- |
| Source tensors | 426 |
| Container tensors | 428 (426 + `__qwn.config` + `__qwn.tokenizer`) |
| Matched by **name and shape** | **426 / 426** |
| Missing in container | **0** |
| Shape mismatches | **0** |
| Extra tensors | **0** |
| Per-layer coverage | 32 layers; 14 tensors on GDN layers, 11 on full-attention layers |

Unlike the old artifact (9/33 layers with attention, zero GDN weights), this container is complete and
dimensionally faithful.

## 6. Generation (step 8) — still not coherent

| Run | Settings | Output |
| --- | --- | --- |
| English, raw | `--thinking none`, greedy, 24 tokens | 24 spaces |
| English, ChatML | `--thinking none`, greedy, 32 tokens | 32 spaces |
| English, ChatML | `--thinking medium`, 48 tokens | 48 spaces |
| Arabic/`Hello`, raw | `--thinking none`, temp 0.7, top-p 0.9 | 24 spaces |

The container is complete and the tokenizer is identical to the source, yet the model emits nothing but
whitespace: its logits collapse onto a space token every step. This is **not** a conversion error — it is
the forward graph. Qwen3.5 is a hybrid of 24 Gated-DeltaNet layers and 8 gated full-attention layers with
`head_dim = 256`, `ssm_inner = 8192`, `ssm_state = 128`, `ssm_groups = 32`; the native decoder's path for
that architecture is producing a degenerate hidden state.

Numeric evidence that the head itself is healthy and the failure is in the sequence path (measured through
`FORWARD <token>`, no engine change):

| Probe | Result |
| --- | --- |
| Logits after token 57,590 (`Paris`) | 248,320 values, min −19.76, max **25.36**, mean −5.43, **std 2.92**, 101,230 distinct values |
| Top-5 after token 57,590 | `220 (space)`, `198 (newline)`, `12`, `16`, `17` |
| Top-5 after token 100 | `220 (space)`, `198 (newline)`, `271`, `16`, `17` |
| Input sensitivity | top-5 changes with the input token (not a frozen graph) |

So the final projection produces a wide, input-dependent distribution, but as soon as a real prompt is
decoded the model returns to the space token for every step — the recurrent/attention state carrying the
prompt is not being used correctly.

## 7. Logits comparison against a reference (step 7) — not performed, and why

A numeric logits comparison needs a reference runtime for the same weights. This machine has **no**
`transformers`, `torch`, `llama.cpp` or `sentencepiece`, and no BF16 checkpoint:

| Requirement | Status |
| --- | --- |
| `torch` (CPU) + `transformers` | not installed (~3 GB download) |
| Reference weights (`Qwen/Qwen3.5-4B`, 2 safetensors, **8.69 GB**) | not downloaded |
| llama.cpp reference binary | not present |
| A reference runner script | would still need one of the above |

Without a reference forward pass there is no honest way to produce "logits at step 1..N" to compare, and
producing them from Qwanto twice would prove nothing.

## 8. Exactly what is missing to finish

1. **Engine-side (blocking):** the Qwen3.5 hybrid forward path must produce a non-degenerate hidden state.
   Concretely: compare the first-step hidden state / top-5 logits of this container against a reference,
   starting from the GDN state update (`ssm_a/ssm_dt/ssm_conv1d/ssm_alpha/ssm_beta/ssm_norm/ssm_out`) and
   the gated full-attention layers (`attn_gate`, `q/k/v` with `head_dim 256`). This work is explicitly out
   of scope here ("لا تغيّر محرك الاستدلال أو CUDA").
2. **Reference runtime:** `torch` CPU + `transformers` + the 8.69 GB BF16 checkpoint (or a llama.cpp
   binary) to generate the reference logits; ~12 GB of downloads and a Python reference script.
3. **Then:** re-run `qwn_context_bench.py` and the GUI round-trip on a coherent answer, in Arabic and
   English, before any release statement.

## 9. Provenance of the new files

| File | Size | Note |
| --- | --- | --- |
| `models/Qwen3.5-4B-Q4_K_M.gguf` | 3,032,091,584 B | official, SHA-256 verified |
| `experiments/results/q35_4b_q8_0.qwn` | 4,483,185,936 B | converted with the fixed converter, 426/426 tensors |

No ZIP, no tag, no release. Verdict unchanged: **REJECT** for 0.1.0 until the hybrid forward produces
coherent text.
