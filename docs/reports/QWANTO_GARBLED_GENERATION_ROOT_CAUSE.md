# Qwanto — Garbled Generation: Root Cause Report

- **Date:** 2026-11-16
- **Scope:** find and fix the cause of incoherent generation. No performance work, no packaging, no release.
- **Result:** the root cause is in the **conversion pipeline**, not the tokenizer, not CUDA, not sampling. A
  fail-closed gate now prevents it from recurring. Producing a *coherent* model still requires a valid
  source checkpoint, which is not present in this workspace (§7).

---

## 1. Symptom

Every generation path produced degenerate token loops:

| Path | Output |
| --- | --- |
| `4B_q8_0.qwn`, CPU AVX2, plain prompt | `jim留下出自出自出自owersowers…` |
| `4B_hyper_vsq2.qwn`, CUDA, plain prompt | `ودودودودودودودود…` |
| `4B_q8_0.qwn`, CPU, ChatML template | `ALSEALSEALSEALSE…` |
| GUI (`/v1/chat/completions`) | `ودودودود… Acompanh… gespan…` |

Both backends, both with and without a chat template, through CLI and GUI.

## 2. Tokenizer parity — PASS (not the cause)

The tokenizer is embedded in the `.qwn` container (`__qwn.tokenizer`, read by `tok_load_memory`).
It was extracted from `4B_hyper_vsq2.qwn` and compared against the source GGUF vocabulary:

| Check | Qwanto | Source GGUF | Verdict |
| --- | --- | --- | --- |
| Vocabulary entries | 248,320 | 248,320 | equal |
| Merge rules | 247,587 | 247,587 | equal |
| Token id → string, all ids | — | — | **0 mismatches out of 248,320** |
| `"Paris"` | 57,590 | 57,590 | equal |
| `"<|im_start|>"` | 248,045 | 248,045 | equal |
| Container `vocab_size` | 248,320 | 248,320 | equal |

Evidence: `dist/tokenizer_parity.json`, script `dist/_tok_parity.py`.

The tokenizer is correct. It also means the token→embedding row index is correct, which rules out the
whole "tokenizer mismatch" family of causes.

## 3. Container integrity — FAIL (the cause)

Reading the tensor table of `4B_none.qwn` (the **unquantized** F16/BF16 source container, 8.06 GB,
built before any quantization) gives 443 tensors. Their census:

| Expected per 33-layer transformer | Found |
| --- | --- |
| 33 × `self_attn.q/k/v/o_proj` | **9 layers only** |
| 33 × `post_attention_layernorm` | **0** |
| 33 × `input_layernorm` | 33 ✓ |
| 33 × `mlp.gate/up/down` | 33 ✓ |
| 1 × `model.embed_tokens` | ✓ |
| 1 × `lm_head` | **absent** (head falls back to embeddings) |
| llama.cpp-style names | **`blk.0.ssm_a`, `blk.0.ssm_conv1d.weight`, `blk.0.ssm_dt.bias`, `blk.0.ssm_alpha.weight`, `blk.0.ssm_beta.weight`** |

The decoder resolves tensors by name (`qwn_find`). For 24 of 33 layers it finds no attention weights at
all, never finds a post-attention norm, and never finds five tensors whose names were left in llama.cpp
form (`blk.0.*`). The graph it executes is therefore incomplete, and the output is a token loop — on CPU
and CUDA alike, exactly as observed.

Because the **unquantized** container is already broken, the defect precedes quantization: `4B_q4_0`,
`4B_q8_0` and `4B_hyper_vsq2` were all produced from a corrupt parent.

## 4. Where the conversion broke

`c/tools/qwn_convert.py::map_gguf_tensor_name()` translated llama.cpp GGUF names to Qwanto names, but:

```python
            if sub in name_map:
                return f"model.layers.{layer}.{name_map[sub]}"
            if sub.startswith("nextn."):
                return f"model.layers.{layer}.mtp.{sub[len('nextn.'):]}"
    return name          # <-- silent pass-through
```

Any tensor the map did not know was **silently written with its original llama.cpp name**, and nothing
checked the result. The container therefore stayed loadable (443 tensors, correct metadata, correct
tokenizer, correct shapes for what was present) while being semantically incomplete. Nothing in the
pipeline — not `validate_qwn`, not the loader, not the tests — compared the tensor set with the
architecture it claims to implement.

A second, separate defect is visible in the same metadata: `4B_hyper_vsq2.qwn` declares
`head_dim = 256` while its own source container declares `head_dim = 160` (hidden 2560, 16 heads).
That would break attention for that artifact specifically; it is recorded here and is **not** fixed,
because it can only be verified by re-running the conversion against a valid source (§7).

## 5. Sampling / decoding — not the cause

The garbage reproduced with deterministic settings: `temperature = 0`, `top_p = 1`, `--thinking none`,
16–32 output tokens, through the CLI and through the GUI. That removes repetition penalty, top-k/top-p
and temperature from the causal chain. (The earlier `«ALSEALSE…»` run used a ChatML template and also
failed, which is consistent: a broken graph cannot be rescued by prompt formatting.)

## 6. Fix

`c/tools/qwn_convert.py`:

1. **Fail-closed name mapping.** An unmapped `blk.*` tensor now raises
   `ValueError: unmapped GGUF tensor name: <name>` instead of being written under its llama.cpp name.
2. **Structural validation before writing.** New `validate_tensor_set(names, n_layers)` is called from
   `convert_model()` immediately after `_read_gguf_tensors()` — that is, on every user-facing conversion,
   before anything is written. The low-level tensor reader stays usable for synthetic fixtures, so the
   gate protects real conversions without changing the library API or breaking existing tests. It refuses
the conversion when:
   - any tensor kept a `blk.` name,
   - the embedding is missing,
   - any layer lacks `input_layernorm` or `post_attention_layernorm`,
   - any layer has neither the four attention projections nor the Gated-DeltaNet set.
   The message names the counts and first offender, e.g.
   `conversion produced an incomplete model: 5 tensor(s) kept a llama.cpp name, first: blk.0.ssm_a; 33/33 layers lack norm tensors (layer 0: post_attention_layernorm.weight); 24/33 layers have neither attention nor GDN tensors (first: layer 1)`.

`c/tests/test_qwn_conversion_validation.py` (8 tests, all passing):

| Test | Asserts |
| --- | --- |
| `test_validator_accepts_complete_model` | a complete dense model passes |
| `test_validator_accepts_hybrid_gdn_blocks` | hybrid GDN blocks pass |
| `test_validator_rejects_missing_post_attention_norm` | `3/3 layers lack norm tensors` |
| `test_validator_rejects_layers_without_attention` | `1/5 layers … first: layer 4` |
| `test_validator_rejects_leaked_llama_names` | leaked `blk.0.ssm_a` rejected |
| `test_mapper_maps_hybrid_and_attention_tensors` | `blk.12.ssm_a → model.layers.12.self_attn.gdn_a`, `blk.3.ffn_norm → post_attention_layernorm`, `attn_q`, `token_embd` |
| `test_mapper_refuses_unknown_block_tensor` | unknown `blk.` tensor raises |
| `test_shipped_4b_artifact_fails_validation` | **the artifact that generated gibberish is rejected** by the gate (real file, read from `experiments/results/4B_none.qwn`) |

Run: `python -m pytest c/tests/test_qwn_conversion_validation.py -q` → **8 passed**.
Converter-related subset: `pytest c/tests -q -k "convert or qwn_convert or model"` → **31 passed, 12 skipped, 0 failed**.
Full suite after the change: `pytest c/tests -q` → **283 passed, 17 skipped, 0 failed** (275 before this
work + the 8 new tests), so the gate does not disturb the existing conversion fixtures.

## 7. What is still blocked (and why no coherent model exists yet)

The gate prevents bad containers from being produced; it cannot repair the existing ones, because 24
layers' attention weights are simply not in the file. Regenerating a correct model needs the original
checkpoint, and this workspace does not contain a usable one:

| Candidate source | State |
| --- | --- |
| `experiments/results/4B_q4_0.gguf` (2.44 GB) | **not a GGUF file** — first bytes `f7 1e ac 65 …`, no `GGUF` magic |
| `models/Qwen3.8-Flash-Next-UD-Q4_K_XL/…-00001-of-00004.gguf` | 10.9 MB, valid `GGUF` v3 header but **declares 0 tensors** |
| shards 2–3 of the same download | ~49 GB each, not a complete standalone checkpoint |
| any `.safetensors` / PyTorch directory | none present |

So the required acceptance evidence — "the model answers coherently in Arabic and English" — **cannot be
produced in this workspace**. Re-running the conversion here would fail the new gate by design, which is
the correct behaviour: previously it produced a silently broken container.

## 8. Note on the context measurements (as requested)

The two numbers describe different configurations, not a contradiction:

| Run | Settings | Result |
| --- | --- | --- |
| Earlier ctx-2048 probe | default **thinking mode (medium)**, 512 identical words, 8 output tokens, gateway path | 201.7 s wall |
| `qwn_context_bench.py` | `--thinking none`, ~600-token English prompt, 32 output tokens, direct engine | prefill 31.3 / 33.2 / 36.6 s at ctx 512/2048/4096 |

Hidden reasoning tokens (thinking mode) plus a pathological repeated prompt explain the 201.7 s figure.
Both are real; neither is used as a performance claim for the product. This is not the current
investigation's subject.

## 9. Status

- Root cause: **identified and fixed at the source** (silent name fallback + no structural validation),
  with a regression test that pins the exact artifact which produced the garbled text.
- Coherence: **not achieved** — blocked on a valid source checkpoint; no model in the workspace can be
  converted into a working one today.
- Release 0.1.0 remains **REJECTED**. No ZIP was rebuilt, no release was declared.

### Files changed

| File | Change |
| --- | --- |
| `c/tools/qwn_convert.py` | fail-closed `map_gguf_tensor_name`, new `validate_tensor_set`, call before emitting a container |
| `c/tests/test_qwn_conversion_validation.py` | new: 8 regression tests, including the shipped artifact |
| `dist/_tok_parity.py`, `dist/tokenizer_parity.json` | tokenizer parity measurement (evidence) |
