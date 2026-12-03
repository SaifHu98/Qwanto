# Universal Runtime Acceptance Report

**Status date:** 2026-11-22
**Decision: NO RELEASE.** The runtime now executes and certifies four complete
checkpoint families, full NFC tokenization, isolated multi-slot serving, and
CUDA routed MoE. The universal architecture claim is still unmet. No commit,
tag, push, or release was made.

## 1. What was accepted

| Claim | Verdict | Evidence |
|---|---|---|
| Dense Llama-layout inference (SmolLM2-135M) | **PASS** | 5/5 top-1, 5/5 top-5, cosine ≥0.999701, 3/5 greedy exact |
| Dense Qwen2 inference (Qwen2.5-0.5B) | **PASS** | 5/5 top-1, 5/5 top-5, cosine ≥0.998231, 4/5 greedy exact |
| Hybrid Qwen3.5 GDN inference | **PASS** | 4/4 top-1, 4/4 top-5, cosine 0.99949–0.99992, 96/96 greedy ids on CPU and CUDA |
| MoE inference with router/top-k/dispatch (Granite-1B-A400M) | **PASS for inference; exact BF16 routing identity NOT claimed** | CPU 5/5 top-1, 4/5 top-5, 5/5 greedy; F32 router 0/768 top-k mismatches on native input |
| CUDA dense execution | **PASS** | 342 GPU matmuls, 0 CPU fallbacks, same logits as CPU |
| CUDA hybrid execution | **PASS** | Qwen3.5 CUDA logits 4/4 and greedy 96/96; 498 GPU matmuls in probe, 0 CPU fallbacks |
| CUDA MoE with F32 router | **PASS** | 5/5 top-1, 4/5 top-5, 5/5 greedy exact; 8,403 GPU matmuls, 0 fallbacks, 0 unsupported projections |
| Full NFC tokenizer | **PASS** | 11/11 cases per model, 44/44 total; full Unicode 16 tables, not a two-case exception |
| 1/2/4/8 isolated slots | **PASS** | Separate qwnrun process per slot; no cross-slot marker appeared; KV/GDN state cannot be shared |
| Cancellation / disconnect | **PASS** | Closed stream killed the worker in 0.42 s; pool respawned it and served the next request |
| Explicit failure instead of silent fallback | **PASS** | Unsupported multi-slot CUDA and unsupported dtypes fail with a named reason |
| Real checkpoints and independent references | **PASS** | Four checkpoints, four HF reference sets, pinned SHAs and metrics |
| Regression safety | **PASS** | 321 Python tests passed, 17 skipped; 21/21 native C suites passed |

## 2. What was not accepted

| Requirement | Verdict | Why |
|---|---|---|
| Universal architecture coverage | **FAIL** | Mistral/MQA are fixture-verified components only; Mamba/SSM, RWKV, multimodal, and embedding/rerank remain uncertified and several have no execution path |
| Exact BF16 whole-run MoE routing identity | **NOT CLAIMED** | Seven wider-margin route differences remain after upstream hidden-state drift; the F32 router itself is exact on identical input |
| MQA independent certification | **NOT CLAIMED** | Derived `kv_heads=1` F32 fixture: top-1 5/5, greedy 2/5; no production MQA checkpoint |
| CUDA multi-slot | **DELIBERATELY REFUSED** | Each worker would duplicate weights in VRAM; the pool requires CPU for slots > 1 |
| Long-run memory-leak soak | **NOT RUN** | One warm cycle at each slot count was measured; no multi-hour soak |
| Release readiness | **REJECTED** | The remaining architecture families are missing deliverables, not polish |

## 3. Detailed evidence

### 3.1 Certified artifacts

| Model | Artifact SHA-256 |
|---|---|
| Qwen2.5-0.5B-Instruct Q8_0 | `388cdb2480a68d21e7bd5e02009c9f30d60461f1e2342cb8a2635efff63b179c` |
| SmolLM2-135M-Instruct Q8_0 | `e8ceaffe80ccbba309f8068f1d7e4d3f38f4090bbebfe0edf88b80fad75b65f6` |
| Qwen3.5-4B hybrid Q8_0 | `797630d8318708b194a675d04706f027e71c8820225f43c5efeebb290e37b45a` |
| Granite-3.0-1B-A400M Q8_0 | `50e0e47fc30a141b64c8a458a9ef38548cce8828bffa3719c1f562f6ec6f3c1a` |

Qwen2.5 and Qwen3.5 were regenerated with the full normalizer. Their token
probes, logits, and greedy sequences were rerun against the regenerated
artifacts; the manifest and catalog now pin the new SHAs.

### 3.2 Dense and hybrid

- SmolLM2: top-1 5/5, top-5 5/5, min cosine 0.9997012, greedy 3/5 exact.
- Qwen2.5: top-1 5/5, top-5 5/5, min cosine 0.99823116, greedy 4/5 exact.
  `english_raw` diverges at token 4, after a matching prefix.
- Qwen3.5-4B: 32 layers (24 GDN + 8 attention), top-1 4/4, top-5 4/4,
  cosine 0.9994927–0.9999223, greedy 96/96 ids. The rerun after NFC produced
  the same metrics. The 2026-11-22 CUDA rerun after the ABI/capacity changes
  reproduced the logits file byte-for-byte and greedy 96/96; the CUDA greedy
  file is byte-identical to CPU. Current fingerprints are pinned in
  `qwen35_cuda_rerun_provenance.json`.
- CUDA Qwen2.5: 342 GPU matmuls, 0 fallbacks.
- CUDA Qwen3.5 probe: 498 GPU matmuls, 0 fallbacks, `backend=cuda`,
  `kernel=q8-0-34-warp-f32`.
- Dense conformance fixtures: tiny-random Mistral F32 and derived MQA F32
  each match top-1/top-5 5/5 (cosine 0.999987/0.999992); greedy is 4/5 and
  2/5. They are `VERIFIED_COMPONENT`, not production certification.

### 3.3 MoE closure

The MoE evidence separates three claims instead of collapsing them into one
"match" number:

| Comparison | Result |
|---|---|
| F32 router on the same native input | **0/768 top-k mismatches**, min cosine 1.0, max abs 2.384e-06 |
| BF16 router on the same native input | 32/768 top-k differences, max boundary margin 0.001953 |
| Expert outputs on the same native input | min cosine 0.99765 |
| Native dispatch + combine on the same native input | min cosine 0.99755 |
| Full-run forward input | min cosine 0.90714 at layer 4, position 15 |
| Full-run combine | min cosine 0.80901; upstream drift, not expert arithmetic |

The F32 result is the proof that the router itself is correct. The BF16
reference deliberately remains a separate, weaker comparison: it has 7
wider-margin rows caused by hidden-state drift over earlier layers. They are
listed in `experiments/results/moe_closure.json` and pinned by
`c/tests/test_moe_closure.py`; they are not described as near-ties.

CUDA MoE uses a new exact F32 GEMV kernel, not a dtype conversion. One real
Granite chat request reported:

```
backend_actual=cuda
kernel=q8-0-34-warp-f32
gpu_matmul_count=8403
cpu_fallback_count=0
unsupported_projection_count=0
```

The 8,403 snapshot predates the dedicated F32-router counter. A fresh real
Granite `/v1/completions` request reported:

```
backend_actual=cuda
gpu_matmul_count=3713
cuda_f32_gemv_count=133
cuda_f32_router_gemv_count=133
cpu_fallback_count=0
unsupported_projection_count=0
```

The router counter increments only after `qwn_cuda_abi_f32_gemv` succeeds; the
all-F32 and router counts are equal on Granite, so `gpu_matmul_count` alone is
not being used as proof of the router path.

The ABI now exposes `QWN_CUDA_TENSOR_F32_4`, `QWN_CUDA_CAP_F32_GEMV`, and
`qwn_cuda_abi_f32_gemv`. The resident-tensor capacity is 4,096 because
Granite's first token touches 24 layers × 8 experts × 3 projections plus the
attention path; the old 512-entry cache filled in the first forward.

### 3.4 Tokenizer

`c/tools/gen_nfc.py` generated Unicode 16 tables: 2,081 decompositions, 961
compositions, and 393 canonical-combining-class ranges. `c/tok.h` applies
canonical ordering and Hangul composition, not a special case for two probes.

- Native NFC unit test: **10/10**.
- Hash over all single-code-point NFC outputs matches Python: `85125dfb58147ced`.
- Tokenizer parity: **11/11 cases on each of four models (44/44)**.
  This includes Arabic, Arabic diacritics, decomposed accents, multilingual
  text, code, whitespace, and emoji.
- The former Qwen NFC gap is closed; no model has a residual mismatch.

### 3.5 Multi-slot isolation and cancellation

`EnginePool` starts one independent qwnrun process per slot, each with
`kv_slots=1`. The pool never shares a decoder, paged KV, or GDN/conv state
between requests. A closed stream calls `abort()`, terminates that worker, and
spawns a replacement.

Measured on Qwen2.5-0.5B Q8_0, CPU, 48 generated tokens per client:

| Slots/clients | Load s | Mean TTFT s | Wall s | Tokens/s | Worker RSS/private MiB before | RSS MiB after | Replace s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.62 | 0.310 | 1.90 | 25.26 | 305 / 369 | 838 | 0.417 |
| 2 | 3.04 | 0.401 | 2.46 | 39.05 | 611 / 737 | 1,677 | 0.418 |
| 4 | 5.86 | 1.251 | 5.34 | 35.94 | 1,222 / 1,475 | 3,354 | 0.416 |
| 8 | 11.60 | 1.900 | 7.77 | 49.41 | 2,443 / 2,949 | 6,702 | 0.417 |

All runs had zero cross-slot markers, the expected worker count before and
after cancellation, and a successful post-cancel request. RSS rises after the
first generation because mmap-backed weights are touched; private bytes rose
about 10% in this single cycle. No long-run leak claim is made.

Evidence: `experiments/results/multislot_matrix.json` and
`experiments/results/multislot_{1,2,4,8}.log`.

### 3.6 Fail-closed behavior

- `slots > 1` with a non-CPU backend raises
  `multi-slot inference currently requires --backend cpu; CUDA slots would
  duplicate model weights in VRAM`.
- An FP32 projection on an older DLL without the F32 symbol exits explicitly
  instead of silently using the CPU.
- A worker that crashes or is cancelled is replaced; the request is not
  retried silently.

## 4. Regression status

Commands actually run:

```
python -m pytest c/tests/ -q
python c/tools/build_and_run_c_tests.py
python experiments/qwn_tokenizer_parity.py experiments/results/tokenizer_parity.json
python experiments/qwn_moe_closure.py ...
python experiments/qwn_multislot_matrix.py --slots 1,2,4,8
```

Results:

- Python: **321 passed, 17 skipped, 17 subtests passed** in 171.92 s.
  The additional two tests are the real multi-slot output and native KV/GDN
  state-isolation cases in `c/tests/test_real_multislot_isolation.py`.
- Native C: **21/21 suites passed**, including 433/433 speculative assertions.
- MoE closure gate: 4/4 passed.
- Certified regression: 5/5 passed, including manifest SHAs and 44/44 parity.

## 5. Why release is still rejected

The original goal was a universal runtime, not a four-model runtime:

1. Mistral/MQA have only tiny F32 fixture top-1 evidence; Mamba/SSM, RWKV,
   multimodal, and embedding/rerank have no independently certified checkpoint.
2. CUDA multi-slot is intentionally refused, so the CUDA product contract is
   single-slot except for the CPU pool.
3. The BF16 whole-run MoE reference is not an exact route match; only the F32
   router and identical-input expert/dispatch math are proven.
4. Long-run memory stability has not been soaked beyond one cycle per slot
   count.

## 6. Conditions to reopen release

1. Certify or explicitly drop Mistral, MQA, Mamba/SSM, RWKV, multimodal, and
   embedding/rerank from the universal claim.
2. Decide CUDA multi-slot: shared-weight workers, an explicit single-slot
   product limit, or per-slot eviction.
3. Run a multi-hour 1/2/4/8-client soak with repeated cancellations if a
   memory-leak claim is needed.
4. Re-run the full regression suite and publish the resulting SHAs.

## 7. Permitted and forbidden claims

**Permitted:**

- “Qwanto executes dense Llama-layout, dense Qwen2, hybrid Qwen3.5 GDN, and
  Granite MoE checkpoints with independent HF logits evidence.”
- “The F32 MoE router is exact on identical native input; the BF16 whole-run
  comparison has documented drift.”
- “CUDA dense, CUDA hybrid Qwen3.5, and CUDA Granite MoE run with zero CPU fallbacks.”
- “The tokenizer passes 44/44 NFC/multilingual parity cases.”
- “CPU serving isolates 1/2/4/8 slots in separate processes and recovers from
  cancellation.”

**Forbidden:**

- “Qwanto supports all transformer architectures.”
- “BF16 whole-run MoE routing is identical to HF.”
- “CUDA multi-slot is supported.”
- “Mistral/MQA/Mamba/RWKV/multimodal/embedding are supported.”
- “Long-run memory stability is proven.”
