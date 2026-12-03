# Qwanto — Final Engineering Closure Report

**Date:** 2026-11-20
**Decision:** **NO RELEASE.** No commit, tag, push, or release was made.
**Scope:** MoE correctness, full NFC, multi-slot isolation/cancellation, CUDA
MoE, and the regression/documentation closure requested in this round.

## 1. Verdicts

| # | Requirement | Verdict | Decisive evidence |
|---:|---|---|---|
| 1 | MoE router/top-k/expert/combine correctness | **PASS with a stated boundary** | F32 router on identical native input: **0/768** top-k mismatches, max abs **2.384e-06**. BF16 whole-run is **not** claimed exact: 7 wider-margin rows from upstream drift are listed. |
| 2 | Full NFC tokenizer | **PASS** | Full Unicode 16 tables; C **10/10**; **44/44** cases across four models; all-code-point hash `85125dfb58147ced`. |
| 3 | Multi-slot 1/2/4/8 + cancellation | **PASS on CPU** | One process per slot; zero cross-slot markers; worker replacement in **~0.42 s**; recovery request 200. CUDA multi-slot is explicitly refused. |
| 4 | CUDA MoE F32 router | **PASS** | Exact F32 GEMV; Granite **5/5 top-1**, **5/5 greedy**, **8,403 GPU matmuls**, **0 CPU fallbacks**, **0 unsupported projections**. |
| 5 | Documentation + regression gates | **PASS** | Python **321 passed / 17 skipped**; C **21/21** suites; MoE closure and certified-manifest tests included. |

The universal architecture claim remains incomplete: Mistral/MQA have only
tiny F32 fixture top-1 evidence, while Mamba/SSM, RWKV, multimodal, and
embedding/rerank have no independently certified checkpoint. This is why the
release decision is still **NO RELEASE**.

## 2. Certified artifacts (SHA-256)

| Artifact | SHA-256 |
|---|---|
| `experiments/results/qwen25_0_5b_q8_0.qwn` | `388cdb2480a68d21e7bd5e02009c9f30d60461f1e2342cb8a2635efff63b179c` |
| `experiments/results/smollm2_135m_q8_0.qwn` | `e8ceaffe80ccbba309f8068f1d7e4d3f38f4090bbebfe0edf88b80fad75b65f6` |
| `experiments/results/q35_4b_hf_q8_0.qwn` | `797630d8318708b194a675d04706f027e71c8820225f43c5efeebb290e37b45a` |
| `experiments/results/granite_1b_a400m_q8_0.qwn` | `50e0e47fc30a141b64c8a458a9ef38548cce8828bffa3719c1f562f6ec6f3c1a` |

The Qwen2.5 and Qwen3.5 containers were regenerated with the normalizer and
their tokenizer probes, logits, and greedy runs were repeated. Manifest,
catalog, and provenance pins now use the new hashes.

## 3. Model evidence

| Model | Top-1 | Top-5 | Min cosine | Greedy exact |
|---|---:|---:|---:|---:|
| Qwen2.5-0.5B, CPU | 5/5 | 5/5 | 0.99823116 | 4/5 |
| Qwen2.5-0.5B, CUDA | 5/5 | 5/5 | 0.99823313 | 4/5 |
| SmolLM2-135M, CPU | 5/5 | 5/5 | 0.99970120 | 3/5 |
| Qwen3.5-4B, CPU | 4/4 | 4/4 | 0.99949268 | 4/4 (96/96 ids) |
| Qwen3.5-4B, CUDA | 4/4 | 4/4 | 0.99949268 | 4/4 (96/96 ids; byte-identical to CPU) |
| Granite-1B-A400M, CPU | 5/5 | 4/5 | 0.99695713 | 5/5 |
| Granite-1B-A400M, CUDA | 5/5 | 4/5 | 0.99696386 | 5/5 |

Qwen3.5 CUDA was rerun on 2026-11-22 after the ABI/tensor-capacity changes.
The logits file is byte-identical to the previous run and greedy is
byte-identical to CPU (96/96 IDs); see
`experiments/results/qwen35_cuda_rerun_provenance.json`.

Two dense conformance fixtures are separately recorded as
**VERIFIED COMPONENT**, not production certification: tiny-random Mistral F32
and a derived `kv_heads=1` MQA F32 fixture both match top-1/top-5 5/5, with
min cosine 0.999987/0.999992 and greedy 4/5/2/5. Q8_0 flips Mistral top-1 on
near-ties. Evidence: `tiny_mistral_qwn_logits_f32.json` and
`tiny_mqa_qwn_logits_f32.json`.

## 4. MoE evidence — three separate claims

| Comparison | Result |
|---|---|
| Native F32 router vs HF F32 linear on the **same native input** | **0/768** top-k mismatches; min cosine 1.0; max abs 2.384e-06 |
| HF BF16 router on the **same native input** | 32/768 top-k differences; maximum boundary margin 0.001953 (near-ties) |
| Native experts vs HF experts on the **same native input** | 6,144 outputs; min cosine 0.99765 |
| Native dispatch/combine vs HF on the **same native input** | min cosine 0.99755 |
| BF16 **whole-run** reference | 7 wider-margin route rows; min input cosine 0.907; not claimed as exact |

The F32 result proves the router. The BF16 whole-run gap is upstream
hidden-state drift, not evidence of an F32 router defect, and it is stored
rather than explained away.

## 5. Tokenizer evidence

- Generator: `c/tools/gen_nfc.py`.
- Tables: Unicode 16, 2,081 decompositions, 961 compositions, 393 CCC ranges.
- Native algorithm: canonical ordering, Hangul composition, recursive
  composition.
- C test: `NFC: 10/10 cases passed`.
- Per-model parity: **11/11** for Qwen3.5, Qwen2.5, SmolLM2, and Granite
  (**44/44** total).
- All-code-point hash vs Python: `85125dfb58147ced`.

Categories covered: English, Arabic, Arabic diacritics, combining marks,
decomposed NFC, Hamza, multilingual, code, ChatML, whitespace, emoji.

## 6. Multi-slot evidence

`EnginePool` starts an independent `qwnrun` process per slot (`kv_slots=1`).
No decoder, paged KV, or GDN/conv state is shared. A disconnect aborts and
replaces only that worker.

The real isolation test `c/tests/test_real_multislot_isolation.py` goes beyond
marker absence: two Qwen2.5 slots receive different prompts, produce different
greedy sequences, and reproduce their own sequence byte-for-byte when reused
after the other slot. It also drives two real Qwen3.5 GDN workers through the
native `PREFILL_IDS`/`STATE` probes; KV and GDN hashes differ per process, are
non-empty, and are reproduced after an intermediate sequence proves reset.

Qwen2.5-0.5B Q8_0, CPU, 48 tokens/client:

| Slots/clients | Load s | Mean TTFT s | Wall s | Tokens/s | Worker RSS before MiB | Replacement s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.62 | 0.310 | 1.90 | 25.26 | 305 | 0.417 |
| 2 | 3.04 | 0.401 | 2.46 | 39.05 | 611 | 0.418 |
| 4 | 5.86 | 1.251 | 5.34 | 35.94 | 1,222 | 0.416 |
| 8 | 11.60 | 1.900 | 7.77 | 49.41 | 2,443 | 0.417 |

All runs: zero cross-slot markers, expected worker count before/after
cancellation, successful post-cancel request. RSS grows with slot count
because the workers are isolated processes. No long-run leak soak is claimed.

## 7. CUDA MoE evidence

Real Granite gateway request telemetry:

```
backend_actual=cuda
kernel=q8-0-34-warp-f32
gpu_matmul_count=8403
gpu_kernel_launch_count=8403
gpu_projection_count=8403
gpu_upload_count=2221
gpu_upload_bytes=1306660032
gpu_resident_bytes=1306660032
cpu_fallback_count=0
unsupported_projection_count=0
cuda_dll_sha256=04b998e42b882464c1c389d4c7bc96a5e08cff254ad282b2f2bf86406113bcde
```

The earlier 8,403-matmul snapshot predates the dedicated F32-router counter.
A fresh real `/v1/completions` request on the same Granite artifact and DLL
reported:

```
backend_actual=cuda
kernel=q8-0-34-warp-f32
gpu_matmul_count=3713
cuda_f32_gemv_count=133
cuda_f32_router_gemv_count=133
cpu_fallback_count=0
unsupported_projection_count=0
cuda_dll_sha256=04b998e42b882464c1c389d4c7bc96a5e08cff254ad282b2f2bf86406113bcde
```

`cuda_f32_router_gemv_count` increments only after a successful
`qwn_cuda_abi_f32_gemv` call in the MoE router path. The equality between the
all-F32 and router-F32 counters shows that every F32 projection in this
artifact was the router, not an unrelated projection that merely happened to
run on CUDA. `gpu_matmul_count` alone cannot establish that distinction.

Implementation:

- `QWN_CUDA_TENSOR_F32_4` and `QWN_CUDA_CAP_F32_GEMV`.
- `qwn_cuda_abi_f32_gemv` and an fp32 warp GEMV kernel.
- Resident tensor capacity raised 512 -> 4,096; Granite's first forward
  exceeded 512 distinct matrices before completing the router path.
- Older DLLs without the F32 symbol still fail explicitly; no silent CPU
  fallback.

## 8. Reproduction commands

Run from the repository root on the recorded Windows host.

### Build and tests

```
python c/tools/build_native.py
cmd /c "c\build_cuda.bat"
python c/tools/build_and_run_c_tests.py
python -m pytest c/tests/ -q
```

### Tokenizer

```
python experiments/qwn_tokenizer_parity.py experiments/results/tokenizer_parity.json
```

Expected summary: `{'cases': 11, 'exact': 11}` for each of the four models.

### MoE closure

```
set QWN_MOE_TRACE_BUILD=1
python c/tools/build_native.py
python experiments/qwn_moe_closure.py models/granite-3.0-1b-a400m experiments/results/granite_1b_a400m_q8_0.qwn experiments/results/moe_trace_dump experiments/results/moe_closure.json
python c/tools/build_native.py
```

Expected decisive fields:

```
router_on_native_input_f32.topk_mismatches = 0
router_on_native_input_f32.max_abs <= 1e-5
router_on_native_input.max_tie_margin <= 0.01
dispatch_combine_from_native_input.min_cosine >= 0.99
```

### CUDA MoE parity

```
python experiments/qwn_generic_logits.py experiments/results/granite_1b_a400m_q8_0.qwn experiments/results/granite_hf_reference.json experiments/results/granite_qwn_logits_cuda.json --tokenizer models/granite-3.0-1b-a400m --threads 16 --backend cuda
```

Expected: 5/5 top-1, 4/5 top-5, 5/5 greedy.

### Multi-slot matrix

```
python experiments/qwn_multislot_matrix.py --slots 1,2,4,8 --out experiments/results/multislot_matrix.json
```

Expected: four runs, zero cross-slot markers, `worker_replaced=true` for all.

### Dense Qwen reruns

```
python experiments/qwn_generic_logits.py experiments/results/qwen25_0_5b_q8_0.qwn experiments/results/qwen25_hf_reference.json experiments/results/qwen25_qwn_logits.json --tokenizer models/Qwen2.5-0.5B-Instruct --threads 16 --backend cpu
python experiments/qwen35_qwn_logits.py cpu
python experiments/qwen35_qwn_logits.py cuda
python experiments/qwen35_qwn_greedy.py cpu
python experiments/qwen35_qwn_greedy.py cuda
```

## 9. Regression results

| Check | Result |
|---|---|
| Python | **321 passed, 17 skipped, 17 subtests passed** (171.92 s) |
| Native C | **21/21 suites passed**, including 433/433 speculative assertions |
| Certified regression | Manifest SHAs, reference probes, metrics thresholds, 44/44 parity |
| MoE closure gate | F32 exact, BF16 near-tie margin, 7 documented drift rows, expert/dispatch math |
| Engine pool tests | 4/4: isolation, parallel workers, cancellation replacement, CUDA refusal |
| Docs / release / brand / skills | All checks passed |

Evidence files:

- `experiments/results/tokenizer_parity.json`
- `experiments/results/moe_closure.json`
- `experiments/results/granite_qwn_logits_cuda.json`
- `experiments/results/granite_cuda_telemetry.json`
- `experiments/results/qwen35_qwn_logits_cuda.json`
- `experiments/results/qwen35_qwn_greedy_forward_cuda.json`
- `experiments/results/qwen35_cuda_rerun_provenance.json`
- `experiments/results/qwen35_cuda_telemetry_rerun.json`
- `experiments/results/tiny_mistral_qwn_logits_f32.json`
- `experiments/results/tiny_mqa_qwn_logits_f32.json`
- `experiments/results/multislot_matrix.json`
- `experiments/certification/certified_models.json`
- `experiments/results/pytest_full.log`
- `experiments/results/c_tests_run.log`

## 10. Limits and release gate

Not accepted or not measured:

- Production Mistral/MQA certification; Mamba/SSM, RWKV, multimodal,
  embedding/rerank.
- CUDA multi-slot (refused to avoid VRAM weight duplication).
- Multi-hour memory-leak soak.
- Exact BF16 whole-run MoE routing identity.

**Final decision:** the four-model engineering closure is accepted; the
universal Qwanto release is rejected as incomplete. Do not tag, publish, or
ship from this state.
