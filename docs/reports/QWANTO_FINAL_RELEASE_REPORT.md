# Qwanto Final Release Report

**Date:** 2026-11-20
**Decision:** **NO RELEASE / RELEASE REJECTED**
**No commit, tag, push, or release was made.**

## 1. Executive summary

The engineering closure round is complete for the four certified checkpoint
families:

- Dense Llama layout (SmolLM2-135M).
- Dense Qwen2 (Qwen2.5-0.5B).
- Hybrid Qwen3.5 GDN + full attention.
- Routed MoE (Granite-3.0-1B-A400M), on CPU and CUDA.

It also closes three previously open gaps:

- Full Unicode 16 NFC: 11/11 tokenizer cases per model, 44/44 total.
- Isolated CPU multi-slot serving: 1/2/4/8 workers, cancellation recovery.
- CUDA MoE: exact F32 router GEMV, 8,403 GPU matmuls, 0 CPU fallbacks.

The universal architecture gate is still unmet. Mistral/MQA have only tiny
F32 fixture top-1 evidence; Mamba/SSM, RWKV, multimodal, and embedding/rerank
have no independently certified checkpoint. Release remains rejected; this is
not a tag or publish approval.

## 2. Release gates

| Gate | Required | Actual | Result |
|---|---|---|---|
| Qwen3.5-4B generation is coherent | No corrupt spaces/tokens; correct stop | Arabic/English raw + ChatML coherent; ChatML stops | **PASS** |
| Dense checkpoints | Real checkpoint + HF reference | SmolLM2 5/5 top-1; Qwen2.5 5/5 top-1 | **PASS** |
| Hybrid checkpoint | Real checkpoint + HF reference | CPU/CUDA 4/4 top-1, 96/96 greedy IDs | **PASS** |
| MoE checkpoint | Router/top-k/dispatch + HF reference | CPU and CUDA 5/5 top-1, 5/5 greedy exact | **PASS** |
| CUDA MoE | Real GPU path, no dtype narrowing | F32 GEMV; 8,403 GPU matmuls; 0 fallbacks | **PASS** |
| Tokenizer | Exact NFC/multilingual parity | 44/44 cases | **PASS** |
| Multi-slot isolation | 1/2/4/8 clients; KV/GDN isolation | Separate process per slot; zero cross-slot markers | **PASS (CPU)** |
| Cancellation | Disconnect kills and replaces only that worker | Replacement in ~0.42 s; recovery 200 | **PASS** |
| Architecture matrix complete | Dense, GQA/MQA, MoE, hybrid, Mamba/SSM, RWKV, multimodal, embedding | Four families certified; Mistral/MQA fixture components; four entries uncertified | **FAIL** |
| Performance matrix complete | All KV variants/lengths; CPU + CUDA concurrency | Qwen3.5 matrix complete for measured rows; CUDA multi-slot refused; long soak missing | **INCOMPLETE** |
| No silent fallback | Unsupported path fails explicitly | Named errors for CUDA multi-slot and missing kernels | **PASS** |
| Regression suite | Python and native tests | 321 Python passed/17 skipped; 21/21 C suites | **PASS** |
| Release authorization | Quality + architecture evidence | Architecture gate fails | **REJECTED** |

## 3. Artifacts pinned this round

| Model | SHA-256 |
|---|---|
| Qwen2.5-0.5B Q8_0 | `388cdb2480a68d21e7bd5e02009c9f30d60461f1e2342cb8a2635efff63b179c` |
| SmolLM2-135M Q8_0 | `e8ceaffe80ccbba309f8068f1d7e4d3f38f4090bbebfe0edf88b80fad75b65f6` |
| Qwen3.5-4B hybrid Q8_0 | `797630d8318708b194a675d04706f027e71c8820225f43c5efeebb290e37b45a` |
| Granite-1B-A400M MoE Q8_0 | `50e0e47fc30a141b64c8a458a9ef38548cce8828bffa3719c1f562f6ec6f3c1a` |

Qwen2.5 and Qwen3.5 were regenerated with the normalizer. Their tokenizer
probes, logits, and greedy sequences were rerun; the manifest, catalog, and
provenance files pin the new SHAs.

## 4. MoE result — what is and is not claimed

| Comparison | Result |
|---|---|
| F32 router on identical native input | **0/768 top-k mismatches**, max abs 2.384e-06 |
| BF16 router on identical input | 32/768 differences, max margin 0.001953 |
| Expert outputs on identical input | min cosine 0.99765 |
| Dispatch/combine on identical input | min cosine 0.99755 |
| BF16 whole-run | seven wider-margin rows due to hidden-state drift; min input cosine 0.907 |

The F32 router is exact. The BF16 whole-run reference is not claimed as exact
routing identity. Both facts are stored in
`experiments/results/moe_closure.json` and pinned by
`c/tests/test_moe_closure.py`.

CUDA telemetry from a real Granite gateway request:

```
backend_actual=cuda
kernel=q8-0-34-warp-f32
gpu_matmul_count=8403
cpu_fallback_count=0
unsupported_projection_count=0
cuda_dll_sha256=04b998e42b882464c1c389d4c7bc96a5e08cff254ad282b2f2bf86406113bcde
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

`cuda_f32_router_gemv_count` increments only after a successful
`qwn_cuda_abi_f32_gemv` call from the router path; it is not derived from the
total `gpu_matmul_count`.

## 5. Multi-slot result

Qwen2.5-0.5B, CPU, 48 tokens per client, one qwnrun process per slot:

| Slots | Mean TTFT s | Tokens/s | Worker RSS before MiB | Replacement s |
|---:|---:|---:|---:|---:|
| 1 | 0.310 | 25.26 | 305 | 0.417 |
| 2 | 0.401 | 39.05 | 611 | 0.418 |
| 4 | 1.251 | 35.94 | 1,222 | 0.416 |
| 8 | 1.900 | 49.41 | 2,443 | 0.417 |

Zero cross-slot markers; every run recovered after cancellation. RSS grows with
slot count because workers are isolated processes. CUDA slots are refused
explicitly to avoid VRAM weight duplication. No long-run leak soak was run.

## 6. Why release is still rejected

1. Mistral/MQA have fixture-level top-1 evidence only; Mamba/SSM, RWKV,
   multimodal, and embedding/rerank remain uncertified.
2. CUDA is single-slot by design; there is no shared-weight CUDA pool.
3. The BF16 whole-run MoE route is not identical to HF; only the F32 router and
   identical-input expert math are proven.
4. Multi-slot memory stability has one warm cycle per count, not a multi-hour
   soak.

## 7. Required work before a future release

1. Certify or explicitly drop the six uncertified architecture families.
2. Decide whether CUDA multi-slot is a product requirement; if yes, implement
   shared weights or bounded eviction.
3. Run a multi-hour 1/2/4/8-client soak with repeated cancellations.
4. Re-run the full regression suite and publish the final SHAs.

## 8. Final decision

**The four-model engineering closure is accepted. The universal Qwanto release
is rejected as incomplete.** This report is the release-gate record; it is not
approval to tag, publish, or ship.

Evidence index:

- `ARCHITECTURE_SUPPORT_MATRIX.md`
- `UNIVERSAL_RUNTIME_ACCEPTANCE_REPORT.md`
- `MODEL_COMPATIBILITY_TESTS.md`
- `INFERENCE_CORRECTNESS_REPORT.md`
- `PERFORMANCE_ACCEPTANCE_REPORT.md`
- `experiments/results/tokenizer_parity.json`
- `experiments/results/moe_closure.json`
- `experiments/results/granite_qwn_logits_cuda.json`
- `experiments/results/granite_cuda_telemetry.json`
- `experiments/results/multislot_matrix.json`
- `experiments/certification/certified_models.json`
