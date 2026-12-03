# Qwanto Performance Acceptance Report — Qwen3.5-4B

**Date:** 2026-11-20
**Measurement rule:** every number below came from a real `qwnrun`/gateway process on the host. No simulated numbers are included. Missing cells are marked **NOT MEASURED** or **UNAVAILABLE**, not estimated.

## 1. Verdict

| Scope | Verdict |
|---|---|
| Qwen3.5-4B, CPU Q8_0, KV FP16, 24–4096 token prompts | **Measured and internally consistent** |
| Qwen3.5-4B, CUDA Q8_0, KV FP16, 24/512/2,048/4,096 prompts | **Measured; decode is slightly faster than CPU at 512/2,048, but short-prompt and 4,096 prefill are slower** |
| KV Q8 / Q4 CPU at 512 | **Measured**; not correctness-certified |
| KV Q8 CUDA at 512 | **Measured**; very slow prefill |
| KV Q4 CUDA | **UNAVAILABLE** by explicit engine error |
| Qwen3.5 1/2/4/8-client concurrency | **Measured at 24 prompt tokens**; strictly serialized by the single KV slot |
| Qwen2.5 1/2/4/8 isolated slots | **Measured**; one process per slot, parallel decode, cancellation recovery |
| Universal performance acceptance across all requested architectures/formats | **INCOMPLETE; release rejected** |

The measured CPU and CUDA paths are usable for Qwen3.5-4B text inference. They do not justify a universal performance or release claim.

## 2. Host and configuration

| Item | Value |
|---|---|
| OS | Windows 11 (10.0.26300) |
| CPU inference threads | 16 |
| System RAM | ~31 GB |
| GPU | NVIDIA GeForce RTX 5070 Ti Laptop GPU, 11.91 GB, CUDA SM89 |
| Model | `experiments/results/q35_4b_hf_q8_0.qwn` (Q8_0, fixed tokenizer) |
| Context size | 8,192 |
| Prefill batch | 64 |
| Decode budget | 16 tokens for the main matrix (8 for KV and concurrency tests) |
| Sampling | temperature 0, top_p 1, `thinking=none` |
| Prompts | `experiments/results/perf_prompts/prompt_24.txt` … `prompt_4096.txt`; prompt tokens verified by the engine |

Primary evidence files:

- `experiments/results/qwen35_cpu_fp16_perf.json`
- `experiments/results/qwen35_cuda_fp16_perf.json`
- `experiments/results/qwen35_kv_perf.json`
- `experiments/results/qwen35_concurrency_perf.json`
- `experiments/results/qwen35_concurrency_stream_perf.json`
- `experiments/results/multislot_matrix.json`

## 3. Main matrix — Q8_0 weights, FP16 KV

### CPU

| Prompt tokens | Prefill ms | Prefill tok/s | Decode wall ms (16 tokens) | Decode tok/s | Backend actual | CPU fallback |
|---:|---:|---:|---:|---:|---|---:|
| 24 | 1,274.455 | 18.83 | 3,344.199 | 4.784 | CPU | 0 |
| 512 | 23,958.121 | 21.37 | 3,475.858 | 4.603 | CPU | 0 |
| 2,048 | 106,105.081 | 19.30 | 3,465.912 | 4.616 | CPU | 0 |
| 4,096 | 253,275.218 | 16.17 | 3,677.272 | 4.351 | CPU | 0 |

### CUDA

| Prompt tokens | Prefill ms | Prefill tok/s | Decode wall ms (tokens) | Decode tok/s | GPU matmuls | CPU fallback |
|---:|---:|---:|---:|---:|---:|---:|
| 24 | 2,295.840 | 10.45 | 2,684.004 (16) | 5.961 | 4,233 | 0 |
| 512 | 21,335.882 | 24.00 | 2,825.125 (16) | 5.663 | 5,969 | 0 |
| 2,048 | 111,332.950 | 18.40 | 1,552.579 (8) | 5.153 | 9,929 | 0 |
| 4,096 | 297,987.875 | 13.75 | 1,740.517 (8) | 4.596 | 17,865 | 0 |

The 2,048/4,096 CUDA rows were completed in a background process after the earlier 295-second foreground attempts. They use **8 decode tokens**, not 16, and explicit contexts (4,096 and 8,192 respectively), so their decode tok/s is not directly comparable to the 16-token CUDA 24/512 rows. No number was estimated.

Observations:

- CPU prefill is roughly a flat ~16–21 tok/s across the tested range; the 4,096 case degrades to 16.17 tok/s.
- CPU decode is ~4.35–4.78 tok/s, nearly independent of prompt length because only 16 tokens are decoded.
- CUDA 512 has slightly higher prefill throughput than CPU (24.00 vs 21.37 tok/s) and slightly higher decode throughput (5.66 vs 4.60 tok/s).
- CUDA 24 is **slower** than CPU in prefill (2.30 s vs 1.27 s) because kernel/transfer setup dominates at short context.
- CUDA 2,048 is close to CPU prefill (18.40 vs 19.30 tok/s), but CUDA 4,096 falls to 13.75 tok/s versus CPU 16.17 tok/s.
- CUDA reports thousands of GPU matmuls and zero CPU fallback; the “CUDA” rows are not silent CPU execution.

## 4. KV-cache variants at 512 prompt tokens

All rows use 8 decode tokens, so their decode tok/s is not directly comparable to the 16-token main matrix.

| Backend | Requested KV | Actual KV mode | Prefill ms | Prefill tok/s | Decode ms (8) | Decode tok/s | GPU matmuls | CPU fallback | Result |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| CPU | FP16 | fp16 | 23,958 | 21.37 | 3,476 | 4.603 | 0 | 0 | measured |
| CPU | Q8 | q8 / Q8-symmetric | 25,978.770 | 19.71 | 1,605.855 | 4.982 | 0 | 0 | measured |
| CPU | turboquant-q4 | qwn-q4-kv | 23,454.818 | 21.83 | 1,606.885 | 4.979 | 0 | 0 | measured |
| CUDA | FP16 | fp16 | 21,335.882 | 24.00 | 2,825.125 (16) | 5.663 | 5,969 | 0 | measured |
| CUDA | Q8 | Q8-CUDA | 100,886.715 | 5.075 | 1,774.662 | 4.508 | 129,480 | 0 | measured, slow |
| CUDA | turboquant-q4 | — | — | — | — | — | — | — | **UNAVAILABLE** |

CUDA Q4 exact error:

```
[ERROR] CUDA TurboQuant KV kernels are unavailable.
qwnrun open error: CUDA backend requested but qwn_cuda.dll/device is unavailable
```

The engine failed closed. There was **no silent fallback** to CPU or to another KV format; `rc=1`.

The CUDA Q8 path moved 34,078,720 bytes to the device and used 12,480 Q8-CUDA kernels. Its 100.9 s prefill is a real, measured regression relative to FP16 at the same prompt length; it is not recommended for this workload without further kernel work.

## 5. Multi-client concurrency

### 5.1 Non-streaming run (wall time only)

Prompt: 24 tokens. Decode: 8 tokens. Temperature 0.1 (cache bypass). Gateway started with `kv_slots=1`.

| Clients | Total wall s | Per-request wall s | Effective behavior |
|---:|---:|---|---|
| 1 | 3.312 | 3.311 | one request at a time |
| 2 | 6.257 | 3.122, 6.256 | serialized |
| 4 | 12.510 | 3.123, 6.224, 9.363, 12.508 | serialized |
| 8 | 25.083 | 3.141 … 25.081 | serialized |

### 5.2 Streaming run (queue wait + TTFT)

Same 24-token prompt, 8 decode tokens, `stream=true`. `queue_wait` is the gateway's `x-qwanto-queue-wait-ms` response header; TTFT is time to the first content SSE event. Both include scheduler queueing.

| Clients | Total wall s | Queue wait ms (all requests) | TTFT s (all requests) |
|---:|---:|---|---|
| 1 | 4.045 | 0 | 2.666 |
| 2 | 5.214 | 0, 2,616 | 1.191, 3.836 |
| 4 | 10.716 | 0, 2,638, 5,321, 7,940 | 1.201, 3.884, 6.549, 9.214 |
| 8 | 21.701 | 0, 2,674, 5,346, 8,016, 10,668, 13,493, 16,204, 19,020 | 1.247, 3.915, 6.589, 9.259, 11.948, 14.760, 17.486, 20.271 |

**Interpretation:** the gateway serializes requests because the configured KV slot count is 1. Queue wait grows roughly linearly with arrival order; there is no parallel decode throughput gain. Total wall time for 8 clients (21.7 s) is close to 8× the single-request completion time. This is an honest single-slot result, not a claim of 8-way parallelism.

### 5.3 Process-per-slot matrix (Qwen2.5-0.5B, CPU)

`EnginePool` starts one independent `qwnrun` process per slot. Each worker has
`kv_slots=1`, so no decoder/KV/GDN state is shared. Every client streamed 48
tokens; the last column is the time from disconnecting a long stream to a new
worker PID appearing. All four runs had zero cross-slot markers and a
successful request after cancellation.

| Slots/clients | Load s | Mean TTFT s | Wall s | Tokens/s | Worker RSS before MiB | Replace s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.62 | 0.310 | 1.90 | 25.26 | 305 | 0.417 |
| 2 | 3.04 | 0.401 | 2.46 | 39.05 | 611 | 0.418 |
| 4 | 5.86 | 1.251 | 5.34 | 35.94 | 1,222 | 0.416 |
| 8 | 11.60 | 1.900 | 7.77 | 49.41 | 2,443 | 0.417 |

This is parallel isolation, not shared-weight batching: RSS grows with slot
count. CUDA slots are refused because the same design would duplicate weights
in VRAM. No long-run leak soak was performed.

## 6. What was not measured

| Missing cell | Reason |
|---|---|
| CPU/CUDA KV Q8/Q4 at 24, 2,048, 4,096 | only 512 tested |
| CUDA KV Q4 at any length | engine reports kernels unavailable |
| Concurrency at 512 prompt tokens | only 24-token prompts tested to keep the sweep bounded |
| Qwen3.5 concurrency with `kv_slots > 1` | Qwen3.5 ran with one slot; the isolated matrix used Qwen2.5 |
| FP16 **weights** | this acceptance used Q8_0 weights; FP16 KV is not FP16 weights |
| MoE/Mamba/RWKV/multimodal performance | those architectures have no runnable checkpoint/path on this host |
| Energy, thermal throttling over long runs | not instrumented |

No missing cell was filled with an estimate or a simulation.

## 7. Acceptance decision

- **Qwen3.5-4B CPU text path:** performance is measured and acceptable for local interactive use, with decode around 4.4–4.8 tok/s and 512-token prefill around 24 s on this host.
- **Qwen3.5-4B CUDA text path:** works; it is faster in decode at 512, slower at short prefill, and slower than CPU at 4,096 prefill. It is not a universal win (CUDA KV Q8 is much slower; CUDA KV Q4 is unavailable).
- **Qwen2.5 multi-slot path:** 1/2/4/8 isolated workers measured; cancellation replaced the worker in ~0.42 s and recovery succeeded. Throughput rises from 25.3 to 49.4 tok/s at 8 clients, but TTFT also rises from 0.31 to 1.90 s.
- **Universal performance acceptance:** **REJECTED AS INCOMPLETE** because the requested matrix still includes unmeasured KV variants at 24/2,048/4,096, 512-token and multi-slot concurrency, and all non-Qwen architectures.
- **Release:** not approved. See `QWANTO_FINAL_RELEASE_REPORT.md`.
