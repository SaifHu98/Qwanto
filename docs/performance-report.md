# Verified Performance & Accuracy Report

All measurements below were captured directly from unmodified repository binaries (`c/qwnrun.exe`, `c/qwn_cuda.dll`, `c/openai_server.py`) with real weights and warmup iterations. No external third-party engine outputs, extrapolated timings, or synthetic scores are included.

> [!IMPORTANT]
> `experiments/results/4B_hyper_vsq2.qwn` remains **BLOCKED** fail-closed due to SHA-256 manifest mismatch (`776fa131... != 43c128cd...`) and is excluded from runnable throughput benchmarks. Legacy 2026-08 records remain archived in [benchmarks/benchmark_matrix.json](../benchmarks/benchmark_matrix.json).

## Hardware & Build Environment

- **Host:** Windows 11 (`10.0.26300`), 32 logical CPU threads (AVX2 + F16C + FMA + AVX-VNNI)
- **GPU:** NVIDIA GeForce RTX 5070 Ti Laptop GPU (`12,227` MiB VRAM, driver `616.87`, NVCC `13.3`)
- **Compiler:** Clang `21.1.6` (`-O3 -mavx2 -mf16c -mfma -fopenmp`)
- **2026-11-30 10x Suite Binary Hashes:**
  - `c/qwnrun.exe`: `94df53ce400cbf7b23dca79371836c8d13ded0012df62018bdd1901337d4526e`
  - `c/qwn_cuda.dll`: `bec81555c0bef0e04613f46851a826cc5f92eb4b8bc43def80b5903e99cf1fbd`
- **2026-12-03 Post-VNNI-Batch Patch Hashes:**
  - `c/qwnrun.exe`: `490f3caf37399cb8f3987fc90b3db8d01d71ce29fbf8572a12b2750f96463da4`
  - `c/qwn_cuda.dll`: `bec81555c0bef0e04613f46851a826cc5f92eb4b8bc43def80b5903e99cf1fbd`

---

## Native 10x Engine Benchmark (`2026-11-30`, Warmup = 2, Runs = 10, `temp = 0.0`)

Evidence artifact: [`benchmarks/evidence/windows/2026-11-30/benchmark_10x_verified.json`](../benchmarks/evidence/windows/2026-11-30/benchmark_10x_verified.json) and [`benchmark_10x_verified.csv`](../benchmarks/evidence/windows/2026-11-30/benchmark_10x_verified.csv).

| Model | Size (MiB) | Backend | Kernel | Prefill Median (tok/s) | Decode Median (tok/s) | Decode P95 (tok/s) | TTFT Median (ms) | RAM RSS (MiB) | VRAM Resident (MiB) | GPU Matmuls | CPU Fallback |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SmolLM2-135M** (`Q8_0`) | 138.7 | `cuda` | `q8-0-34-warp-f32` | 6097.1 | **261.4** | 263.6 | 7.22 | 350.9 | 181.9 | 164,580 | 0 |
| **SmolLM2-135M** (`Q8_0`) | 138.7 | `cpu` | `avx2` | 1128.6 | **152.0** | 157.3 | 39.02 | 223.3 | 0.0 | 0 | 0 |
| **SmolLM2-135M** (`Q8_0`) | 138.7 | `cpu` | `vnni` | 786.9 | **147.5** | 150.9 | 55.93 | 223.4 | 0.0 | 0 | 0 |
| **Qwen2.5-0.5B** (`Q8_0`) | 507.1 | `cuda` | `q8-0-34-warp-f32` | 2648.2 | **237.6** | 245.6 | 13.59 | 765.9 | 525.3 | 131,820 | 0 |
| **Qwen2.5-0.5B** (`Q8_0`) | 507.1 | `cpu` | `avx2` | 423.5 | **41.0** | 41.3 | 85.07 | 640.2 | 0.0 | 0 | 0 |
| **Granite-3.0-1B-A400M** (`MoE Q8_0`) | 1356.7 | `cuda` | `q8-0-34-warp-f32` | 111.4 | **15.3** | 15.5 | 314.16 | 1600.6 | 1327.4 | 572,676 | 0 |
| **Granite-3.0-1B-A400M** (`MoE Q8_0`) | 1356.7 | `cpu` | `avx2` | 316.0 | **67.9** | 69.7 | 110.76 | 1466.5 | 0.0 | 0 | 0 |
| **Qwen3.5-4B** (`GDN+GQA Q8_0`) | 4275.5 | `cuda` | `q8-0-34-warp-f32` | 283.1 | **69.1** | 70.8 | 123.64 | 4887.2 | 4379.0 | 194,220 | 0 |
| **Qwen3.5-4B** (`GDN+GQA Q8_0`) | 4275.5 | `cpu` | `avx2` | 28.4 | **5.2** | 5.2 | 1231.55 | 4765.7 | 0.0 | 0 | 0 |

- **Observation on Sparse MoE (`Granite-3.0-1B-A400M`):** On this benchmark, CPU `avx2` (`67.9` tok/s) outperforms the current MoE CUDA dispatch (`15.3` tok/s) by **4.4x** because per-token active expert launches incur launch overhead on small active slices. Fusing CUDA MoE expert dispatch is tracked in [`ROADMAP.md`](../ROADMAP.md).
- **Fail-closed integrity gate:** `experiments/results/4B_hyper_vsq2.qwn` returned `rc=1` (`model is marked BLOCKED in repository model manifest`).

---

## Gateway Streaming TTFT (`2026-11-30`, N = 10, `q35_4b_hf_q8_0.qwn` CUDA)

Evidence artifact: [`benchmarks/evidence/windows/2026-11-30/gateway_ttft_10x.json`](../benchmarks/evidence/windows/2026-11-30/gateway_ttft_10x.json).

| Prompt Length | Median TTFT (ms) | P95 TTFT (ms) | Errors |
| ---: | ---: | ---: | ---: |
| 24 tokens | 107.61 | 127.32 | 0 / 10 |
| 512 tokens | 1822.03 | 1825.89 | 0 / 10 |

---

## Dispatch Parity & Accuracy Evaluation (`2026-12-03`, Post-Patch Build)

Evidence artifacts:
- [`benchmarks/evidence/windows/2026-11-30/dispatch_smollm2_135m.json`](../benchmarks/evidence/windows/2026-11-30/dispatch_smollm2_135m.json)
- [`benchmarks/evidence/windows/2026-11-30/dispatch_qwen35_4b.json`](../benchmarks/evidence/windows/2026-11-30/dispatch_qwen35_4b.json)
- [`benchmarks/evidence/windows/2026-11-30/accuracy_smollm2_135m.json`](../benchmarks/evidence/windows/2026-11-30/accuracy_smollm2_135m.json)
- [`benchmarks/evidence/windows/2026-11-30/accuracy_qwen35_4b.json`](../benchmarks/evidence/windows/2026-11-30/accuracy_qwen35_4b.json)

### Cross-Backend Parity (`temp = 0`, `seed = 42`, `kv_cache = fp16`)

| Model | Generated Tokens | Arms Tested | Greedy Output Parity | Max CPU Fallback on CUDA |
| --- | ---: | --- | --- | ---: |
| `smollm2_135m_q8_0.qwn` | 32 | `scalar`, `avx2`, `vnni`, `cuda` | **100% character-exact across all 4 arms** | 0 |
| `q35_4b_hf_q8_0.qwn` | 24 | `avx2`, `vnni`, `cuda` | **100% character-exact across all 3 arms** | 0 (`6,225` GPU matmuls) |

### Perplexity (`--ppl`), KV-Cache Fidelity & QA Accuracy

| Model | Backend / Kernel | KV Cache | Tokens | PPL | Avg NLL | QA (`3` prompts) |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `Qwen3.5-4B` | `cpu` / `avx2` | `fp16` | 92 | 25.9855 | 3.2575 | **3 / 3** |
| `Qwen3.5-4B` | `cpu` / `vnni` | `fp16` | 92 | 25.9852 | 3.2575 | **3 / 3** |
| `Qwen3.5-4B` | `cuda` / `q8-0-34-warp-f32` | `fp16` | 92 | 25.9855 | 3.2575 | **3 / 3** |
| `Qwen3.5-4B` | `cpu` / `avx2` | `q8` | 92 | 25.9649 | 3.2567 | — |
| `Qwen3.5-4B` | `cuda` / `q8-0-34-warp-f32` | `q8` | 92 | 25.9556 | 3.2564 | — |
| `Qwen3.5-4B` | `cpu` / `avx2` | `turboquant-q4` | 92 | 28.6078 | 3.3537 | — |
| `SmolLM2-135M` | `cpu` / `avx2` vs `vnni` vs `cuda` | `fp16` | 97 | 97.0492 / 97.0490 / 97.0418 | 4.5752 / 4.5752 / 4.5751 | (backend-identical completions) |

- **Passkey Recall (`Qwen3.5-4B`, CUDA):** `cuda_ctx512` **PASS** (`73914`); `cuda_ctx1536` **FAIL** (raw completion drifted after repetitive identical filler sentences).

---

## How to Reproduce

```bash
# 1. Verify cross-arm parity on your model
python c/tools/verify_dispatch.py --model <path-to-model.qwn>

# 2. Run perplexity, QA, KV-cache fidelity, and passkey recall evaluation
python benchmarks/eval_accuracy.py --model <path-to-model.qwn>

# 3. Run single-shot benchmark evidence script
python benchmarks/benchmark_reproducible.py --model <path-to-model.qwn> --backend cuda --max-tokens 64

# 4. Run gateway TTFT latency benchmark (N=10, warmup=2)
python benchmarks/gateway_ttft.py --model <path-to-model.qwn> --prompts 24 512 --runs 10 --warmup 2
```
