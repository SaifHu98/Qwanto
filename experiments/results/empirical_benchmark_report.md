# Qwanto Empirical Benchmark Report

Generated at: 2026-11-09 13:16:57
Platform: Windows 11 x64, OpenMP 32-threads, AVX2 + VNNI + F16C + FMA
GPU: NVIDIA GeForce RTX 5070 Ti Laptop GPU (12GB VRAM, SM_120 CUDA 13.3)

### 1. Model Footprint & Compression

| Model Variant | Format | Parameters | Disk Size (GB) | Effective BPW | Compression vs BF16 |
|---|---|---|---|---|---|
| **4B_none (BF16 Baseline)** | BF16 / FP32 | 4,326,354,399 | 8.06 GB | 16.005 bpw | **0.0%** |
| **4B_q4_0 (Standard 4-bit)** | Q4_0 Superblock | 4,337,423,716 | 2.28 GB | 4.516 bpw | **71.7%** |
| **4B_tiny_adaptive (Mixed Precision)** | HyperVSQ2 + Q4_0 + BF16 | 4,326,354,399 | 1.99 GB | 3.959 bpw | **75.3%** |
| **4B_hyper_vsq2 (Ultra-Compact)** | HyperVSQ-2 (2-bit ternary) | 4,326,354,399 | 1.18 GB | 2.341 bpw | **85.4%** |

### 2. Real Inference Performance (Prompt: "Once upon a time", 16 tokens, Ctx: 512)

| Model Variant | CPU Total tok/s | CPU Decode tok/s | CPU TTFT (ms) | CUDA Total tok/s | CUDA Decode tok/s | CUDA TTFT (ms) | GPU Matmuls | CPU Fallbacks | Kernel (CPU / CUDA) |
|---|---|---|---|---|---|---|---|---|---|
| **4B_none (BF16 Baseline)** | 0.16 | **0.31** | 50780.8 | 0.15 | **0.29** | 55123.8 | 0 | 4352 | `f32-avx2` / `cpu-fallback` |
| **4B_q4_0 (Standard 4-bit)** | 0.95 | **1.26** | 4065.5 | 0.84 | **1.06** | 3987.9 | 0 | 4352 | `q4_0-avx2` / `cpu-fallback` |
| **4B_tiny_adaptive (Mixed Precision)** | 2.10 | **4.02** | 3647.7 | 2.50 | **5.15** | 3283.4 | 3,168 | 1184 | `vnni-delayed-reduction` / `hypervsq2-74-q8-reference` |
| **4B_hyper_vsq2 (Ultra-Compact)** | 5.69 | **11.68** | 1435.4 | 6.10 | **14.49** | 1514.1 | 4,352 | 0 | `vnni-delayed-reduction` / `hypervsq2-74-q8-reference` |
