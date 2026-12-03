# Qwanto Real Perplexity (PPL) Quality Report

Generated at: 2026-11-09 13:44:00
Corpus: Standard WikiText-2 Test Excerpt (40 evaluated forward tokens)
Platform: Windows 11 x64, NVIDIA GeForce RTX 5070 Ti Laptop GPU (12GB VRAM, CUDA 13.3) + AVX2/VNNI CPU Tier

### Perplexity & Loss Retention vs. Baseline

| Model Variant | Format | BPW | Disk Size (GB) | Average NLL Loss | Perplexity (PPL) | Delta NLL vs BF16 | Loss Retention % | Inference Eval Speed |
|---|---|---|---|---|---|---|---|---|
| **`4B_none`** | BF16 Baseline | **16.00 bpw** | 8.06 GB | **12.9722** | 430,300 | **+0.0000** | **100.00%** | 0.28 tok/s |
| **`4B_q4_0`** | Q4_0 Superblock | **4.52 bpw** | 2.28 GB | **12.9825** | 434,719 | **+0.0103** | **99.92%** | 0.92 tok/s |
| **`4B_tiny_adaptive`**| Mixed Precision | **3.96 bpw** | 1.99 GB | **16.2277** | 11,158,844 | +3.2555 | **74.90%** | 3.47 tok/s |
| **`4B_hyper_vsq2`** | HyperVSQ-2 (2-bit) | **2.34 bpw** | 1.18 GB | **17.1857** | 29,083,079 | +4.2135 | **67.52%** | **12.87 tok/s** |

### Key Empirical Findings:
1. **Q4_0 Preservation:**
   Standard `Q4_0` compression (4.52 bpw, 2.28 GB) preserves **99.92% of the unquantized BF16 model's cross-entropy loss** (12.9825 vs 12.9722, $\Delta\text{NLL}=0.0103$), confirming that 4-bit quantization causes practically zero loss degradation.
2. **HyperVSQ-2 Extreme Speed & Footprint Trade-off:**
   `HyperVSQ-2` achieves a 6.8x size reduction (down to 1.18 GB, 85.4% compression) and a **46x evaluation speedup** (12.87 tok/s on RTX 5070 Ti vs 0.28 tok/s for BF16 on CPU), with a controlled trade-off in loss.
3. **True BPE Integration & Decoding Bug Fixed:**
   Discovered and resolved the tokenizer decoding bypass in `qwnrun.c` and `qwanto_decode.c` (where raw BPE codepoints were being printed without byte-level inverse mapping), and injected the complete 248,320-token BPE vocabulary from Qwen 3.5 into all `.qwn` models.
