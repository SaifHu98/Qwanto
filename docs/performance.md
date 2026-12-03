# QWN Performance & Quantization Methodology

Qwanto performance numbers are strictly host-, binary-, and model-hash specific. Every published throughput claim traces directly to a real `qwnrun` process or streaming gateway benchmark, recorded with warm-up runs, >=10 measured iterations (Median and P95), hardware/OS metadata, binary SHA-256, and model SHA-256.

- Latest 10x reproducible single-host dataset (current verified binary): `benchmarks/evidence/windows/2026-11-30/benchmark_10x_verified.json`
- Latest 10x OpenAI streaming gateway dataset: `benchmarks/evidence/windows/2026-11-30/gateway_ttft_10x.json`
- Reproducible human summary report: [`performance-report.md`](performance-report.md)
- Reproducible harness & evidence rules: [`benchmark-methodology.md`](benchmark-methodology.md)

## Generate Your Own Host Report

Run `c/qwnrun` directly on your own hardware using `benchmarks/benchmark_reproducible.py` or `benchmarks/gateway_ttft.py`:

```sh
python benchmarks/gateway_ttft.py --base-url http://127.0.0.1:8000 --model qwanto --prompt-tokens 512 --samples 10 --warmup 2
```

## Quantization Trade-Off Summary

| Quantization Format | Weight Footprint (Bits / Elem) | Native Inference Path | Operational Notes |
| --- | ---: | --- | --- |
| `F32` | 32.0 | CPU + CUDA (`f32_gemv_f32`) | Highest precision; used for norms, biases, and MoE routers |
| `F16` / `BF16` | 16.0 | CPU + CUDA (`k_embed_lookup`) | Standard half-precision embeddings and reference conversion inputs |
| `Q8_0` | 8.50 (`34 B / 32`) | CPU AVX2/VNNI + CUDA Resident | Primary verified production format across Dense, Hybrid GDN, and Granite MoE |
| `Q4_0` | 4.50 (`18 B / 32`) | CPU AVX2 + CUDA `__dp4a` | Compact 4-bit block quantization |
| `HyperVSQ-2` | 2.3125 payload / 2.34 container | CPU AVX-VNNI + CUDA `__dp4a` | Extreme sub-2.4-bpw compression (kernels pass 140+ differential tests; checked-in 4B file on host is quarantined `BLOCKED`) |
| `Q2_K` / `Q3_K` / `Q8_K` / `IQ2–IQ4` | Varies | CPU row decoders | Source-preserving containers via `--quant none` |

## External Baseline Boundary

Historical `llama-server` GGUF comparisons (`EXPERIMENTAL_EXTERNAL`) remain separated from native `.qwn` rows so differences in architecture, tokenizer overhead, or prompt templates are never conflated with native `.qwn` speedups.
