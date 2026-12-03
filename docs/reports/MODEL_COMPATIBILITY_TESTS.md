# Model Compatibility Tests

**Status date:** 2026-11-20
All results below were produced by executed processes on the host described in
`ARCHITECTURE_SUPPORT_MATRIX.md`. No result is simulated, extrapolated, or
copied from an earlier model claim without re-running the artifact.

## 1. Test inventory

| Test | Command | Artifact |
|---|---|---|
| Full Python suite | `python -m pytest c/tests/ -q` | terminal output (321 passed, 17 skipped) |
| Native C suites | `python c/tools/build_and_run_c_tests.py` | 21/21 suites passed |
| Tokenizer parity | `python experiments/qwn_tokenizer_parity.py experiments/results/tokenizer_parity.json` | `experiments/results/tokenizer_parity.json` |
| NFC unit test | C suite `test_nfc.exe` | 10/10 cases |
| Dense/MoE logits + greedy | `python experiments/qwn_generic_logits.py <artifact> <reference> <out> --tokenizer <hf_dir> --threads 16` | per-model `*_qwn_logits.json` |
| Qwen3.5 reference metrics | `python experiments/qwen35_qwn_logits.py <cpu\|cuda>` + `python experiments/qwen35_qwn_greedy.py <cpu\|cuda>` | 4 cases, 96/96 greedy ids on CPU and CUDA |
| CUDA telemetry | `/v1/qwanto/telemetry` after a real request | `granite_cuda_telemetry.json`; F32-router counter probe: `granite_cuda_f32_router_telemetry.json` |
| Mistral/MQA conformance fixtures | `python experiments/qwn_generic_logits.py ... --backend cpu` with F32 artifacts | `tiny_mistral_qwn_logits_f32.json`; `tiny_mqa_qwn_logits_f32.json` |
| MoE router capture | `python experiments/qwn_moe_closure.py models/granite-3.0-1b-a400m <artifact> <dump> <out>` | `moe_closure.json` |
| CUDA MoE | same logits command with `--backend cuda` | `granite_qwn_logits_cuda.json` |
| Multi-slot matrix | `python experiments/qwn_multislot_matrix.py --slots 1,2,4,8` | `multislot_matrix.json` |

## 2. Certified checkpoints and results

| Model | Architecture | Artifact SHA-256 (prefix) | Top-1 | Top-5 | Min cosine | Greedy exact |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | dense Qwen2, GQA, QKV bias | `388cdb2480a6` | 5/5 | 5/5 | 0.99823116 | 4/5 |
| SmolLM2-135M-Instruct | dense Llama, GQA | `e8ceaffe80cc` | 5/5 | 5/5 | 0.99970120 | 3/5 |
| Qwen3.5-4B | hybrid 24 GDN + 8 attention, CPU | `797630d83187` | 4/4 | 4/4 | 0.99949268 | 4/4 (96/96 ids) |
| Qwen3.5-4B | hybrid 24 GDN + 8 attention, CUDA | `797630d83187` | 4/4 | 4/4 | 0.99949268 | 4/4 (96/96 ids; byte-identical to CPU) |
| Granite-3.0-1B-A400M | MoE, 32 experts, top-8, CPU | `50e0e47fc30a` | 5/5 | 4/5 | 0.99695713 | 5/5 |
| Granite-3.0-1B-A400M | MoE, 32 experts, top-8, CUDA | `50e0e47fc30a` | 5/5 | 4/5 | 0.99696386 | 5/5 |

### Conformance fixtures (not CERTIFIED)

These are explicitly tiny random/derived fixtures. They verify tensor mapping
and shape handling, not production model quality or complete greedy identity.

| Fixture | Status | Top-1 | Top-5 | Min cosine | Greedy exact |
|---|---|---:|---:|---:|---:|
| `tiny-random-MistralForCausalLM`, F32 | **VERIFIED COMPONENT** | 5/5 | 5/5 | 0.99998731 | 4/5 |
| Derived Mistral `kv_heads=1`, F32 MQA | **VERIFIED COMPONENT** | 5/5 | 5/5 | 0.99999237 | 2/5 |

Q8_0 is not certified for either fixture: on the Mistral fixture it changed
three near-tie top-1 results. Evidence:
`experiments/results/tiny_mistral_qwn_logits_f32.json` and
`experiments/results/tiny_mqa_qwn_logits_f32.json`; the reference files are
`tiny_mistral_hf_reference_f32.json` and `tiny_mqa_hf_reference_f32.json`.

Full SHAs:

```
qwen25_0_5b_q8_0.qwn  388cdb2480a68d21e7bd5e02009c9f30d60461f1e2342cb8a2635efff63b179c
smollm2_135m_q8_0.qwn e8ceaffe80ccbba309f8068f1d7e4d3f38f4090bbebfe0edf88b80fad75b65f6
q35_4b_hf_q8_0.qwn    797630d8318708b194a675d04706f027e71c8820225f43c5efeebb290e37b45a
granite_1b_a400m.qwn  50e0e47fc30a141b64c8a458a9ef38548cce8828bffa3719c1f562f6ec6f3c1a
```

Qwen3.5 CUDA rerun fingerprints (`qwen35_cuda_rerun_provenance.json`):

```
artifact=q35_4b_hf_q8_0.qwn 797630d8...
qwnrun.exe 461a4afe...  qwn_cuda.dll 04b998e4...
logits=qwen35_qwn_logits_cuda.json 02d322bd... (unchanged)
greedy=qwen35_qwn_greedy_forward_cuda.json 93a922ca... (byte-identical to CPU)
cuda_probe: backend=cuda kernel=q8-0-34-warp-f32 gpu_matmul_count=498 cpu_fallback_count=0
```

Qwen2.5 CUDA telemetry (real run):

```
backend_requested=cuda backend_actual=cuda
gpu_matmul_count=342 gpu_kernel_launch_count=342
cpu_fallback_count=0 unsupported_projection_count=0
gpu_kernel_ms=47.005 gpu_transfer_ms=1.957
```

Granite CUDA MoE telemetry (real gateway request):

```
backend_actual=cuda
kernel=q8-0-34-warp-f32
gpu_matmul_count=8403 gpu_kernel_launch_count=8403
gpu_projection_count=8403 gpu_upload_count=2221
gpu_upload_bytes=1306660032 gpu_resident_bytes=1306660032
cpu_fallback_count=0 unsupported_projection_count=0
cuda_dll_sha256=04b998e42b882464c1c389d4c7bc96a5e08cff254ad282b2f2bf86406113bcde
```

The 8,403 snapshot predates the dedicated router counter. A fresh real
`/v1/completions` request (4 generated tokens) on the same artifact reported:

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

`cuda_f32_router_gemv_count` is incremented only after a successful
`qwn_cuda_abi_f32_gemv` call from the router path. The all-F32 and router
counters agree on Granite, so the total `gpu_matmul_count` is not hiding a
non-router F32 projection or a CPU fallback. Evidence:
`experiments/results/granite_cuda_f32_router_telemetry.json`.

The Qwen2.5 dense CUDA logits reproduce the CPU top-1/top-5 and cosine values.
Granite CUDA reproduces the CPU top-1/top-5/greedy counts. In both cases no CPU
fallback or unsupported projection was counted.

## 3. Tokenizer parity

Eleven probes per checkpoint (44 total) were encoded by native
`qwnrun TOKENIZE` and by the Hugging Face tokenizer for the same model:
`english`, `arabic`, `arabic_diacritics`, `combining_marks`, `code`, `chatml`,
`hamza`, `multilingual`, `nfc_decomposed`, `whitespace`, and `emoji`.

| Model | Cases | Exact |
|---|---:|---:|
| Qwen3.5-4B | 11 | **11/11** |
| Qwen2.5-0.5B | 11 | **11/11** |
| SmolLM2-135M | 11 | **11/11** |
| Granite-1B-A400M | 11 | **11/11** |

### NFC implementation

`c/tools/gen_nfc.py` generates Unicode 16 canonical decomposition tables (2,081
entries), canonical composition tables (961 entries), and 393
canonical-combining-class ranges. `c/tok.h` performs canonical ordering,
Hangul composition, and recursive composition. It is not a two-case exception.

Evidence:

- C NFC cases: `NFC: 10/10 cases passed`.
- Hash of all single-code-point NFC outputs versus Python:
  `85125dfb58147ced`.
- The former `combining_marks`/`nfc_decomposed` Qwen gap is gone; no model has a
  residual mismatch.

### Regex profiles

The converter embeds an explicit `pre_tokenizer` profile (`qwen35` / `qwen2` /
`gpt2`, plus `individual_digits`), and `c/tok.h` applies the corresponding split
rules. Arabic diacritics, Hamza forms, GPT-2 whitespace, digit grouping,
multilingual text, and ChatML all match.

## 4. MoE-specific tests

Executed against Granite-3.0-1B-A400M:

- **Prefill:** 32 tokens, 24 MoE layers, 32 experts, top-8.
- **Telemetry:** 24 MoE calls, 768 token routes, 686 expert groups.
- **Prefill logits:** top-1 and top-5 match HF; cosine 0.99990245.
- **Decode logits:** 5/5 top-1, 4/5 top-5; min cosine 0.996957.
- **Greedy:** 5/5 sequences exact.
- **F32 router isolation:** 0/768 top-k mismatches on the same native input;
  min cosine 1.0; max abs 2.384e-06.
- **BF16 router on the same input:** 32/768 top-k differences, maximum boundary
  margin 0.001953. These are near-ties, not a router defect.
- **Expert outputs:** min cosine 0.99765 on identical input.
- **Dispatch + combine:** min cosine 0.99755 on identical input.
- **Whole-run BF16:** 7 wider-margin route rows remain because hidden state
  drifts over earlier layers; they are listed, not explained away.
- **CUDA:** PASS, with the telemetry above. The new exact F32 GEMV kernel keeps
  the router in F32; it does not cast to Q8_0 or BF16.

The ABI additions are `QWN_CUDA_TENSOR_F32_4`, `QWN_CUDA_CAP_F32_GEMV`, and
`qwn_cuda_abi_f32_gemv`. The resident-tensor capacity was raised from 512 to
4,096 because Granite's first forward touched more than 512 distinct matrices;
the old limit failed before the router path completed.

## 5. Multi-slot and cancellation

`EnginePool` runs one `qwnrun` process per slot, each with `kv_slots=1`.
Requests never share decoder, paged KV, or GDN/conv state. A disconnected
stream aborts and replaces only its worker. The real isolation test
`c/tests/test_real_multislot_isolation.py` uses different Qwen2.5 prompts and
requires byte-identical output when each slot is reused after the other slot,
then reads native Qwen3.5 `STATE kv=... gdn=...` hashes and requires distinct,
non-empty, reproducible per-process state across reuse.

Qwen2.5-0.5B Q8_0, CPU, 48 tokens/client:

| Slots | Load s | Mean TTFT s | Wall s | Tokens/s | Cross-slot markers | Replace s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.62 | 0.310 | 1.90 | 25.26 | 0 | 0.417 |
| 2 | 3.04 | 0.401 | 2.46 | 39.05 | 0 | 0.418 |
| 4 | 5.86 | 1.251 | 5.34 | 35.94 | 0 | 0.416 |
| 8 | 11.60 | 1.900 | 7.77 | 49.41 | 0 | 0.417 |

All four runs had the expected worker count before and after cancellation and a
successful request after the replacement. CUDA multi-slot is refused by design
because per-slot weight duplication can exhaust VRAM.

## 6. Regression suites

- `python -m pytest c/tests/ -q`: **321 passed, 17 skipped, 17 subtests
  passed** in 171.92 s.
- `python c/tools/build_and_run_c_tests.py`: **21/21 native suites passed**,
  including 433/433 speculative-engine assertions.
- The certified manifest pins the four artifact SHAs, logits thresholds, and
  44/44 tokenizer parity. A changed artifact or degraded metric fails the suite.
- `c/tests/test_moe_closure.py` pins the F32 exact result, the BF16 near-tie
  margin, the seven documented wider-margin rows, and the identical-input
  expert/dispatch thresholds.

## 7. Not tested

- Mistral checkpoint execution (no suitable local checkpoint).
- Standalone MQA (no checkpoint).
- Mamba/SSM, RWKV (no kernels, no converted checkpoints).
- Multimodal vision tower and image preprocessing.
- Embedding/reranker pooling heads.
- CUDA multi-slot (deliberately refused).
- Multi-hour memory-leak soak.
- Q4_0 weight logits against an independent reference.
