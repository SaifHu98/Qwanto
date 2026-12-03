# Qwanto Inference Correctness Report — Qwen3.5-4B

**Date:** 2026-11-20
**CUDA rerun:** 2026-11-22
**Scope:** Qwen3.5-4B text inference in the native Qwanto engine, compared against an independent Hugging Face reference. No commit/tag/push/release was performed.

## 1. Verdict

| Claim | Verdict |
|---|---|
| The corrupted-space / unreadable-token generation bug on Qwen3.5-4B is fixed in the canonical container and gateway | **PASS** |
| Native logits agree with an independent HF reference on the tested cases | **PASS** (4/4 cases, top-1 exact; CPU and CUDA) |
| Native greedy generation agrees token-for-token with HF | **PASS** (4/4 sequences, 96/96 token IDs) |
| Arabic and English raw/ChatML generation is coherent and stops correctly | **PASS** |
| Thinking mode produces reasoning followed by a final answer | **PASS** on the tested 62-token case |
| Universal model/architecture correctness | **NOT CLAIMED** — only Qwen3.5-4B text was certified |

A successful build was not treated as correctness evidence. The comparisons below use actual checkpoint execution and an independent implementation.

**CUDA rerun after the ABI/tensor-capacity changes (2026-11-22):** the logits
file reproduced byte-for-byte (`SHA-256 02d322bd…`), and greedy reproduced
4/4 sequences and 96/96 IDs. The CUDA greedy file is byte-identical to the
CPU evidence (`SHA-256 93a922ca…`). Current binaries: `qwnrun.exe`
`461a4afe…`, `qwn_cuda.dll` `04b998e4…`; artifact `797630d8…`. Fingerprints:
`experiments/results/qwen35_cuda_rerun_provenance.json`.

## 2. Canonical artifact and provenance

| Artifact | SHA-256 | Bytes | Role |
|---|---|---|---|
| `experiments/results/q35_4b_hf_q8_0.qwn` | `797630d8318708b194a675d04706f027e71c8820225f43c5efeebb290e37b45a` | 4,483,181,840 | **Canonical**, converted from `models/Qwen3.5-4B` with the full NFC tokenizer |
| `experiments/results/q35_4b_hf_q8_0_broken_tokenizer.qwn` | `56232f1f4defa935b731f67e13430de4371361303b46029f1bc601da70f43bc0` | 4,483,185,936 | Archived failure evidence; not used for serving |

Provenance JSON: `experiments/results/qwen35_artifact_provenance.json`.

## 3. Root cause of the corrupt generation

The weights and forward pass were not the primary fault. The standard container had been built with a tokenizer inherited from a GGUF conversion:

- Vocabulary: 248,320 entries (the HF Qwen3.5 vocabulary is 248,044 base entries plus 26 added tokens).
- `pre_tokenizer`: **null**; `added_tokens`: **empty**.
- EOS was wrong for the HF checkpoint.
- The gateway also rendered a GLM chat template instead of Qwen3.5's ChatML template.

Consequences observed with the archived artifact/old path:

| Case | HF prompt tokens | Broken native prompt tokens | Broken output |
|---|---:|---:|---|
| `مرحبا، كيف حالك؟` | 8 | 16 | `֪ʶ ʽ ֪ʶ ...` garbage |
| `ما هي عاصمة فرنسا؟` | 6 | 18 | unreadable repeated tokens |
| Arabic ChatML | 14 | 41 | repeated `<|im_end|>` / `<|im_start|>` fragments |

The HF tokenizer regex also requires combining marks `\p{M}`. The native tokenizer was matching only `\p{L}`, so Arabic diacritics were split incorrectly.

## 4. Fixes applied

1. **`c/tools/qwn_hf_qwen35.py`**
   - Serializes the HF tokenizer into the C-compatible BPE representation.
   - Converts HF merges to token pairs.
   - Preserves all added tokens.
   - Reads EOS from `tokenizer_config.json` (Qwen3.5 EOS = `248046`, `<|im_end|>`).
2. **`c/tools/gen_unicode.py`, `c/tok_unicode.h`, `c/tok.h`**
   - Added `uni_M` and `is_M`.
   - Main token regex changed to `[\p{L}\p{M}]+`.
   - Regenerated the Unicode tables.
3. **`c/openai_server.py`**
   - Added `render_chat_qwen35()`.
   - `detect_chat_format()` selects Qwen3.5 ChatML from `config.is_qwen35`; it no longer silently falls back to the GLM template when Qwen tools are absent.
   - `enable_thinking=false` emits the required empty thinking block; `enable_thinking=true` emits `assistant\n thinking\n`.
   - Response-cache keys now include `max_tokens`, so a short cached answer cannot satisfy a longer completion request (regression test added).
4. **`c/qwnrun.c`**
   - Windows argv is rebuilt from `GetCommandLineW()` as UTF-8 instead of the ANSI code page. A direct Arabic CLI prompt now tokenizes as 6 tokens and generates coherent text.
5. **Tests**
   - `c/tests/test_openai_server.py`: Qwen ChatML, thinking, and tool-template tests.
   - `c/tests/test_tok.c`: Windows-compatible `fgets` input path.
   - `c/tests/test_response_cache.py`: completion-budget isolation.

## 5. Independent reference

The reference is a separate Python/PyTorch execution of the original checkpoint, not another path inside Qwanto:

- Model: `models/Qwen3.5-4B` (BF16 source).
- Python: 3.14.
- `torch 2.14.0+cpu`.
- `transformers 5.23.0`.
- Script: `experiments/qwen35_hf_reference.py`.
- Output: `experiments/results/qwen35_hf_reference.json` (full 248,320-wide logits for four cases).

Native logits were obtained with the Qwen token IDs supplied by HF through the native `FORWARD` protocol (`experiments/qwen35_qwn_logits.py`), eliminating tokenizer differences from the logits comparison. The tokenizer was tested separately.

## 6. Logits comparison

Vocabulary: 248,320. Metrics are computed over the full vocabulary.

### CPU, Q8_0 weights, FP16 KV

| Case | Prompt tokens | Cosine | Top-1 | Top-5 overlap | MAE | RMSE | Max abs |
|---|---:|---:|---|---:|---:|---:|---:|
| `english_raw` | 5 | 0.999922 | match | 5/5 | 0.022568 | 0.028346 | 0.138178 |
| `arabic_question` | 6 | 0.999493 | match | 5/5 | 0.051501 | 0.065689 | 0.582505 |
| `arabic_chatml` | 14 | 0.999839 | match | 5/5 | 0.025994 | 0.032763 | 0.166741 |
| `english_chatml` | 15 | 0.999813 | match | 5/5 | 0.024457 | 0.031306 | 0.244141 |

Source: `experiments/results/qwen35_logits_metrics.json`.

### CUDA, Q8_0 weights, FP16 KV

| Case | Cosine | Top-1 | Top-5 overlap | MAE | RMSE | Max abs |
|---|---:|---|---:|---:|---:|---:|
| `english_raw` | 0.999922 | match | 5/5 | 0.022564 | 0.028341 | 0.138245 |
| `arabic_question` | 0.999493 | match | 5/5 | 0.051501 | 0.065689 | 0.582536 |
| `arabic_chatml` | 0.999839 | match | 5/5 | 0.025995 | 0.032764 | 0.166670 |
| `english_chatml` | 0.999813 | match | 5/5 | 0.024454 | 0.031302 | 0.244173 |

Source: `experiments/results/qwen35_logits_metrics_cuda.json`.
The CUDA run reported `gpu_matmul_count > 0` and `cpu_fallback_count=0`; it is not a CPU fallback wearing a CUDA label.

The 2026-11-22 rerun on the rebuilt `qwnrun.exe` and current
`qwn_cuda.dll` produced the same logits file (`SHA-256 02d322bd…`), so every
metric above is unchanged. A separate current-binary probe reported
`backend=cuda`, `kernel=q8-0-34-warp-f32`, `gpu_matmul_count=498`, and
`cpu_fallback_count=0` (`qwen35_cuda_telemetry_rerun.json`).

## 7. Greedy generation comparison

`experiments/qwen35_qwn_greedy.py` ran native prefill/decode with the canonical artifact and compared every generated ID with HF greedy decoding.

| Case | Prompt tokens | Generated tokens | First ID | Exact sequence |
|---|---:|---:|---|---|
| `english_raw` | 5 | 24 | match | **24/24** |
| `arabic_question` | 6 | 24 | match | **24/24** |
| `arabic_chatml` | 14 | 24 | match | **24/24** |
| `english_chatml` | 15 | 24 | match | **24/24** |

Total: **4/4 sequences and 96/96 generated token IDs exact.**
Evidence: `experiments/results/qwen35_qwn_greedy_forward.json`.

The CUDA rerun (`python experiments/qwen35_qwn_greedy.py cuda`) produced the
same 4/4 sequences and 96/96 IDs. Its file
`experiments/results/qwen35_qwn_greedy_forward_cuda.json` is byte-identical
to the CPU file (`SHA-256 93a922ca…` for both).

Example native Arabic output (HF decode of the same IDs):
`عاصمة فرنسا هي باريس (Paris)، وهي أكبر مدينة في فرنسا...`
Example native English output:
` Paris.\nA. True\nB. False\nAnswer:\nA\n...`

The raw continuation is not a polished assistant answer; it is the mathematically matching continuation of the raw prompt. That distinction matters when judging “quality.”

## 8. Tokenizer parity

The native tokenizer was tested against HF on eleven cases, including plain English, Arabic, Arabic diacritics, combining marks, NFC-decomposed accents, Hamza forms, multilingual text, code, ChatML, whitespace, and emoji:

- Encode: **11/11**.
- Decode round-trip: **11/11**.
- The full NFC normalizer (Unicode 16 decomposition/composition/CCC tables) closes the former decomposed-accent gap.

Examples from `experiments/results/tokenizer_cases.tsv`:

| Text | Native token IDs |
|---|---|
| `The capital of France is` | `760,6511,314,9338,369` |
| `ما هي عاصمة فرنسا؟` | `148360,159138,42526,161467,191450,152033` |
| Arabic ChatML prompt | `248045,846,198,...,248046,198,248045,74455,198` |
| `123456` | `16,17,18,19,20,21` |
| `مَرْحَبًا` | `9873,164865,28850,150765,150021` |

## 9. Gateway behavior

Canonical gateway evidence (`experiments/results/qwen35_gateway_final.json`, `qwen35_gateway_thinking.json`, `qwen35_gateway_correctness.json`):

| Case | Prompt tokens | Completion tokens | Output | Finish |
|---|---:|---:|---|---|
| Raw Arabic completion | 6 | 24 | `\nعاصمة فرنسا هي باريس (Paris)، وهي أكبر مدينة...` | `length` (budget) |
| Arabic ChatML, no thinking | 18 | 11 | `عاصمة فرنسا هي **باريس** (Paris).` | `stop` |
| English ChatML, no thinking | 19 | 8 | `The capital of France is **Paris**.` | `stop` |
| Arabic ChatML, thinking | 21 | 62 | reasoning, then `عاصمة فرنسا هي **باريس**.` | `stop` |

The no-thinking ChatML prompt uses the Qwen empty thinking block. With thinking enabled, the model emits a reasoning block and then the answer. No repeated spaces, replacement characters, or unreadable token fragments were observed in these runs.

Direct CLI Arabic after the UTF-8 argv fix:

```
Prompt tokens: 6, generating up to 8 tokens...
عاصمة فرنسا هي باريس (Paris
```

This confirms the fix is not gateway-only.

## 10. Regression checks

| Check | Result |
|---|---|
| `python -m pytest c/tests/ -q` | **321 passed, 17 skipped, 17 subtests passed** |
| C suite via `python c/tools/build_and_run_c_tests.py` | **All 21 C tests passed** |
| Qwen template tests | 7 passed |
| Canonical artifact logits, CPU + CUDA | 4/4 top-1, 4/4 top-5 each |
| Greedy sequence comparison | 96/96 IDs exact |

Logs: `logs/pytest_final.log`, `logs/ctest_final.log`, `logs/qwen35_qwn_greedy_final.log`; CUDA rerun logs: `experiments/results/qwen35_logits_cuda_rerun.log`, `experiments/results/qwen35_greedy_cuda_rerun.log`.

## 11. Limitations (not hidden)

- Only **four** logit cases were certified for Qwen3.5. They cover Arabic/English, raw/ChatML, but not long context or 2,048/4,096-token prompts.
- Qwen3.5 CUDA was rerun for both logits and greedy on 2026-11-22; both are exact on the four cases above. Long-context and additional prompts remain unmeasured.
- Text-only path only. The vision tower/multimodal path was not executed.
- The raw Arabic 24-token completion ends at the budget and contains a long encyclopedic continuation; this is a budget/quality observation, not a tokenizer failure.
- The older gateway evidence was produced before the response-cache key fix. The cache behavior is covered by a unit regression test; a new full gateway rerun after that one-line change was not performed.
