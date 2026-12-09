<div align="center">

<img src="docs/assets/qwanto-social-preview.png" alt="Qwanto — Verifiable Tiered-Memory Local LLM Runtime" width="100%">

# Qwanto

### Tiered `VRAM → Host RAM → NVMe mmap` Inference Runtime · OpenAI & Anthropic Local Gateway · Fail-Closed `.qwn` Security

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-2563eb?style=for-the-badge)](LICENSE)
[![Release: Public Source Preview](https://img.shields.io/badge/Release-Public%20Source%20Preview-0ea5e9?style=for-the-badge)](RELEASE_READINESS.md)
[![Security: Fail-Closed SHA-256](https://img.shields.io/badge/Integrity-Fail--Closed%20SHA--256-10b981?style=for-the-badge)](docs/security-model.md)
[![APIs: OpenAI + Anthropic](https://img.shields.io/badge/Gateway-OpenAI%20%2Fv1%20%2B%20Anthropic%20%2Fv1%2Fmessages-8b5cf6?style=for-the-badge)](docs/api.md)
[![Engines: C11 CUDA-Graph AVX-512 + GGUF](https://img.shields.io/badge/Runtime-C11%20%7C%20CUDA%20Graph%20%7C%20AVX--512%20%7C%20GGUF-f59e0b?style=for-the-badge)](docs/architecture.md)

[Quick Start](#quick-start) ·
[Universal Formats](#universal-model-formats) ·
[Qwen4-35B Tiered Offload](#55b-qwen4exp-tiered-offload) ·
[Core Innovations](#whats-inside-the-engine) ·
[Benchmarks & Parity](#verified-benchmarks--parity) ·
[Live Web Studio](#live-web-studio) ·
[Architecture](#architecture) ·
[Security](#security--integrity) ·
[Roadmap](ROADMAP.md)

</div>

---

> [!IMPORTANT]
> **Honest Publication Scope (`Public Source Preview`):** Qwanto ships today as an **Apache-2.0 source-first engineering runtime**. Signed end-user MSI/NSIS/DMG desktop installers, Apple Metal execution on physical Mac hardware (`macos-latest` CI verifies the C/OpenMP CPU suite only), and `experiments/results/4B_hyper_vsq2.qwn` (rejected fail-closed due to manifest SHA-256 mismatch) remain blocked for GA binary distribution. See [RELEASE_READINESS.md](RELEASE_READINESS.md) and [FINAL_LIVE_VERIFICATION_GATE_REPORT.md](FINAL_LIVE_VERIFICATION_GATE_REPORT.md).

---

## Why Qwanto?

Modern local models break single-device assumptions in two directions: **dense/hybrid checkpoints demand deterministic speed and cryptographic trust**, while **55B-class sparse MoE + Per-Layer-Embedding (PLE) models exceed consumer 12 GB GPUs and 32 GB system RAM**.

Qwanto solves both through one unified local stack:

| Engineering Pillar | What Actually Ships in Source | Verified Evidence |
| :--- | :--- | :--- |
| **CUDA-Graph + GPU-Resident MoE** | Persistent `d_pos`-parameterized **CUDA Graph decode capture**, **4-lanes/block high-ILP `Q8_0`**, **fused Gate+Up+SwiGLU**, tiled **`Q4_0`/`Q8_0` prefill**, and slab-packed **GPU-Resident MoE** (`0` CPU fallbacks) | **`469.74 tok/s`** (`135M`), **`385.66 tok/s`** (`0.5B`), **`375.50 tok/s`** decode / **`1988.41 tok/s`** prefill (`Granite MoE` = **`22.8x`/`93.0x`** vs prior CUDA), **`84.11 tok/s`** (`Qwen3.5-4B Q8_0`) |
| **Tiered Memory & Lazy PLE** | Streams `.qwn` tensors across **VRAM → RAM → NVMe `mmap`** with async layer prefetching, plus automatic `qwen4exp` GGUF + multi-shard GGUF tiering (`orchestrator.py`) | **`46.41 tok/s`** bench / **`47.19 tok/s`** warm server SSE / **`46.90 tok/s`** gateway SSE on `33.5 GiB` `Qwen4-35B-A3B` on a single 12 GB RTX 5070 Ti |
| **Zero-Heap AVX-512 & VNNI SIMD** | CPUID-dispatched `Scalar`, `AVX2`, `AVX-VNNI`, `AVX-512F+VNNI` (`2x8` & `4x4` ZMM GEMM) + zero-heap Flash GQA (`QwnKVBlockPool`) | **`20/20`** Flash GQA configs faster (`1.00x–24.73x`, error `<= 5.36e-07`, `0` hot-path `malloc`/`free`) |
| **Cross-Turn KV & DeltaNet Resume** | Token-history prefix diffing + `QwnPrefixAnchor` branching state snapshots for both GQA and **Hybrid Qwen3.5 Gated-DeltaNet** | **`5.9x–17x`** faster prefill across `smollm2`, `qwen25`, `granite_1b`, `q35_4b_hf`, **100% parity** (`thinking=none` / `medium` / `--speculative`), `0` leaks |
| **`ADAPT` Self-Speculative Decoding** | Draft-free 4-way circular ring `SuffixDrafter` (`6/3/2-gram` + longest-match) + Beta-prior adaptive draft selector + transactional SSM/KV rollback | **`1.58x–6.86x`** lossless speedup (`granite_1b` `225.65 tok/s`, `q35_4b_hf` code refactor `34.88 tok/s`) with exact greedy parity |
| **Universal Formats & Dual Gateway** | OpenAI `/v1/*` + **Anthropic `/v1/messages`**, non-blocking `/health` (`loading` → `running`), **split `.gguf` shards**, & HF `safetensors` `--auto-pack` | Mandatory SHA-256 verification before mapping `.qwn`, `_is_safe_path()` containment, HTTP defense headers, `0 MiB` VRAM leak on hot-switch |

---

## Universal Model Formats

Qwanto executes verified native `.qwn` containers at full CUDA-Graph / AVX-512 speed while seamlessly orchestrating single or split GGUF checkpoints and HuggingFace source directories:

| Input Format | Execution Path | Integrity & Tiering Behavior |
| :--- | :--- | :--- |
| **`.qwn` Container** | Native `qwnrun` (CUDA Graph / AVX-512 / AVX2) | Mandatory fail-closed SHA-256 check + VRAM/RAM/NVMe `mmap` tiering |
| **`.gguf` File or Split-Shard Directory (`*-00001-of-*.gguf`)** | Auto-planned `orchestrator.py` → `llama-server` | Scans shards, aggregates total bytes, sets `-ngl 999 --n-cpu-moe` + `--lazy-mode on` |
| **HuggingFace `safetensors` Dir / `.pt` / `.pth` / `.bin`** | `coli pack` or `--auto-pack` (`--auto-quant q8_0\|q4_0\|...`) | Converts → writes `.manifest.json` → pins SHA-256 → launches native `qwnrun` |

```bash
# Auto-pack a local HuggingFace directory (config.json + *.safetensors) to verified .qwn & run:
python c/coli run --model path/to/hf-model-dir --auto-pack --auto-quant q8_0 "Explain CUDA Graphs in two lines."

# Serve a single GGUF or split-shard GGUF directory directly with automatic VRAM/RAM/NVMe orchestration:
python c/coli serve --model path/to/model-or-shard-dir --ctx 16384 --port 8080
```

---

## 55B `qwen4exp` Tiered Offload

<details open>
<summary><b>Running 33.5 GiB Qwen4-35B-A3B (55.52B total params w/ 14.08 GB PLE table) on 12 GB VRAM + 32 GB RAM</b></summary>

For hybrid sparse architectures such as `qwen4exp` (40 blocks: 30 Gated-DeltaNet + 10 Sparse Attention, 256 experts Top-8 + a `13.11 GiB` `Q5_0` `per_layer_token_embd` table), [`c/orchestrator.py`](c/orchestrator.py) automatically scans GGUF tensor descriptors and computes optimal split placement:

- **VRAM (`~10.2 GiB` active):** All **40/40** dense/GDN/QSA/mHC/router/head layers (`2.41 GB`) + **16/40** routed MoE expert layers + `q8_0` Flash-Attention KV cache (`~0.17 GB` @ 16K ctx)
- **Host RAM / NVMe `mmap`:** Remaining **24/40** MoE expert layers (`--n-cpu-moe 24`) + **`14.08 GB`** PLE token lookup table streamed on demand (`--lazy-mode on`)
- **Result on RTX 5070 Ti Laptop (12 GB) + Ryzen 9 9955HX:** Zero WDDM shared-memory spills, **`179.07 tok/s` `llama-bench` prefill / `46.41 tok/s` decode**, **`44.05–47.19 tok/s` warm `llama-server`**, **`38.53 tok/s` warm gateway JSON / `45.41–46.90 tok/s` warm gateway SSE**, **`53.42 tok/s` aggregate across 4 concurrent slots (`0` KV leaks)**, and **`0 MiB` VRAM residual** after `.qwn <-> .gguf` switching & `/v1/qwanto/unload` (see [PRODUCTION_QUALIFICATION_REPORT.md](PRODUCTION_QUALIFICATION_REPORT.md)).

</details>

---

## Quick Start

### Prerequisites

| Component | Requirement | Needed For |
| :--- | :--- | :--- |
| **C Compiler** | `Clang >= 18` or `GCC >= 12` with OpenMP | Building `qwnrun` and running the native C test suites |
| **Python** | `Python >= 3.10` (`pip install -r requirements-ci.txt`) | CLI (`c/coli`), gateway (`c/openai_server.py`), orchestrator & tests |
| **CUDA / Node (Optional)** | NVIDIA CUDA Toolkit `>= 12.x`; `Node.js >= 20` | Rebuilding `qwn_cuda` DLL or editing the React UI under `web/` |
| **GGUF Tiered Engine (Optional)** | `llama-server` (`llama.cpp b13032+` CUDA/Vulkan) in `c/` or `PATH` | Serving `.gguf` & `qwen4exp` models alongside `.qwn` containers |

### 1. Clone and Build the Native Runtime

```bash
git clone https://github.com/SaifHu98/Qwanto.git
cd Qwanto

# Windows (Clang + LLVM OpenMP -> outputs c/qwnrun.exe)
python c/tools/build_native.py

# Linux / macOS / WSL (GCC or Clang + OpenMP -> outputs c/qwnrun)
make -C c qwnrun
```

### 2. Inspect Hardware, Pack & Pin a `.qwn` Model

Qwanto never guesses memory limits or silently loads unverified `.qwn` weights:

```bash
# 1. Measure true pure-DRAM Q4_0 / Q8_0 bandwidth & optimal thread count
./c/qwnrun --probe --json

# 2. Pack a local GGUF or HuggingFace model directory into .qwn
python c/coli pack <path-to-gguf-or-hf-dir> models/model.qwn --quant q8_0

# 3. Pin the SHA-256 digest in verified-models.json (fail-closed enforcement)
sha256sum models/model.qwn   # Windows PowerShell: Get-FileHash models/model.qwn -Algorithm SHA256
python c/coli register models/model.qwn --expected-sha256 <64-char-hex-sha256>

# 4. Run 10-point environment, memory, CUDA & SHA-256 diagnostics
python c/coli doctor --model models/model.qwn
```

### 3. Serve `.qwn` or `.gguf` via Dual API + Web Studio

```bash
# Option A: Serve a verified .qwn container (OpenAI + Anthropic + Web UI on port 8080)
python c/openai_server.py --model models/model.qwn --host 127.0.0.1 --port 8080

# Option B: Serve a 33B–55B GGUF (auto-planned VRAM/RAM/mmap tiering via orchestrator.py)
python c/openai_server.py --model <path-to-model.gguf> --host 127.0.0.1 --port 8080

# Option C: One-shot CLI inference
python c/coli run --model <path-to-model.gguf> --ngen 256 "Explain NVMe-to-VRAM tiering concisely."

# Verify /health, /v1/models, and live streaming SSE
python examples/smoke_test.py --url http://127.0.0.1:8080
```

<table>
<tr>
<td width="50%">

**OpenAI Python SDK (`/v1/chat/completions`)**

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local-dev")
stream = client.chat.completions.create(
    model="q35_4b_hf_q8_0.qwn",
    messages=[{"role": "user", "content": "Summarize Qwanto's memory tiers."}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

</td>
<td width="50%">

**Anthropic SDK Compatible (`/v1/messages`)**

```python
import json, urllib.request

req = urllib.request.Request(
    "http://127.0.0.1:8080/v1/messages",
    data=json.dumps({
        "model": "q35_4b_hf_q8_0.qwn",
        "max_tokens": 128,
        "messages": [{"role": "user", "content": "List the 3 cache tiers."}],
    }).encode(),
    headers={"Content-Type": "application/json"},
)
print(json.loads(urllib.request.urlopen(req).read())["usage"])
```

</td>
</tr>
</table>

<details>
<summary><b>More build &amp; verification commands: Web UI rebuild, CUDA DLL build, Docker, Nix Flake &amp; sample <code>coli doctor</code></b></summary>

```bash
# Rebuild single-source Web UI bundle & run Vitest suite
cd web && npm install && npm run build && npm test && cd ..

# Recompile Windows CUDA ABI DLL (nvcc >= 12.x required)
c\build_cuda.bat

# Reproducible container or Nix dev shell
docker build -t qwanto:preview .
nix develop
```

Observed `python c/coli doctor` & fail-closed tamper refusal:

```text
qwanto doctor · experiments\results\smollm2_135m_q8_0.qwn
[  ok] model.path         model container is readable
[  ok] model.config       embedded __qwn.config present
[  ok] model.tokenizer    embedded __qwn.tokenizer present
[  ok] model.integrity    SHA-256 integrity verified
[  ok] model.shards       valid QWN container
[  ok] storage.disk       model backing store is available
[  ok] memory.ram         host RAM fits container metadata
[  ok] engine.binary      engine executable is ready
[  ok] accelerator.cuda   CUDA engine and devices are available
[  ok] security.isolation unauthenticated local access (set QWANTO_API_KEY for authorization)
result ok

Tampered model exit code: 1 (refused fail-closed)
  qwnrun open error: model SHA-256 integrity mismatch (tampered or corrupted file)
```

</details>

---

## Architecture

```mermaid
flowchart LR
    C["Clients · Web Studio · Tauri · CLI · SDKs"] --> G["openai_server.py Loopback Gateway<br/>Auth · FIFO Scheduler · /v1/chat/completions · /v1/messages"]
    G -->|".qwn verified SHA-256"| P["EnginePool (1 Worker / KV Slot)"]
    P --> N["qwnrun (C11)<br/>Prefix Resume · ADAPT Speculative · Flash GQA<br/>AVX-512 VNNI · AVX2 · GPU-Resident CUDA"]
    G -->|".gguf auto-planned"| O["orchestrator.py Tiered Planner<br/>VRAM Split · --n-cpu-moe · --lazy-mode on"]
    O --> L["llama-server Backend Proxy<br/>VRAM Core + Top-K MoE + Host mmap PLE"]
```

<div align="center">
  <img src="docs/assets/qwanto-architecture.svg" alt="Qwanto End-to-End Architecture" width="96%">
</div>

<br>

<div align="center">
  <img src="docs/assets/qwanto-tiered-memory.svg" alt="Qwanto VRAM to RAM to NVMe Tiered Memory Hierarchy" width="96%">
</div>

| Subsystem | Key Source Files | Responsibility |
| :--- | :--- | :--- |
| **Native C Decoder & Prefill** | [`c/qwnrun.c`](c/qwnrun.c), [`c/qwanto_decode.c`](c/qwanto_decode.c), [`c/qwanto_kernels.c`](c/qwanto_kernels.c), [`c/qwanto_native.c`](c/qwanto_native.c) | Container loader, zero-overhead descriptor cache, AVX-512/VNNI/AVX2 kernels, DeltaNet & MoE decoding |
| **Flash GQA, Speculative & Thinking** | [`c/qwn_paged_kv.c`](c/qwn_paged_kv.c), [`c/qwn_speculative.c`](c/qwn_speculative.c), [`c/qwanto_thinking.c`](c/qwanto_thinking.c) | Pool-backed online-softmax GQA, `SuffixDrafter` + `ADAPT`, `QwnPrefixAnchor` branching, thinking gate |
| **CUDA ABI Bridge** | [`c/cuda/qwn_cuda_abi.h`](c/cuda/qwn_cuda_abi.h), [`c/cuda/qwn_hypervsq2_cuda_abi.cu`](c/cuda/qwn_hypervsq2_cuda_abi.cu) | Versioned `qwn_cuda` library with FP16 Flash-Decoding KV & in-VRAM DeltaNet recurrence |
| **Gateway, Tier Orchestrator & CLI** | [`c/openai_server.py`](c/openai_server.py), [`c/orchestrator.py`](c/orchestrator.py), [`c/backends.py`](c/backends.py), [`c/coli`](c/coli), [`c/doctor.py`](c/doctor.py) | Multi-slot `EnginePool`, OpenAI + Anthropic SSE, GGUF/`qwen4exp` tiered placement, diagnostics |
| **Web & Desktop Shell** | [`web/README.md`](web/README.md), [`desktop/src-tauri/Cargo.toml`](desktop/src-tauri/Cargo.toml) | Single-source React/Vite studio + Tauri v2 approval-gated Qwanto Code host |

---

## What's Inside the Engine?

<details>
<summary><b>Deep-dive on Qwanto's 2026-12 kernel, memory & serving optimizations</b></summary>

1. **CUDA Graph Decode, High-ILP `Q8_0`, Fused SwiGLU & GPU-Resident MoE ([`c/cuda/qwn_hypervsq2_cuda_abi.cu`](c/cuda/qwn_hypervsq2_cuda_abi.cu)):** Captures the full token decode pipeline once via pinned `d_tokens`/`d_pos` uploads (zero per-token WDDM launch overhead across all layers + LM head + argmax), reads `Q8_0` at 4-lanes/block (`8` weights/lane) with fused `q8_0_gate_up_swiglu_f32`, tiles `Q4_0`/`Q8_0` prefill batches (`8` tokens/warp), and packs all MoE router/expert `gate/up/down` slabs into contiguous VRAM buffers with `k_moe_topk_softmax` exact CPU parity (`22.76x` MoE decode speedup, `93.0x` MoE prefill speedup).
2. **Zero-Heap Online-Softmax Flash GQA ([`c/qwn_paged_kv.c`](c/qwn_paged_kv.c)):** Fuses multi-page GQA attention into one single-pass K/V load with `AVX-512` `_mm512_cvtph_ps` + `AVX2` fallback, dynamically splits blocks (`ch_blocks = 4..32`) for narrow `n_kv_heads` (`<= 4`) or wide head dims (`HD >= 128`), and hoists scratch buffers onto `QwnKVBlockPool` (`0` per-layer `malloc`/`free`).
3. **Cross-Turn Prefix Resume Across GQA & Hybrid DeltaNet ([`c/qwanto_decode.c`](c/qwanto_decode.c)):** Preserves exact KV + Gated-DeltaNet recurrent/conv state across turns via `prefix_complete_len` and split-point `QwnPrefixAnchor` snapshots (`5.9x–17x` prefill speedup on linear & branched conversations, verified isolated across `1..16` concurrent clients).
4. **`ADAPT` Self-Speculative Decoding ([`c/qwn_speculative.c`](c/qwn_speculative.c)):** Proposes candidate continuations from a 4-way circular ring `SuffixDrafter` with Beta-prior adaptive draft lengths, verifies batched logits via `qwn_decoder_verify_batch`, and commits/rolls back `QwnDecoderCheckpoint` + `QwnSsmReplayBuf` transactionally.
5. **Runtime-Dispatched AVX-512 VNNI & Fused Projections ([`c/qwanto_kernels.c`](c/qwanto_kernels.c)):** CPUID-gated `avx512bw`/`avx512vl`/`avx512vnni`, `2x8` + `4x4` ZMM batched GEMM, fused `Q+K+V` / `gate+up` / `ssm` projections (`qwn_matmul_group_f32`), Cody-Waite SIMD `fast_exp`/`silu`, and OpenMP `ACTIVE`/`SPREAD` topology defaults.
6. **Async Layer-Ahead NVMe Prefetch & Pure-DRAM Probe:** Dedicated Win32/`pthread` `QwnPrefetchWorker` (`0` TSan races, `0` ASan/UBSan errors) activated strictly when `nvme_bytes > 0` (`--no-prefetch` supported for clean A/B measurements), paired with `qwnrun --probe --json` sizing buffers above L2+L3 (`288 MiB Q4_0`, `272 MiB Q8_0`).

</details>

---

## Verified Benchmarks & Parity

All numbers below were observed directly on **Windows 11 · AMD Ryzen 9 9955HX (16C/32T, 80 MiB L2+L3, AVX-512F + AVX-VNNI) · 32 GiB DDR5-5600 (`89.6 GB/s` peak) · NVIDIA RTX 5070 Ti Laptop GPU (`12,227 MiB` VRAM)**. Full artifacts and SHA-256 provenance live in [docs/performance-report.md](docs/performance-report.md) and [FINAL_LIVE_VERIFICATION_GATE_REPORT.md](FINAL_LIVE_VERIFICATION_GATE_REPORT.md).

### 1. Tiered GGUF `qwen4exp` Throughput (`2026-12-06` — `55.52B` Params on 12 GB VRAM)

| Surface / Configuration | Model (`Quant`) | Prefill | Decode / E2E | Notes |
| :--- | :--- | ---: | ---: | :--- |
| **`llama-bench` (`b13032`, `ncmoe=24`, `t=16`)** | `Qwen4-35B-A3B` (`Q4_K_M`) | **179.07 tok/s** (`pp256`) | **46.41 tok/s** (`tg64`) | `16/40` MoE + `40/40` core layers VRAM; `24` MoE host |
| **Direct `llama-server` (Warm)** | `Qwen4-35B-A3B` (`Q4_K_M`) | `52.2–71.4 tok/s` | **40.80 tok/s** JSON · **47.19 tok/s** SSE | `--lazy-mode on --n-cpu-moe 24 -fa on -ctk q8_0 -ctv q8_0` |
| **Qwanto Gateway (Warm, `ctx=16K`)** | `Qwen4-35B-A3B` (`Q4_K_M`) | **741.85 tok/s** (`7.8K` prompt) | **38.53 tok/s** JSON · **46.90 tok/s** SSE | `+168 ms` JSON overhead (`~0%` SSE overhead); `4K/8K/16K` Passkey `PASS` |
| **Qwanto Gateway (`--kv-slots 4`, 4 Clients)** | `Qwen4-35B-A3B` (`Q4_K_M`) | — | **53.42 tok/s** agg (`4.79 s`) | `10,486 MiB` VRAM, `0` errors, **`0` cross-slot leaks** |

### 2. Native `.qwn` CUDA Acceleration (`2026-12-09` Before vs After — Warm `--serve` & `verify_dispatch.py`)

<div align="center">
  <img src="docs/assets/qwanto-benchmarks.svg" alt="Qwanto Verified CPU vs CUDA Throughput Chart" width="96%">
</div>

| Model (`.qwn`) | Size (MiB) | Before CUDA (`--serve`) | After CUDA (`--serve` Graph + Fused) | CLI `verify_dispatch.py` (`AVX2` / `CUDA`) | Accuracy (`PPL` CUDA / QA / Passkey) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **SmolLM2-135M** (`Q8_0`) | 138.7 | `206.67` dec / `6144.43` pref | **`469.74` dec (`2.27x`)** / `5843.21` pref | `337.40` / **`647.39 tok/s`** (`exact`) | `0` fallbacks; exact dispatch |
| **Qwen2.5-0.5B** (`Q8_0`) | 507.1 | `197.80` dec / `2725.40` pref | **`385.66` dec (`1.95x`)** / `2610.80` pref | `94.07` / **`429.52 tok/s`** (`exact`) | PPL `83.1893` · QA `3/3` · Passkey `512/1536` `PASS` |
| **Granite-3.0-1B-A400M** (`MoE`) | 1356.7 | `16.50` dec / `21.38` pref | **`375.50` dec (`22.76x`) / `1988.41` pref (`93.0x`)** | `94.62` / **`418.85 tok/s`** (`exact`) | PPL `60.9578` · QA `3/3` · Passkey `FAIL` (base 400M) |
| **Qwen3.5-4B** (`GDN+GQA Q8_0`) | 4275.5 | `69.99` dec / `286.12` pref | **`84.11` dec (`+20.2%`)** / `275.08` pref | `10.13` / **`88.69 tok/s`** (`exact`) | PPL `25.9854` · QA `3/3` · Passkey `512/1536` `PASS` |

> [!NOTE]
> **CPU `ADAPT` Speculative Peaks & Pure-DRAM Probe:** On `Ryzen 9 9955HX`, warm CPU + `ADAPT` self-speculation reaches **`105.3 tok/s`** (`Qwen2.5-0.5B`), **`225.7 tok/s`** (`Granite-1B`), and **`34.88 tok/s`** (`Qwen3.5-4B` code refactor, exact greedy parity). Enlarging `qwnrun --probe` to `288 MiB Q4_0` / `272 MiB Q8_0` reports realistic pure-DRAM rates of **`59.35 GB/s` (`Q4_0`)** and **`61.84 GB/s` (`Q8_0`)** within the `89.6 GB/s` DDR5-5600 physical limit. `experiments/results/4B_hyper_vsq2.qwn` stays fail-closed **`BLOCKED`** (`rc=1`, manifest SHA-256 mismatch).

### 3. Release Gate & Kernel Parity Summary (`2026-12-06`)

| Gate Suite | Observed Result | Source Artifact |
| :--- | :--- | :--- |
| **Gate 1 — Serve Prefix Resume & Isolation** | **PASS:** `4/4` models exact parity (`thinking=none`), `thinking=medium` (`[True, True]` on `0.5B`/`4B`), `--speculative` on `q35_4b_hf` (`[True, True]`), `0` leaks | [`FINAL_LIVE_VERIFICATION_GATE_REPORT.md`](FINAL_LIVE_VERIFICATION_GATE_REPORT.md) |
| **Gate 2 — Flash GQA Microbench** | **PASS:** `30/30` page boundaries (`<= 5.36e-07`), `20/20` geometries **`1.00x–24.73x`** AVX-512 speedup (`0` heap allocs/call) | [`c/qwn_paged_kv.c`](c/qwn_paged_kv.c) |
| **Gate 5 — Multi-Session Stress (`1..16` conc)** | **PASS:** `0` HTTP errors, `0` cross-session leaks, CUDA multi-slot duplication guard active | [`FINAL_LIVE_VERIFICATION_GATE_REPORT.md`](FINAL_LIVE_VERIFICATION_GATE_REPORT.md) |
| **Production Qualification (`.qwn <-> .gguf`)** | **PASS:** Warm Gateway vs Direct (`45.41–46.90 tok/s` SSE), `4K/8K/16K` Passkey `PASS`, `0 MiB` VRAM leak on switch/unload, pinned `b13032` | [`PRODUCTION_QUALIFICATION_REPORT.md`](PRODUCTION_QUALIFICATION_REPORT.md) |
| **Dispatch Parity (`verify_dispatch.py`)** | **PASS:** Character-exact output across `scalar`, `avx2`, `vnni`, and `cuda` (`0` CPU fallbacks) | [`c/tools/verify_dispatch.py`](c/tools/verify_dispatch.py) |

<details>
<summary><b>Historical 2026-08-22 Benchmark Matrix Archive (Pre-Block Reference Disclosure)</b></summary>

Archived entries in [benchmarks/benchmark_matrix.json](benchmarks/benchmark_matrix.json) measured earlier `2026-08-22` prototype runs (`Backend Actually Used`: `cpu-hypervsq2`, `4B_hyper_vsq2.qwn` at `8.154199 tok/s`) prior to the `2026-11-26` integrity closure that marked `experiments/results/4B_hyper_vsq2.qwn` **BLOCKED**. Those records remain strictly for schema regression tests ([`c/tests/test_benchmark_matrix.py`](c/tests/test_benchmark_matrix.py)) and must not be cited as current runtime performance.

</details>

---

## Live Web Studio

Running `c/openai_server.py` (or `python c/coli web --model <path>`) serves the obsidian-teal React + TypeScript + Vite console directly on `http://127.0.0.1:8080/` with **60fps `requestAnimationFrame` token batching**, safe Markdown + syntax-highlighted code blocks, one-click Copy buttons, and live TTFT / `tok/s` telemetry. All screenshots below were captured live via Chrome DevTools Protocol against `q35_4b_hf_q8_0.qwn` (`CUDA`):

<div align="center">
  <img src="docs/assets/qwanto-web-hero.png" alt="Qwanto Web Studio home view with glowing Hummingbird emblem and tri-accent starter cards" width="94%">
</div>

<br>

<div align="center">
  <img src="docs/assets/qwanto-web-demo.png" alt="Qwanto Web Studio live streaming Markdown and Python OpenAI example from Qwen3.5-4B" width="94%">
</div>

<details>
<summary><b>Open Web Console Settings Drawer Screenshot (Model Selector, Temperature &amp; Token Controls)</b></summary>

<div align="center">
  <img src="docs/assets/qwanto-web-settings.png" alt="Qwanto Web Studio settings bar with active model selector and sampling parameters" width="94%">
</div>

</details>

---

## Security & Integrity

- **Mandatory Fail-Closed Verification:** Every `.qwn` load validates container SHA-256 against `docs/model-manifest.json`, `verified-models.json`, or `--expected-sha256` before weight mapping; no silent bypass exists ([docs/security-model.md](docs/security-model.md)).
- **Containment & HTTP Defense:** Filesystem routes pass `_is_safe_path()`. HTTP JSON and SSE streams enforce `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and `Referrer-Policy: strict-origin-when-cross-origin`, alongside opt-in `QWANTO_API_KEY` bearer authentication and `127.0.0.1` loopback binding by default.
- **Safety Guardrails:** `thinking_level=low` stays disabled fail-closed (`HTTP 400`) to prevent truncated-layer incoherence; `none`, `medium`, and `high` remain active. Vulnerability reports: [SECURITY.md](SECURITY.md).

---

## Platform & Release Maturity Matrix

| Surface / Capability | Status | Verified Scope (`2026-12-06`) | Notes |
| :--- | :--- | :--- | :--- |
| **Native Engine (Windows Clang + CUDA)** | **Verified (Source)** | **`23/23`** C test entries locally (`test_i4_acc512` skipped on non-AVX512 Win build) | RTX 5070 Ti CUDA ABI v1 verified; CI runs CPU suite |
| **Native Engine (Linux Ubuntu GCC)** | **Verified (Source)** | `make -C c CC=gcc qwnrun test-c` **100% PASS** in WSL & `ubuntu-latest` CI | Includes `AVX-512` (`test_i4_acc512`), `idot` (`avx512-vnni`), `io_uring` (`test_uring`) |
| **Native Engine (macOS ARM64 CPU)** | **CI-Verified CPU Only** | `make -C c qwnrun test-c` passed on hosted `macos-latest` (`arm64`) CI | Apple Metal (`METAL=1`) & signed `.app`/`.dmg` remain untested |
| **Gateway, Orchestrator & CLI** | **Verified** | `pytest c/tests/ -q` `exit 0` (`338` `.` passed / `17` `s` skipped) | OpenAI `/v1/*` + Anthropic `/v1/messages` + `qwen4exp` GGUF tiering + `c/coli doctor` |
| **Web Studio (`web/`)** | **Verified** | `tsc -b && vite build` (`9.11s`) + Vitest **`13/13` files / `65/65` tests** | Single-source React + Vite UI |
| **Signed Desktop / MSI / NSIS Installers** | **Blocked (GA Pending)** | [`.github/workflows/release.yml`](.github/workflows/release.yml) | Pending code signing certificates, macOS notarization & GA installers |

---

## FAQ

<details>
<summary>Which model formats and architectures work end-to-end?</summary>

- **Native `.qwn` containers:** Dense Qwen2.5, SmolLM2, hybrid Qwen3.5 (`GDN + GQA`), LLaMA-style dense models, and Granite MoE (`Q8_0` CPU & CUDA-Graph/resident MoE verified; `Q4_0` CPU & CUDA verified; see [docs/qwn-supported-quantizations.md](docs/qwn-supported-quantizations.md)). `experiments/results/4B_hyper_vsq2.qwn` stays fail-closed `BLOCKED`.
- **Single & split-shard `.gguf` via `orchestrator.py`:** General `.gguf` files, split shard families (`*-00001-of-NNNNN.gguf` directories or files), and `qwen4exp` Hybrid MoE + PLE models (`Qwen4-35B-A3B`) automatically placed across VRAM (`-ngl 999 --n-cpu-moe`), host RAM, and on-demand `mmap` (`--lazy-mode on`).
- **HuggingFace `safetensors` / PyTorch `.pt` sources:** Convert explicitly via `python c/coli pack` or pass `--auto-pack` on `run`/`chat`/`serve`/`web` (or `"auto_convert": true` on `POST /v1/qwanto/load`) to pack, emit `.manifest.json`, and register a verified SHA-256 container automatically.

</details>

<details>
<summary>Why is <code>turboquant-q4</code> accuracy marked conditional?</summary>

Wait before applying 4-bit KV cache quantization to compact `<1B` models: in [`benchmarks/eval_accuracy.py`](benchmarks/eval_accuracy.py), `turboquant-q4` stays reasonable on `Qwen3.5-4B` (`25.99 -> 28.56` PPL), but degrades `Qwen2.5-0.5B` (`83.20 -> 871.58` PPL). Use `fp16` or `q8_0` KV cache (`-ctk q8_0 -ctv q8_0` for `qwen4exp` GGUFs) when accuracy matters.

</details>

<details>
<summary>Where is the full documentation index?</summary>

Start at [docs/index.md](docs/index.md), [docs/quickstart.md](docs/quickstart.md), [docs/development.md](docs/development.md), [docs/api.md](docs/api.md), and [docs/troubleshooting.md](docs/troubleshooting.md).

</details>

---

## Roadmap, Contributing & Attribution

- **Roadmap:** [ROADMAP.md](ROADMAP.md) — macOS Metal validation, physical `C:\` NVMe `.qwn` residency certification, and signed desktop releases.
- **Contributing:** Pull requests welcome! See [CONTRIBUTING.md](CONTRIBUTING.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), and [docs/development.md](docs/development.md).
- **Support:** Open bugs or hardware compatibility reports via [GitHub Issue Templates](.github/ISSUE_TEMPLATE/bug_report.yml) or [SUPPORT.md](SUPPORT.md).
- **Attribution & License:** Licensed under [Apache License 2.0](LICENSE). Preserves upstream Colibri multi-tier memory attribution and acknowledges MIT-licensed pattern inspirations in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Cite Qwanto via [CITATION.cff](CITATION.cff).
