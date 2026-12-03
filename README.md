<div align="center">

<img src="docs/assets/qwanto-social-preview.png" alt="Qwanto — A Verifiable, Tiered-Memory Local LLM Runtime" width="100%">

# Qwanto

**A Verifiable, Tiered-Memory Local LLM Runtime**

Run quantized models locally with **`VRAM -> Host RAM -> NVMe mmap`** layer-ahead streaming, **mandatory fail-closed SHA-256 verification**, **cross-backend dispatch parity (`Scalar` · `AVX2` · `AVX-VNNI` · `AVX-512` · `CUDA`)**, an **OpenAI-compatible API gateway**, and a **single-source Web UI**.

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-2563eb.svg)](LICENSE)
[![Release: Public Source Preview](https://img.shields.io/badge/Release-Public%20Source%20Preview-0ea5e9.svg)](RELEASE_READINESS.md)
[![Security: Fail-Closed SHA-256](https://img.shields.io/badge/Security-Fail--Closed%20SHA--256-10b981.svg)](docs/security-model.md)
[![API: OpenAI /v1 Compatible](https://img.shields.io/badge/API-OpenAI%20%2Fv1%2Fchat%2Fcompletions-8b5cf6.svg)](docs/api.md)
[![Runtime: C11 · CUDA · AVX2 · VNNI · AVX-512](https://img.shields.io/badge/Engine-C11%20%7C%20CUDA%20%7C%20AVX2%20%7C%20VNNI-f59e0b.svg)](docs/architecture.md)

[Quick Start](#quick-start) ·
[Live Web Studio](#live-web-studio) ·
[Benchmarks & Parity](#verified-benchmarks--backend-parity) ·
[Architecture](#architecture--tiered-memory) ·
[Security & Integrity](#security--integrity) ·
[Support Matrix](#platform--release-maturity-matrix) ·
[Roadmap](ROADMAP.md)

</div>

---

> [!IMPORTANT]
> **Publication Scope (`Public Source Preview`):** Qwanto is released today as an **Apache-2.0 source-first runtime**. Signed end-user desktop installers, Apple Metal execution on Mac hardware (`macos-latest` CI verifies the CPU C/OpenMP test suite only), and `experiments/results/4B_hyper_vsq2.qwn` (blocked fail-closed due to manifest SHA-256 mismatch) are excluded. See [RELEASE_READINESS.md](RELEASE_READINESS.md).

## Why Qwanto?

| Pillar | What Qwanto Ships Today | Verified Guarantee |
| --- | --- | --- |
| **Tiered Memory Engine** | Streams `.qwn` weights across **VRAM -> Host RAM -> NVMe `mmap`** with layer-ahead prefetching | `4 KiB`-aligned tensors, `64 B` padding, tail-block footer ([spec](docs/qwn-format.md)) |
| **Zero-Overhead Hot Path** | Pure C99/C11 decoder + CUDA ABI (`qwn_cuda.dll` / `libqwn_cuda.so`) with load-time descriptor resolution | Scalar, AVX2, AVX-VNNI (`VNNI_BATCH_MB=4`), AVX-512, CUDA (`0` CPU fallbacks) |
| **Fail-Closed Integrity** | Mandatory SHA-256 verification against manifest, `verified-models.json`, or `--expected-sha256` | Refuses tampered or blocked containers (`rc=1`); `thinking_level=low` returns `HTTP 400` |
| **Drop-In OpenAI Gateway** | Thread-pooled gateway (`c/openai_server.py`) with `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health` | SSE streaming, opt-in `QWANTO_API_KEY`, `_is_safe_path()` + security headers |
| **Single-Source UI & CLI** | Obsidian-teal React + TypeScript + Vite console (`web/`) with `60fps` rAF SSE batching, Tauri desktop (`desktop/`), & modern `c/coli` CLI | Vector Hummingbird UI, Markdown + one-click Copy, zero filesystem scope in browser |

---

## Quick Start

### Prerequisites

| Component | Requirement | Needed For |
| --- | --- | --- |
| **C Compiler** | `Clang >= 18` or `GCC >= 12` with OpenMP | Compiling native `qwnrun` runtime & C tests |
| **Python** | `Python >= 3.10` (`pip install -r requirements-ci.txt`) | CLI (`c/coli`), OpenAI gateway (`c/openai_server.py`), packing & tests |
| **Model Packing (Optional)** | `pip install -e ".[convert]"` (`safetensors`, `torch`, `transformers`) | Packing HuggingFace directories into `.qwn` containers |
| **GPU / Web UI (Optional)** | NVIDIA CUDA Toolkit `>= 12.x` (`nvcc`); `Node.js >= 20` | Recompiling `qwn_cuda` DLL or modifying `web/` frontend |

### 1. Clone and Build the Native Runtime

```bash
git clone https://github.com/SaifHu98/Qwanto.git
cd Qwanto

# Windows (Clang + LLVM OpenMP; outputs c/qwnrun.exe)
python c/tools/build_native.py

# Linux / macOS / WSL (GCC or Clang + OpenMP; outputs c/qwnrun)
make -C c qwnrun
```

### 2. Pack, Verify & Pin a `.qwn` Model

Qwanto executes verified `.qwn` containers fail-closed (no unpinned silent loads):

```bash
# 1. Inspect runtime ISA capabilities & binary SHA-256
./c/qwnrun --build-info --json

# 2. Pack a local GGUF file or HuggingFace model directory into .qwn
python c/coli pack <path-to-gguf-or-hf-dir> models/model.qwn --quant q8_0

# 3. Pin the container SHA-256 in verified-models.json (prints digest & registers)
sha256sum models/model.qwn   # Windows PowerShell: Get-FileHash models/model.qwn -Algorithm SHA256
python c/coli register models/model.qwn --expected-sha256 <64-char-hex-sha256>

# 4. Run 10-point environment, memory, CUDA, and SHA-256 diagnostics
python c/coli doctor --model models/model.qwn
```

### 3. Serve the OpenAI API + Web UI

```bash
# Start gateway + Web console at http://127.0.0.1:8080/
python c/openai_server.py --model models/model.qwn --host 127.0.0.1 --port 8080

# Verify /health, /v1/models, and live streaming SSE in one shot
python examples/smoke_test.py --url http://127.0.0.1:8080

# Or run a full end-to-end terminal walkthrough (capabilities, doctor, tamper test, CUDA, OpenAI SSE)
python examples/demo_terminal.py --model models/model.qwn --backend cuda
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local-dev")
stream = client.chat.completions.create(
    model="q35_4b_hf_q8_0.qwn",
    messages=[{"role": "user", "content": "Explain NVMe-to-VRAM tiering concisely."}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

<details>
<summary>More setup options: Web UI rebuild, CUDA DLL rebuild, Docker, Nix Flake &amp; sample <code>coli doctor</code> output</summary>

```bash
# Rebuild Web UI bundle & run UI tests
cd web && npm install && npm run build && npm test && cd ..

# Recompile CUDA ABI DLL on Windows (nvcc required)
c\build_cuda.bat

# Container or Nix reproducible shell
docker build -t qwanto:preview .
nix develop
```

Observed `python c/coli doctor` & fail-closed SHA-256 tamper output:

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

## Live Web Studio

Running `c/openai_server.py` (or `python c/coli web --model <path.qwn>`) serves the built `web/dist` obsidian-teal studio directly on `http://127.0.0.1:8080/` with **60fps `requestAnimationFrame` token batching**, safe Markdown + fenced code blocks, one-click Copy actions, and live TTFT / `tok/s` telemetry. All screenshots below were captured live via Chrome DevTools Protocol against `q35_4b_hf_q8_0.qwn` (`CUDA`):

<div align="center">
  <img src="docs/assets/qwanto-web-hero.png" alt="Qwanto Web Studio home view with glowing Hummingbird emblem and tri-accent starter cards" width="94%">
</div>

<br>

<div align="center">
  <img src="docs/assets/qwanto-web-demo.png" alt="Qwanto Web Studio live streaming Markdown and Python OpenAI example from Qwen3.5-4B" width="94%">
</div>

<details>
<summary>Open Web Console Settings Drawer Screenshot (Gateway Endpoint, Model Selector, Temperature &amp; Token Controls)</summary>

<div align="center">
  <img src="docs/assets/qwanto-web-settings.png" alt="Qwanto Web Studio settings bar with active model selector and sampling parameters" width="94%">
</div>

</details>

---

## Verified Benchmarks & Backend Parity

All measurements below were collected directly from repository binaries (`c/qwnrun.exe`, `c/qwn_cuda.dll`, `c/openai_server.py`) on **Windows 11 (`32` logical threads, AVX2/FMA/F16C/AVX-VNNI) + NVIDIA RTX 5070 Ti Laptop GPU (`12,227` MiB VRAM, driver `616.87`, Clang `21.1.6`, NVCC `13.3`)**. Full JSON/CSV artifacts and binary SHA-256 provenance are published in [docs/performance-report.md](docs/performance-report.md) and [benchmarks/evidence/windows/2026-11-30/benchmark_10x_verified.csv](benchmarks/evidence/windows/2026-11-30/benchmark_10x_verified.csv).

<div align="center">
  <img src="docs/assets/qwanto-benchmarks.svg" alt="Qwanto 10x Verified CPU vs CUDA Throughput Chart" width="96%">
</div>

### Native 10x Throughput (`2026-11-30`, Warmup = 2, Measured Runs = 10, `temp = 0.0`)

| Model | Size (MiB) | Backend / Kernel | Prefill Median (tok/s) | Decode Median (tok/s) | Decode P95 (tok/s) | TTFT Median (ms) | RAM RSS (MiB) | VRAM Resident (MiB) | CPU Fallback |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SmolLM2-135M** (`Q8_0`) | 138.7 | `cuda` (`q8-0-34-warp-f32`) | 6097.1 | **261.4** | 263.6 | 7.22 | 350.9 | 181.9 | 0 |
| **SmolLM2-135M** (`Q8_0`) | 138.7 | `cpu` (`avx2`) | 1128.6 | **152.0** | 157.3 | 39.02 | 223.3 | 0.0 | 0 |
| **Qwen2.5-0.5B** (`Q8_0`) | 507.1 | `cuda` (`q8-0-34-warp-f32`) | 2648.2 | **237.6** | 245.6 | 13.59 | 765.9 | 525.3 | 0 |
| **Qwen2.5-0.5B** (`Q8_0`) | 507.1 | `cpu` (`avx2`) | 423.5 | **41.0** | 41.3 | 85.07 | 640.2 | 0.0 | 0 |
| **Granite-3.0-1B-A400M** (`MoE`) | 1356.7 | `cpu` (`avx2`) | 316.0 | **67.9** | 69.7 | 110.76 | 1466.5 | 0.0 | 0 |
| **Granite-3.0-1B-A400M** (`MoE`) | 1356.7 | `cuda` (`q8-0-34-warp-f32`) | 111.4 | **15.3** | 15.5 | 314.16 | 1600.6 | 1327.4 | 0 |
| **Qwen3.5-4B** (`GDN+GQA Q8_0`) | 4275.5 | `cuda` (`q8-0-34-warp-f32`) | 283.1 | **69.1** | 70.8 | 123.64 | 4887.2 | 4379.0 | 0 |
| **Qwen3.5-4B** (`GDN+GQA Q8_0`) | 4275.5 | `cpu` (`avx2`) | 28.4 | **5.2** | 5.2 | 1231.55 | 4765.7 | 0.0 | 0 |

- **Gateway Streaming TTFT (`q35_4b_hf_q8_0.qwn` CUDA, N = 10, `0` errors):** `107.61 ms` median (`127.32 ms` P95) at `24` prompt tokens; `1822.03 ms` median (`1825.89 ms` P95) at `512` prompt tokens.
- **Honest Sparse MoE Disclosure:** On `Granite-3.0-1B-A400M`, CPU `avx2` (`67.9` tok/s) beats the current unbatched MoE CUDA path (`15.3` tok/s) by **4.4x** due to per-expert launch overhead. Fusing CUDA MoE dispatch is prioritized in [ROADMAP.md](ROADMAP.md).
- **Blocked Artifact Gate:** `experiments/results/4B_hyper_vsq2.qwn` fails closed (`rc=1`, manifest SHA-256 mismatch).

### Cross-Backend Numerical Parity & Runtime Fidelity (`2026-12-03`)

These checks in [c/tools/verify_dispatch.py](c/tools/verify_dispatch.py) and [benchmarks/eval_accuracy.py](benchmarks/eval_accuracy.py) verify **backend numerical equivalence, perplexity stability, and KV-cache fidelity across Qwanto's own kernels** (not general capability or leaderboard superiority vs external engines):

| Verification Suite | Arms / KV Modes | Observed Result |
| --- | --- | --- |
| **Dispatch Parity (`SmolLM2-135M`, 32 tok)** | `scalar` · `avx2` · `vnni` · `cuda` | **100% character-exact across all 4 arms** (`0` CPU fallbacks) |
| **Dispatch Parity (`Qwen3.5-4B`, 24 tok)** | `avx2` · `vnni` · `cuda` | **100% character-exact across all 3 arms** (`6,225` GPU matmuls, `0` fallbacks) |
| **Perplexity (`Qwen3.5-4B`, `--ppl`, 92 tok)** | `fp16` / `q8` / `turboquant-q4` | `25.9855` (`AVX2 FP16`) == `25.9855` (`CUDA FP16`), `25.9852` (`VNNI FP16`), `25.9556` (`CUDA Q8`), `28.6078` (`CPU TurboQuant-Q4`) |
| **Sanity QA & Passkey (`Qwen3.5-4B`)** | `avx2` · `vnni` · `cuda` | **3 / 3** QA sanity prompts identical across all arms; CUDA passkey **`PASS`** at `ctx512` (`73914`), **`FAIL`** at `ctx1536` under repetitive filler |

```bash
# Reproduce dispatch parity and backend fidelity checks on any verified .qwn container
python c/tools/verify_dispatch.py --model <path-to-model.qwn>
python benchmarks/eval_accuracy.py --model <path-to-model.qwn>
```

<details>
<summary>Historical 2026-08-22 Benchmark Matrix Archive (Pre-Block Reference — Read Disclosure)</summary>

Archived records in [benchmarks/benchmark_matrix.json](benchmarks/benchmark_matrix.json) measured earlier `2026-08-22` prototype runs (`Backend Actually Used`: `cpu-hypervsq2`, `4B_hyper_vsq2.qwn` at `8.154199` tok/s) prior to the `2026-11-26` integrity closure that marked `experiments/results/4B_hyper_vsq2.qwn` **BLOCKED** due to manifest SHA-256 mismatch (`776fa131... != 43c128cd...`). Those prototype numbers are retained solely for historical regression traceability (`c/tests/test_benchmark_matrix.py`) and must not be used for current release evaluation.

</details>

---

## Architecture & Tiered Memory

<div align="center">
  <img src="docs/assets/qwanto-architecture.svg" alt="Qwanto End-to-End Architecture" width="96%">
</div>

<br>

<div align="center">
  <img src="docs/assets/qwanto-tiered-memory.svg" alt="Qwanto VRAM to RAM to NVMe Tiered Memory Hierarchy" width="96%">
</div>

| Subsystem | Key Files | Responsibility |
| --- | --- | --- |
| **Native Engine** | [c/qwnrun.c](c/qwnrun.c), [c/qwanto_decode.c](c/qwanto_decode.c), [c/qwanto_kernels.c](c/qwanto_kernels.c), [c/qwanto_native.c](c/qwanto_native.c) | Container loader, load-time tensor resolution, GQA/GDN/MoE decoder, SIMD kernels |
| **CUDA ABI Bridge** | [c/cuda/qwn_cuda_abi.h](c/cuda/qwn_cuda_abi.h), [c/cuda/qwn_hypervsq2_cuda_abi.cu](c/cuda/qwn_hypervsq2_cuda_abi.cu) | Versioned `qwn_cuda` shared library, GPU-resident projection & KV execution |
| **OpenAI Gateway & CLI** | [c/openai_server.py](c/openai_server.py), [c/coli](c/coli), [c/doctor.py](c/doctor.py) | Multi-slot `EnginePool`, OpenAI REST + SSE streaming, `.qwn` packing, diagnostics |
| **Web & Desktop Shell** | [web/README.md](web/README.md), [desktop/src-tauri/Cargo.toml](desktop/src-tauri/Cargo.toml) | Browser-only React console + optional Tauri v2 desktop wrapper |
| **`.qwn` Container** | [docs/qwn-format.md](docs/qwn-format.md) | `4 KiB` header, `4 KiB`-aligned tensor payloads, `64 B` padding, embedded config/tokenizer, 8-byte tail-block offset |

---

## Security & Integrity

- **Mandatory Fail-Closed Verification:** Every model open verifies container SHA-256 against `docs/model-manifest.json`, `verified-models.json`, or `--expected-sha256` before reading weights into memory; no silent bypass is permitted ([docs/security-model.md](docs/security-model.md)).
- **Containment & Defense Headers:** User-supplied filesystem paths pass `_is_safe_path()`. HTTP responses enforce `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and strict `Referrer-Policy`. Opt-in `QWANTO_API_KEY` enforces bearer authorization.
- **Quality & Safety Guardrails:** `thinking_level=low` stays disabled fail-closed (`HTTP 400`) to avoid layer-truncated incoherent generations (`none`, `medium`, and `high` remain active).
- **Reporting Vulnerabilities:** See [SECURITY.md](SECURITY.md).

---

## Platform & Release Maturity Matrix

| Surface / Capability | Status | Verified Scope | Notes |
| --- | --- | --- | --- |
| **Native Engine (Windows Clang + CUDA)** | **Verified (Source)** | `23/23` C test entries locally (`test_i4_acc512` skipped on non-AVX512 Win build) + `windows-latest` CI `success` | RTX 5070 Ti CUDA verified (`qwn_cuda.dll` ABI v1); CI tests CPU path without VNNI |
| **Native Engine (Linux Ubuntu GCC)** | **Verified (Source)** | `make -C c CC=gcc qwnrun test-c` passed in WSL & `ubuntu-latest` CI (`success`) | Includes AVX-512 (`test_i4_acc512`) and `io_uring` (`test_uring`) |
| **Native Engine (macOS ARM64 CPU)** | **CI-Verified CPU Only** | `make -C c qwnrun test-c` passed on hosted `macos-latest` (`arm64`) CI | Apple Metal (`METAL=1`) & signed `.app`/`.dmg` remain untested/unbuilt |
| **Python Gateway & CLI Tools** | **Verified** | `pytest`: `334` passed, `17` skipped; `verify_dispatch`, `eval_accuracy`, `smoke_test` | OpenAI `/v1/*` + SSE + `c/coli doctor` + `coli register` |
| **Web Dashboard (`web/`)** | **Verified** | `tsc -b && vite build` + `vitest` (`12` files / `63` tests) + live CDP screenshots | Single-source React/Vite UI |
| **Signed Desktop / MSI / NSIS Installers** | **Not Available (Blocked)** | [`.github/workflows/release.yml`](.github/workflows/release.yml) | Pending signing certificates, notarization, and packaged GA bundles |

---

## FAQ

<details>
<summary>Which model architectures and quantizations are verified end-to-end?</summary>

Dense Qwen2.5, SmolLM2, hybrid Qwen3.5 (`GDN + GQA`), LLaMA-style dense containers, and Granite MoE in `.qwn` format (`Q8_0` verified across CPU & CUDA; `Q4_0` CPU GEMV verified; see [docs/qwn-supported-quantizations.md](docs/qwn-supported-quantizations.md)). `experiments/results/4B_hyper_vsq2.qwn` remains fail-closed `BLOCKED`.

</details>

<details>
<summary>How do I inspect dispatch and perplexity on my own hardware?</summary>

Run `python c/tools/verify_dispatch.py --model <model.qwn>` to compare `scalar`, `avx2`, `vnni`, and `cuda` outputs and enforce `cpu_fallback_count == 0`, then run `python benchmarks/eval_accuracy.py --model <model.qwn>` for `--ppl`, KV-cache fidelity, and parity checks.

</details>

<details>
<summary>Where is the full documentation index?</summary>

Start at [docs/index.md](docs/index.md), [docs/quickstart.md](docs/quickstart.md), [docs/development.md](docs/development.md), [docs/api.md](docs/api.md), and [docs/troubleshooting.md](docs/troubleshooting.md).

</details>

---

## Roadmap, Contributing & Attribution

- **Roadmap:** [ROADMAP.md](ROADMAP.md) — CUDA MoE expert dispatch fusion, VNNI tile optimizations, macOS Metal validation, and signed desktop releases.
- **Contributing:** Pull requests welcome! See [CONTRIBUTING.md](CONTRIBUTING.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), and [docs/development.md](docs/development.md).
- **Support:** File bugs, hardware compatibility reports, or feature requests using [GitHub Issue Templates](.github/ISSUE_TEMPLATE/bug_report.yml) or read [SUPPORT.md](SUPPORT.md).
- **Attribution & License:** Licensed under the [Apache License 2.0](LICENSE). Preserves upstream Colibri multi-tier memory attribution and acknowledges MIT-licensed pattern inspirations from [`opensetlabs/openset-llm`](THIRD_PARTY_NOTICES.md). Cite Qwanto via [CITATION.cff](CITATION.cff).
