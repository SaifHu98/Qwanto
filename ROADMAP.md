# Qwanto Public Roadmap & Release Milestones

Qwanto follows strict evidence-based milestones: no feature moves from planned/experimental to supported without unit tests, reproducible benchmarks, and SHA-256 verification.

---

## Current Milestone: `v0.1.0-beta.9` — Public Source Launch

**Status:** Source repository verified locally on Windows x64 (`CUDA sm_120` + `AVX2/AVX-VNNI`) and Linux WSL (`Ubuntu 24.04`). Binary installers remain unsigned / gated on hosted CI & Apple runner verification.

- [x] Dense (`SmolLM2`, `Qwen2.5`), Hybrid Linear Attention (`Qwen3.5` 3:1 Gated-DeltaNet + GQA), and Routed MoE (`Granite-3.0-1B-A400M`) verified on CPU and CUDA
- [x] Fail-closed SHA-256 verification enforced in `qwnrun`, `c/coli`, and `c/openai_server.py` (no silent bypasses or TOFU auto-hashing)
- [x] Corrupt `4B_hyper_vsq2.qwn` artifact quarantined (`BLOCKED`); disabled incoherent `thinking_level=low` truncation (`HTTP 400`)
- [x] OpenAI `/v1/chat/completions`, `/v1/completions`, `/v1/models`, SSE streaming, and loopback security headers
- [ ] Trigger hosted GitHub Actions CI run across Ubuntu, Windows, and macOS runners after publishing/pushing

---

## Milestone `v0.2.0` — Signed Cross-Platform Installers & Verified HyperVSQ-2 Model Artifact

- [ ] Provision clean, checksum-verified `HyperVSQ-2` 4B model conversion & manifest (replacing quarantined artifact provenance)
- [ ] Run real hosted macOS (`macos-latest`) build, native test suite, Apple Silicon / Metal validation, and DMG notarization pipeline (`release.yml`)
- [ ] Configure protected GitHub `release-signing` environment secrets (`SIGNING_ENABLED=true`: Azure Artifact Signing on Windows, Apple Developer ID on macOS, GPG on Linux)
- [ ] Ship verified NSIS/MSI, AppImage/DEB, and DMG installers with `SHA256SUMS`

---

## Milestone `v0.3.0` — Native `.qwn` MTP, K-Quant CUDA, and Extended Hardware Backends

- [ ] Validate end-to-end speculative Multi-Token Prediction (`MTP`) draft weights and parity benchmarks on native `.qwn` models
- [ ] Add `CUDA ABI v1/v2` native GEMV/GEMM optimization for sparse routed MoE (addressing Granite CUDA decode latency vs CPU AVX2) and direct `Q4_K`/`Q5_K`/`Q6_K` runtime support
- [ ] Full `Qwen3.8-27B` hybrid DeltaNet/SSM + full-attention + mixed IQ end-to-end quality certification
- [ ] Multi-GPU tensor/layer partitioning for oversized `.qwn` containers (`>24 GB VRAM`)

---

## How to Contribute

Good areas for first-time contributors:
- **Tests & Platform Verification:** Running and reporting native/CUDA builds via [Performance Report](.github/ISSUE_TEMPLATE/performance_report.yml) on varied GPUs/CPUs (Linux ARM64, AMD ROCm exploration, Apple Silicon).
- **Kernels & Quantization:** Vectorized AVX-512 / NEON / CUDA kernels for `Q4_0`, `Q8_K`, and `IQ4_XS` (see [`docs/dtype-support-roadmap.md`](docs/dtype-support-roadmap.md)).
- **Examples & Client Integrations:** Zero-dependency workflows in `examples/` compatible with OpenAI `/v1`.

See [CONTRIBUTING.md](CONTRIBUTING.md) and [docs/development.md](docs/development.md) before opening a pull request.
