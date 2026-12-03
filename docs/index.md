# Qwanto Documentation

Qwanto Native is a local-first C11 + CUDA inference engine with validated `.qwn` model containers, an OpenAI-compatible gateway (`c/openai_server.py`), a chat-only browser console (**Qwanto Web**), and a Tauri desktop workspace (**Qwanto Code**).

## Start Here

- [Repository Overview](../README.md) — build, convert, verify, and serve in 30 seconds
- [Architecture](architecture.md) — runtime layers, memory tiering, and surface isolation
- [API & Gateway Contract](api.md) — OpenAI `/v1` endpoints, streaming, `thinking_level`, and control plane
- [Security Model](security-model.md) — fail-closed SHA-256 verification, loopback defaults, `_is_safe_path()`
- [Local-Only Guarantees](local-only.md) — air-gapped defaults and permitted runtime boundaries
- [Troubleshooting](troubleshooting.md) — build, gateway, CUDA, and container-integrity fixes

## Engine, Container & Performance

- [QWN Container Format](qwn-format.md) — 4 KiB header, alignment invariants, and tail index
- [Supported Architectures & Quantizations](qwn-supported-quantizations.md) — code-backed support matrix and explicit non-claims
- [Q8_0 AVX-VNNI Kernel Contract](q8-0-vnni-contract.md) — opt-in INT8 dot-product kernel bounds
- [Benchmark Methodology](benchmark-methodology.md) — `MEASURED` vs `UNAVAILABLE` evidence rules
- [Performance Report](performance-report.md) — reproducible single-host CPU & CUDA benchmarks
- [Dtype & Architecture Roadmap](dtype-support-roadmap.md) — planned quantization & model expansion
- [Model Conversion & Acquisition](conversion.md) · [Acquisition Design](model-acquisition-design.md) · [Model Manifest](model-manifest.json)

## Desktop Coding Agent & Releases

- [Desktop Runtime & Agent](desktop-agent.md) — Tauri v2 supervisor, approval tokens, Plan/Agent modes
- [Web UI Boundary](web-ui.md) — browser chat-only surface contract
- [Skills & Plugins](skills-and-plugins.md) — built-in capability packages
- [Packaging & Signing](packaging.md) — Windows/macOS/Linux sidecar staging and signing gates
- [Release Readiness](../RELEASE_READINESS.md) — verified gates and current release blockers
- [Contributing](../CONTRIBUTING.md) · [Security Policy](../SECURITY.md) · [Third-Party Notices](../THIRD_PARTY_NOTICES.md)

> **Surface boundary:** Qwanto Web in the browser is a chat-only HTTP client. Project inspection, file writes, terminal execution, diffs, approvals, and agent tools run solely in **Qwanto Code** (`desktop/`).

## Open-Source Guides & Governance

- [Quick Start Guide](quickstart.md) — 3-step build, integrity check, and OpenAI API launch
- [Developer & Test Guide](development.md) — Native C/CUDA, Python pytest, Web Vitest, and CI workflows
- [Project Roadmap](../ROADMAP.md) — Active milestones (CUDA MoE kernel fusion, VNNI optimization, installer signing)
- [Release Readiness Status](../RELEASE_READINESS.md) — Public source status vs. binary GA installer blockers
- [Third-Party Notices](../THIRD_PARTY_NOTICES.md) — Upstream Colibri attribution, `openset-llm` inspirations, and licenses
