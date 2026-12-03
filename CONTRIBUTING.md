# Contributing to Qwanto Native

Thank you for your interest in contributing to Qwanto. Keep changes focused, preserve the dependency-free default CPU path and `.qwn` container invariants, and review [AGENTS.md](AGENTS.md) before modifying core runtime code.

By participating in this project, you agree to follow our [Code of Conduct](CODE_OF_CONDUCT.md).

## Development Workflow

1. Fork the repository and create a topic branch off `main`.
2. Open your pull request against **`main`** (keep PRs focused on one logical change).
3. Run the relevant validation suites for any subsystem you touch before opening a PR.

## Local Validation Commands

Run the verification suite matching your changes:

- **Native C unit tests (cross-platform):**

  ```sh
  python c/tools/build_and_run_c_tests.py
  ```

  Or on Linux / macOS:

  ```sh
  make -C c CC=gcc qwnrun test-c
  ```

- **CUDA tests (requires NVIDIA CUDA Toolkit + GPU):**

  ```sh
  make -C c CUDA=1 cuda-test
  # Windows CUDA DLL + kernel tests:
  c\build_cuda.bat
  ```

- **Python runtime, gateway & security tests:**

  ```sh
  python -m pytest c/tests/ -q
  ```

- **Web dashboard build & unit tests:**

  ```sh
  cd web && npm ci && npm run build && npm test
  ```

- **Rust desktop host checks (`desktop/`):**

  ```sh
  cargo check --manifest-path desktop/src-tauri/Cargo.toml
  cargo test --manifest-path desktop/src-tauri/Cargo.toml
  cargo clippy --manifest-path desktop/src-tauri/Cargo.toml -- -D warnings
  ```

- **Documentation, branding & security hygiene checks:**

  ```sh
  python c/tools/check_doc_links.py
  python c/tools/check_brand_assets.py
  python c/tools/check_skill_packages.py
  python c/tools/check_release_workflow.py
  python c/tools/audit_secrets.py
  ```

## Contribution Standards

- **Correctness & Zero-Overhead Hot Path:** Never add dynamic allocations, string formatting (`snprintf`), or hash lookups inside `c/qwanto_decode.c` per-token loops.
- **No Unverified Performance Claims:** Benchmark reports must come from `benchmarks/benchmark_reproducible.py` or `benchmarks/gateway_ttft.py` with commit hash, hardware, OS, compiler, binary & model SHA-256, warm-up count, >=10 measured iterations (for release claims), and exact command lines.
- **Clean Markdown:** Ensure zero trailing whitespace on `.md` lines (`! git grep -n '[[:blank:]]$' -- '*.md'`).
- **No Secrets or Weights:** Never commit `.qwn`, `.gguf`, `.safetensors`, `.env`, API keys, or compiled binaries.
