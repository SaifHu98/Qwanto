# Developer Guide

## Repository Structure

| Path | Responsibility |
| --- | --- |
| `c/` | Native C11 engine (`qwnrun.c`, `qwanto_decode.c`, `qwanto_kernels.c`), legacy MoE runtime (`glm.c`), Python gateway (`openai_server.py`), CLI (`coli`), diagnostics (`doctor.py`), integrity (`model_acquisition.py`) |
| `c/cuda/` | Versioned CUDA ABI v1 header (`qwn_cuda_abi.h`) and resident/tiled CUDA kernels (`qwn_hypervsq2_cuda_abi.cu`) |
| `c/tools/` | Model converters (`qwn_convert.py`, `qwn_hf_generic.py`), build scripts (`build_native.py`), hygiene/CI guards |
| `c/tests/` | C differential tests (`test_*.c`), `.cu` kernel tests, and Python unit/parity/E2E suites (`test_*.py`) |
| `web/` | Single React 18 + TypeScript + Vite UI (`Qwanto Web` chat console & shared `Qwanto Code` views) |
| `desktop/` | Tauri v2 desktop wrapper (`Qwanto Code`) with Rust workspace containment, approval tokens, and sidecar lifecycle |
| `benchmarks/` | Reproducible benchmark harness (`benchmark_reproducible.py`, `gateway_ttft.py`) and host evidence JSON/CSV records |
| `skills/` | Nine built-in structured capability packages validated by `c/tools/check_skill_packages.py` |
| `docs/` | Architecture specs, `.qwn` format contract, API reference, performance reports, and packaging docs |

---

## Build Commands by Subsystem

### 1. Native C Engine

- **Windows (Clang + MSVC LLVM OpenMP):** `python c/tools/build_native.py`
- **Linux (`gcc`):** `make -C c CC=gcc qwnrun`
- **Windows CUDA (`qwn_cuda.dll` + `coli_cuda.dll`):** `c\build_cuda.bat` (inside x64 VS Developer shell with `nvcc`)
- **Linux CUDA:** `make -C c CUDA=1 qwnrun`

### 2. Web Frontend (`web/`)

```sh
cd web
npm ci
npm run build   # runs `tsc -b && vite build`
npm test        # runs Vitest unit suite
```

### 3. Desktop Host (`desktop/`, Optional)

Requires Rust `1.85+`, Tauri v2 system deps (`webkit2gtk-4.1-dev`, `libsoup-3.0-dev` on Linux), `cargo-tauri`, staged `qwnrun`, and frozen `qwanto-gateway`:

```sh
cargo check --manifest-path desktop/src-tauri/Cargo.toml
cargo test --manifest-path desktop/src-tauri/Cargo.toml
cargo clippy --manifest-path desktop/src-tauri/Cargo.toml -- -D warnings
```

---

## Test & Hygiene Suite

Run targeted checks for every modified area before opening a PR:

```sh
# 1. Native C unit & differential tests
python c/tools/build_and_run_c_tests.py   # Windows/cross
make -C c test-c                          # Linux/POSIX

# 2. Python suite (API, integrity, parity, conversion, benchmarks)
python -m pytest c/tests/ -q

# 3. Web build + Vitest
cd web && npm run build && npm test && cd ..

# 4. Repository hygiene & security checks
python c/tools/check_doc_links.py
python c/tools/check_brand_assets.py
python c/tools/check_skill_packages.py
python c/tools/check_release_workflow.py
python c/tools/audit_secrets.py
```

Note on skipped tests: `pytest` skips external GGUF parity tests only when external fixture weights are absent, and skips GNU `make` build tests when `make` is not installed on Windows. Missing external fixtures never mask code failures.

---

## Adding a Model Architecture or Quantization

1. **Architecture registration:** Add tensor role classification and config extraction in `c/tools/qwn_arch_registry.py` and `c/tools/qwn_roles.py`.
2. **Conversion & metadata:** Wire extraction in `c/tools/qwn_convert.py`, preserving `4 KiB` headers, `4 KiB`-aligned / `64 B`-padded payloads, embedded `__qwn.config`, and `__qwn.tokenizer`.
3. **Native CPU + CUDA parity:** Implement scalar/AVX2 forward pass in `c/qwanto_decode.c` / `c/qwanto_kernels.c` and (where applicable) resident kernels in `c/cuda/qwn_hypervsq2_cuda_abi.cu`.
4. **Evidence gate:** Verify logit parity (`0` greedy mismatches) against a reference checkpoint, register SHA-256 checksums, and update `docs/qwn-supported-quantizations.md`.

---

## CI & Contribution Workflow

GitHub Actions (`.github/workflows/ci.yml`) validates:
- Native C engine across Ubuntu (`gcc`), macOS (`clang`), and Windows (`clang` + isolated OpenMP smoke check).
- Rust check, tests, and strict `clippy` on Ubuntu.
- Python test suite & asset/release policy guards.
- Web build & Vitest unit suite.
- Markdown trailing whitespace, broken link check, Apache-2.0 `LICENSE` integrity, and secret scan.
