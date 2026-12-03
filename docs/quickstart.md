# Quick Start Guide

This guide walks from a clean source checkout to verified local inference in under five minutes.

---

## 1. Prerequisites

| Component | Linux (`x86_64` / `aarch64`) | Windows (`x64`) |
| --- | --- | --- |
| C11 compiler + OpenMP | `gcc` or `clang` + `libomp-dev` | LLVM `clang` + Visual Studio Build Tools (`libomp140.x86_64.dll`), or MinGW-w64 `gcc` |
| Python | Python `3.10+` (`numpy` for tests/conversion; **stdlib-only** for `c/openai_server.py` and `c/coli doctor`) | Python `3.10+` |
| Optional CUDA GPU | NVIDIA CUDA Toolkit (`nvcc` + `libcudart`) | NVIDIA CUDA Toolkit (`nvcc` + MSVC `cl.exe` in VS Developer shell) |
| Optional Conversion | `pip install -e ".[convert]"` (`torch`, `safetensors`, `transformers`) | Same |
| Optional Web UI (`web/`) | Node.js `20+` (`npm`) | Node.js `20+` (`npm`) |

> **macOS note:** A `macos-latest` build job is configured in `.github/workflows/ci.yml`, but local runtime and Metal GPU execution on Apple Silicon remain unverified locally. Treat macOS as **CI-configured / locally unverified**.

---

## 2. Clone & Build the Native Runtime

```sh
git clone https://github.com/SaifHu98/Qwanto.git
cd Qwanto
```

### Linux / POSIX

```sh
make -C c CC=gcc qwnrun
./c/qwnrun --build-info
```

### Windows (PowerShell)

```powershell
python c/tools/build_native.py
.\c\qwnrun.exe --build-info
```

Verify `--build-info` prints `openmp_runtime_loaded=true` and reports detected SIMD capabilities (`avx2`, `vnni`, `fma`, etc.).

### Optional NVIDIA CUDA Backend

On Windows (from a Visual Studio x64 Developer Command Prompt or with `cl.exe` and `nvcc` on `PATH`):

```powershell
c\build_cuda.bat
```

On Linux with `nvcc`:

```sh
make -C c CUDA=1 qwnrun
```

Without CUDA libraries, Qwanto runs deterministically on its OpenMP + AVX2 / AVX-VNNI CPU path.

---

## 3. Convert or Register a `.qwn` Model

Install conversion dependencies if converting from Hugging Face Safetensors or GGUF:

```sh
pip install -e ".[convert]"
```

Pack a local model directory into a `.qwn` container (this also emits a sidecar `<model>.qwn.manifest.json` containing the SHA-256 digest):

```sh
python c/coli pack path/to/hf-model-dir my_model.qwn --quant q8_0
python c/coli inspect my_model.qwn
```

If you already hold a `.qwn` file without a sidecar manifest, inspect its SHA-256 hash and register it explicitly (Qwanto refuses unpinned `.qwn` files fail-closed):

```sh
# Linux/macOS: sha256sum my_model.qwn
# Windows:     Get-FileHash my_model.qwn -Algorithm SHA256
python c/coli register my_model.qwn --expected-sha256 <64-hex-sha256>
```

---

## 4. Run Preflight Diagnostics

```sh
python c/coli doctor --model my_model.qwn
```

Expected passing checks include `model.path`, `model.integrity`, `model.shards`, `engine.binary`, `accelerator.cuda` (or CPU notice), and `security.isolation`.

---

## 5. Run Native CLI Inference

```sh
# CUDA (GPU-resident async stream)
./c/qwnrun my_model.qwn "Explain NVMe-to-VRAM tiering in two sentences." 64 2048 --backend cuda --thinking none --temp 0.0

# CPU SIMD fallback (explicit AVX2 fp32-act or opt-in AVX-VNNI int8)
./c/qwnrun my_model.qwn "Explain NVMe-to-VRAM tiering in two sentences." 64 2048 --backend cpu --kernel avx2 --thinking none --temp 0.0
```

Expected output prints generated tokens cleanly to `stdout`, followed by machine-readable backend, kernel, prefill/decode tok/s, GPU matmul count, and fallback counters on `stderr`.

---

## 6. Start the OpenAI `/v1` Gateway & Test Streaming

```sh
python c/openai_server.py --model my_model.qwn --host 127.0.0.1 --port 8000
```

Wait for:

```text
QWANTO_GATEWAY_READY {"gateway":"qwanto","api_version":"1",...,"url":"http://127.0.0.1:8000"}
```

In a second terminal, query the streaming endpoint:

```sh
python examples/openai_chat.py --model qwanto --prompt "What does Qwanto's .qwn format guarantee?"
```

Or check health & chat via `curl`:

```sh
curl -fsS http://127.0.0.1:8000/health
bash examples/curl_chat.sh
```

---

## 7. Build & Open the Web Console (Optional)

```sh
cd web && npm install && npm run build
cd ..
python c/coli web --model my_model.qwn --host 127.0.0.1 --port 8000
```

Then open `http://127.0.0.1:8000/` in your browser. For further troubleshooting, see [Troubleshooting](troubleshooting.md).
