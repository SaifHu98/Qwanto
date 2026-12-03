# Troubleshooting

## Model rejected with SHA-256 / manifest verification failure

`qwnrun` and `c/openai_server.py` enforce fail-closed SHA-256 verification before loading any `.qwn` file (`QWANTO_VERIFY_SHA256=0` and silent bypass flags are disabled).

- If you packed a model yourself with `python c/coli pack <src> <out.qwn>`, verify the generated `<out.qwn>.manifest.json` sits beside the `.qwn` file, or register the verified digest explicitly:

  ```sh
  sha256sum path/to/model.qwn
  python c/coli register path/to/model.qwn --expected-sha256 <64-hex-sha256>
  ```

- If a model fails with `BLOCKED` or `SHA-256 mismatch` (such as the quarantined `experiments/results/4B_hyper_vsq2.qwn` file), do not force it to run — re-convert from a clean verified upstream checkpoint instead.

## Gateway returns HTTP 400 on `thinking_level=low`

`thinking_level=low` (`fast`, `0`, `reasoning_effort=low|minimal`) is cleanly disabled because 4-layer truncation degraded output coherence. Use `none` (default), `medium`, or `high`.

## The dashboard says the gateway is not running

Start the gateway cleanly against a verified `.qwn` file, then open or probe `http://127.0.0.1:8000`:

```sh
python c/coli web --model path/to/model.qwn --host 127.0.0.1 --port 8000
```

Run `python c/coli doctor --model path/to/model.qwn` to diagnose missing binaries, missing CUDA DLLs, or integrity mismatches before starting the server.

## The dashboard says the wrong server is selected

The configured URL answered like a static web server (such as Vite on port `5173` or `python -m http.server` on `8080`) rather than Qwanto's gateway. Point the endpoint to `http://127.0.0.1:8000/v1` — the gateway health probe lives at `/health` while OpenAI and Qwanto control endpoints live under `/v1`.

## Windows OpenMP DLL or CUDA DLL not found

- Run `python c/tools/build_native.py` to compile `c/qwnrun.exe` linked against MSVC LLVM OpenMP (`libomp140.x86_64.dll` placed next to `c/qwnrun.exe`), and run `c/qwnrun.exe --build-info` to confirm `openmp_runtime_loaded=true`.
- If NVIDIA CUDA Toolkit (`nvcc` + `cl.exe`) is available, run `c\build_cuda.bat` to compile `c/qwn_cuda.dll`. Without `qwn_cuda.dll`, Qwanto safely uses its OpenMP AVX2 / AVX-VNNI CPU fallback unless `--backend cuda` is explicitly forced.

## Benchmark values appear as `Unavailable`

Missing sensors, zero-token outputs, or host profiles are never synthesized. Run `benchmarks/benchmark_reproducible.py` directly against your compiled `qwnrun` and verified `.qwn` file to generate host-specific evidence.
