# Support

## Before Opening an Issue

1. Check [Troubleshooting](docs/troubleshooting.md) for common gateway, port, build, and model-validation issues.
2. Run the built-in environment diagnostics against your model path:

   ```sh
   python c/coli doctor --model path/to/model.qwn
   ```

   Or check your native runtime binary flags directly:

   ```sh
   ./c/qwnrun --build-info
   ```

3. Verify your `.qwn` container integrity against its SHA-256 manifest or registry:

   ```sh
   python c/coli inspect path/to/model.qwn
   ```

## Where to Ask Questions & Report Issues

- **Bug reports & build issues:** [Open a Bug Report](https://github.com/SaifHu98/Qwanto/issues/new?template=bug_report.yml) with OS, compiler/CUDA versions, exact commands, and non-sensitive logs.
- **Feature requests:** [Propose an Improvement](https://github.com/SaifHu98/Qwanto/issues/new?template=feature_request.yml).
- **Model architecture / quantization requests:** [Request Model Support](https://github.com/SaifHu98/Qwanto/issues/new?template=model_compatibility.yml).
- **Performance & hardware benchmarks:** [Submit a Benchmark Report](https://github.com/SaifHu98/Qwanto/issues/new?template=performance_report.yml) using `benchmarks/benchmark_reproducible.py`.
- **Security vulnerabilities:** Please do **not** open a public issue. Follow [SECURITY.md](SECURITY.md) to report via GitHub Security Advisories.
