## Summary

Describe the problem and the smallest change that solves it.

## Validation

- [ ] Native C unit tests: `python c/tools/build_and_run_c_tests.py` (or `make -C c test-c`)
- [ ] Python test suite: `python -m pytest c/tests/ -q`
- [ ] Web UI build & tests (if `web/` changed): `cd web && npm run build && npm test`
- [ ] Hygiene checks: `check_doc_links.py`, `check_brand_assets.py`, `audit_secrets.py`
- [ ] CUDA changes tested on CUDA host (`make -C c CUDA=1 cuda-test` or `c\build_cuda.bat`)
- [ ] Performance claims include commit, hardware, SHA-256 hashes, warm-up policy, and N >= 10 runs

## Compatibility

- [ ] Default CPU build remains dependency-free
- [ ] `.qwn` container invariants and fail-closed SHA-256 verification remain intact
- [ ] No model files, secrets, compiled binaries, or temporary artifacts are committed
