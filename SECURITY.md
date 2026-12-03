# Security Policy — Qwanto Native

## Local-First Security Model

Qwanto Native is engineered as a **privacy-first, local-only AI inference runtime**. By default, model inference, prompt processing, KV/SSM state, and hardware diagnostics stay on your local machine.

### Core Security Controls

1. **No Default Outbound Telemetry or Cloud Fallbacks:**
   In default local serving mode, `qwnrun` and `c/openai_server.py` make no background analytics calls, update beacons, or cloud inference fallbacks. Model downloads require explicit user selection and HTTPS host checks.
2. **Fail-Closed `.qwn` SHA-256 Integrity Verification:**
   Both `qwnrun` (`c/qwanto_decode.c`) and the Python gateway (`c/model_acquisition.py`, `c/openai_server.py`) require `.qwn` model artifacts to match a pinned SHA-256 checksum (via sidecar `.manifest.json`, `docs/model-manifest.json`, `experiments/certification/certified_models.json`, `verified-models.json`, or explicit `--expected-sha256`).
   - Silent bypass flags, trust-on-first-use auto-registration (`record_on_first_pass`), and `QWANTO_VERIFY_SHA256=0` overrides are disabled and fail closed.
   - Blocked or mismatched artifacts (such as the quarantined `experiments/results/4B_hyper_vsq2.qwn` file on the repository host) are refused before inference.
3. **Strict Loopback Binding by Default:**
   The HTTP gateway (`c/openai_server.py`) binds to `127.0.0.1` by default. Binding to non-loopback interfaces should be paired with a strong `QWANTO_API_KEY` and a TLS-terminating reverse proxy.
4. **Constant-Time Bearer Authentication:**
   When `QWANTO_API_KEY` is configured, Authorization headers are compared using `secrets.compare_digest`.
5. **Filesystem Boundary Containment:**
   User-supplied filesystem paths pass `_is_safe_path()` containment checks to block directory traversal (`../`) before mutation or loading.
6. **HTTP Defense-in-Depth Headers:**
   Gateway JSON responses include `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and `Referrer-Policy` headers alongside allowlisted CORS defaults.
7. **Structured Process Execution & Desktop Approval Tokens:**
   Subprocesses launch using explicit `argv` lists without shell interpolation (`eval`/`exec` with user data is prohibited). In **Qwanto Code** (`desktop/`), file modifications and commands require short-lived, single-use session/workspace-bound approval tokens.

---

## Supported Versions

Only the active `main` branch receives security fixes. Prior unsigned beta tags are snapshots only.

| Version | Supported | Notes |
| --- | :---: | --- |
| `main` | Yes | Active development and security fixes |
| `v0.1.0-beta.*` | No | Historical unsigned beta tags |

---

## Reporting a Vulnerability

If you discover a security vulnerability, unexpected network egress, or integrity bypass in Qwanto:

1. **Do not open a public GitHub issue.**
2. Report it privately through **[GitHub Security Advisories](https://github.com/SaifHu98/Qwanto/security/advisories/new)** on `SaifHu98/Qwanto`.
3. Include:
   - Affected component (`qwnrun`, `c/openai_server.py`, converter, `web/`, or `desktop/`).
   - Minimal reproduction steps or proof of concept.
   - Expected vs. actual security boundary behavior.
4. Maintainers aim to acknowledge private advisories promptly and coordinate a fix before public disclosure.
