# Qwanto Local Gateway & OpenAI API Reference

`c/openai_server.py` exposes an OpenAI-compatible HTTP `/v1` API and Qwanto control-plane endpoints using Python's standard library (`ThreadingHTTPServer`). It binds to `127.0.0.1` by default and serves `web/dist` when built.

## Quick Launch

```sh
# Preferred: starts gateway + local web console (or add --no-browser)
python c/coli web --model path/to/model.qwn --host 127.0.0.1 --port 8000 --no-browser

# Direct server invocation
python c/openai_server.py --model path/to/model.qwn --host 127.0.0.1 --port 8000

# Vite UI dev mode in a second terminal (connect to http://127.0.0.1:8000/v1)
cd web && npm install && npm run dev -- --host 127.0.0.1 --port 5173
```

## Authentication & Security Headers

- **Loopback default:** Binds `127.0.0.1` unless `--host` is overridden.
- **Bearer Auth (`QWANTO_API_KEY`):** Opt-in via `--api-key` or `QWANTO_API_KEY`. Token validation uses `secrets.compare_digest`. `/health` stays accessible for readiness probing; `/v1/*` enforces Bearer auth when configured.
- **Defense headers:** Responses include `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and `Referrer-Policy` headers.
- **Path containment:** Every user-supplied path passes `_is_safe_path()` containment checks, and `.qwn` loading enforces mandatory SHA-256 verification before spawning inference.

## Endpoints

### Readiness & OpenAI `/v1` Inference

| Method & Path | Auth Required | Purpose |
| --- | :---: | --- |
| `GET /health` | No | Gateway identity, `api_version`, scheduler queue state, memory tiers, hardware info (`hwinfo`), and endpoint discovery map |
| `GET /v1/models` | If key set | OpenAI-format model list for the active loaded `.qwn` model |
| `GET /v1/models/{id}` | If key set | Metadata for the active model ID |
| `POST /v1/chat/completions` | If key set | OpenAI-compatible chat completions (SSE `stream: true` and synchronous JSON), `temperature`, `top_p`, `max_tokens`, `thinking_level` (`none`, `medium`, `high`), `reasoning_effort` (`medium`, `high`), `stop` |
| `POST /v1/completions` | If key set | Legacy text completions (`prompt`, `max_tokens`, `temperature`, `top_p`, `stream`, `thinking_level`) |

> **Thinking-level contract:** Valid values are `none` (default for API requests unless configured otherwise), `medium`, and `high`. Explicitly requesting deprecated `low` / `fast` / `0` / `reasoning_effort=low|minimal` returns `HTTP 400` fail-closed rather than silently degrading model output.

### Qwanto Control Plane & Diagnostics

Control-plane endpoints return `schema_version: "1"` alongside operational status:

| Method & Path | Purpose |
| --- | --- |
| `GET /v1/qwanto/config` | Current runtime configuration (`backend`, `ctx_size`, `kv_cache_quant`, capabilities) |
| `GET /v1/qwanto/telemetry` | Process & GPU telemetry snapshot, active slots, queue counters |
| `GET /v1/qwanto/doctor` | Host, runtime, model, and security readiness diagnostics |
| `GET /v1/qwanto/benchmarks` | Local reproducible benchmark evidence payloads when present |
| `GET /v1/qwanto/security` | Active local-only containment, binding, and auth summary |
| `GET /v1/qwanto/models` / `POST /v1/qwanto/load` / `POST /v1/qwanto/unload` | Model discovery, SHA-256-verified loading, and unloading |
| `POST /v1/qwanto/models/verify` | Inspect and verify a `.qwn` artifact against an expected 64-hex SHA-256 or pinned manifest (`record_on_first_pass` disabled) |
| `POST /v1/qwanto/convert` & `GET /v1/qwanto/convert/status` | Controlled local conversion of GGUF / Safetensors / PyTorch checkpoints to `.qwn` |
| `POST /v1/qwanto/download` & `POST /v1/qwanto/download/preset` | Explicit user-initiated HTTPS acquisition with host/disk/SHA-256 validation (plus `/pause`, `/resume`, `/cancel`, `/status`) |

## Browser vs. Desktop Boundary

The browser UI calls HTTP endpoints only (`/health` and `/v1/*`). Local filesystem picking, workspace reads/edits, terminal execution, diffs, and approval-gated tools exist exclusively inside the **Qwanto Code** Tauri desktop host (`desktop/`).
