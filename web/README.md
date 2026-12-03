# Qwanto Web

React + TypeScript + Vite frontend for **Qwanto Native**.

- **Browser mode (`Qwanto Web`)**: Local chat console connecting over HTTP to a running Qwanto OpenAI-compatible gateway (`http://127.0.0.1:8000/v1` during Vite dev, or same-origin `/v1` when served directly from `web/dist` by `c/openai_server.py`). Browser mode intentionally has no local filesystem, terminal, or desktop agent access.
- **Desktop mode (`Qwanto Code`)**: Packages this same UI inside Tauri v2 (`../desktop`) with Rust IPC for workspace-contained agent tools and managed sidecar lifecycle.

## Run Locally

Start the local gateway first:

```sh
python c/coli web --model path/to/model.qwn --host 127.0.0.1 --port 8000 --no-browser
```

Then run Vite in development mode (or serve the production `web/dist` build directly from port 8000):

```sh
npm install
npm run dev
```

## Build & Test

```sh
npm test
npm run build
```

API keys entered in the UI are kept strictly in browser memory (never persisted to `localStorage`). Any gateway metrics or telemetry fields not supplied by the live server render as `Unavailable`.
