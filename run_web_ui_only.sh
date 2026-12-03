#!/usr/bin/env bash
# Qwanto Web UI Only - No Model Required
# Serves the static dashboard UI on loopback. API calls require a running Qwanto gateway.
set -euo pipefail

cd "$(dirname "$0")"

echo ""
echo "  Qwanto Web Dashboard (UI Only — Loopback Static Preview)"
echo ""

if [ ! -f "web/dist/index.html" ]; then
    echo "[INFO] Building web UI..."
    (cd web && npm install && npm run build)
    echo ""
fi

if [ ! -f "web/dist/index.html" ]; then
    echo "[ERROR] Build failed — web/dist/index.html not found"
    exit 1
fi

echo "[INFO] Starting web UI server on http://127.0.0.1:8080/"
echo "[INFO] Start a local gateway on port 8000 for live inference."
echo "[INFO] Press Ctrl+C to stop."
echo ""

cd web/dist
python3 -m http.server 8080 --bind 127.0.0.1
