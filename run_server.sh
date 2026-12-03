#!/usr/bin/env bash
# Qwanto Native Quick Launcher (Linux/macOS/WSL)
# Usage: MODEL_PATH=/path/to/model.qwn ./run_server.sh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
MODEL_PATH="${MODEL_PATH:-}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"

echo ""
echo "  Qwanto Native — Local Inference Runtime & OpenAI Gateway"
echo "  Loopback: http://${HOST}:${PORT}/"
echo ""

if [ -z "$MODEL_PATH" ] || [ ! -f "$MODEL_PATH" ]; then
    echo "[ERROR] Set MODEL_PATH to an existing verified .qwn file."
    echo "  Example: MODEL_PATH=./models/model.qwn ./run_server.sh"
    echo "  Convert: python3 c/coli pack path/to/hf-model output.qwn --quant q8_0"
    exit 1
fi

cd "$ROOT_DIR"
if [ ! -x "c/qwnrun" ]; then
    echo "[INFO] Building c/qwnrun..."
    make -C c qwnrun
fi

exec python3 c/coli web --model "$MODEL_PATH" --host "$HOST" --port "$PORT"
