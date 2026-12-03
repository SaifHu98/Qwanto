#!/usr/bin/env bash
# Example cURL workflow against Qwanto's local OpenAI-compatible gateway.
# Start first: python c/openai_server.py --model path/to/model.qwn --port 8000

set -euo pipefail

BASE_URL="${QWANTO_URL:-http://127.0.0.1:8000}"
MODEL_ID="${QWANTO_MODEL_ID:-qwanto}"

AUTH_ARGS=()
if [[ -n "${QWANTO_API_KEY:-}" ]]; then
  AUTH_ARGS=(-H "Authorization: Bearer ${QWANTO_API_KEY}")
fi

echo "==> Listing loaded models"
curl -fsS "${AUTH_ARGS[@]}" "${BASE_URL}/v1/models"
echo

echo "==> Streaming chat completion"
curl -N -fsS "${AUTH_ARGS[@]}" \
  -H "Content-Type: application/json" \
  "${BASE_URL}/v1/chat/completions" \
  -d "{
    \"model\": \"${MODEL_ID}\",
    \"messages\": [
      {\"role\": \"user\", \"content\": \"Summarize why HyperVSQ-2 reduces memory traffic in 2 bullet points.\"}
    ],
    \"temperature\": 0.0,
    \"max_tokens\": 160,
    \"stream\": true
  }"
echo
