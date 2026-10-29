#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
CONFIG_PATH="${CONFIG_PATH:-$PROJECT_ROOT/config/online_dagger_openpi_pi05_spoon.yaml}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-9200}"
INFER_SERVER_URL="${INFER_SERVER_URL:-http://127.0.0.1:8000}"
CKPT_LOCAL_PREFIX="${CKPT_LOCAL_PREFIX:-}"
CKPT_URI_PREFIX="${CKPT_URI_PREFIX:-}"

cd "$PROJECT_ROOT"

CMD=(
  "$PYTHON_BIN"
  -m src.tool.train_server
  --config "$CONFIG_PATH"
  --host "$HOST"
  --port "$PORT"
)

if [[ -n "$INFER_SERVER_URL" ]]; then
  CMD+=(--infer_server_url "$INFER_SERVER_URL")
fi
if [[ -n "$CKPT_LOCAL_PREFIX" ]]; then
  CMD+=(--ckpt_local_prefix "$CKPT_LOCAL_PREFIX")
fi
if [[ -n "$CKPT_URI_PREFIX" ]]; then
  CMD+=(--ckpt_uri_prefix "$CKPT_URI_PREFIX")
fi

exec "${CMD[@]}"
