#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
CONFIG_PATH="${CONFIG_PATH:-$PROJECT_ROOT/config/online_dagger_openpi_pi05_spoon.yaml}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
TRAIN_SERVER_URL="${TRAIN_SERVER_URL:-http://127.0.0.1:9200}"
ROLLOUT_UPLOAD_URI_PREFIX="${ROLLOUT_UPLOAD_URI_PREFIX:-}"
ROLLOUT_TRAIN_DIR_PREFIX="${ROLLOUT_TRAIN_DIR_PREFIX:-}"
INFERENCE_CACHE_DIR="${INFERENCE_CACHE_DIR:-$PROJECT_ROOT/.cache/inference}"

if [[ -z "$CHECKPOINT_PATH" ]]; then
  echo "CHECKPOINT_PATH is required" >&2
  exit 2
fi

export INFERENCE_CACHE_DIR
cd "$PROJECT_ROOT"

CMD=(
  "$PYTHON_BIN"
  -m src.tool.inference_server
  --config "$CONFIG_PATH"
  --checkpoint "$CHECKPOINT_PATH"
  --host "$HOST"
  --port "$PORT"
)

if [[ -n "$TRAIN_SERVER_URL" ]]; then
  CMD+=(--train_server_url "$TRAIN_SERVER_URL")
fi
if [[ -n "$ROLLOUT_UPLOAD_URI_PREFIX" ]]; then
  CMD+=(--rollout_upload_uri_prefix "$ROLLOUT_UPLOAD_URI_PREFIX")
fi
if [[ -n "$ROLLOUT_TRAIN_DIR_PREFIX" ]]; then
  CMD+=(--rollout_train_dir_prefix "$ROLLOUT_TRAIN_DIR_PREFIX")
fi

exec "${CMD[@]}"
