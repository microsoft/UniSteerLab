#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
CONFIG_PATH="${CONFIG_PATH:-$PROJECT_ROOT/config/online_hil_serl_openpi_pi05_spoon.yaml}"
HIL_SERL_ACTOR_CHECKPOINT="${HIL_SERL_ACTOR_CHECKPOINT:-}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
REWARD_SERVER_URL="${REWARD_SERVER_URL:-}"
HIL_SERL_TRAIN_SERVER_URL="${HIL_SERL_TRAIN_SERVER_URL:-http://127.0.0.1:8011}"

if [[ -z "$HIL_SERL_ACTOR_CHECKPOINT" ]]; then
  echo "HIL_SERL_ACTOR_CHECKPOINT is required" >&2
  exit 2
fi

cd "$PROJECT_ROOT"

CMD=(
  "$PYTHON_BIN"
  -m src.tool.hil_serl_inference_server
  --config "$CONFIG_PATH"
  --checkpoint "$HIL_SERL_ACTOR_CHECKPOINT"
  --host "$HOST"
  --port "$PORT"
)

if [[ -n "$REWARD_SERVER_URL" ]]; then
  CMD+=(--reward_server_url "$REWARD_SERVER_URL")
fi
if [[ -n "$HIL_SERL_TRAIN_SERVER_URL" ]]; then
  CMD+=(--hil_serl_train_server_url "$HIL_SERL_TRAIN_SERVER_URL")
fi

exec "${CMD[@]}"
