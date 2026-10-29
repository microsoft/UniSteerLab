#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
CONFIG_PATH="${CONFIG_PATH:-$PROJECT_ROOT/config/online_dsrl_openpi_pi05_spoon.yaml}"
BASE_POLICY_CHECKPOINT="${BASE_POLICY_CHECKPOINT:-}"
DSRL_ACTOR_CHECKPOINT="${DSRL_ACTOR_CHECKPOINT:-}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
REWARD_SERVER_URL="${REWARD_SERVER_URL:-}"
UNISTEER_TRAIN_SERVER_URL="${UNISTEER_TRAIN_SERVER_URL:-}"
ROLLOUT_UPLOAD_URI_PREFIX="${ROLLOUT_UPLOAD_URI_PREFIX:-}"
ROLLOUT_TRAIN_DIR_PREFIX="${ROLLOUT_TRAIN_DIR_PREFIX:-}"
INFERENCE_CACHE_DIR="${INFERENCE_CACHE_DIR:-$PROJECT_ROOT/.cache/inference}"

if [[ -z "$BASE_POLICY_CHECKPOINT" ]]; then
  echo "BASE_POLICY_CHECKPOINT is required" >&2
  exit 2
fi
if [[ -z "$DSRL_ACTOR_CHECKPOINT" ]]; then
  echo "DSRL_ACTOR_CHECKPOINT is required" >&2
  exit 2
fi

export INFERENCE_CACHE_DIR
cd "$PROJECT_ROOT"

CMD=(
  "$PYTHON_BIN"
  -m src.tool.inference_server
  --config "$CONFIG_PATH"
  --checkpoint "$BASE_POLICY_CHECKPOINT"
  --dsrl_actor_checkpoint "$DSRL_ACTOR_CHECKPOINT"
  --host "$HOST"
  --port "$PORT"
)

if [[ -n "$REWARD_SERVER_URL" ]]; then
  CMD+=(--reward_server_url "$REWARD_SERVER_URL")
fi
if [[ -n "$UNISTEER_TRAIN_SERVER_URL" ]]; then
  CMD+=(--unisteer_train_server_url "$UNISTEER_TRAIN_SERVER_URL")
fi
if [[ -n "$ROLLOUT_UPLOAD_URI_PREFIX" ]]; then
  CMD+=(--rollout_upload_uri_prefix "$ROLLOUT_UPLOAD_URI_PREFIX")
fi
if [[ -n "$ROLLOUT_TRAIN_DIR_PREFIX" ]]; then
  CMD+=(--rollout_train_dir_prefix "$ROLLOUT_TRAIN_DIR_PREFIX")
fi

exec "${CMD[@]}"
