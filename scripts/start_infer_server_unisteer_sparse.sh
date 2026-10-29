#!/usr/bin/env bash
set -euo pipefail

INFER_SAS_TOKEN="${INFER_SAS_TOKEN:-}"
export INFER_SAS_TOKEN
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
USE_UV="${USE_UV:-true}"
PYTHON_BIN="${PYTHON_BIN:-python}"
CONFIG_PATH="${CONFIG_PATH:-$PROJECT_ROOT/config/online_unisteer_openpi_pi05_sparse_template.yaml}"
BASE_POLICY_CHECKPOINT="${BASE_POLICY_CHECKPOINT:?Set BASE_POLICY_CHECKPOINT to your local path}"
DSRL_ACTOR_CHECKPOINT="${DSRL_ACTOR_CHECKPOINT:?Set DSRL_ACTOR_CHECKPOINT to your local path}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
UNISTEER_TRAIN_SERVER_URL="${UNISTEER_TRAIN_SERVER_URL:-http://127.0.0.1:9200}"
ROLLOUT_UPLOAD_URI_PREFIX="${ROLLOUT_UPLOAD_URI_PREFIX:-https://storage.example.invalid/checkpoints}"
ROLLOUT_TRAIN_DIR_PREFIX="${ROLLOUT_TRAIN_DIR_PREFIX:?Set ROLLOUT_TRAIN_DIR_PREFIX to your local path}"
ROLLOUT_AZCOPY_EXCLUDE_REGEX="${ROLLOUT_AZCOPY_EXCLUDE_REGEX:-(^|.*/)images/.*;(^|.*/)(base|wrist)\\.mp4$}"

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
export ROLLOUT_AZCOPY_EXCLUDE_REGEX
cd "$PROJECT_ROOT"

if [[ "$USE_UV" == "true" ]]; then
  PYTHON_CMD=(uv run python)
else
  PYTHON_CMD=("$PYTHON_BIN")
fi

CMD=(
  "${PYTHON_CMD[@]}"
  -m src.tool.inference_server
  --config "$CONFIG_PATH"
  --checkpoint "$BASE_POLICY_CHECKPOINT"
  --dsrl_actor_checkpoint "$DSRL_ACTOR_CHECKPOINT"
  --host "$HOST"
  --port "$PORT"
  --unisteer_train_server_url "$UNISTEER_TRAIN_SERVER_URL"
)

if [[ -n "$ROLLOUT_UPLOAD_URI_PREFIX" ]]; then
  CMD+=(--rollout_upload_uri_prefix "$ROLLOUT_UPLOAD_URI_PREFIX")
fi
if [[ -n "$ROLLOUT_TRAIN_DIR_PREFIX" ]]; then
  CMD+=(--rollout_train_dir_prefix "$ROLLOUT_TRAIN_DIR_PREFIX")
fi

exec "${CMD[@]}"