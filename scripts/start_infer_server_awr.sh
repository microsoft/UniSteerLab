#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STORAGE_LOCAL_ROOT="${STORAGE_LOCAL_ROOT:?Set STORAGE_LOCAL_ROOT to your local path}"
STORAGE_URI_ROOT="${STORAGE_URI_ROOT:-https://storage.example.invalid/checkpoints}"
AWR_RUN_NAME="${AWR_RUN_NAME:-openpi_awr_pi05_sim_value_from_init}"
PYTHON_BIN="${PYTHON_BIN:-$PROJECT_ROOT/.venv/bin/python}"
CONFIG_PATH="${CONFIG_PATH:-$PROJECT_ROOT/config/online_awr_openpi_pi05_sim_value.yaml}"
BASE_POLICY_CHECKPOINT="${BASE_POLICY_CHECKPOINT:?Set BASE_POLICY_CHECKPOINT to your local path}"
AWR_ACTOR_CHECKPOINT="${AWR_ACTOR_CHECKPOINT:?Set AWR_ACTOR_CHECKPOINT to your local path}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
AWR_TRAIN_SERVER_URL="${AWR_TRAIN_SERVER_URL:-http://127.0.0.1:9300}"
ROLLOUT_UPLOAD_URI_PREFIX="${ROLLOUT_UPLOAD_URI_PREFIX:-$STORAGE_URI_ROOT/${AWR_RUN_NAME}_rollouts/}"
ROLLOUT_TRAIN_DIR_PREFIX="${ROLLOUT_TRAIN_DIR_PREFIX:-$STORAGE_LOCAL_ROOT/${AWR_RUN_NAME}_rollouts/}"
ROLLOUT_AZCOPY_EXCLUDE_REGEX="${ROLLOUT_AZCOPY_EXCLUDE_REGEX:-(^|.*/)images/.*;(^|.*/)(base|wrist)\\.mp4$}"
INFERENCE_CACHE_DIR="${INFERENCE_CACHE_DIR:-$PROJECT_ROOT/.cache/inference}"

for required_path in "$PYTHON_BIN" "$CONFIG_PATH" "$BASE_POLICY_CHECKPOINT" "$AWR_ACTOR_CHECKPOINT"; do
  if [[ ! -e "$required_path" ]]; then
    echo "Required path does not exist: $required_path" >&2
    exit 2
  fi
done

unset UNISTEER_TRAIN_SERVER_URL
export INFERENCE_CACHE_DIR
export ROLLOUT_AZCOPY_EXCLUDE_REGEX
cd "$PROJECT_ROOT"

CMD=(
  "$PYTHON_BIN"
  -m src.tool.inference_server
  --config "$CONFIG_PATH"
  --checkpoint "$BASE_POLICY_CHECKPOINT"
  --dsrl_actor_checkpoint "$AWR_ACTOR_CHECKPOINT"
  --host "$HOST"
  --port "$PORT"
  --awr_train_server_url "$AWR_TRAIN_SERVER_URL"
)

if [[ -n "$ROLLOUT_UPLOAD_URI_PREFIX" ]]; then
  CMD+=(--rollout_upload_uri_prefix "$ROLLOUT_UPLOAD_URI_PREFIX")
fi
if [[ -n "$ROLLOUT_TRAIN_DIR_PREFIX" ]]; then
  CMD+=(--rollout_train_dir_prefix "$ROLLOUT_TRAIN_DIR_PREFIX")
fi

exec "${CMD[@]}"
