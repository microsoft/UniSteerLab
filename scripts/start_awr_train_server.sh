#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STORAGE_LOCAL_ROOT="${STORAGE_LOCAL_ROOT:?Set STORAGE_LOCAL_ROOT to your local path}"
STORAGE_URI_ROOT="${STORAGE_URI_ROOT:-https://storage.example.invalid/checkpoints}"
AWR_RUN_NAME="${AWR_RUN_NAME:-openpi_awr_pi05_insert_hard}"
PYTHON_BIN="${PYTHON_BIN:-$PROJECT_ROOT/.venv/bin/python}"
CONFIG_PATH="${CONFIG_PATH:-$PROJECT_ROOT/config/online_awr_openpi_pi05_insert_hard0802.yaml}"
BASE_POLICY_CHECKPOINT="${BASE_POLICY_CHECKPOINT:?Set BASE_POLICY_CHECKPOINT to your local path}"
ACTOR_INIT_CHECKPOINT="${ACTOR_INIT_CHECKPOINT:?Set ACTOR_INIT_CHECKPOINT to your local path}"
AWR_RESUME_CHECKPOINT="${AWR_RESUME_CHECKPOINT:-}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-9300}"
AUTO_TRAIN="${AUTO_TRAIN:-true}"
INFER_SERVER_URL="${INFER_SERVER_URL:-http://127.0.0.1:8000}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-$STORAGE_LOCAL_ROOT/$AWR_RUN_NAME}"
CKPT_LOCAL_PREFIX="${CKPT_LOCAL_PREFIX:-$STORAGE_LOCAL_ROOT/$AWR_RUN_NAME}"
CKPT_URI_PREFIX="${CKPT_URI_PREFIX:-$STORAGE_URI_ROOT/$AWR_RUN_NAME}"

for required_path in "$PYTHON_BIN" "$CONFIG_PATH" "$BASE_POLICY_CHECKPOINT" "$ACTOR_INIT_CHECKPOINT"; do
  if [[ ! -e "$required_path" ]]; then
    echo "Required path does not exist: $required_path" >&2
    exit 2
  fi
done

cd "$PROJECT_ROOT"

CMD=(
  "$PYTHON_BIN"
  -m src.tool.awr_train_server
  --config "$CONFIG_PATH"
  --base_checkpoint "$BASE_POLICY_CHECKPOINT"
  --actor_checkpoint "$ACTOR_INIT_CHECKPOINT"
  --host "$HOST"
  --port "$PORT"
  --checkpoint_dir "$CHECKPOINT_DIR"
  --auto_train "$AUTO_TRAIN"
  --infer_server_url "$INFER_SERVER_URL"
)

if [[ -n "$AWR_RESUME_CHECKPOINT" ]]; then
  CMD+=(--awr_checkpoint "$AWR_RESUME_CHECKPOINT")
fi
if [[ -n "$CKPT_LOCAL_PREFIX" ]]; then
  CMD+=(--ckpt_local_prefix "$CKPT_LOCAL_PREFIX")
fi
if [[ -n "$CKPT_URI_PREFIX" ]]; then
  CMD+=(--ckpt_uri_prefix "$CKPT_URI_PREFIX")
fi

exec "${CMD[@]}"
