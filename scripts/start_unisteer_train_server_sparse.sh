#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
USE_UV="${USE_UV:-true}"
PYTHON_BIN="${PYTHON_BIN:-python}"
CONFIG_PATH="${CONFIG_PATH:-$PROJECT_ROOT/config/online_unisteer_openpi_pi05_sparse_template.yaml}"
BASE_POLICY_CHECKPOINT="${BASE_POLICY_CHECKPOINT:?Set BASE_POLICY_CHECKPOINT to your local path}"
DSRL_INIT_CKPT="${DSRL_INIT_CKPT:?Set DSRL_INIT_CKPT to your local path}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-9200}"
AUTO_TRAIN="${AUTO_TRAIN:-true}"
INFER_SERVER_URL="${INFER_SERVER_URL:-http://127.0.0.1:8000}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:?Set CHECKPOINT_DIR to your local path}"
CKPT_URI_PREFIX="${CKPT_URI_PREFIX:-https://storage.example.invalid/checkpoints}"
CKPT_LOCAL_PREFIX="${CKPT_LOCAL_PREFIX:?Set CKPT_LOCAL_PREFIX to your local path}"

if [[ -z "$BASE_POLICY_CHECKPOINT" ]]; then
  echo "BASE_POLICY_CHECKPOINT is required" >&2
  exit 2
fi

cd "$PROJECT_ROOT"

if [[ "$USE_UV" == "true" ]]; then
  PYTHON_CMD=(uv run python)
else
  PYTHON_CMD=("$PYTHON_BIN")
fi

CMD=(
  "${PYTHON_CMD[@]}"
  -m src.tool.unisteer_train_server
  --config "$CONFIG_PATH"
  --base_checkpoint "$BASE_POLICY_CHECKPOINT"
  --host "$HOST"
  --port "$PORT"
  --checkpoint_dir "$CHECKPOINT_DIR"
  --auto_train "$AUTO_TRAIN"
)

if [[ -n "$DSRL_INIT_CKPT" ]]; then
  CMD+=(--dsrl_checkpoint "$DSRL_INIT_CKPT")
fi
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
