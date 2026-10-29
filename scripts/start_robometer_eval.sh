#!/usr/bin/env bash
set -euo pipefail

ROBOMETER_REPO="${ROBOMETER_REPO:-/data/v-junjielu/robometer}"
ROBOMETER_MODEL="${ROBOMETER_MODEL:-/data/v-junjielu/models/Robometer-4B}"
ROBOMETER_HOST="${ROBOMETER_HOST:-0.0.0.0}"
ROBOMETER_PORT="${ROBOMETER_PORT:-8001}"

cd "$ROBOMETER_REPO"
uv run python robometer/evals/eval_server.py \
  model_path="$ROBOMETER_MODEL" \
  server_url="$ROBOMETER_HOST" \
  server_port="$ROBOMETER_PORT"
