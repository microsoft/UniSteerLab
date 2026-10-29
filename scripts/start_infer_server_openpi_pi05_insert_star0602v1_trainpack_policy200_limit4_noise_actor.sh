#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UV_BIN="${UV_BIN:-uv}"

CONFIG_PATH="${CONFIG_PATH:-$PROJECT_ROOT/config/offline_noise_sft_openpi_pi05_insert_star0602v1_trainpack_policy200_limit4_lbfgs3_anchor1e2_stride1.yaml}"
BASE_POLICY_CHECKPOINT="${BASE_POLICY_CHECKPOINT:?Set BASE_POLICY_CHECKPOINT to your local path}"
DSRL_ACTOR_CHECKPOINT="${DSRL_ACTOR_CHECKPOINT:?Set DSRL_ACTOR_CHECKPOINT to your local path}"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-18000}"
TRAIN_SERVER_URL="${TRAIN_SERVER_URL:-}"

cd "$PROJECT_ROOT"

CMD=(
  "$UV_BIN"
  run
  python
  -m
  src.tool.inference_server
  --config "$CONFIG_PATH"
  --checkpoint "$BASE_POLICY_CHECKPOINT"
  --dsrl_actor_checkpoint "$DSRL_ACTOR_CHECKPOINT"
  --host "$HOST"
  --port "$PORT"
)

if [[ -n "$TRAIN_SERVER_URL" ]]; then
  CMD+=(--train_server_url "$TRAIN_SERVER_URL")
fi

echo "Starting OpenPI pi05 inference server with tested trainpack policy200+limit4 noise actor"
echo "  config: $CONFIG_PATH"
echo "  base policy: $BASE_POLICY_CHECKPOINT"
echo "  noise actor: $DSRL_ACTOR_CHECKPOINT"
echo "  endpoints:"
echo "    /act           -> original policy actor"
echo "    /act_dsrl_full -> DSRL noise actor + OpenPI decode"
echo "  url: http://$HOST:$PORT"

exec "${CMD[@]}"
