#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG_PATH="${CONFIG_PATH:-$PROJECT_ROOT/config/offline_policy_sft_pi05_insert_star0602v1_trainpack_step25000_stride1.yaml}"

cd "$PROJECT_ROOT"
uv run python -m src.tool.train_server --config "$CONFIG_PATH"
