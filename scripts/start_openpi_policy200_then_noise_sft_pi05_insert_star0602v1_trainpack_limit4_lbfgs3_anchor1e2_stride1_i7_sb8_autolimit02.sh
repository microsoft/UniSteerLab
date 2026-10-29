#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
POLICY_SFT_CONFIG="${POLICY_SFT_CONFIG:-$PROJECT_ROOT/config/offline_policy_sft_pi05_insert_star0602v1_trainpack_step200_for_noise_limit4_i7_sb8_autolimit02.yaml}"
NOISE_SFT_CONFIG="${NOISE_SFT_CONFIG:-$PROJECT_ROOT/config/offline_noise_sft_openpi_pi05_insert_star0602v1_trainpack_policy200_limit4_lbfgs3_anchor1e2_stride1_i7_sb8_autolimit02.yaml}"
DATA_ROOT="${DATA_ROOT:?Set DATA_ROOT to your local path}"
RUN_NAME="${RUN_NAME:-openpi_noise_sft_pi05_insert_star0602v1_trainpack_policy200_limit4_lbfgs3_anchor1e2_stride1_i7_sb8_autolimit02_b128_u1m}"
TARGET_ROOT="${TARGET_ROOT:?Set TARGET_ROOT to your local path}"
BOOTSTRAP_CKPT="${BOOTSTRAP_CKPT:?Set BOOTSTRAP_CKPT to your local path}"
ACTOR_OUTPUT="${ACTOR_OUTPUT:?Set ACTOR_OUTPUT to your local path}"
NPROC_PER_NODE="${NPROC_PER_NODE:-$(nvidia-smi -L | wc -l)}"
NUM_UPDATES="${NUM_UPDATES:-1000000}"
BATCH_SIZE="${BATCH_SIZE:-128}"
NUM_WORKERS="${NUM_WORKERS:-4}"
LOG_EVERY="${LOG_EVERY:-20}"

cd "${PROJECT_ROOT}"
mkdir -p "$(dirname "${BOOTSTRAP_CKPT}")"
mkdir -p "${TARGET_ROOT}"

uv run python -m src.tool.noise_sft   --policy_sft_config "${POLICY_SFT_CONFIG}"   --noise_sft_config "${NOISE_SFT_CONFIG}"   --data_root "${DATA_ROOT}"   --device cuda:0   --bootstrap_device cpu   --nproc_per_node "${NPROC_PER_NODE}"   --num_updates "${NUM_UPDATES}"   --batch_size "${BATCH_SIZE}"   --num_workers "${NUM_WORKERS}"   --log_every "${LOG_EVERY}"   --target_root "${TARGET_ROOT}"   --bootstrap_dsrl_checkpoint "${BOOTSTRAP_CKPT}"   --actor_output "${ACTOR_OUTPUT}"
