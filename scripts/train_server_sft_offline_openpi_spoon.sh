CONFIG_PATH="${1:-}"

if [ -z "${CONFIG_PATH}" ]; then
  echo "Usage: bash train_server_sft_offline_openpi_spoon.sh <config_path>"
  exit 1
fi

uv run python -m src.tool.train_server --config "${CONFIG_PATH}"
