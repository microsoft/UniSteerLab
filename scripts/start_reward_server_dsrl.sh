PYTHON_BIN=/path/to/miniconda3/envs/openpi0/bin/python

REWARD_HOST=0.0.0.0
REWARD_PORT=9101
REWARD_RESULT_ROOT=./reward_jobs

ROBOMETER_EVAL_URL=http://127.0.0.1:8001
ROBOMETER_EVAL_ENDPOINT=/evaluate_batch_npy
ROBOMETER_FFMPEG_BIN=/path/to/miniconda3/envs/openpi0/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2
ROBOMETER_MAX_FRAMES_PER_REQUEST=196

REWARD_MODE=delta_progress
SUCCESS_THRESHOLD=0.8
MIN_SUCCESS_FRAMES=1
SUCCESS_DETECTION_MODE=consecutive
SUCCESS_WINDOW_SIZE=2

$PYTHON_BIN -m src.tool.reward_server \
  --backend robometer_eval \
  --robometer_eval_url "$ROBOMETER_EVAL_URL" \
  --robometer_eval_endpoint "$ROBOMETER_EVAL_ENDPOINT" \
  --robometer_ffmpeg_bin "$ROBOMETER_FFMPEG_BIN" \
  --robometer_max_frames_per_request "$ROBOMETER_MAX_FRAMES_PER_REQUEST" \
  --host "$REWARD_HOST" \
  --port "$REWARD_PORT" \
  --result_root "$REWARD_RESULT_ROOT" \
  --reward_mode "$REWARD_MODE" \
  --success_threshold "$SUCCESS_THRESHOLD" \
  --min_success_frames "$MIN_SUCCESS_FRAMES" \
  --success_detection_mode "$SUCCESS_DETECTION_MODE" \
  --success_window_size "$SUCCESS_WINDOW_SIZE"
