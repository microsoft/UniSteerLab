# Real-robot NSL-SAC

Select `dsrl.trainer: nsl_sac` using
`config/online_nsl_sac_openpi_pi05_insert_hard0802.yaml`.
The existing DSRL server, infer server, model/human partition and trajectory format are reused.
The default `dsrl` trainer and the independent AWR trainer retain their existing losses.

## Training semantics

- Train on completed model episodes. Human segments are reported but not ingested into SAC.
- Success gives terminal reward 1; all other rewards are 0. Reset is failure, including when `success=true`.
- Discount is 0.99 per chunk. Both successful and failed episode ends have mask 0.
- Success/failure replay sampling is 50/50. Both sides must be present before updating.
- Critic loss is the sum of the two TD MSEs plus 0.5 times the sum of the two MC-return MSEs. Targets use min twin-Q without entropy backup.
- Actor loss is `mean(alpha * log_prob - min(Q1,Q2))`; log-prob is averaged over noise dimensions and includes tanh and scale corrections.
- Alpha uses softplus, initially 0.006, target entropy 0.5 and Adam LR 3e-4. Actor/critic use AdamW LR 1e-5/2e-5, betas (0.9,0.95), weight decay 0.01 and gradient clip 1.
- The real-robot pixel/state actor and pixel/state twin-Q architectures are retained. The new configuration disables image augmentation for this comparison.
- Before any actor update, rollout bypasses the actor and samples unbounded standard Gaussian noise. Training samples are bounded from the first update; subsequent rollout uses `limit * tanh(Gaussian)`, default limit 1. Historical Gaussian noise is never clipped in replay.
- Prediction remains 50 steps, execution/replanning 10 steps, with one 32D noise repeated over the prediction horizon.

Every newly ingested chunk adds `critic_update_ratio / batch_size` critic updates to the budget. The defaults are 20/256. The actor and alpha update on cumulative critic steps 0,2,4,... . Each critic optimizer step updates both Q networks. Fractional budget and the update phase persist across rounds/checkpoints. For 2,560 new chunks this gives 200 critic and 100 actor updates. Simulator batch 2,048 gives eight times fewer optimizer steps for the same new data, so these settings do not match optimizer counts.

Full checkpoints contain replay, optimizers, target Q, temperature, counters, unused budget and Torch/replay RNG. Even a failure-only round saves its data and budget. Use only an NSL-SAC full checkpoint to resume NSL-SAC; a legacy DSRL/AWR training checkpoint is not interchangeable. Keep bootstrap directory restoration disabled when resuming a full checkpoint to avoid ingesting old episodes again.

## Launch using the existing scripts

Set these variables in both terminals, using the base checkpoint and normalization appropriate to your task. The example config retains the current Insert Hard data/statistics paths.

```bash
cd /path/to/ebai/unisteer_plus_latest
export PYTHON_BIN="$PWD/.venv/bin/python"
export CONFIG_PATH="$PWD/config/online_nsl_sac_openpi_pi05_insert_hard0802.yaml"
export BASE_POLICY_CHECKPOINT=/path/to/your/base_policy.pt
export CHECKPOINT_DIR=/path/to/exp_pi/openpi_nsl_sac_pi05_insert_hard/checkpoint
export DSRL_INIT_CKPT=/path/to/exp_pi/openpi_nsl_sac_pi05_insert_hard/init.pt
export DSRL_ACTOR_CHECKPOINT="$DSRL_INIT_CKPT"
export AWR_TRAIN_SERVER_URL=""
```

Create the fresh initialization **once**, then load that same checkpoint in both services:

```bash
"$PYTHON_BIN" -m src.tool.bootstrap_dsrl_actor_checkpoint \
  --config "$CONFIG_PATH" --output "$DSRL_INIT_CKPT" --device cpu
```

Train terminal:

```bash
bash scripts/start_dsrl_train_server.sh
```

Infer terminal (the existing URL option name is reused to route model/human segments):

```bash
UNISTEER_TRAIN_SERVER_URL=http://127.0.0.1:9200 \
  bash scripts/start_infer_server_dsrl.sh
```

For separate machines, set the existing checkpoint/rollout URI prefixes and reachable service URLs. Continue saving failed trajectories. To resume, point both checkpoint variables to the saved full NSL-SAC checkpoint and do not rerun bootstrap.

Per-update metrics and plots use the existing `checkpoint_dir/rl_metrics/` artifacts. Logs include actual actor/critic/alpha counts, TD/MC losses, entropy, alpha, Q values, replay sizes and pending budget.

## Local checks

```bash
OMP_NUM_THREADS=2 .venv/bin/python -m src.debug.smoke_nsl_sac
OMP_NUM_THREADS=2 .venv/bin/python -m src.debug.smoke_unisteer_pipeline --config config/debug_unisteer_pipeline_smoke.yaml
```

The SAC smoke compares against pure loss/sampling functions from the local simulator repository, checks binary model episodes and reset failures, budget/resume equivalence, inference checkpoint loading, and infer-side segment routing. It uses synthetic observations, not a real robot or VLA checkpoint.
