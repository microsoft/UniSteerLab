# Real-robot NSL-PPO

Implementation: `src/trainer/PPOTrainer.py`. Configuration:
`config/online_nsl_ppo_openpi_pi05_insert_hard0802.yaml`.

This implements the simulator's **fresh_on_policy** route. It is distinct from its older success/failure split-replay PPO experiments. Existing DSRL, NSL-SAC and AWR keep their own training paths. No controller code or request/response protocol changes are required.

## Algorithm and defaults

| Setting | Value |
|---|---|
| Actor | Existing pixel/state unsquashed Gaussian actor, 4×512 MLP |
| Value | State-only 4×512 distributional value, 16 bins over [0,1] |
| Initial noise distribution | Exactly N(0,I); sample the actor directly |
| Subsequent noise | Unbounded Gaussian; no tanh or noise clipping |
| Prediction / execution | 50 / 10 steps, 32D noise repeated over 50 steps |
| Reward | Terminal success 1, everything else 0; reset is failure |
| Discount / GAE lambda | 0.99 per chunk / 0.95 |
| Value target | Discounted Monte Carlo return |
| Actor advantage | GAE, normalized over the complete round, clipped to [-3,3] |
| PPO ratio | Joint log-probability, summed over all 32 noise dimensions |
| PPO clip / log-ratio bound | 0.2 / 20 |
| Entropy | Mean per dimension, coefficient 0.01 |
| Reference KL | Mean per dimension KL(current Gaussian || N(0,I)), coefficient 0.005 |
| Actor / value LR | 1e-5 / 2e-5 |
| Optimizer | AdamW, betas (0.9,0.95), eps 1e-8, weight decay 0.01 |
| Gradient clipping | Norm 1.0 |
| Minibatch size / update epochs | 256 / 2 |
| Actor image augmentation / dropout | Disabled |

All completed model episodes from the current round enter training. Human inverse targets do not. A model segment ending in intervention remains a failed episode under the existing segment rules. A round containing only successes or only failures can update; there is no split-replay readiness gate.

Before any optimization, compute old log-probabilities and values using the current, unchanged behavior policy. Prepare GAE and MC returns once. Keep these tensors fixed across all minibatches. Each update epoch shuffles the complete round and visits every chunk once without replacement, including the final smaller minibatch. Each minibatch updates actor and value once. Thus C chunks yield `ppo_update_epochs * ceil(C / batch_size)` actor updates and the same number of value updates. For C=2,560 the defaults give 20 actor + 20 value updates. This is not the SAC/AWR ratio-based update budget.

The initial reference Gaussian is fixed for regularization. The old behavior policy changes between rounds and is used in the PPO ratio. They are different objects. Value fitting uses MC returns, not GAE+V, matching the simulator implementation.

## Exact-input check without controller changes

The controller already saves state and source noise in `dsrl_episode.msgpack`, and primary/wrist images in the trajectory. Its frame remapping can select a neighboring frame after trimming, and the camera snapshots are not necessarily atomic. Recomputing a log-probability from an arbitrary saved frame would not establish on-policy correctness.

`src/tool/ppo_rollout.py` therefore stores a small inference receipt per PPO action request in the **local** `INFERENCE_CACHE_DIR/ppo_receipts/` directory. It records:

- SHA-256 of the actual actor pixels and state;
- joint behavior log-probability, sampling temperature and deterministic flag;
- checkpoint policy ID and actor update count.

The receipt key hashes the state and source noise already returned to the controller. No images or full observations are duplicated. At `/rollout_complete`, the infer server attaches each receipt to its existing sidecar step **before** segment slicing and upload/SCP. Segment slicing retains these fields. The train server reconstructs observations through the normal trajectory reader, checks both cameras/state against the digest, verifies the policy ID, and checks recomputed old log-probability against the receipt (atol 1e-3, rtol 1e-5 for batch/device roundoff).

A mismatch is an error identifying the episode/chunk, not a silently substituted observation. Old datasets without receipts cannot train this on-policy mode. Collect with stochastic sampling at temperature 1; deterministic evaluation data is rejected for training. Keep the receipt directory until rollout completion/retry succeeds. For separate infer/train machines, receipts travel inside the normal uploaded sidecar; the cache itself need not be shared.

This assumes the existing synchronous collect → update → reload workflow. The frozen base policy and preprocessing must remain unchanged within that workflow. No new controller state machine is introduced.

## Round lifecycle and recovery

1. Read and validate all model episodes from `/rollout_complete`.
2. Freeze the numerical old log-probabilities, GAE and returns; update actor/value.
3. Clear current-round data and record consumed round/episode IDs.
4. Atomically save the full checkpoint, then write metric plots and notify infer reload.

Checkpoints contain actor/value, both optimizers, policy ID, update counter, consumed IDs, shuffle RNG and Torch CPU/CUDA RNG. Inference and training must load the **same** initial or resumed checkpoint. A repeated completed round performs zero updates, including after checkpoint restore. Relabeling the same consumed episodes with a new round ID is rejected.

Checkpoints are saved at round boundaries. They do not support mid-minibatch continuation. If an in-process update fails partway, further updates/saving are rejected until the last completed checkpoint is reloaded; recollect or retry the uncommitted round with its matching behavior checkpoint. Historical replay bootstrap, `/add_episode`, `/add_transition` and arbitrary `/train_step` are not PPO training entry points.

## Launch

Use the existing DSRL scripts, selecting the PPO config. Supply the correct base policy checkpoint and verify task normalization paths in the config.

```bash
cd /path/to/ebai/unisteer_plus_latest
export PYTHON_BIN="$PWD/.venv/bin/python"
export CONFIG_PATH="$PWD/config/online_nsl_ppo_openpi_pi05_insert_hard0802.yaml"
export BASE_POLICY_CHECKPOINT=/path/to/base_policy.pt
export CHECKPOINT_DIR=/path/to/exp_pi/openpi_nsl_ppo_pi05_insert_hard/checkpoint
export DSRL_INIT_CKPT=/path/to/exp_pi/openpi_nsl_ppo_pi05_insert_hard/init.pt
export DSRL_ACTOR_CHECKPOINT="$DSRL_INIT_CKPT"
export INFERENCE_CACHE_DIR="$PWD/.cache/inference"
export AWR_TRAIN_SERVER_URL=""

# Fresh run only: create once, share the resulting checkpoint with both services.
"$PYTHON_BIN" -m src.tool.bootstrap_dsrl_actor_checkpoint \
  --config "$CONFIG_PATH" --output "$DSRL_INIT_CKPT" --device cpu

# Train terminal:
bash scripts/start_dsrl_train_server.sh

# Infer terminal, with the same environment variables:
UNISTEER_TRAIN_SERVER_URL=http://127.0.0.1:9200 \
  bash scripts/start_infer_server_dsrl.sh
```

On separate machines, configure the existing checkpoint/rollout URI or SCP transport. For resume, point both checkpoint variables at the saved full PPO checkpoint and do not recreate the initialization. The existing URL name routes model/human segments; it does not select the UniSteer loss.

## Validation and diagnostics

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python -m src.debug.smoke_nsl_ppo
```

The CPU smoke checks simulator GAE/reference-KL parity, joint Gaussian density and clipped-surrogate gradients, fixed targets, no-replacement coverage, last minibatches, success-only/failure-only rounds, exact-input mismatch rejection, checkpoint continuation, and duplicate rounds. An end-to-end synthetic test exercises the actual infer handlers, receipt attachment, model/human slicing, primary/wrist NPY loading and train server; only the VLA is mocked. This is not a real-robot or real-VLA rollout test.

Per-minibatch metrics use the existing `checkpoint_dir/rl_metrics/` CSV/summary/SVG artifacts: policy/value loss, value MSE, entropy, reference KL, approximate behavior KL, ratio, clipping fraction, noise mean/std, gradients and actual update counts. `ratio_update0_abs_delta` should be close to zero before the first update. Inspect KL, clipping fraction, std and return/SR together; actor loss alone is not a policy-quality measure.

Implementation record: added independent PPO math and round trainer, added compact inference receipts, extended existing binary-episode reading and checkpoint loading, and added the fresh PPO configuration and smoke. The controller, base-policy training and existing SAC/AWR losses are unchanged.
