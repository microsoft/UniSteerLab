# Real-robot NSL

Follow the [CPU setup](../README.md#real-robot-learner-on-cpu) and run commands from `real_robot`. The training API consumes complete episodes. Your collector handles the robot connection and motion commands.

Before enabling motion, verify the camera order, action units and coordinate frames with actuators disabled. Enforce workspace, joint and speed limits in the controller and provide an independent emergency stop. Noise limits do not bound physical motion.

For online collection, follow [two-machine training](#two-machine-training). For a new generator, start with [supervised fine-tuning](#supervised-fine-tuning).

## Model and dependency guidance

The LeRobot versions used by the NSL learners constrain Transformers to versions
with [known advisories](https://github.com/advisories/GHSA-x9r9-c232-4q39).
Use only reviewed local model, tokenizer, and processor assets. After staging
them, set `HF_HUB_OFFLINE=1` for training and inference. Do not use these
environments to serve arbitrary models. Review dependency alerts before
deployment; offline mode does not patch the dependencies.

## Choose a learner

| Algorithm | Collection and updates |
| --- | --- |
| `awr` | Regress the noise actor on successes and fit the value model on both outcomes. Optional human demonstrations are inverted under the same frozen generator. |
| `ppo` | Use fresh stochastic samples at temperature 1. Record the identity, observation digest and joint log probability of the collecting policy. Update for two epochs and discard the batch. |
| `sac` | Collect from the standard Gaussian before the first actor update. Subsequent samples use `5.0 * tanh(x)` by default. Train twin critics with a fractional update budget and a delayed actor. |

For SAC, `dsrl.noise_action_limit` scales the actor’s tanh output. Enforce motion limits separately in the robot controller. When resuming, match the noise limit stored in the checkpoint.

## 1. Select a frozen policy and initialize the learner

The examples use SmolVLA. Skip initialization if you already created this checkpoint in the CPU setup. Replace `awr` with `ppo` or `sac` for autonomous collection with those learners.

```bash
python train.py awr --model smolvla --init --output outputs/smolvla-awr-0.pt
```

For π0 or π0.5, choose the matching learner. Use the same `--model` value for SFT, collection and both services.

```bash
python train.py awr --model pi0 --init --output outputs/pi0-awr-0.pt
python train.py awr --model pi05 --init --output outputs/pi05-awr-0.pt
```

The default is `pi05`. Use `--device cpu` for CPU-only training. Initialization and training on recorded model decisions require no VLA weights. Use the same model, algorithm and settings when collecting and resuming. Each learner checkpoint can contain real observations in replay. Keep it private.

| Setting | SmolVLA | π0 and π0.5 |
| --- | --- | --- |
| Default frozen checkpoint | `assets/smolvla` | `assets/pi0` or `assets/pi05` |
| State width with 7-D proprioception | 967 | 2,055 |
| State and action normalization | Mean and standard deviation | Quantiles with task-specific `piper_stack` overrides |
| AWR inverse target | First inferred noise vector | Mean over the first ten inferred vectors |

All three models use a 32-dimensional noise sample repeated across the full 50-step horizon. The collector replans after ten controls. Keep the decoder length equal to the trained chunk size. The actor state concatenates seven raw proprioceptive coordinates with the last valid prefix hidden state (960 features for SmolVLA, 2,048 for π0 and π0.5). Keep separate learner checkpoints and replay for each backbone and frozen policy.

## 2. Configure the collector

For SmolVLA, supply a local LeRobot directory with `config.json` and `model.safetensors`, or a trusted native training `.pt` with `policy_config` and `model`. The adapter loads the full policy strictly and freezes its parameters. Supply the matching SmolVLM configuration and tokenizer assets through the checkpoint's `vlm_model_name` or a local override. Use absolute actions, two ordered RGB cameras (primary then wrist), and a policy trained for the robot's observation and action coordinates. Aloha conversion and RTC are unsupported.

Use a dedicated, trusted checkpoint directory. In-process policy reloads accept only siblings of the configured checkpoint, without symlinks for the checkpoint, configuration or weights. To switch directories, restart with the new configuration. PyTorch loads use `weights_only=True`. Older AWR/SAC snapshots containing pickled NumPy replay or deques are incompatible; start a fresh run rather than disabling restricted loading.

The [SmolVLA preset](../real_robot/configs/models/smolvla.yaml) is merged over the algorithm template. For custom paths, save an override such as `local.yaml` and pass `--config local.yaml` to the CLI and `config="local.yaml"` to `load_learner_config`. Overrides apply last.

```yaml
policy_type: smolvla
inference_checkpoint_path: assets/smolvla
smolvla:
  vlm_model_name: assets/smolvlm
data:
  finetune:
    stats_data_path: assets/stats
```

For π0 and π0.5 set `inference_checkpoint_path`, `openpi_tokenizer_path` and `data.finetune.stats_data_path`. Use a complete LeRobot policy directory with `config.json` and `model.safetensors` or a trusted native training checkpoint. The directory loader rejects missing and unexpected weights after LeRobot key conversion. Review `overwrite_stats` against your checkpoint.

All three models need the training statistics file `dataset_statistics_train.json` in the configured statistics directory. SmolVLA defaults to `mean` and `std` arrays under both `proprio` and `action`. The collector and AWR demonstration inversion must use the same normalization.

The following Python interface is intended for an existing data collector. Load the learner once per round. For each decision, pass batched uint8 RGB tensors of shape `[1, 3, 224, 224]`, a physical pose and gripper tensor of shape `[1, 7]`, and a one-element instruction list.

```python
from nsl_robot.config import load_learner_config
from nsl_robot.agent.inference_agent import InferenceAgent
from nsl_robot.rounds import make_trainer, predict_chunk, save_episode

cfg = load_learner_config("awr", model="smolvla")
agent = InferenceAgent(cfg)
learner = make_trainer(cfg, "outputs/smolvla-awr-0.pt")

def decide(primary, wrist, proprio, instruction):
    return predict_chunk(
        agent, learner, image=primary, image_wrist=wrist,
        proprio=proprio, task_description=[instruction],
    )

def finish_episode(records, success, destination):
    save_episode(destination, records, success=success)
```

`decide` returns predicted actions and a matching record. Keep one record per executed decision, in time order, and supply the completed episode's boolean success label. Reuse the record that generated the action. Resampling would break the observation–noise pairing. Use a new `.npz` file for each episode.

For existing logs, `--episodes` also accepts controller directories containing `meta.json`, `primary.npy`, `wrist.npy` and `dsrl_episode.msgpack`. Camera files hold uint8 RGB arrays in TCHW or THWC order. For [UniSteer recordings](#unisteer-collectors-and-human-takeovers), pass the original directory or its parent to `--episodes`. Metadata requires a boolean `success` and optionally `is_reset`. The MessagePack object contains a unique `request_id` and a `steps` list. Each step has an increasing `step_index`, the stored actor `state`, and the sampled `noise_action`. PPO also requires a `ppo` receipt on each step. Never infer missing behavior probabilities from a newer policy.

## 3. Update and resume

```bash
python train.py awr --model smolvla --resume outputs/smolvla-awr-0.pt --round-id round-001 \
  --episodes data/success.npz data/failure.npz --output outputs/smolvla-awr-1.pt
```

Use the new checkpoint for the next collection and resume from it at the next update. AWR waits for both outcomes. SAC requires ready replay and a sufficient update budget. The CLI saves the new replay state even if the round has no updates. For PPO, always initialize first and resume from the exact checkpoint used to sample that round. Supply stable, unique round and episode IDs. For AWR and SAC, submit each trajectory only once.

## Supervised fine-tuning

[SmolVLA](../real_robot/configs/sft/smolvla.yaml), [π0](../real_robot/configs/sft/pi0.yaml) and [π0.5](../real_robot/configs/sft/pi05.yaml) default to full-parameter SFT. All parameters enter AdamW, including the vision encoder, language model, multimodal projection, action expert and action projections. Only parameters connected to the action loss receive gradients. Training uses FP32 weights and BF16 autocast on CUDA.

Start with a local base policy and tokenizer as described under [collector configuration](#2-configure-the-collector). Supply trusted two-camera [demonstrations](#optional-human-guidance-for-awr) or a directory of trajectories. With `is_human.npy`, SFT uses only human frames and pads each action window within its continuous human segment. It skips model-only recordings in a directory. Without the flags, SFT uses the entire demonstration. The default stride is one frame. π0.5 masks padded actions. SmolVLA repeats the final action and honors an explicit `action_is_pad` batch mask.

```bash
python sft.py --model smolvla --config local.yaml \
  --demos data/demo_1 data/demo_2 --steps 1000 --batch-size 4 \
  --lr 1e-5 --output outputs/smolvla-sft

python sft.py --model pi0 --demos data/demo_1 data/demo_2 \
  --steps 1000 --batch-size 1 --output outputs/pi0-sft

python sft.py --model pi05 --demos data/demo_1 data/demo_2 \
  --steps 1000 --batch-size 1 --output outputs/pi05-sft
```

π0 and π0.5 share the [OpenPI training settings](../real_robot/configs/sft/openpi.yaml) and default to `assets/tokenizer`. Place the LeRobot base policy in `assets/pi0` or `assets/pi05`. π0 passes the normalized continuous state through its state projection at each denoising step. For a YAML-only run, set `init_ckpt`, `data.finetune.data_path` and `log_dir`, then run `python sft.py --config recipe.yaml`. Set `multi_gpu: true` to launch one process per GPU. Set `train_vlm: false` for expert training with a frozen backbone.

`--batch-size` sets the per-device batch size. Set `global_batch_size` in YAML to accumulate gradients across batches. Without that setting an explicit CLI batch size runs one batch per optimizer step. `--lr` sets the peak learning rate of the cosine schedule.

SFT reads `dataset_statistics_train.json` from `data.finetune.stats_data_path` or computes statistics from the supplied demonstrations. The first data directory holds generated statistics. Each data directory caches window metadata. Set `data.finetune.force_regenerate_meta: true` after changing the data.

The run directory defaults to `<output>-run` when `--output` is set. Model snapshots go to `checkpoint/` and resumable AdamW and scheduler snapshots go to `optimizer_checkpoint/`. Configure `save_optimizer_freq` and `save_optimizer_on_final` to control the latter. Reuse the run directory to resume or set `resume_checkpoint_path` to a trusted optimizer snapshot. Model-only snapshots load weights with a fresh optimizer. Use a new export path or omit `--output` to keep only training checkpoints.

Copy the exported directory to the inference host. Set both `inference_checkpoint_path` and `data.finetune.stats_data_path` to that directory in the collector configuration. Keep the tokenizer and normalization settings consistent. Start a new NSL learner when changing the generator.

## Two-machine training

Install the real-robot environment on both hosts. Train owns the optimizer, replay and checkpoints. Infer runs the frozen generator and noise actor alongside the controller. Use one Infer service per Train run. Both listen on loopback.

Use trusted hosts and a private rollout directory. Keep both services on loopback and use SSH forwarding between hosts. Do not expose the ports to a shared network or accept checkpoints or trajectories from untrusted users.

On the training host, start a run with a dedicated output directory.

```bash
python serve.py train ppo --model smolvla --output outputs/ppo
```

Train initializes the learner automatically. To start from a trusted local learner file, add `--resume outputs/initial.pt` on the first launch. Restarting with the same output directory restores the checkpoint in `current.json`. For AWR with human demonstrations or takeovers, configure the same frozen policy, tokenizer and normalization statistics on both hosts. Use the same release on both hosts. File paths may differ. The AWR services compare content hashes for the weights, configuration, local tokenizer files and training statistics. They also compare normalization and decision settings. Use local tokenizer assets for file-level checks. Train loads the policy on the first human segment and reuses it. Allow enough memory on Train for the policy alongside the learner. Model-only rounds, PPO and SAC need the frozen policy only on Infer.

On the inference host, replace `train-host` with the training host's SSH alias and keep the tunnel open. In a second terminal, start Infer with the collector configuration.

```bash
ssh -N -o ExitOnForwardFailure=yes -L localhost:8081:localhost:8081 train-host
```

```bash
python serve.py infer ppo --model smolvla --config local.yaml --root data/rollouts
```

For AWR or SAC, select the same algorithm on both hosts. Pass matching actor and learner overrides via `--config` on each host. Use `--port` to change a listener and `--train-port` to change the forwarded port used by Infer.

### Controller protocol

Send POST requests to `http://localhost:8080`. Keep the controller responsible for execution and motion limits.

| Endpoint | Payload | Response |
| --- | --- | --- |
| `/register_rollout` | Optional JSON request with a `request_id` | Returns the supplied ID or creates one |
| `/act_dsrl_full` | MessagePack with encoded RGB images `o` and `w`, seven float32 values as bytes in `s`, instruction string `t` | MessagePack with row-major float32 `action` bytes and `meta` |
| `/rollout_complete` | JSON with a unique round `request_id`, `trajectory_dir` under `--root` and optional `num_trajectories` | AWR returns HTTP 202 with `status=accepted` and the round ID. Set `wait` to true for a synchronous response with the actor `step` |

Use 224 × 224 RGB images. Persist the exact decoded frames in `primary.npy` and `wrist.npy`. For each executed decision, store its frame index and the returned `meta.state` and `meta.noise_action` in `dsrl_episode.msgpack`. Keep a unique episode ID in each sidecar's `request_id`. Infer stores PPO sampling receipts under `--root/.receipts` and attaches them during transfer.

**Save failed trajectories as well as successes.** Set `save_false_traj: true` on controllers that provide this option. Use `success: false` and `is_reset: false` for ordinary failures. AWR updates the actor on successes and trains the value model on both outcomes. The learner waits for both replay pools to contain data. A completed round can therefore keep the previous actor step.

After closing every episode in a round, submit the round directory once. Each episode's `meta.json` supplies its outcome. A round can also consist of a single episode directory.

```bash
curl --fail-with-body -H 'Content-Type: application/json' \
  -d '{"request_id":"round-001","trajectory_dir":"round-001","num_trajectories":2}' \
  http://localhost:8080/rollout_complete

curl --fail-with-body 'http://localhost:8080/rollout_status?request_id=round-001'
curl --fail-with-body http://localhost:8080/dsrl_actor_status
```

Poll `GET /rollout_status?request_id=…` on Infer until `status` is `completed` and `publication.status` is `ok`. The response includes the loaded `publication.policy_version` and actor `step`. During training, `GET /actor_status` and `GET /dsrl_actor_status` report the last published actor. Start the next collection only after publication. If the status is `failed`, inspect `error` before retrying. An unknown ID returns `unknown`. Train also exposes `GET /status` with the active request ID and a `busy` flag.

AWR uses asynchronous submission by default on `/rollout_complete`. PPO, SAC and the UniSteer `/submit_rollout` endpoint wait for publication by default. Set the JSON field `wait` to `false` for an asynchronous response or `true` to block until synchronization.

Infer and Train communicate over HTTP through the SSH tunnel. The controller and Infer share the local collection directory. Train needs no access to that directory.

1. At startup, Infer calls `POST /actor` on Train to load the current actor and revision.
2. At the end of each round, Infer calls `POST /rollout_complete` with the actor revision in `X-Revision` and an uncompressed ZIP body of at most 8 GiB. Model segments contain decision frames, states, sampled noise and any PPO receipts. Each AWR human segment contains the instruction, all executed actions, decision indices, raw proprioception and RGB images at those indices. Numeric human data travels in `human.safetensors`.
3. Train accepts the upload and updates the learner in the background. It builds action windows within each human segment, then batches decisions across segments for fixed-point inversion. The service and offline trainer use the same batch limit, `dsrl_inverse_sft.sample_batch_size`. Each segment keeps its own terminal reward and returns.
4. After Train commits the checkpoint, Infer fetches the updated actor from `POST /actor` as safetensors inside a MessagePack response. Infer loads it before reporting completion to the controller.

Only one training round can run at a time. A different round submitted while busy receives HTTP 409. After a connection failure, check the round status and retry with the same ID and unchanged files. Train skips duplicate updates and rejects conflicting IDs, stale actor revisions on new rounds and previously trained episodes.

## Optional human guidance for AWR

Add `--human data/demo_1 data/demo_2` to an AWR update. These are successful demonstration directories. Each needs `meta.json` with `success: true`, either `human_collect: true` or all-true `is_human.npy`, an instruction in `task_instruction.txt` or the metadata field `task`, image arrays as above, `action.npy`, and `proprio.npy` or `left_arm_poseuler_arm.npy`. Match all frame counts. The loader supports separate gripper arrays in `gripper_ctrl_smooth.npy` and `left_arm_joint_status.npy`.

Use the same frozen generator, tokenizer and normalization as collection. Set `data.finetune.use_gripper_master` consistently for SFT and inversion. It defaults to true for π0 and π0.5 and false for SmolVLA. Fixed-point inversion uses 16 iterations with a decision stride of ten. Only original views contribute to the human update. The inverse procedure produces noise targets for the same AWR learner.

## UniSteer collectors and human takeovers

For an existing [UniSteer](https://github.com/microsoft/UniSteer) controller, point Infer at the collection root and use the controller's port. Start Train and configure the tunnel as in [two-machine training](#two-machine-training).

```bash
# Train host
python serve.py train awr --model smolvla --config local.yaml --output outputs/awr
# Infer host
python serve.py infer awr --model smolvla --config local.yaml --root data/rollouts --port 8000
```

Use `POST /act_unisteer` with the same MessagePack fields as `/act_dsrl_full`. For the frozen policy alone, `POST /act` returns MessagePack-encoded action bytes. Check the active actor with `GET /actor_status`. Submit the closed directory with `POST /submit_rollout`. The JSON fields match `/rollout_complete`. The path can be absolute or relative to `--root`. Supply a stable `request_id` for retries. By default this endpoint waits for training and actor synchronization.

| File | Contents |
| --- | --- |
| `meta.json` | Boolean `success`, optional boolean `is_reset`, and `task` or a separate `task_instruction.txt` |
| `action.npy`, `proprio.npy` | Aligned executed actions and observations. The alternate pose and gripper files listed above also work. |
| `primary.npy`, `wrist.npy` | RGB frames. NSL converts numbered JPEGs under `images/primary_image_crop/` and `images/wrist_image_crop/` when arrays are missing. If existing arrays have a different resolution, NSL caches matching policy crops separately. |
| `is_human.npy` | One boolean or 0/1 per executed frame. True means human control. |
| `unisteer_episode.msgpack` | Unique `request_id` and model `steps` with `step_index`, `state` and `noise_action`. Optional `decision_indices` must match the step indices. Omit this file for all-human recordings. |

The controller switches control, cancels queued model actions on takeover and requests a fresh chunk on the first frame after handback. Save one unsplit recording. Count original trajectories in `num_trajectories`. NSL reads nested round directories and skips hidden directories.

AWR treats each continuous human takeover in a mixed recording as a separate successful episode. It inverts that segment's actions and assigns a reward of 1 to its last decision, even if the model later fails. Human and model successes share the same replay buffer and weighting rule. A takeover ends the preceding model segment with zero reward. A final model segment earns a reward of 1 only if the task succeeds without a reset.

For example, if the model acts, a human corrects it, and the model finishes successfully, replay receives one model failure, one human success and one model success. Keep `is_reset` false for a normal failure or a change of control.

If a saved recording has `is_reset: true`, only its last segment inherits that flag. AWR rejects a final human segment with this flag. Fully human demonstrations require `success: true` and `is_reset` false or omitted.

SAC and PPO use only model decisions. PPO also requires the original sampling receipts and identical decoded pixels.

To prepare JPEGs in advance or train from a saved round, use the same frozen policy and statistics as the collector.

```bash
python -m nsl_robot.tool.prepare_data --data-root data/rollouts/round-001
python train.py awr --model smolvla --config local.yaml --round-id round-001 \
  --episodes data/rollouts/round-001 --output outputs/round-001.pt
```
