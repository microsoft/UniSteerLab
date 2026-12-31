# LIBERO-10

## Install and check the learner

Start at the repository root in a fresh shell on Linux with Python 3.12, Make and a C++ compiler. The two EGL probe packages build from source. Install CMake first and put its native binary on the build path so that pip's isolated build can find it.

```bash
cd simulation/libero
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install cmake==3.31.10
export PATH="$(python -c 'import cmake; print(cmake.CMAKE_BIN_DIR)'):$PATH"
python -m pip install -r requirements.txt
python -m pip check
```

The checks below work without a pre-existing LIBERO user configuration. Training requires CUDA, EGL and a LIBERO assets directory compatible with `hf-libero`.

Point `--checkpoint` to a local SmolVLA, π0 or π0.5 LeRobot policy directory containing the model configuration, weights and matching preprocessing assets.
See [model and dependency guidance](real_robot.md#model-and-dependency-guidance)
before running with local model assets.

## Inspect the schedule on CPU

```bash
python train.py ppo --model pi05 --checkpoint assets/pi05 \
  --assets assets/libero --output outputs/ppo --check
python -m pytest -q tests
```

The check resolves configuration, imports the learner and builds the epoch schedule. It does not open the supplied model or simulator files.

## Train

```bash
PYTHONHASHSEED=42 torchrun --standalone --nproc-per-node=8 train.py awr \
  --model smolvla --checkpoint assets/smolvla \
  --assets assets/libero --output outputs/smolvla-awr
```

Set `PYTHONHASHSEED` to match `runner.multitask_actor_learner.seed` before launching. Choose `ppo` or `sac` for the other learners. Use a separate output directory per run. Pass `--resume PATH` to restore a compatible distributed checkpoint. Each rank writes a local LIBERO configuration under the run directory. TensorBoard is enabled by default.

For π0, use a two-camera LIBERO checkpoint such as [lerobot/pi0_libero_base](https://huggingface.co/lerobot/pi0_libero_base). Keep the processor JSON files and normalization statistics with the weights. Pass `--tokenizer` to use a local PaliGemma tokenizer with π0 or π0.5.

```bash
PYTHONHASHSEED=42 torchrun --standalone --nproc-per-node=8 train.py ppo \
  --model pi0 --checkpoint assets/pi0_libero_base --tokenizer assets/tokenizer \
  --assets assets/libero --output outputs/pi0-ppo
```

For SmolVLA, use a two-camera LIBERO policy such as [smolvla-libero-10](https://huggingface.co/bensturgis/smolvla-libero-10) with the matching SmolVLM configuration and tokenizer available locally.

The mixed-task scheduler uses eight ranks, 10 tasks, 50 initial states per task and eight rollouts per state. It schedules 4,000 trajectories in eight batches per epoch. Sixty epochs give 480 collection batches. The actor takes pooled features and proprioception, repeats a 32-dimensional noise vector over 50 steps, and executes ten actions before replanning.

| Learner | Preset | Update rule |
| --- | --- | --- |
| AWR | 1× | Actor regression uses successful samples. Actor and additional value update ratios are both 10. |
| PPO | 2× | Joint log probability, split replay, update ratios of 20. Consumed replay clears after the update. |
| SAC | 4× | Critic ratio 80, actor interval 2 and noise limit 1 after initial Gaussian collection. |

Settings are in `configs/`. Learner implementations are in `src/runners/dsrl_awr.py`, `dsrl_ppo.py` and `dsrl_sac.py`. The distributed coordinator is `src/runners/dsrl_multitask_actor_learner.py`.
