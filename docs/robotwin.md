# RoboTwin

## Install and check the learner

Start at the repository root in a fresh shell on Linux with Git and Python 3.12. This environment supports the tests and `--check` without simulator assets.

```bash
cd simulation/robotwin
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

See [model and dependency guidance](real_robot.md#model-and-dependency-guidance)
before running with local model assets.

## Install the simulator

MPLib 0.2.1 requires NumPy 1.x and the learner uses NumPy 2.x. Give the Ray simulator workers a separate Python 3.12 environment. Run the following from `simulation/robotwin` with the learner environment active. Use a CUDA 12.8 toolkit with `nvcc`, a compatible C++ compiler and Vulkan support.

```bash
python -m venv .sim
.sim/bin/python -m pip install -r requirements-simulator.txt
.sim/bin/python -m pip install --no-build-isolation git+https://github.com/NVlabs/curobo.git@v0.7.8
.sim/bin/python -m pip check
export ROBOTWIN_PYTHON="$PWD/.sim/bin/python"
```

Place [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin/tree/266f3aadf505a4f7fe9af0faa41a20f5f47cd123) at `assets/RoboTwin`. Install its task and robot assets, then generate the planner paths from the checkout root. Repeat this step after moving the assets.

```bash
(cd assets/RoboTwin && "$ROBOTWIN_PYTHON" scripts/update_embodiment_config_path.py)
```

Keep `ROBOTWIN_PYTHON` set when launching training. Use the learner's `torchrun` in `.venv`.

For the default `--model smolvla`, supply a local [SmolVLA checkpoint](https://huggingface.co/lerobot/smolvla_robotwin) with three cameras, a 14-dimensional state normalizer, a 50-step chunk and a 32-dimensional internal action space. Set `ROBOTWIN_VLM_MODEL_PATH` to the metadata directory of SmolVLM2-500M-Video-Instruct if it is absent from the Hugging Face cache. The native adapter checks the schema and processor metadata.

For `--model pi0`, supply a LeRobot π0 directory with weights, config, processors and normalization statistics for 14-D absolute joint actions and 14-D states. Use three cameras named `cam_high`, `cam_left_wrist`, `cam_right_wrist` or `camera1`, `camera2`, `camera3` in that order. The presets use a 50-step chunk with 32 internal action coordinates. Pass `--tokenizer assets/tokenizer` for a local PaliGemma tokenizer.

## Run one task

```bash
python train.py ppo --task move_can_pot --difficulty hard \
  --robotwin assets/RoboTwin --checkpoint assets/smolvla_robotwin \
  --output outputs/hard/move_can_pot/ppo --check
python -m pytest -q tests

torchrun --standalone --nproc-per-node=1 train.py awr \
  --task move_can_pot --difficulty easy --robotwin assets/RoboTwin \
  --checkpoint assets/smolvla_robotwin --output outputs/easy/move_can_pot/awr
```

The check validates the scenario pair and learner configuration without launching the simulator. Use `python train.py --help` for task names. Launch each task, difficulty and algorithm independently. Each run owns its actor, replay and checkpoints. Use `--resume PATH` for the matching run.

## Training configuration

The manifests cover eight tasks at two difficulty levels. Each task and difficulty has 50 training and 50 evaluation scenarios with disjoint seeds.

The presets use 30 epochs, eight rollouts per scenario and an initial log standard deviation of −0.4. The update multipliers are 4× for AWR, 2× for PPO and 4× for SAC.

All three learners concatenate the last valid prefix token and mean prefix hidden state with 14 raw joint and gripper coordinates. The input width is 1,934 for SmolVLA and 4,110 for π0 with a 2,048-dimensional language backbone. The generator receives normalized state. Keep separate learner checkpoints and replay for each model.

PPO sums log probabilities over all 32 noise coordinates during collection and updates. Entropy and reference KL use per-coordinate averages. Resuming PPO requires a checkpoint with `ppo_logprob_reduction: joint`.
