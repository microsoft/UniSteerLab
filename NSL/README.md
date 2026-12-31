# Noise Space Learning for VLA Adaptation

[Noise Space Learning (NSL)](https://arxiv.org/abs/2610.13943v1) trains a noise policy while the vision–language–action model stays frozen. The policy samples a 32-dimensional noise vector from the model's hidden state and the robot's raw proprioception. The frozen model decodes the noise into an action chunk.

| Environment | Frozen generator | Learners | Guide |
| --- | --- | --- | --- |
| LIBERO-10 | SmolVLA, π0 or π0.5 | NSL-AWR, NSL-PPO, NSL-SAC | [Distributed training](docs/libero.md) |
| RoboTwin | SmolVLA or π0 | NSL-AWR, NSL-PPO, NSL-SAC | [Single-task training](docs/robotwin.md) |
| Real robot | SmolVLA, π0 or π0.5 | NSL-AWR, NSL-PPO, NSL-SAC | [Collection and training](docs/real_robot.md) |

## Start here

Use Linux, Git and Python 3.12. Start each setup in a fresh shell at the repository root. Each environment has its own dependencies. The real-robot learner uses `nsl_robot` to avoid importing the parent project's `src` package. The simulators each have a local `src` package. Avoid adding project folders to `PYTHONPATH`.

The LeRobot versions used here constrain Transformers to versions with [known advisories](https://github.com/advisories/GHSA-x9r9-c232-4q39). Use only reviewed local model, tokenizer and processor assets. After staging them, set `HF_HUB_OFFLINE=1` for training and inference. Do not use these environments to serve arbitrary models. Review dependency alerts before deployment; offline mode does not patch the dependencies.

For simulation, follow the [LIBERO setup](docs/libero.md#install-and-check-the-learner) or [RoboTwin setup](docs/robotwin.md#install-and-check-the-learner).

### Real-robot learner on CPU

Test the learner and create an initial checkpoint without a robot or model weights.

```bash
cd NSL/real_robot
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES="" python -m pytest -q tests
python train.py awr --model smolvla --device cpu --init --output outputs/smolvla-awr-0.pt
```

Choose a new output path on subsequent runs. The real-robot CLI defaults to `--model pi05`. For π0 or SmolVLA, pass `--model pi0` or `--model smolvla` consistently across training, inference and collection. Before NSL, [supervised fine-tuning](docs/real_robot.md#supervised-fine-tuning) trains the full SmolVLA, π0 or π0.5 policy by default. The [real-robot guide](docs/real_robot.md) covers the collector API and [separate inference and training hosts](docs/real_robot.md#two-machine-training).

## Training

Each environment provides `train.py` and the presets `configs/{awr,ppo,sac}.yaml`. For rollouts, supply a frozen model checkpoint, matching preprocessing assets and a simulator or robot interface. Load checkpoints only from trusted sources.

PPO uses the joint likelihood ratio over all 32 noise coordinates. The default SAC noise limit is 1.0 in simulation and 5.0 on the real robot. Real-robot AWR supports [human demonstrations](docs/real_robot.md#optional-human-guidance-for-awr) and [takeovers recorded by a UniSteer collector](docs/real_robot.md#unisteer-collectors-and-human-takeovers).

## License

Original NSL code is licensed under the [Apache License 2.0](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for upstream code and scenario materials.
