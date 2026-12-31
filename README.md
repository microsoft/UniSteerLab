# 🤖 UniSteerLab

**Noise Space Learning for vision-language-action models in simulation and on real robots.**

[NSL paper](https://arxiv.org/abs/2610.13943) · [UniSteer paper](https://arxiv.org/abs/2605.10821)

This repository is the official implementation for **Noise Space Learning (NSL)**, which adapts a pretrained vision-language-action (VLA) model without updating its weights.
A noise policy samples a noise vector conditioned on the model's hidden features and the robot's proprioception.
The frozen model decodes that noise into an action chunk.
While [UniSteer](https://github.com/microsoft/UniSteer) focuses on combining noise space learning with human-in-the-loop (HIL), this repository yields complete and optimized RL algorithms for simulators and real robots.

## 🧭 Environments and algorithms

| Environment | Frozen generator | Learners | Guide |
| --- | --- | --- | --- |
| LIBERO-10 | SmolVLA, π0 or π0.5 | NSL-AWR, NSL-PPO, NSL-SAC | [Distributed training](docs/libero.md) |
| RoboTwin | SmolVLA or π0 | NSL-AWR, NSL-PPO, NSL-SAC | [Single-task training](docs/robotwin.md) |
| Real robot | SmolVLA, π0 or π0.5 | NSL-AWR, NSL-PPO, NSL-SAC | [Collection and training](docs/real_robot.md) |

## 🚀 Quickstart

Use Linux, Git, and Python 3.12. Start from the repository root in a fresh shell
and install each learner in its own Python environment. Run commands from the
selected learner directory rather than adding project folders to `PYTHONPATH`.

For simulation, follow the [LIBERO setup](docs/libero.md#install-and-check-the-learner) or [RoboTwin setup](docs/robotwin.md#install-and-check-the-learner).

### Real-robot learner on CPU

Create an initial NSL-AWR checkpoint without a robot or model weights.

```bash
cd real_robot
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py awr --model smolvla --device cpu --init --output outputs/smolvla-awr-0.pt
```

Choose a new output path on subsequent runs. The real-robot CLI defaults to `--model pi05`. For π0 or SmolVLA, pass `--model pi0` or `--model smolvla` consistently across training, inference and collection. Before NSL, [supervised fine-tuning](docs/real_robot.md#supervised-fine-tuning) trains the full SmolVLA, π0 or π0.5 policy by default. The [real-robot guide](docs/real_robot.md) covers the collector API and [separate inference and training hosts](docs/real_robot.md#two-machine-training).

## 🛠️ Training

Each environment provides `train.py` and the presets `configs/{awr,ppo,sac}.yaml`. For rollouts, supply a frozen model checkpoint, matching preprocessing assets, and a simulator or robot interface.

PPO uses the joint likelihood ratio over all 32 noise coordinates. The default SAC noise limit is 1.0 in simulation and 5.0 on the real robot. Real-robot AWR supports [human demonstrations](docs/real_robot.md#optional-human-guidance-for-awr) and [takeovers recorded by a UniSteer collector](docs/real_robot.md#unisteer-collectors-and-human-takeovers).

## 📚 Citation

```bibtex
@misc{lu2026noisespacelearning,
  title         = {Noise Space Learning for {VLA} Adaptation},
  author        = {Lu, Junjie and Zhang, Chuheng and Wang, Yucen and Jiang, Yuhua and
                   Qin, Xinyao and Xu, Min and Zhao, Li},
  year          = {2026},
  eprint        = {2610.13943},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2610.13943}
}

@misc{lu2026unisteer,
  title         = {{UniSteer}: Unified Noise Steering for Efficient Human-Guided {VLA} Adaptation},
  author        = {Lu, Junjie and Qin, Xinyao and Jiang, Yuhua and Wang, Kaixin and
                   Zhang, Chuheng and Liang, Bin and Yang, Jun and Xu, Min and Zhao, Li},
  year          = {2026},
  eprint        = {2605.10821},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2605.10821}
}
```

## 📜 License

UniSteerLab is available under the [MIT License](LICENSE).
Bundled upstream components retain their own license terms; see [third-party notices](THIRD_PARTY_NOTICES.md).
