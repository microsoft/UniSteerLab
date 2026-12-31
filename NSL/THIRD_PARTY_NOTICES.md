# Third-party notices

The [Apache License 2.0](LICENSE) covers original NSL code. The following upstream components retain their own copyright and license notices.

- The simulation runtime includes code derived from [RLinf](https://github.com/RLinf/RLinf) under the [Apache License 2.0](LICENSE). NSL adapts the training runners, model wrappers, logging, replay, configuration and tests for the supported environments.
- Simulation and real-robot adapters use [Hugging Face LeRobot](https://github.com/huggingface/lerobot) for training, policy inference and preprocessing. The [lighting transforms](real_robot/nsl_robot/utils/lerobot_lighting.py) are extracted from [LeRobot](https://github.com/huggingface/lerobot/blob/9603c327d8b2ca453a254d9f0a764936bff3ff4e/src/lerobot/transforms/transforms.py) and include [PlanckianJitter](https://github.com/TheZino/PlanckianJitter) under its [MIT license](LICENSES/PlanckianJitter-MIT.txt). See the [LeRobot license and notices](LICENSES/LeRobot.txt).
- The [cosine warmup scheduler](real_robot/nsl_robot/utils/optim.py) includes Naoki Katsura's MIT license and copyright notice.
- The [RoboTwin manifests](simulation/robotwin/manifests) include task instructions from [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin/tree/266f3aadf505a4f7fe9af0faa41a20f5f47cd123) under the [MIT license](LICENSES/RoboTwin-MIT.txt).

Simulator installations, datasets, model weights and other separately downloaded assets are subject to their respective licenses.
