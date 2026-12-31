# Copyright 2025 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified for the NSL release.

import json
from pathlib import Path

import draccus
import torch
from omegaconf import DictConfig


def load_frozen_config(checkpoint):
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig

    metadata = json.loads((Path(checkpoint) / "config.json").read_text())
    if metadata.pop("type", None) != "smolvla":
        raise ValueError(f"Expected a SmolVLA checkpoint at {checkpoint}")
    # The checkpoint contains the VLM weights. Text freezing only affects fine-tuning.
    metadata.pop("freeze_text_model", None)
    metadata.update(device="cpu", load_vlm_weights=False)
    return draccus.decode(SmolVLAConfig, metadata)


def get_model(cfg: DictConfig, torch_dtype=torch.bfloat16):
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    from src.models.embodiment.smolvla.native_compat import (
        install_native_smolvla_compat,
    )
    from src.models.embodiment.smolvla.smolvla_policy_lerobot_aligned import (
        SmolVLAForRLActionPrediction,
    )

    policy = SmolVLAPolicy.from_pretrained(
        cfg.model_path, config=load_frozen_config(cfg.model_path)
    )
    model = SmolVLAForRLActionPrediction(cfg, policy=policy)
    model.to(torch_dtype)
    install_native_smolvla_compat(model.policy)
    return model
