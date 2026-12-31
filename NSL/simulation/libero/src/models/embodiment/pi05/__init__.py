# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified for the NSL release.

from __future__ import annotations

import torch
from omegaconf import DictConfig


def get_model(cfg: DictConfig, torch_dtype: torch.dtype | None):
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy

    from src.models.embodiment.pi05.pi05_policy import (
        PI05ForDSRLActionPrediction,
    )
    from src.models.embodiment.pi_flow_policy import load_pi_policy

    policy = load_pi_policy(
        cfg=cfg,
        torch_dtype=torch_dtype,
        policy_class=PI05Policy,
        model_name="Pi05",
    )

    return PI05ForDSRLActionPrediction(cfg=cfg, policy=policy)
