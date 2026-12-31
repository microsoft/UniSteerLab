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

from src.models.embodiment.modules.dsrl_actor import (
    PI05_POOLED,
    PI05_POOLED_PROPRIO,
)
from src.models.embodiment.pi_flow_policy import (
    PiFlowPolicyForDSRLActionPrediction,
)


class PI05ForDSRLActionPrediction(PiFlowPolicyForDSRLActionPrediction):
    """Frozen Pi05 backbone exposing the context contract used by DSRL."""

    model_name = "Pi05"
    pooled_variant = PI05_POOLED
    pooled_proprio_variant = PI05_POOLED_PROPRIO

    def _denoise_step(
        self,
        context: dict,
        x_t: torch.Tensor,
        timestep: torch.Tensor,
    ) -> torch.Tensor:
        return self.policy.model.denoise_step(
            prefix_pad_masks=context["prefix_pad_masks"],
            past_key_values=context["past_key_values"],
            x_t=x_t,
            timestep=timestep,
        )
