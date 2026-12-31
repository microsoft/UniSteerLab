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

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
from torch import nn

from src.models.embodiment.modules.gaussian_policy_unsquashed import (
    GaussianPolicy,
)

SMOLVLA_POOLED = "smolvla_pooled"
SMOLVLA_POOLED_PROPRIO = "smolvla_pooled_proprio"
PI0_POOLED = "pi0_pooled"
PI0_POOLED_PROPRIO = "pi0_pooled_proprio"
PI05_POOLED = "pi05_pooled"
PI05_POOLED_PROPRIO = "pi05_pooled_proprio"
REAL_ROBOT_ALIGNED = "real_robot_aligned"
DSRL_MODEL_VARIANTS = frozenset(
    {
        SMOLVLA_POOLED,
        SMOLVLA_POOLED_PROPRIO,
        PI0_POOLED,
        PI05_POOLED,
        PI0_POOLED_PROPRIO,
        PI05_POOLED_PROPRIO,
        REAL_ROBOT_ALIGNED,
    }
)
DSRL_RAW_PROPRIO_VARIANTS = frozenset(
    {
        SMOLVLA_POOLED_PROPRIO,
        PI0_POOLED_PROPRIO,
        PI05_POOLED_PROPRIO,
        REAL_ROBOT_ALIGNED,
    }
)


def append_raw_proprio(
    state: torch.Tensor,
    raw_proprio: Any,
) -> torch.Tensor:
    if state.ndim != 2:
        raise ValueError(f"State must have shape [B,D], got {tuple(state.shape)}")
    proprio = torch.as_tensor(
        raw_proprio,
        dtype=torch.float32,
        device=state.device,
    )
    if proprio.ndim != 2 or int(proprio.shape[0]) != int(state.shape[0]):
        raise ValueError(
            "Raw proprio must have shape [B,P] matching the state batch, "
            f"got proprio={tuple(proprio.shape)}, state={tuple(state.shape)}"
        )
    return torch.cat((state.float(), proprio), dim=-1).detach().cpu()


class SmallPixelEncoder(nn.Module):
    """Four-layer VALID CNN used by the real-robot noise actor."""

    def __init__(
        self,
        *,
        pixel_size: int,
        pixel_channels: int,
        features: Sequence[int],
        strides: Sequence[int],
    ) -> None:
        super().__init__()
        if len(features) != len(strides):
            raise ValueError(
                "CNN features and strides must have equal lengths, "
                f"got {len(features)} and {len(strides)}"
            )
        if not features:
            raise ValueError("CNN must contain at least one layer")

        layers: list[nn.Module] = []
        in_channels = int(pixel_channels)
        for raw_out_channels, raw_stride in zip(features, strides, strict=True):
            out_channels = int(raw_out_channels)
            stride = int(raw_stride)
            if out_channels <= 0 or stride <= 0:
                raise ValueError(
                    "CNN features and strides must be positive, "
                    f"got out_channels={out_channels}, stride={stride}"
                )
            conv = nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=stride,
                padding=0,
            )
            nn.init.orthogonal_(conv.weight, gain=float(np.sqrt(2.0)))
            nn.init.zeros_(conv.bias)
            layers.extend((conv, nn.ReLU(inplace=True)))
            in_channels = out_channels
        self.network = nn.Sequential(*layers)

        with torch.no_grad():
            dummy = torch.zeros(
                1,
                int(pixel_channels),
                int(pixel_size),
                int(pixel_size),
            )
            self.output_dim = int(self.network(dummy).flatten(start_dim=1).shape[1])

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        if pixels.ndim != 4:
            raise ValueError(
                f"Actor pixels must have shape [B,C,H,W], got {tuple(pixels.shape)}"
            )
        encoded = self.network(pixels.to(dtype=torch.float32) / 255.0)
        return encoded.flatten(start_dim=1)


class RealRobotAlignedGaussianPolicy(GaussianPolicy):
    """Pixel/state Gaussian actor with an exact initial N(0, I) output."""

    def __init__(
        self,
        *,
        state_dim: int,
        output_dim: int,
        hidden_dims: Sequence[int],
        pixel_size: int,
        pixel_channels: int,
        cnn_features: Sequence[int],
        cnn_strides: Sequence[int],
        pixel_latent_dim: int,
        freeze_log_std: bool,
    ) -> None:
        if int(pixel_latent_dim) <= 0:
            raise ValueError(f"pixel_latent_dim must be > 0, got {pixel_latent_dim}")
        super().__init__(
            input_dim=int(state_dim) + int(pixel_latent_dim),
            output_dim=int(output_dim),
            hidden_dims=tuple(int(value) for value in hidden_dims),
            log_std_init=0.0,
            action_horizon=1,
            freeze_log_std=freeze_log_std,
        )
        self.state_dim = int(state_dim)
        self.pixel_size = int(pixel_size)
        self.pixel_channels = int(pixel_channels)
        self.pixel_encoder = SmallPixelEncoder(
            pixel_size=self.pixel_size,
            pixel_channels=self.pixel_channels,
            features=cnn_features,
            strides=cnn_strides,
        )
        self.pixel_bottleneck = nn.Linear(
            self.pixel_encoder.output_dim,
            int(pixel_latent_dim),
        )
        nn.init.xavier_normal_(self.pixel_bottleneck.weight)
        nn.init.zeros_(self.pixel_bottleneck.bias)
        self.pixel_bottleneck_norm = nn.LayerNorm(int(pixel_latent_dim))

        nn.init.zeros_(self.mean_layer.weight)
        nn.init.zeros_(self.mean_layer.bias)
        if self.log_std_layer is not None:
            nn.init.zeros_(self.log_std_layer.weight)
            nn.init.zeros_(self.log_std_layer.bias)

    def _encode_observation(
        self,
        observation: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        if set(observation) != {"pixels", "state"}:
            raise ValueError(
                "Real-robot-aligned actor observation must contain exactly "
                f"'pixels' and 'state', got {sorted(observation)}"
            )
        pixels = observation["pixels"]
        state = observation["state"]
        if pixels.ndim != 4 or tuple(pixels.shape[1:]) != (
            self.pixel_channels,
            self.pixel_size,
            self.pixel_size,
        ):
            raise ValueError(
                "Actor pixel shape mismatch: expected "
                f"[B,{self.pixel_channels},{self.pixel_size},{self.pixel_size}], "
                f"got {tuple(pixels.shape)}"
            )
        if pixels.dtype != torch.uint8:
            raise TypeError(f"Actor pixels must be uint8, got {pixels.dtype}")
        if state.ndim != 2 or int(state.shape[1]) != self.state_dim:
            raise ValueError(
                f"Actor state must have shape [B,{self.state_dim}], got {tuple(state.shape)}"
            )
        if int(pixels.shape[0]) != int(state.shape[0]):
            raise ValueError(
                "Actor pixels/state batch mismatch: "
                f"pixels={pixels.shape[0]}, state={state.shape[0]}"
            )

        pixel_features = self.pixel_encoder(pixels)
        pixel_latent = torch.tanh(
            self.pixel_bottleneck_norm(self.pixel_bottleneck(pixel_features))
        )
        return torch.cat((pixel_latent, state.float()), dim=-1)

    def _compute_mean_log_std(
        self,
        observation: Mapping[str, torch.Tensor],
        log_std_offset: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = self._encode_observation(observation)
        return super()._compute_mean_log_std(
            features,
            log_std_offset=log_std_offset,
        )
