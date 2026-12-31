#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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

"""Lighting transforms for supervised training."""

from collections.abc import Callable, Sequence
import math
from typing import Any

import torch
from torch import Tensor, nn

# From the paper authors' MIT-licensed reference implementation:
# https://github.com/TheZino/PlanckianJitter


_PLANCKIAN_BLACKBODY_COEFFICIENTS = (
    (0.6743, 0.4029, 0.0013),
    (0.6281, 0.4241, 0.1665),
    (0.5919, 0.4372, 0.2513),
    (0.5623, 0.4457, 0.3154),
    (0.5376, 0.4515, 0.3672),
    (0.5163, 0.4555, 0.4103),
    (0.4979, 0.4584, 0.4468),
    (0.4816, 0.4604, 0.4782),
    (0.4672, 0.4619, 0.5053),
    (0.4542, 0.4630, 0.5289),
    (0.4426, 0.4638, 0.5497),
    (0.4320, 0.4644, 0.5681),
    (0.4223, 0.4648, 0.5844),
    (0.4135, 0.4651, 0.5990),
    (0.4054, 0.4653, 0.6121),
    (0.3980, 0.4654, 0.6239),
    (0.3911, 0.4655, 0.6346),
    (0.3847, 0.4656, 0.6444),
    (0.3787, 0.4656, 0.6532),
    (0.3732, 0.4656, 0.6613),
    (0.3680, 0.4655, 0.6688),
    (0.3632, 0.4655, 0.6756),
    (0.3586, 0.4655, 0.6820),
    (0.3544, 0.4654, 0.6878),
    (0.3503, 0.4653, 0.6933),
)


_PLANCKIAN_MIN_TEMPERATURE = 3_000


_PLANCKIAN_MAX_TEMPERATURE = 15_000


_PLANCKIAN_TEMPERATURE_STEP = 500


def _per_sample(values: Tensor) -> Tensor:
    """Reshape a `(B,)` parameter tensor so it broadcasts over `(B, N, C, H, W)` frames."""
    return values.view(-1, 1, 1, 1, 1)


def _uniform(
    batch_size: int,
    low: float,
    high: float,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> Tensor:
    return torch.empty(batch_size, device=device).uniform_(low, high, generator=generator)


def _check_pair(
    value: Any, name: str, cast: type, scalar: Callable[[Any], tuple[Any, Any]] | None = None
) -> tuple[Any, Any]:
    """Parse an argument given as a single number or a `(min, max)` pair into a pair of `cast`.

    A single number becomes `(value, value)` unless `scalar` maps it to a different pair.
    """
    number = int if cast is int else int | float
    if isinstance(value, number) and not isinstance(value, bool):
        low, high = (value, value) if scalar is None else scalar(value)
    elif isinstance(value, Sequence) and len(value) == 2:
        low, high = value
    else:
        raise TypeError(
            f"{name} must be a{'n int' if cast is int else ' number'} or a sequence with length 2."
        )
    return cast(low), cast(high)


class BatchedTransform(nn.Module):
    """Base class for a random transform applied to a batch of frames with independent parameters per sample.

    Subclasses implement `make_params`, which draws one parameter set per batch item from an explicit
    generator, and `transform`, which consumes them and holds all of the math. Every random draw lives in
    `make_params`, so `transform` can be compiled, or run one chunk of the batch at a time, without changing
    the augmentation. Inputs are float frames in `[0, 1]` of shape `(B, N, C, H, W)`, where the `N` frames of
    a sample share its parameters.
    """

    def make_params(
        self, shape: torch.Size, device: torch.device, generator: torch.Generator | None = None
    ) -> dict[str, Any]:
        """Draw one set of transform parameters per batch item.

        Args:
            shape (`torch.Size`):
                Shape of the frames about to be transformed, `(B, N, C, H, W)`.
            device (`torch.device`):
                Device to draw the parameters on.
            generator (`torch.Generator`, *optional*):
                Generator on `device` to draw from; the default generator of `device` if `None`.

        Returns:
            `dict[str, Any]`: Parameter tensors whose leading dimension is `B`.
        """
        return {}

    def transform(self, frames: Tensor, params: dict[str, Any]) -> Tensor:
        """Transform the frames with the given per-sample parameters.

        Args:
            frames (`torch.Tensor`):
                Float frames in `[0, 1]` of shape `(B, N, C, H, W)`.
            params (`dict[str, Any]`):
                The output of `make_params` for these frames.

        Returns:
            `torch.Tensor`: The transformed frames, same shape as the input.
        """
        raise NotImplementedError

    def forward(self, frames: Tensor, generator: torch.Generator | None = None) -> Tensor:
        """Draw parameters for the batch and transform it."""
        return self.transform(frames, self.make_params(frames.shape, frames.device, generator))


class BatchedGaussianPatchBrightness(BatchedTransform):
    """Per-sample spatially varying brightness with Gaussian patches.

    Simulates uneven overhead lighting, spotlights and shadow patches, as found in robot workspaces with
    several light sources.

    Args:
        num_patches (`int | Sequence[int]`, *optional*, defaults to `(1, 4)`):
            Range for the number of patches.
        sigma_range (`Sequence[float]`, *optional*, defaults to `(0.05, 0.25)`):
            Range for the Gaussian sigma as a fraction of the image size.
        factor_range (`Sequence[float]`, *optional*, defaults to `(0.4, 1.6)`):
            Range for the brightness factor at a patch center.
    """

    def __init__(
        self,
        num_patches: int | Sequence[int] = (1, 4),
        sigma_range: Sequence[float] = (0.05, 0.25),
        factor_range: Sequence[float] = (0.4, 1.6),
    ) -> None:
        super().__init__()
        self.num_patches = _check_pair(num_patches, "num_patches", int)
        if not 1 <= self.num_patches[0] <= self.num_patches[1]:
            raise ValueError(
                f"num_patches must satisfy 1 <= min <= max, but got {self.num_patches}."
            )
        if not isinstance(sigma_range, Sequence) or len(sigma_range) != 2:
            raise TypeError("sigma_range must be a sequence with length 2.")
        self.sigma_range = (float(sigma_range[0]), float(sigma_range[1]))
        if not 0.0 < self.sigma_range[0] <= self.sigma_range[1]:
            raise ValueError(
                f"sigma_range must satisfy 0 < min <= max, but got {self.sigma_range}."
            )
        if not isinstance(factor_range, Sequence) or len(factor_range) != 2:
            raise TypeError("factor_range must be a sequence with length 2.")
        self.factor_range = (float(factor_range[0]), float(factor_range[1]))
        if not 0.0 <= self.factor_range[0] <= self.factor_range[1]:
            raise ValueError(
                f"factor_range must satisfy 0 <= min <= max, but got {self.factor_range}."
            )

    def make_params(
        self, shape: torch.Size, device: torch.device, generator: torch.Generator | None = None
    ) -> dict[str, Any]:
        batch_size, max_patches = shape[0], self.num_patches[1]
        count = torch.randint(
            self.num_patches[0], max_patches + 1, (batch_size,), device=device, generator=generator
        )
        valid = torch.arange(max_patches, device=device).unsqueeze(0) < count.unsqueeze(1)
        factors = torch.empty(batch_size, max_patches, device=device).uniform_(
            *self.factor_range, generator=generator
        )
        return {
            "centers": torch.rand(batch_size, max_patches, 2, device=device, generator=generator),
            "sigmas": torch.empty(batch_size, max_patches, device=device).uniform_(
                *self.sigma_range, generator=generator
            ),
            # An unused patch has factor 1 and therefore no effect.
            "factors": torch.where(valid, factors, torch.ones_like(factors)),
            "valid": valid,
        }

    def transform(self, frames: Tensor, params: dict[str, Any]) -> Tensor:
        height, width = frames.shape[-2:]
        grid_y = torch.linspace(0, 1, height, device=frames.device, dtype=frames.dtype).view(
            1, 1, height, 1
        )
        grid_x = torch.linspace(0, 1, width, device=frames.device, dtype=frames.dtype).view(
            1, 1, 1, width
        )
        centers = params["centers"].to(frames.dtype)
        cy = centers[..., 0].unsqueeze(-1).unsqueeze(-1)
        cx = centers[..., 1].unsqueeze(-1).unsqueeze(-1)
        sigma = params["sigmas"].to(frames.dtype).unsqueeze(-1).unsqueeze(-1)
        factor = params["factors"].to(frames.dtype).unsqueeze(-1).unsqueeze(-1)
        gauss = torch.exp(-((grid_y - cy) ** 2 + (grid_x - cx) ** 2) / (2 * sigma**2))
        mask = (1.0 + (factor - 1.0) * gauss).prod(dim=1)
        return (frames * mask.unsqueeze(1).unsqueeze(1)).clamp_(0.0, 1.0)


class BatchedRandomShadow(BatchedTransform):
    """Per-sample vertical shadow or highlight band with smooth edges.

    Simulates cast shadows from objects or people near the workspace. Symmetric: the band darkens or
    brightens with equal probability, so BatchNorm statistics do not shift.

    Args:
        opacity (`float | Sequence[float]`, *optional*, defaults to `(0.3, 0.6)`):
            Range for the band opacity, within `[0, 1]`.
    """

    def __init__(self, opacity: float | Sequence[float] = (0.3, 0.6)) -> None:
        super().__init__()
        self.opacity = _check_pair(opacity, "opacity", float)
        if not 0.0 <= self.opacity[0] <= self.opacity[1] <= 1.0:
            raise ValueError(f"opacity must satisfy 0 <= min <= max <= 1, but got {self.opacity}.")

    def make_params(
        self, shape: torch.Size, device: torch.device, generator: torch.Generator | None = None
    ) -> dict[str, Any]:
        batch_size = shape[0]
        coin = torch.rand(batch_size, device=device, generator=generator)
        return {
            "opacity": _uniform(batch_size, *self.opacity, device, generator),
            "start": torch.rand(batch_size, device=device, generator=generator),
            "width": _uniform(batch_size, 1 / 3, 2 / 3, device, generator),
            "direction": torch.where(coin < 0.5, -1.0, 1.0),
        }

    def transform(self, frames: Tensor, params: dict[str, Any]) -> Tensor:
        batch_size, _, _, height, width = frames.shape
        band_width = (params["width"] * width).round().clamp(1, width)
        x_start = (params["start"] * (width - band_width)).round()
        columns = torch.arange(width, device=frames.device, dtype=frames.dtype).unsqueeze(0)
        in_band = (columns >= x_start.unsqueeze(1)) & (
            columns < (x_start + band_width).unsqueeze(1)
        )
        band_value = (1.0 + params["direction"] * params["opacity"]).unsqueeze(1)
        mask = torch.where(in_band, band_value, torch.ones_like(band_value)).to(frames.dtype)
        mask = mask.view(batch_size, 1, 1, width).expand(batch_size, 1, height, width)
        smoothing_size = min(8, height, width)
        if smoothing_size > 1:
            small = nn.functional.avg_pool2d(mask, smoothing_size, stride=smoothing_size)
            mask = nn.functional.interpolate(
                small, size=(height, width), mode="bilinear", align_corners=False
            )
        return (frames * mask.unsqueeze(1)).clamp_(0.0, 1.0)


class BatchedGammaCorrection(BatchedTransform):
    """Per-sample gamma correction, to simulate exposure variation.

    Models different auto-exposure settings and sensor response curves. Gamma is sampled log-uniformly,
    so brightening and darkening are equally likely and BatchNorm statistics do not shift.

    Args:
        gamma (`float | Sequence[float]`, *optional*, defaults to `(0.5, 2.0)`):
            Range for the gamma value (below 1 brightens, above 1 darkens), or a positive number `g` for
            the symmetric range `(min(g, 1/g), max(g, 1/g))`.
    """

    def __init__(self, gamma: float | Sequence[float] = (0.5, 2.0)) -> None:
        super().__init__()
        if isinstance(gamma, int | float) and gamma <= 0:
            raise ValueError(f"gamma must be positive, but got {gamma}.")
        self.gamma = _check_pair(
            gamma, "gamma", float, scalar=lambda g: (min(g, 1.0 / g), max(g, 1.0 / g))
        )
        if not 0.0 < self.gamma[0] <= self.gamma[1]:
            raise ValueError(f"gamma must satisfy 0 < min <= max, but got {self.gamma}.")

    def make_params(
        self, shape: torch.Size, device: torch.device, generator: torch.Generator | None = None
    ) -> dict[str, Any]:
        log_gamma = _uniform(
            shape[0], math.log(self.gamma[0]), math.log(self.gamma[1]), device, generator
        )
        return {"gamma": log_gamma.exp()}

    def transform(self, frames: Tensor, params: dict[str, Any]) -> Tensor:
        return frames.pow(_per_sample(params["gamma"])).clamp_(0.0, 1.0)


class BatchedPlanckianJitter(BatchedTransform):
    """Per-sample color temperature shift along the Planckian locus.

    Samples one black-body temperature per sample and applies the correlated red and blue channel scaling
    while preserving the green channel; coefficients between the tabulated 500 K steps are interpolated.

    Reference: Zini et al., "Planckian Jitter", CVPR 2022 Workshop.

    Args:
        temperature (`int | Sequence[int]`, *optional*, defaults to `(3000, 15000)`):
            A fixed color temperature or range in Kelvin, between 3000 K and 15000 K.
    """

    def __init__(self, temperature: int | Sequence[int] = (3_000, 15_000)) -> None:
        super().__init__()
        self.temperature = _check_pair(temperature, "temperature", int)
        if not (
            _PLANCKIAN_MIN_TEMPERATURE
            <= self.temperature[0]
            <= self.temperature[1]
            <= _PLANCKIAN_MAX_TEMPERATURE
        ):
            raise ValueError(
                "temperature must satisfy "
                f"{_PLANCKIAN_MIN_TEMPERATURE} <= min <= max <= {_PLANCKIAN_MAX_TEMPERATURE}, "
                f"but got {self.temperature}."
            )
        self.register_buffer(
            "table", torch.tensor(_PLANCKIAN_BLACKBODY_COEFFICIENTS), persistent=False
        )

    def make_params(
        self, shape: torch.Size, device: torch.device, generator: torch.Generator | None = None
    ) -> dict[str, Any]:
        return {
            "temperature": torch.randint(
                self.temperature[0],
                self.temperature[1] + 1,
                (shape[0],),
                device=device,
                generator=generator,
            )
        }

    def transform(self, frames: Tensor, params: dict[str, Any]) -> Tensor:
        if frames.shape[-3] != 3:
            raise ValueError(
                f"PlanckianJitter expects 3-channel frames, but got shape {tuple(frames.shape)}."
            )
        table = self.table.to(device=frames.device, dtype=frames.dtype)
        position = (
            params["temperature"].to(frames.dtype) - _PLANCKIAN_MIN_TEMPERATURE
        ) / _PLANCKIAN_TEMPERATURE_STEP
        left = position.floor().long()
        right = (left + 1).clamp(max=len(_PLANCKIAN_BLACKBODY_COEFFICIENTS) - 1)
        weight = (position - left.to(frames.dtype)).unsqueeze(1)
        coefficients = torch.lerp(table[left], table[right], weight)
        scale = torch.stack(
            (
                coefficients[:, 0] / coefficients[:, 1],
                torch.ones_like(coefficients[:, 1]),
                coefficients[:, 2] / coefficients[:, 1],
            ),
            dim=1,
        )
        return (frames * scale.view(-1, 1, 3, 1, 1)).clamp_(0.0, 1.0)
