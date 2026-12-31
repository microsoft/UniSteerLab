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

import math

import torch

FULL_CHUNK = "full_chunk"
REPEAT_SINGLE = "repeat_single"
DCT_LOW_FREQUENCY = "dct_low_frequency"
DSRL_NOISE_LAYOUTS = frozenset({FULL_CHUNK, REPEAT_SINGLE, DCT_LOW_FREQUENCY})


def resolve_noise_actor_output_dim(
    *,
    layout: str,
    chunk_size: int,
    max_action_dim: int,
    single_noise_dim: int,
    repeat_horizon: int,
    dct_modes: int,
) -> int:
    layout = str(layout).lower()
    chunk_size = int(chunk_size)
    max_action_dim = int(max_action_dim)
    if chunk_size <= 0 or max_action_dim <= 0:
        raise ValueError(
            "chunk_size and max_action_dim must be positive, "
            f"got chunk_size={chunk_size}, max_action_dim={max_action_dim}"
        )

    if layout == FULL_CHUNK:
        return chunk_size * max_action_dim
    if layout == REPEAT_SINGLE:
        if int(single_noise_dim) != max_action_dim:
            raise ValueError(
                "single_noise_dim must equal max_action_dim for repeat_single, "
                f"got single_noise_dim={single_noise_dim}, max_action_dim={max_action_dim}"
            )
        if int(repeat_horizon) != chunk_size:
            raise ValueError(
                "repeat_horizon must equal chunk_size for repeat_single, "
                f"got repeat_horizon={repeat_horizon}, chunk_size={chunk_size}"
            )
        return max_action_dim
    if layout == DCT_LOW_FREQUENCY:
        if not 1 <= int(dct_modes) <= chunk_size:
            raise ValueError(
                "dct_modes must be in [1, chunk_size] for dct_low_frequency, "
                f"got dct_modes={dct_modes}, chunk_size={chunk_size}"
            )
        return int(dct_modes) * max_action_dim
    raise ValueError(
        f"noise layout must be one of {sorted(DSRL_NOISE_LAYOUTS)}, got {layout!r}"
    )


def build_variance_normalized_dct_basis(
    *,
    chunk_size: int,
    dct_modes: int,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    chunk_size = int(chunk_size)
    dct_modes = int(dct_modes)
    if not 1 <= dct_modes <= chunk_size:
        raise ValueError(
            "dct_modes must be in [1, chunk_size], "
            f"got dct_modes={dct_modes}, chunk_size={chunk_size}"
        )
    if not dtype.is_floating_point:
        raise TypeError(f"DCT basis dtype must be floating point, got {dtype}")

    time = torch.arange(chunk_size, dtype=torch.float64).unsqueeze(1) + 0.5
    frequency = torch.arange(dct_modes, dtype=torch.float64).unsqueeze(0)
    basis = torch.cos((math.pi / chunk_size) * time * frequency)
    basis[:, 0] *= math.sqrt(1.0 / chunk_size)
    if dct_modes > 1:
        basis[:, 1:] *= math.sqrt(2.0 / chunk_size)

    # Row normalization preserves unit marginal variance at every timestep
    # while retaining a smooth low-frequency temporal parameterization.
    basis /= torch.linalg.vector_norm(basis, dim=1, keepdim=True)
    return basis.to(device=device, dtype=dtype)


def lift_noise_latent(
    noise_latent: torch.Tensor,
    *,
    layout: str,
    chunk_size: int,
    max_action_dim: int,
    single_noise_dim: int,
    repeat_horizon: int,
    dct_modes: int,
    dct_basis: torch.Tensor | None = None,
) -> torch.Tensor:
    output_dim = resolve_noise_actor_output_dim(
        layout=layout,
        chunk_size=chunk_size,
        max_action_dim=max_action_dim,
        single_noise_dim=single_noise_dim,
        repeat_horizon=repeat_horizon,
        dct_modes=dct_modes,
    )
    if noise_latent.numel() % output_dim != 0:
        raise ValueError(
            f"noise_latent with shape {tuple(noise_latent.shape)} cannot be reshaped "
            f"into actor output dimension {output_dim}"
        )

    layout = str(layout).lower()
    if layout == FULL_CHUNK:
        return noise_latent.reshape(-1, int(chunk_size), int(max_action_dim))
    if layout == REPEAT_SINGLE:
        return noise_latent.reshape(-1, 1, int(single_noise_dim)).repeat(
            1, int(repeat_horizon), 1
        )

    if dct_basis is None:
        dct_basis = build_variance_normalized_dct_basis(
            chunk_size=chunk_size,
            dct_modes=dct_modes,
            device=noise_latent.device,
            dtype=noise_latent.dtype,
        )
    expected_basis_shape = (int(chunk_size), int(dct_modes))
    if tuple(dct_basis.shape) != expected_basis_shape:
        raise ValueError(
            f"dct_basis must have shape {expected_basis_shape}, got {tuple(dct_basis.shape)}"
        )
    coefficients = noise_latent.reshape(
        -1,
        int(dct_modes),
        int(max_action_dim),
    )
    basis = dct_basis.to(device=noise_latent.device, dtype=noise_latent.dtype)
    return torch.einsum("tk,bkd->btd", basis, coefficients)
