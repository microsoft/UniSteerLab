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

"""Regression tests for compact DSRL noise parameterizations."""

import torch

from src.models.embodiment.modules.dsrl_noise import (
    DCT_LOW_FREQUENCY,
    FULL_CHUNK,
    REPEAT_SINGLE,
    build_variance_normalized_dct_basis,
    lift_noise_latent,
    resolve_noise_actor_output_dim,
)

CHUNK_SIZE = 50
ACTION_DIM = 32


def test_legacy_layouts_are_bitwise_unchanged() -> None:
    full_latent = torch.randn(3, 1, CHUNK_SIZE * ACTION_DIM)
    expected_full = full_latent.reshape(-1, CHUNK_SIZE, ACTION_DIM)
    actual_full = lift_noise_latent(
        full_latent,
        layout=FULL_CHUNK,
        chunk_size=CHUNK_SIZE,
        max_action_dim=ACTION_DIM,
        single_noise_dim=ACTION_DIM,
        repeat_horizon=CHUNK_SIZE,
        dct_modes=4,
    )
    assert torch.equal(actual_full, expected_full)

    repeat_latent = torch.randn(3, 1, ACTION_DIM)
    expected_repeat = repeat_latent.reshape(-1, 1, ACTION_DIM).repeat(1, CHUNK_SIZE, 1)
    actual_repeat = lift_noise_latent(
        repeat_latent,
        layout=REPEAT_SINGLE,
        chunk_size=CHUNK_SIZE,
        max_action_dim=ACTION_DIM,
        single_noise_dim=ACTION_DIM,
        repeat_horizon=CHUNK_SIZE,
        dct_modes=4,
    )
    assert torch.equal(actual_repeat, expected_repeat)


def test_dct_one_is_repeat_single() -> None:
    latent = torch.randn(5, 1, ACTION_DIM)
    repeat = lift_noise_latent(
        latent,
        layout=REPEAT_SINGLE,
        chunk_size=CHUNK_SIZE,
        max_action_dim=ACTION_DIM,
        single_noise_dim=ACTION_DIM,
        repeat_horizon=CHUNK_SIZE,
        dct_modes=1,
    )
    dct = lift_noise_latent(
        latent,
        layout=DCT_LOW_FREQUENCY,
        chunk_size=CHUNK_SIZE,
        max_action_dim=ACTION_DIM,
        single_noise_dim=ACTION_DIM,
        repeat_horizon=CHUNK_SIZE,
        dct_modes=1,
    )
    assert torch.equal(dct, repeat)


def test_dct_four_has_unit_marginal_variance_and_gradients() -> None:
    modes = 4
    basis = build_variance_normalized_dct_basis(
        chunk_size=CHUNK_SIZE,
        dct_modes=modes,
    )
    assert tuple(basis.shape) == (CHUNK_SIZE, modes)
    assert torch.allclose(
        basis.square().sum(dim=1),
        torch.ones(CHUNK_SIZE),
        atol=1.0e-6,
        rtol=0.0,
    )

    latent = torch.randn(2, modes * ACTION_DIM, requires_grad=True)
    lifted = lift_noise_latent(
        latent,
        layout=DCT_LOW_FREQUENCY,
        chunk_size=CHUNK_SIZE,
        max_action_dim=ACTION_DIM,
        single_noise_dim=ACTION_DIM,
        repeat_horizon=CHUNK_SIZE,
        dct_modes=modes,
        dct_basis=basis,
    )
    assert tuple(lifted.shape) == (2, CHUNK_SIZE, ACTION_DIM)
    lifted.square().mean().backward()
    assert latent.grad is not None
    assert torch.isfinite(latent.grad).all()


def test_dct_output_dimension_and_validation() -> None:
    assert (
        resolve_noise_actor_output_dim(
            layout=DCT_LOW_FREQUENCY,
            chunk_size=CHUNK_SIZE,
            max_action_dim=ACTION_DIM,
            single_noise_dim=ACTION_DIM,
            repeat_horizon=CHUNK_SIZE,
            dct_modes=4,
        )
        == 128
    )

    for invalid_modes in (0, CHUNK_SIZE + 1):
        try:
            resolve_noise_actor_output_dim(
                layout=DCT_LOW_FREQUENCY,
                chunk_size=CHUNK_SIZE,
                max_action_dim=ACTION_DIM,
                single_noise_dim=ACTION_DIM,
                repeat_horizon=CHUNK_SIZE,
                dct_modes=invalid_modes,
            )
        except ValueError:
            pass
        else:
            raise AssertionError(f"dct_modes={invalid_modes} should be rejected")


def main() -> None:
    test_legacy_layouts_are_bitwise_unchanged()
    test_dct_one_is_repeat_single()
    test_dct_four_has_unit_marginal_variance_and_gradients()
    test_dct_output_dimension_and_validation()
    print("DSRL noise-lifting tests passed")


if __name__ == "__main__":
    main()
