from __future__ import annotations

from importlib.metadata import version

import torch
from torch import nn

_SUPPORTED_LEROBOT_VERSION = "0.6.1"


def _cast_linear_input_to_weight_dtype(
    module: nn.Linear,
    inputs: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, ...]:
    if len(inputs) != 1:
        raise ValueError(f"Expected one Linear input, got {len(inputs)}")
    return (inputs[0].to(dtype=module.weight.dtype),)


def install_native_smolvla_compat(policy: nn.Module) -> None:
    installed_version = version("lerobot")
    if installed_version != _SUPPORTED_LEROBOT_VERSION:
        raise RuntimeError(
            f"Expected lerobot=={_SUPPORTED_LEROBOT_VERSION}, got {installed_version}"
        )

    model = policy.model
    for attribute in ("action_in_proj", "action_out_proj"):
        projection = getattr(model, attribute, None)
        if not isinstance(projection, nn.Linear):
            raise TypeError(f"Expected SmolVLA model.{attribute} to be nn.Linear")
        projection.register_forward_pre_hook(_cast_linear_input_to_weight_dtype)
