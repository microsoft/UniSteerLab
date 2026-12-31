from enum import Enum
from typing import Union

import torch


class SupportedModel(Enum):
    SMOLVLA = ("smolvla", "embodied")
    PI0 = ("pi0", "embodied")
    PI05 = ("pi05", "embodied")

    def __new__(cls, value, category):
        obj = object.__new__(cls)
        obj._value_ = value
        obj.category = category
        return obj


def get_supported_model(model_type: str) -> SupportedModel:
    try:
        return SupportedModel(model_type)
    except ValueError as err:
        supported_models = [model.value for model in SupportedModel]
        raise NotImplementedError(
            f"Model type {model_type!r} is not supported. Supported models: {supported_models}"
        ) from err


def torch_dtype_from_precision(precision: Union[int, str, None]) -> torch.dtype | None:
    if precision in ["bf16", "bf16-mixed"]:
        return torch.bfloat16
    if precision in [16, "16", "fp16", "16-mixed"]:
        return torch.float16
    if precision in [32, "32", "fp32", "32-true"]:
        return torch.float32
    if precision in [None, "null"]:
        return None
    raise ValueError(f"Could not parse precision {precision!r} to a torch dtype")
