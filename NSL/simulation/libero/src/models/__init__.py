import torch
from omegaconf import DictConfig

from src.config import SupportedModel, get_supported_model, torch_dtype_from_precision


def get_model(cfg: DictConfig):
    model_type = get_supported_model(cfg.model_type)
    if model_type == SupportedModel.SMOLVLA:
        from src.models.embodiment.smolvla import get_model as build_model
    elif model_type == SupportedModel.PI0:
        from src.models.embodiment.pi0 import get_model as build_model
    elif model_type == SupportedModel.PI05:
        from src.models.embodiment.pi05 import get_model as build_model
    else:
        raise NotImplementedError(f"Unsupported embodied model {cfg.model_type}")

    model = build_model(cfg, torch_dtype_from_precision(cfg.precision))
    if torch.cuda.is_available():
        model = model.cuda()

    return model
