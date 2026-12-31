"""Configuration access at component boundaries; defaults belong to their owner."""

import math
from collections.abc import Mapping
from typing import Any


def cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    """Read mappings (including OmegaConf) or attribute configs without swallowing errors."""
    if cfg is None:
        return default
    if isinstance(cfg, Mapping):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def require_finite(
    name: str,
    value: float,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    exclusive_min: bool = False,
) -> None:
    """Validate a scalar without clipping or silently replacing invalid values."""
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")
    if minimum is not None and (
        value < minimum or (exclusive_min and value == minimum)
    ):
        operator = ">" if exclusive_min else ">="
        raise ValueError(f"{name} must be {operator} {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {value}")


def _select_model(model, custom):
    from nsl_robot.model.policy_config import has_explicit_policy_type, resolve_policy_type

    if has_explicit_policy_type(custom):
        selected = resolve_policy_type(custom)
        if model and model != selected:
            raise ValueError("Model and configuration conflict")
        model = selected
    if model not in (None, "pi0", "pi05", "smolvla"):
        raise ValueError(f"Unsupported model {model!r}")
    return model or "pi05"


def load_learner_config(algorithm, *, model=None, config=None, device=None):
    """Share model selection between the collector and the training CLI."""
    from pathlib import Path

    from omegaconf import OmegaConf

    if algorithm not in {"awr", "ppo", "sac"}:
        raise ValueError(f"Unknown NSL algorithm {algorithm!r}")
    root = Path(__file__).resolve().parents[1] / "configs"
    cfg = OmegaConf.load(root / f"{algorithm}.yaml")
    custom = OmegaConf.load(config) if config is not None else OmegaConf.create({})
    family = _select_model(model, custom)
    if family == "pi0":
        cfg.openpi_policy_type = family
        cfg.inference_checkpoint_path = "assets/pi0"
    elif family == "smolvla":
        del cfg.openpi_policy_type
        del cfg.openpi_tokenizer_path
        cfg = OmegaConf.merge(cfg, OmegaConf.load(root / "models/smolvla.yaml"))
    cfg = OmegaConf.merge(cfg, custom)
    if cfg.dsrl.trainer != "nsl_" + algorithm:
        raise ValueError("Algorithm and configuration disagree")
    if device:
        cfg.device = cfg.dsrl.device = device
        if algorithm == "awr":
            cfg.awr.device = device
    return cfg
