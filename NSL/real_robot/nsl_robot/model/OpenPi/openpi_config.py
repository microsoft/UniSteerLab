"""Shared task-facing configuration; family defaults remain in each adapter."""

from typing import Any

from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature
from lerobot.utils.constants import ACTION, OBS_STATE

from nsl_robot.config import cfg_get
from nsl_robot.model.OpenPi.openpi_common import (
    PRIMARY_IMAGE_KEY,
    WRIST_IMAGE_KEY,
    _resolve_policy_normalization_mode,
    _to_lerobot_normalization_mode,
    openpi_config_device,
    sync_normal_policy_horizon,
)


def openpi_config_kwargs(
    cfg: Any,
    *,
    device: str,
    family: str,
    action_lr_default: float,
    action_wd_default: float,
    warmup_default: int,
    min_lr_default: float,
    tokenizer_length_default: int,
) -> dict[str, Any]:
    config_device = openpi_config_device(device)
    action_dim = int(cfg_get(cfg, "action_dim", 7))
    proprio_dim = int(cfg_get(cfg, "proprio_dim", 7))
    internal_state_dim, internal_action_dim = _internal_dimensions(
        cfg, family=family, proprio_dim=proprio_dim, action_dim=action_dim
    )
    chunk_size = sync_normal_policy_horizon(cfg)
    image_resolution = (
        int(cfg_get(cfg, "image_resolution", (224, 224))[0]),
        int(cfg_get(cfg, "image_resolution", (224, 224))[1]),
    )
    train_vlm = bool(cfg_get(cfg, "train_vlm", False))
    action_lr = float(cfg_get(cfg, "action_lr", action_lr_default))
    action_wd = float(cfg_get(cfg, "action_weight_decay", action_wd_default))
    vlm_lr = float(cfg_get(cfg, "vlm_lr", action_lr))
    vlm_wd = float(cfg_get(cfg, "vlm_weight_decay", action_wd))
    if train_vlm and (abs(vlm_lr - action_lr) > 1e-12 or abs(vlm_wd - action_wd) > 1e-12):
        raise ValueError(
            f"original {family} path uses a single optimizer; "
            "set vlm_lr/action_lr and vlm_weight_decay/action_weight_decay to the same values"
        )

    lr_sched_cfg = cfg_get(cfg, "action_lr_scheduler", {}) or {}
    input_features = {
        PRIMARY_IMAGE_KEY: PolicyFeature(type=FeatureType.VISUAL, shape=(3, *image_resolution)),
        OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(proprio_dim,)),
    }
    if bool(cfg_get(cfg, "use_wrist", False)):
        input_features[WRIST_IMAGE_KEY] = PolicyFeature(
            type=FeatureType.VISUAL, shape=(3, *image_resolution)
        )

    output_features = {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(action_dim,))}

    model_dtype = (
        "bfloat16"
        if (bool(cfg_get(cfg, "use_bf16", True)) and not config_device.startswith("cpu"))
        else "float32"
    )
    model_dtype = str(cfg_get(cfg, "model_parameter_dtype", model_dtype))
    if model_dtype not in ("float32", "bfloat16"):
        raise ValueError("model_parameter_dtype must be float32 or bfloat16")
    state_norm_mode = _to_lerobot_normalization_mode(
        _resolve_policy_normalization_mode(cfg, "state_normalization_mode", "QUANTILES")
    )
    action_norm_mode = _to_lerobot_normalization_mode(
        _resolve_policy_normalization_mode(cfg, "action_normalization_mode", "QUANTILES")
    )

    return dict(
        n_obs_steps=1,
        input_features=input_features,
        output_features=output_features,
        device=config_device,
        paligemma_variant=str(cfg_get(cfg, f"{family}_paligemma_variant", "gemma_2b")),
        action_expert_variant=str(cfg_get(cfg, f"{family}_action_expert_variant", "gemma_300m")),
        dtype=model_dtype,
        chunk_size=chunk_size,
        n_action_steps=chunk_size,
        max_state_dim=internal_state_dim,
        max_action_dim=internal_action_dim,
        num_inference_steps=int(cfg_get(cfg, "num_inference_steps", 10)),
        image_resolution=image_resolution,
        normalization_mapping={
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": state_norm_mode,
            "ACTION": action_norm_mode,
        },
        gradient_checkpointing=bool(cfg_get(cfg, "gradient_checkpointing", False)),
        compile_model=bool(cfg_get(cfg, "use_torch_compile", False)),
        compile_mode=str(cfg_get(cfg, "torch_compile_mode", "max-autotune")),
        freeze_vision_encoder=bool(cfg_get(cfg, "freeze_vision_encoder", False)),
        train_expert_only=not train_vlm,
        optimizer_lr=action_lr,
        optimizer_weight_decay=action_wd,
        optimizer_grad_clip_norm=float(cfg_get(cfg, "max_grad_norm", 1.0)),
        scheduler_warmup_steps=int(cfg_get(lr_sched_cfg, "warmup_steps", warmup_default)),
        scheduler_decay_steps=int(
            cfg_get(lr_sched_cfg, "first_cycle_steps", cfg_get(cfg, "max_updates_total", 30000))
        ),
        scheduler_decay_lr=float(cfg_get(lr_sched_cfg, "min_lr", min_lr_default)),
        tokenizer_max_length=int(
            cfg_get(cfg, f"{family}_tokenizer_max_length", tokenizer_length_default)
        ),
    )


def _internal_dimensions(cfg, *, family, proprio_dim, action_dim):
    internal_state_dim = int(cfg_get(cfg, f"{family}_max_state_dim", 32))
    internal_action_dim = int(cfg_get(cfg, f"{family}_max_action_dim", 32))
    if internal_state_dim < proprio_dim:
        raise ValueError(
            f"{family}_max_state_dim ({internal_state_dim}) must be >= proprio_dim ({proprio_dim})"
        )
    if internal_action_dim < action_dim:
        raise ValueError(
            f"{family}_max_action_dim ({internal_action_dim}) must be >= action_dim ({action_dim})"
        )
    return internal_state_dim, internal_action_dim
