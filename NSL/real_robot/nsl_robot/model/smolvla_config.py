"""Native SmolVLA architecture and task-facing configuration."""

from copy import deepcopy
from pathlib import Path

import draccus
import json
from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature, PreTrainedConfig
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.utils.constants import ACTION, OBS_STATE
import torch

from nsl_robot.config import cfg_get
from nsl_robot.model.OpenPi.openpi_common import (
    PRIMARY_IMAGE_KEY,
    WRIST_IMAGE_KEY,
    _resolve_checkpoint_path,
    _resolve_policy_normalization_mode,
    _to_lerobot_normalization_mode,
    openpi_config_device,
    sync_normal_policy_horizon,
)

# Only native architecture / processor settings belong in the smolvla block.
NATIVE_FIELDS = {
    "vlm_model_name",
    "num_vlm_layers",
    "num_expert_layers",
    "expert_width_multiplier",
    "attention_mode",
    "self_attn_every_n_layers",
    "resize_imgs_with_padding",
    "empty_cameras",
    "prefix_length",
    "pad_language_to",
    "tokenizer_max_length",
    "add_image_special_tokens",
    "min_period",
    "max_period",
    "train_state_proj",
}


def checkpoint_source(cfg, explicit=None):
    path = _resolve_checkpoint_path(cfg, explicit)
    if not path:
        raise ValueError(
            "SmolVLA requires a local pretrained_model_path/init_ckpt or trainer .pt checkpoint"
        )
    return Path(path)


def read_smolvla_config(path):
    payload = None
    if path.is_dir():
        metadata = json.loads((path / "config.json").read_text())
    elif path.is_file() and path.suffix == ".pt":
        # Draccus preserves these two string enums in native policy configs.
        with torch.serialization.safe_globals([FeatureType, NormalizationMode]):
            payload = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or not {"model", "policy_config"} <= payload.keys():
            raise ValueError("SmolVLA trainer checkpoint must include model and policy_config")
        metadata = dict(payload["policy_config"])
    else:
        raise ValueError(f"Unsupported SmolVLA checkpoint {path}")
    metadata.pop("freeze_text_model", None)
    if metadata.get("train_expert_only") is None:
        metadata.pop("train_expert_only", None)
    if metadata.get("pretrained_revision") is None:
        metadata.pop("pretrained_revision", None)
    config = draccus.decode(PreTrainedConfig, metadata)
    if not isinstance(config, SmolVLAConfig):
        raise TypeError(f"Expected a SmolVLA checkpoint at {path}")
    return config, payload


def build_smolvla_config(cfg, *, device, pretrained=None):
    config = (
        deepcopy(pretrained)
        if pretrained is not None
        else SmolVLAConfig(device=openpi_config_device(device))
    )
    _apply_native_options(config, cfg)
    config.device = openpi_config_device(device)
    config.load_vlm_weights = False  # The complete policy weights are loaded below, once.
    _configure_shape(config, cfg, pretrained)
    config.input_features, config.output_features = task_features(cfg)
    config.validate_features()
    config.normalization_mapping = {
        "VISUAL": NormalizationMode.IDENTITY,
        "STATE": _to_lerobot_normalization_mode(
            _resolve_policy_normalization_mode(cfg, "state_normalization_mode", "MEAN_STD")
        ),
        "ACTION": _to_lerobot_normalization_mode(
            _resolve_policy_normalization_mode(cfg, "action_normalization_mode", "MEAN_STD")
        ),
    }
    if cfg_get(cfg, "train_vlm", None) is not None:
        config.train_expert_only = not bool(cfg_get(cfg, "train_vlm"))
    if cfg_get(cfg, "freeze_vision_encoder", None) is not None:
        config.freeze_vision_encoder = bool(cfg_get(cfg, "freeze_vision_encoder"))
    config.compile_model = bool(cfg_get(cfg, "use_torch_compile", False))
    if config.adapt_to_pi_aloha or config.rtc_config is not None:
        raise ValueError("SmolVLA supports absolute actions without Aloha conversion or RTC")
    _configure_optimizer(config, cfg, pretrained is not None)
    return config


def task_features(cfg):
    resolution = tuple(int(x) for x in cfg_get(cfg, "image_resolution", (224, 224)))
    images = (
        [PRIMARY_IMAGE_KEY, WRIST_IMAGE_KEY]
        if cfg_get(cfg, "use_wrist", False)
        else [PRIMARY_IMAGE_KEY]
    )
    inputs = {key: PolicyFeature(type=FeatureType.VISUAL, shape=(3, *resolution)) for key in images}
    inputs[OBS_STATE] = PolicyFeature(
        type=FeatureType.STATE, shape=(int(cfg_get(cfg, "proprio_dim", 7)),)
    )
    return inputs, {
        ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(int(cfg_get(cfg, "action_dim", 7)),))
    }


def _configure_optimizer(config, cfg, has_checkpoint):
    source = str(cfg_get(cfg, "policy_train_hparam_source", "ckpt"))
    if source not in {"ckpt", "config"}:
        raise ValueError("policy_train_hparam_source must be ckpt or config")
    if has_checkpoint and source == "ckpt":
        return
    config.optimizer_lr = float(cfg_get(cfg, "action_lr", config.optimizer_lr))
    config.optimizer_weight_decay = float(
        cfg_get(cfg, "action_weight_decay", config.optimizer_weight_decay)
    )
    config.optimizer_grad_clip_norm = float(
        cfg_get(cfg, "max_grad_norm", config.optimizer_grad_clip_norm)
    )
    if not config.train_expert_only:
        for key, expected in [
            ("vlm_lr", config.optimizer_lr),
            ("vlm_weight_decay", config.optimizer_weight_decay),
        ]:
            if float(cfg_get(cfg, key, expected)) != expected:
                raise ValueError(
                    "SmolVLA uses a single optimizer; VLM and action hyperparameters must agree"
                )
    schedule = cfg_get(cfg, "action_lr_scheduler", {})
    for field, key in [
        ("scheduler_warmup_steps", "warmup_steps"),
        ("scheduler_decay_steps", "first_cycle_steps"),
        ("scheduler_decay_lr", "min_lr"),
    ]:
        setattr(config, field, cfg_get(schedule, key, getattr(config, field)))


def _configure_shape(config, cfg, pretrained):
    horizon = sync_normal_policy_horizon(cfg)
    if pretrained is not None and config.chunk_size != horizon:
        raise ValueError(
            f"Checkpoint chunk_size={config.chunk_size} differs from horizon_steps={horizon}"
        )
    config.chunk_size = config.n_action_steps = horizon
    config.num_steps = int(cfg_get(cfg, "num_inference_steps", 10))
    if config.num_steps < 1:
        raise ValueError("num_inference_steps must be positive")
    for field, external in [("max_state_dim", "proprio_dim"), ("max_action_dim", "action_dim")]:
        width = int(cfg_get(cfg, f"smolvla_{field}", getattr(config, field)))
        if pretrained is not None and width != getattr(pretrained, field):
            raise ValueError(f"smolvla_{field} differs from checkpoint")
        if width < int(cfg_get(cfg, external, 7)):
            raise ValueError(f"smolvla_{field} must be >= {external}")
        setattr(config, field, width)


def _apply_native_options(config, cfg):
    options = dict(cfg_get(cfg, "smolvla", {}) or {})
    unknown = options.keys() - NATIVE_FIELDS
    if unknown:
        raise ValueError(f"Unsupported smolvla settings: {sorted(unknown)}")
    for key, value in options.items():
        setattr(config, key, tuple(value) if key == "resize_imgs_with_padding" else value)
