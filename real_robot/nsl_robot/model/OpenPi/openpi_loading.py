"""Local pretrained-directory and trainer-checkpoint loading for OpenPI."""

from pathlib import Path
from typing import Any

from lerobot.configs import PreTrainedConfig
from safetensors.torch import load_file as load_safetensors_file

from nsl_robot.model.OpenPi.openpi_common import (
    _load_training_checkpoint,
    _resolve_checkpoint_path,
    openpi_config_device,
)


def _remove_pi0_dataset_buffers(weights):
    """Use the robot dataset's statistics in place of embedded LeRobot buffers."""
    for prefix in (
        "normalize_inputs.buffer_observation_state",
        "normalize_targets.buffer_action",
        "unnormalize_outputs.buffer_action",
    ):
        for stat in ("mean", "std"):
            weights.pop(f"{prefix}.{stat}", None)


def _load_pretrained_directory_checkpoint(
    resolved_path: str,
    *,
    device: str,
    policy_type: type,
    config_type: type,
    parameter_dtype: str | None = None,
    runtime_config: PreTrainedConfig | None = None,
):
    config = PreTrainedConfig.from_pretrained(
        pretrained_name_or_path=resolved_path, local_files_only=True
    )
    if not isinstance(config, config_type):
        raise TypeError(f"Expected {config_type.__name__} from {resolved_path}, got {type(config)}")

    config.device = openpi_config_device(device)
    if parameter_dtype is not None:
        config.dtype = parameter_dtype
    for name in ("train_expert_only", "freeze_vision_encoder", "gradient_checkpointing"):
        if hasattr(runtime_config, name):
            setattr(config, name, getattr(runtime_config, name))
    policy = policy_type(config)

    model_file = Path(resolved_path) / "model.safetensors"
    if not model_file.is_file():
        raise FileNotFoundError(f"model.safetensors not found under {resolved_path}")

    original_state_dict = load_safetensors_file(str(model_file), device=device)
    if config.type == "pi0":
        _remove_pi0_dataset_buffers(original_state_dict)
    fixed_state_dict = policy._fix_pytorch_state_dict_keys(original_state_dict, policy.config)
    remapped_state_dict = {
        (key if key.startswith("model.") else f"model.{key}"): value
        for key, value in fixed_state_dict.items()
    }
    policy.load_state_dict(remapped_state_dict, strict=True)
    policy.to(device).eval()
    return policy, config


def load_openpi_policy(
    cfg: Any,
    *,
    config: PreTrainedConfig,
    policy_type: type,
    config_type: type,
    family: str,
    device: str,
    checkpoint_path: str | None = None,
):
    resolved_path = _resolve_checkpoint_path(cfg, checkpoint_path)
    if not resolved_path:
        raise ValueError(
            f"No original {family} model source configured. Set inference_checkpoint_path, "
            "resume_checkpoint_path, init_ckpt, or pretrained_model_path."
        )

    path_obj = Path(resolved_path)
    if path_obj.is_dir():
        policy, loaded_config = _load_pretrained_directory_checkpoint(
            resolved_path,
            device=device,
            policy_type=policy_type,
            config_type=config_type,
            parameter_dtype=config.dtype,
            runtime_config=config,
        )
        return policy, loaded_config, None

    if path_obj.is_file() and path_obj.suffix == ".pt":
        policy = policy_type(config)
        checkpoint = _load_training_checkpoint(
            policy, resolved_path, device=device, family_name=family
        )
        policy.to(device).eval()
        return policy, config, checkpoint

    raise ValueError(
        f"Unsupported original {family} model source: {resolved_path}. "
        "Expected a pretrained directory with model.safetensors or a trainer-produced .pt checkpoint."
    )
