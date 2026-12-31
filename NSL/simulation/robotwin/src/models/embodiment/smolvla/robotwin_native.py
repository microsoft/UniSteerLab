from __future__ import annotations

import gc
import json
import os
from pathlib import Path
from typing import Any

import torch

from src.envs.robotwin.smolvla_io import (
    RoboTwinSmolVLAIOAdapter,
    repair_robotwin_smolvla_schema,
)

VLM_REVISION = "7b375e1b73b11138ff12fe22c8f2822d8fe03467"
VLM_CACHE_REPO = "models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct"
VLM_REQUIRED_METADATA = (
    "chat_template.json",
    "config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "tokenizer_config.json",
)


def _default_huggingface_hub_cache() -> Path:
    explicit = os.environ.get("HF_HUB_CACHE")
    if explicit:
        return Path(explicit).expanduser()
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return Path(hf_home).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def _is_complete_vlm_metadata_snapshot(path: Path) -> bool:
    return all((path / relative).is_file() for relative in VLM_REQUIRED_METADATA)


def _resolve_vlm_model_path(runtime_root: Path) -> Path:
    override = os.environ.get("ROBOTWIN_VLM_MODEL_PATH")
    if override:
        candidate = Path(override).expanduser().resolve()
        if not _is_complete_vlm_metadata_snapshot(candidate):
            raise ValueError(
                "Incomplete native SmolVLM2 metadata snapshot from "
                f"ROBOTWIN_VLM_MODEL_PATH: {candidate}"
            )
        return candidate

    relative_snapshot = Path(VLM_CACHE_REPO) / "snapshots" / VLM_REVISION
    candidates = (
        runtime_root / "cache" / "huggingface" / relative_snapshot,
        _default_huggingface_hub_cache() / relative_snapshot,
    )
    for candidate in candidates:
        candidate = candidate.expanduser().resolve()
        if _is_complete_vlm_metadata_snapshot(candidate):
            return candidate
    searched = ", ".join(str(path) for path in candidates)
    raise ValueError(
        "Incomplete native SmolVLM2 metadata snapshot. "
        f"Searched: {searched}. Set ROBOTWIN_VLM_MODEL_PATH to a complete "
        "local SmolVLM2 snapshot. The VLM model.safetensors file and the "
        "lerobot/smolvla_base snapshot are not required."
    )


def _validate_state_normalizer_contract(checkpoint: Path) -> dict[str, tuple[int, ...]]:
    processor_config_path = checkpoint / "policy_preprocessor.json"
    payload = json.loads(processor_config_path.read_text(encoding="utf-8"))
    steps = payload.get("steps") if isinstance(payload, dict) else None
    if not isinstance(steps, list):
        raise ValueError(f"Invalid SmolVLA preprocessor config: {processor_config_path}")
    normalizer_steps = [
        step
        for step in steps
        if isinstance(step, dict)
        and step.get("registry_name") == "normalizer_processor"
    ]
    if len(normalizer_steps) != 1:
        raise ValueError(
            "Expected exactly one SmolVLA normalizer processor, got "
            f"{len(normalizer_steps)}"
        )
    state_file = normalizer_steps[0].get("state_file")
    if not isinstance(state_file, str) or not state_file:
        raise ValueError("SmolVLA normalizer processor has no state_file")

    from safetensors import safe_open

    stats_path = checkpoint / state_file
    required_keys = (
        "observation.state.mean",
        "observation.state.std",
        "observation.state.min",
        "observation.state.max",
    )
    with safe_open(stats_path, framework="pt", device="cpu") as stats:
        available = set(stats.keys())
        missing = sorted(set(required_keys) - available)
        if missing:
            raise ValueError(
                f"RoboTwin SmolVLA normalizer is missing state statistics: {missing}"
            )
        shapes = {key: tuple(stats.get_tensor(key).shape) for key in required_keys}
    if set(shapes.values()) != {(14,)}:
        raise ValueError(
            "RoboTwin SmolVLA checkpoint does not prove the required 14-D state "
            f"contract: {shapes}"
        )
    return shapes


class RoboTwinNativeSmolVLAGenerator(torch.nn.Module):
    def __init__(self, model_cfg: Any) -> None:
        super().__init__()
        if not torch.cuda.is_available():
            raise RuntimeError("Native RoboTwin SmolVLA requires CUDA")
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
        checkpoint = Path(str(model_cfg.model_path)).resolve()
        if (
            not (checkpoint / "config.json").is_file()
            or not (checkpoint / "model.safetensors").is_file()
        ):
            raise ValueError(
                f"Invalid native RoboTwin SmolVLA checkpoint: {checkpoint}"
            )

        from lerobot.configs import PreTrainedConfig
        from lerobot.policies.factory import (
            get_policy_class,
            make_pre_post_processors,
        )
        from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks

        runtime_root = Path(
            os.environ.get(
                "ROBOTWIN_DSRL_RUNTIME",
                str(Path.home() / ".cache" / "robotwin"),
            )
        ).resolve()
        vlm_model_path = _resolve_vlm_model_path(runtime_root)
        config = PreTrainedConfig.from_pretrained(
            checkpoint,
            cli_overrides=[
                "--device=cpu",
                "--push_to_hub=false",
                f"--pretrained_path={checkpoint}",
                f"--vlm_model_name={vlm_model_path}",
                "--load_vlm_weights=false",
            ],
        )
        schema = repair_robotwin_smolvla_schema(config)
        state_stats = _validate_state_normalizer_contract(checkpoint)
        policy_class = get_policy_class(config.type)
        policy = (
            policy_class.from_pretrained(
                checkpoint,
                config=config,
                local_files_only=True,
                strict=True,
            )
            .to(device)
            .eval()
        )
        config.device = str(device)
        policy_device = next(policy.parameters()).device
        if policy_device != device:
            raise RuntimeError(
                f"Native RoboTwin policy device mismatch: {policy_device} != {device}"
            )
        preprocessor_overrides = {
            "device_processor": {"device": str(device)},
            "tokenizer_processor": {"tokenizer_name": str(vlm_model_path)},
        }
        if schema["preprocessor_rename_map"]:
            preprocessor_overrides["rename_observations_processor"] = {
                "rename_map": schema["preprocessor_rename_map"]
            }
        preprocessor, postprocessor = make_pre_post_processors(
            policy_cfg=config,
            pretrained_path=str(checkpoint),
            preprocessor_overrides=preprocessor_overrides,
        )
        self.policy = policy
        self.preprocessor = preprocessor
        self.postprocessor = postprocessor
        self.model_io_adapter = RoboTwinSmolVLAIOAdapter(config)
        self.make_att_2d_masks = make_att_2d_masks
        self._dsrl_state_dim = (
            int(policy.model.vlm_with_expert.config.text_config.hidden_size) * 2
            + schema["effective_state_shape"][0]
        )
        expected_contract = {
            "chunk_size": 50,
            "max_action_dim": 32,
            "action_dim": 14,
            "dsrl_state_dim": 1934,
        }
        actual_contract = {
            "chunk_size": int(config.chunk_size),
            "max_action_dim": int(config.max_action_dim),
            "action_dim": int(config.action_feature.shape[0]),
            "dsrl_state_dim": self._dsrl_state_dim,
        }
        if actual_contract != expected_contract:
            raise RuntimeError(
                f"Native RoboTwin SmolVLA contract mismatch: {actual_contract}"
            )
        for parameter in self.policy.parameters():
            parameter.requires_grad = False
        print(
            "[native][robotwin-generator] "
            f"device={device} checkpoint={checkpoint} schema={schema['name']} "
            f"state_stats={state_stats} contract={actual_contract}",
            flush=True,
        )

    def get_dsrl_state_dim(self) -> int:
        return self._dsrl_state_dim

    def _preprocess_observation(
        self, env_obs: dict[str, Any]
    ) -> tuple[dict[str, Any], torch.Tensor]:
        batch = self.model_io_adapter.preprocess_observation(env_obs)
        # The VLA normalizer may modify its input in place.
        raw_proprio = batch["observation.state"].clone()
        batch = self.preprocessor(batch)
        return self.policy._prepare_batch(batch), raw_proprio

    @staticmethod
    def _extract_dsrl_state(
        prefix_last_layer: torch.Tensor, raw_proprio: torch.Tensor
    ) -> torch.Tensor:
        if prefix_last_layer.ndim != 3:
            raise ValueError(
                "RoboTwin prefix layer must have shape [batch, tokens, hidden]"
            )
        return torch.cat(
            [
                prefix_last_layer[:, -1, :].float(),
                prefix_last_layer.mean(dim=1).float(),
                raw_proprio.to(device=prefix_last_layer.device, dtype=torch.float32),
            ],
            dim=-1,
        )

    @torch.inference_mode()
    def obs_to_prefix(self, env_obs: dict[str, Any]) -> dict[str, Any]:
        batch, raw_proprio = self._preprocess_observation(env_obs)
        images, image_masks = self.policy.prepare_images(batch)
        state = self.policy.prepare_state(batch)
        language_tokens = batch["observation.language.tokens"]
        language_masks = batch["observation.language.attention_mask"]
        prefix_embeds, prefix_pad_masks, prefix_attention_masks = (
            self.policy.model.embed_prefix(
                images,
                image_masks,
                language_tokens,
                language_masks,
                state=state,
            )
        )
        attention_masks = self.make_att_2d_masks(
            prefix_pad_masks,
            prefix_attention_masks,
        )
        position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        outputs_embeds, past_key_values = self.policy.model.vlm_with_expert.forward(
            attention_mask=attention_masks,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embeds, None],
            use_cache=self.policy.config.use_cache,
            fill_kv_cache=True,
        )
        prefix_last_layer = outputs_embeds[0]
        dsrl_state = self._extract_dsrl_state(prefix_last_layer, raw_proprio)
        if tuple(dsrl_state.shape) != (
            int(prefix_pad_masks.shape[0]),
            self._dsrl_state_dim,
        ):
            raise RuntimeError(f"Unexpected RoboTwin DSRL state: {dsrl_state.shape}")
        return {
            "prefix_last_layer": prefix_last_layer,
            "prefix_pad_masks": prefix_pad_masks,
            "past_key_values": past_key_values,
            "dsrl_state": dsrl_state,
        }

    def prefix_to_dsrl_state(self, prefix: dict[str, Any]) -> torch.Tensor:
        dsrl_state = prefix.get("dsrl_state")
        if not isinstance(dsrl_state, torch.Tensor) or dsrl_state.ndim != 2:
            raise TypeError("Native RoboTwin prefix is missing its DSRL state")
        if int(dsrl_state.shape[1]) != self._dsrl_state_dim:
            raise ValueError(f"Unexpected RoboTwin DSRL state: {dsrl_state.shape}")
        return dsrl_state.detach().cpu().float()

    @torch.inference_mode()
    def _prefix_to_normalized_action_chunks(
        self,
        prefix: dict[str, Any],
        policy_noise: torch.Tensor,
    ) -> torch.Tensor:
        prefix_pad_masks = prefix.get("prefix_pad_masks")
        past_key_values = prefix.get("past_key_values")
        if not isinstance(prefix_pad_masks, torch.Tensor) or past_key_values is None:
            raise TypeError("Invalid native RoboTwin prefix")
        expected_shape = (
            int(prefix_pad_masks.shape[0]),
            int(self.policy.config.chunk_size),
            int(self.policy.config.max_action_dim),
        )
        if tuple(policy_noise.shape) != expected_shape:
            raise ValueError(
                f"Expected RoboTwin policy noise {expected_shape}, got {tuple(policy_noise.shape)}"
            )
        normalized = policy_noise.to(
            device=prefix_pad_masks.device,
            dtype=torch.float32,
        )
        step_size = -1.0 / float(self.policy.config.num_steps)
        for step_index in range(int(self.policy.config.num_steps)):
            timestep = torch.tensor(
                1.0 + step_index * step_size,
                dtype=torch.float32,
                device=prefix_pad_masks.device,
            ).expand(expected_shape[0])
            velocity = self.policy.model.denoise_step(
                x_t=normalized,
                prefix_pad_masks=prefix_pad_masks,
                past_key_values=past_key_values,
                timestep=timestep,
            )
            normalized = normalized + step_size * velocity
        action_dim = int(self.policy.config.action_feature.shape[0])
        normalized = normalized[:, :, :action_dim]
        if self.policy.config.adapt_to_pi_aloha:
            normalized = self.policy._pi_aloha_encode_actions(normalized)
        return normalized

    @torch.inference_mode()
    def prefix_to_action_chunks(
        self,
        prefix: dict[str, Any],
        policy_noise: torch.Tensor,
        **kwargs: Any,
    ) -> torch.Tensor:
        del kwargs
        normalized = self._prefix_to_normalized_action_chunks(prefix, policy_noise)
        raw = self.postprocessor(normalized)
        raw = self.model_io_adapter.postprocess_action(raw)
        return raw.detach().cpu().float()

    def close(self) -> None:
        del self.policy
        del self.preprocessor
        del self.postprocessor
        gc.collect()
        torch.cuda.empty_cache()
