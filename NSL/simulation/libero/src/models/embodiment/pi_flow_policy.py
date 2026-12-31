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

from pathlib import Path
from typing import Any

import torch
from lerobot.policies.common.flow_matching import euler_integrate
from lerobot.policies.common.vla_utils import (
    make_att_2d_masks,
    prepare_attention_masks_4d,
)
from lerobot.utils.constants import (
    ACTION,
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
)
from safetensors.torch import load_file
from torch import nn

from src.envs.model_io import ModelIOAdapter
from src.models.embodiment.modules.dsrl_actor import append_raw_proprio


def pop_pi0_stats(weights):
    """Read the embedded mean/std buffers in older LeRobot Pi0 exports."""
    if "normalize_inputs.buffer_observation_state.mean" not in weights:
        return None

    def pop_pair(prefix):
        return {stat: weights.pop(f"{prefix}.{stat}") for stat in ("mean", "std")}

    state = pop_pair("normalize_inputs.buffer_observation_state")
    action = pop_pair("unnormalize_outputs.buffer_action")
    targets = pop_pair("normalize_targets.buffer_action")
    if any(not torch.equal(action[k], targets[k]) for k in action):
        raise ValueError("Inconsistent Pi0 action normalization statistics")
    return {"observation.state": state, ACTION: action}


def load_pi_policy(
    *,
    cfg,
    torch_dtype: torch.dtype | None,
    policy_class: type[nn.Module],
    model_name: str,
) -> nn.Module:
    from lerobot.configs.policies import PreTrainedConfig

    model_path = Path(str(cfg.model_path)).expanduser()
    model_file = model_path / "model.safetensors"
    if not model_file.is_file():
        raise FileNotFoundError(f"Missing {model_name} checkpoint: {model_file}")

    policy_config = PreTrainedConfig.from_pretrained(model_path)
    if not isinstance(policy_config, policy_class.config_class):
        raise ValueError(f"Expected {model_name} checkpoint, got {policy_config.type}")
    policy_config.device = "cpu"
    if cfg.get("compile_model", None) is not None:
        policy_config.compile_model = bool(cfg.compile_model)
    if torch_dtype in {None, torch.float32}:
        policy_config.dtype = "float32"
    elif torch_dtype == torch.bfloat16:
        policy_config.dtype = "bfloat16"
    else:
        raise ValueError(
            f"{model_name} supports fp32 or bf16 precision, "
            f"got torch dtype {torch_dtype}"
        )

    policy = policy_class(policy_config)
    checkpoint_state = load_file(str(model_file), device="cpu")
    if policy_config.type == "pi0":
        policy.embedded_stats = pop_pi0_stats(checkpoint_state)
    checkpoint_state = policy._fix_pytorch_state_dict_keys(
        checkpoint_state,
        policy.config,
    )
    remapped_state = {
        key if key.startswith("model.") else f"model.{key}": value
        for key, value in checkpoint_state.items()
    }
    policy.load_state_dict(remapped_state, strict=True)
    return policy.requires_grad_(False).eval()


class PiFlowPolicyForDSRLActionPrediction(nn.Module):
    """Shared frozen Pi flow-policy contract used by DSRL."""

    model_name = "Pi"
    pooled_variant = ""
    pooled_proprio_variant = ""

    def __init__(self, cfg, policy: nn.Module) -> None:
        super().__init__()
        self.policy = policy
        self.model_path = str(cfg.model_path)
        self.tokenizer_path = getattr(cfg, "tokenizer_path", None)
        self.model_io_adapter: ModelIOAdapter | None = None
        self.policy_preprocessor, self.policy_postprocessor = (
            self._build_policy_processors()
        )

    def _build_policy_processors(self):
        from lerobot.policies.factory import make_pre_post_processors

        overrides = {"device_processor": {"device": str(self.policy.config.device)}}
        if self.tokenizer_path:
            overrides["tokenizer_processor"] = {"tokenizer_name": self.tokenizer_path}
        post_overrides = {}
        stats = getattr(self.policy, "embedded_stats", None)
        if stats:
            cfg = self.policy.config
            overrides["normalizer_processor"] = {
                "features": {**cfg.input_features, **cfg.output_features},
                "stats": stats,
            }
            post_overrides["unnormalizer_processor"] = {
                "features": cfg.output_features, "stats": stats,
            }
        return make_pre_post_processors(
            policy_cfg=self.policy.config,
            pretrained_path=self.model_path,
            preprocessor_overrides=overrides,
            postprocessor_overrides=post_overrides,
        )

    def set_model_io_adapter(self, adapter: ModelIOAdapter) -> None:
        self.model_io_adapter = adapter

    def _require_model_io_adapter(self) -> ModelIOAdapter:
        if self.model_io_adapter is None:
            raise RuntimeError("Model I/O adapter must be configured before inference")
        return self.model_io_adapter

    def get_action_dim(self) -> int:
        return int(self.policy.config.output_features[ACTION].shape[0])


    def _native_expert_autocast(self):
        parameter = next(self.policy.parameters())
        return torch.autocast(
            device_type=parameter.device.type,
            dtype=torch.bfloat16,
            enabled=(
                parameter.device.type == "cuda"
                and getattr(
                    self,
                    "_native_expert_autocast_dtype",
                    parameter.dtype,
                )
                == torch.bfloat16
            ),
        )


    def _preprocess_obs_batch(
        self,
        env_obs: dict[str, Any],
        *,
        device: torch.device,
    ) -> dict[str, Any]:
        batch_obs = self._require_model_io_adapter().preprocess_observation(env_obs)
        batch_obs = self.policy_preprocessor(batch_obs)
        return {
            key: value.to(device) if isinstance(value, torch.Tensor) else value
            for key, value in batch_obs.items()
        }

    def get_dsrl_state_dim(self, model_variant: str, proprio_dim: int = 0) -> int:
        model_variant = str(model_variant).lower()
        proprio_dim = int(proprio_dim)
        hidden_size = int(
            self.policy.model.paligemma_with_expert.paligemma.config.text_config.hidden_size
        )
        pooled_dim = hidden_size * 2
        if model_variant == self.pooled_variant:
            if proprio_dim != 0:
                raise ValueError(
                    f"{self.pooled_variant} does not consume raw proprio"
                )
            return pooled_dim
        if model_variant == self.pooled_proprio_variant:
            if proprio_dim <= 0:
                raise ValueError(f"proprio_dim must be > 0, got {proprio_dim}")
            return pooled_dim + proprio_dim
        raise ValueError(
            f"{self.model_name} does not support model variant {model_variant!r}"
        )

    @torch.no_grad()
    def _build_context_from_batch(
        self,
        batch_obs: dict[str, Any],
    ) -> dict[str, Any]:
        images, image_masks = self.policy._preprocess_images(batch_obs)
        tokens = batch_obs[OBS_LANGUAGE_TOKENS]
        token_masks = batch_obs[OBS_LANGUAGE_ATTENTION_MASK]
        prefix_embs, prefix_pad_masks, prefix_att_masks = (
            self.policy.model.embed_prefix(
                images,
                image_masks,
                tokens,
                token_masks,
            )
        )
        prefix_att_2d_masks = make_att_2d_masks(
            prefix_pad_masks,
            prefix_att_masks,
        )
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        prefix_att_4d_masks = prepare_attention_masks_4d(prefix_att_2d_masks)

        language_model = (
            self.policy.model.paligemma_with_expert.paligemma.model.language_model
        )
        language_model.config._attn_implementation = "eager"
        outputs, past_key_values = self.policy.model.paligemma_with_expert.forward(
            attention_mask=prefix_att_4d_masks,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )
        return {
            "prefix_last_layer": outputs[0],
            "prefix_pad_masks": prefix_pad_masks,
            "past_key_values": past_key_values,
        }

    @torch.no_grad()
    def encode_observation(self, env_obs: dict[str, Any]) -> dict[str, Any]:
        device = next(self.policy.parameters()).device
        batch_obs = self._preprocess_obs_batch(env_obs, device=device)
        with self._native_expert_autocast():
            return self._build_context_from_batch(batch_obs)

    @torch.no_grad()
    def context_to_dsrl_state(
        self,
        context: dict[str, Any],
        env_obs: dict[str, Any],
        model_variant: str,
    ) -> torch.Tensor:
        model_variant = str(model_variant).lower()
        if model_variant not in {
            self.pooled_variant,
            self.pooled_proprio_variant,
        }:
            raise ValueError(
                f"{self.model_name} does not support model variant {model_variant!r}"
            )

        prefix_last_layer = context["prefix_last_layer"]
        prefix_pad_masks = context["prefix_pad_masks"].to(dtype=torch.bool)
        if prefix_last_layer.ndim != 3 or prefix_pad_masks.ndim != 2:
            raise ValueError(
                f"Invalid {self.model_name} context shapes: "
                f"last_layer={tuple(prefix_last_layer.shape)}, "
                f"pad_masks={tuple(prefix_pad_masks.shape)}"
            )
        if tuple(prefix_last_layer.shape[:2]) != tuple(prefix_pad_masks.shape):
            raise ValueError(
                f"{self.model_name} context token/mask shape mismatch: "
                f"last_layer={tuple(prefix_last_layer.shape)}, "
                f"pad_masks={tuple(prefix_pad_masks.shape)}"
            )

        token_positions = torch.arange(
            prefix_pad_masks.shape[1],
            device=prefix_pad_masks.device,
        ).unsqueeze(0)
        last_valid_indices = torch.where(
            prefix_pad_masks,
            token_positions,
            torch.full_like(token_positions, -1),
        ).amax(dim=1)
        if bool(torch.any(last_valid_indices < 0).item()):
            raise ValueError(
                f"Every {self.model_name} context must contain a valid token"
            )
        batch_indices = torch.arange(
            prefix_last_layer.shape[0],
            device=prefix_last_layer.device,
        )
        last_valid_token = prefix_last_layer[
            batch_indices,
            last_valid_indices.to(device=prefix_last_layer.device),
        ].float()

        mask = prefix_pad_masks.to(
            device=prefix_last_layer.device,
            dtype=prefix_last_layer.dtype,
        ).unsqueeze(-1)
        token_mean = (prefix_last_layer * mask).sum(dim=1) / mask.sum(
            dim=1
        ).clamp_min(1)
        state = torch.cat((last_valid_token, token_mean.float()), dim=-1).detach().cpu()
        if model_variant == self.pooled_proprio_variant:
            if "states" not in env_obs:
                raise KeyError(
                    f"{self.pooled_proprio_variant} requires env_obs['states']"
                )
            state = append_raw_proprio(state, env_obs["states"])
        return state

    def _denoise_step(
        self,
        context: dict[str, Any],
        x_t: torch.Tensor,
        timestep: torch.Tensor,
    ) -> torch.Tensor:
        raise NotImplementedError

    @torch.no_grad()
    def _sample_action_chunk_from_context(
        self,
        context: dict[str, Any],
        policy_noise: torch.Tensor,
    ) -> torch.Tensor:
        prefix_pad_masks = context["prefix_pad_masks"]
        batch_size = int(prefix_pad_masks.shape[0])
        expected_shape = (
            batch_size,
            int(self.policy.config.chunk_size),
            int(self.policy.config.max_action_dim),
        )
        if tuple(policy_noise.shape) != expected_shape:
            raise ValueError(
                f"policy_noise must have shape {expected_shape}, "
                f"got {tuple(policy_noise.shape)}"
            )

        policy_noise = policy_noise.to(
            device=prefix_pad_masks.device,
            dtype=torch.float32,
        )
        with self._native_expert_autocast():
            action_chunk = euler_integrate(
                lambda x_t, timestep: self._denoise_step(context, x_t, timestep),
                policy_noise,
                int(self.policy.config.num_inference_steps),
            )
        return action_chunk[:, :, : self.get_action_dim()]

    @torch.no_grad()
    def normalized_action_chunks_to_env(
        self,
        normalized_actions: torch.Tensor,
    ) -> torch.Tensor:
        if normalized_actions.ndim not in {3, 4}:
            raise ValueError(
                "normalized action chunks must have shape [B,H,A] or [B,N,H,A], "
                f"got {tuple(normalized_actions.shape)}"
            )
        leading_shape = tuple(normalized_actions.shape[:-2])
        flattened = normalized_actions.reshape(
            -1,
            int(normalized_actions.shape[-2]),
            int(normalized_actions.shape[-1]),
        )
        actions = self.policy_postprocessor(flattened)
        actions = self._require_model_io_adapter().postprocess_action(actions)
        return actions.reshape(*leading_shape, *actions.shape[-2:]).detach().cpu()

    @torch.no_grad()
    def context_to_action_chunks(
        self,
        context: dict[str, Any],
        policy_noise: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        if kwargs:
            raise ValueError(
                f"{self.model_name} context action decoding received unsupported "
                f"options: {sorted(kwargs)}"
            )
        normalized_actions = self._sample_action_chunk_from_context(
            context,
            policy_noise,
        )
        return self.normalized_action_chunks_to_env(normalized_actions)
