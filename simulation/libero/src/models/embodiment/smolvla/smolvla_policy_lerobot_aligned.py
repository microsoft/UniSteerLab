# Copyright 2025 The RLinf Authors.
# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
#
# Modified for the NSL release.

from __future__ import annotations

import logging
from typing import Any

import torch
from lerobot.policies.common.vla_utils import make_att_2d_masks
from omegaconf import DictConfig

from src.envs.model_io import ModelIOAdapter
from src.models.embodiment.modules.dsrl_actor import (
    REAL_ROBOT_ALIGNED,
    SMOLVLA_POOLED,
    SMOLVLA_POOLED_PROPRIO,
    append_raw_proprio,
)
from src.models.embodiment.modules.value_head import ValueHead


class SmolVLAForRLActionPrediction(torch.nn.Module):
    """Frozen LeRobot generator for encoding context and decoding the NSL sample."""

    def __init__(self, cfg, policy) -> None:
        super().__init__()
        self.policy = policy
        self.model_path = cfg.model_path
        self._sanitize_invalid_normalizer_stats()
        self.policy_preprocessor, self.policy_postprocessor = (
            self._build_policy_processors(cfg)
        )
        # Constructing this head consumes RNG draws before learner initialization.
        if cfg.get("add_value_head", False):
            state_dim = cfg.get("state_dim", 9)
            self.value_head = ValueHead(
                input_dim=state_dim,
                hidden_sizes=(512, 128),
                output_dim=1,
                activation="relu",
                bias_last=True,
            )
        self.model_io_adapter: ModelIOAdapter | None = None

    def _sanitize_invalid_normalizer_stats(self) -> None:
        """Replace invalid normalizer stats to keep runtime stable.

        Some exported model artifacts may contain inf/nan in normalization buffers,
        which causes lerobot's Normalize.forward() assertions to abort execution.
        """
        fixed_count = 0

        def _maybe_fix(name: str, tensor: torch.Tensor) -> int:
            lname = name.lower()
            if (
                "normalize" not in lname
                and "normalizer" not in lname
                and "unnormalize" not in lname
            ):
                return 0
            if "mean" not in lname and "std" not in lname:
                return 0
            if not (torch.isinf(tensor).any() or torch.isnan(tensor).any()):
                return 0

            with torch.no_grad():
                if "std" in lname:
                    tensor.copy_(torch.ones_like(tensor))
                else:
                    tensor.copy_(torch.zeros_like(tensor))
            return 1

        for name, param in self.policy.named_parameters():
            fixed_count += _maybe_fix(name, param)

        for name, buffer in self.policy.named_buffers():
            fixed_count += _maybe_fix(name, buffer)

        if fixed_count > 0:
            logging.warning(
                "[SmolVLA] Found invalid normalization stats in %d tensors under %s; "
                "replaced with safe defaults (mean=0, std=1).",
                fixed_count,
                self.model_path,
            )

    def _build_policy_processors(self, cfg: DictConfig):
        from lerobot.policies.factory import make_pre_post_processors

        return make_pre_post_processors(
            policy_cfg=self.policy.config,
            pretrained_path=cfg.model_path,
            preprocessor_overrides={
                "device_processor": {"device": str(self.policy.config.device)},
            },
        )

    def set_model_io_adapter(self, adapter: ModelIOAdapter) -> None:
        self.model_io_adapter = adapter

    def _require_model_io_adapter(self) -> ModelIOAdapter:
        if self.model_io_adapter is None:
            raise RuntimeError("Model I/O adapter must be configured before inference")
        return self.model_io_adapter

    def get_action_dim(self) -> int:
        return int(self.policy.config.action_feature.shape[0])

    def _postprocess_action(self, action: torch.Tensor) -> torch.Tensor:
        action = self.policy_postprocessor(action)
        return self._require_model_io_adapter().postprocess_action(action)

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

    def _get_pooled_state_dim(self) -> int:
        hidden_size = int(
            self.policy.model.vlm_with_expert.config.text_config.hidden_size
        )
        return hidden_size * 2

    def get_vla_token_dim(self) -> int:
        return int(self.policy.model.vlm_with_expert.config.text_config.hidden_size)

    def get_dsrl_state_dim(self, model_variant: str, proprio_dim: int = 0) -> int:
        model_variant = str(model_variant).lower()
        proprio_dim = int(proprio_dim)
        if model_variant == SMOLVLA_POOLED:
            if proprio_dim != 0:
                raise ValueError("smolvla_pooled does not consume raw proprio")
            return self._get_pooled_state_dim()
        if model_variant == SMOLVLA_POOLED_PROPRIO:
            if proprio_dim <= 0:
                raise ValueError(f"proprio_dim must be > 0, got {proprio_dim}")
            return self._get_pooled_state_dim() + proprio_dim
        if model_variant == REAL_ROBOT_ALIGNED:
            if proprio_dim <= 0:
                raise ValueError(f"proprio_dim must be > 0, got {proprio_dim}")
            return self.get_vla_token_dim() + proprio_dim
        raise ValueError(f"SmolVLA does not support model variant {model_variant!r}")

    @torch.no_grad()
    def _build_prefix_from_batch(self, batch_obs: dict[str, Any]) -> dict[str, Any]:
        images, img_masks = self.policy.prepare_images(batch_obs)
        state = self.policy.prepare_state(batch_obs)
        lang_tokens = batch_obs["observation.language.tokens"]
        lang_masks = batch_obs["observation.language.attention_mask"]

        prefix_embs, prefix_pad_masks, prefix_att_masks = (
            self.policy.model.embed_prefix(
                images,
                img_masks,
                lang_tokens,
                lang_masks,
                state=state,
            )
        )

        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1

        outputs_embeds, past_key_values = self.policy.model.vlm_with_expert.forward(
            attention_mask=prefix_att_2d_masks,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=self.policy.config.use_cache,
        )

        return {
            "prefix_last_layer": outputs_embeds[0],
            "prefix_pad_masks": prefix_pad_masks,
            "past_key_values": past_key_values,
            "num_lang_tokens": int(lang_tokens.shape[1]),
            "state_seq_len": 1 if state.ndim == 2 else int(state.shape[1]),
            "total_prefix_tokens": int(prefix_embs.shape[1]),
        }

    @torch.no_grad()
    def encode_observation(self, env_obs: dict[str, Any]) -> dict[str, Any]:
        device = next(self.policy.parameters()).device
        batch_obs = self._preprocess_obs_batch(env_obs, device=device)
        with self._native_expert_autocast():
            return self._build_prefix_from_batch(batch_obs)

    @torch.no_grad()
    def context_to_dsrl_state(
        self,
        context: dict[str, Any],
        env_obs: dict[str, Any],
        model_variant: str,
    ) -> torch.Tensor:
        model_variant = str(model_variant).lower()
        prefix_last_layer = context["prefix_last_layer"]
        if model_variant in {SMOLVLA_POOLED, SMOLVLA_POOLED_PROPRIO}:
            last_token = prefix_last_layer[:, -1, :]
            last_layer_mean = prefix_last_layer.mean(dim=1)
            state = torch.cat([last_token, last_layer_mean], dim=-1).detach().cpu()
        elif model_variant == REAL_ROBOT_ALIGNED:
            prefix_pad_masks = context["prefix_pad_masks"].to(dtype=torch.bool)
            if prefix_last_layer.ndim != 3 or prefix_pad_masks.ndim != 2:
                raise ValueError(
                    "Invalid SmolVLA context shapes: "
                    f"last_layer={tuple(prefix_last_layer.shape)}, "
                    f"pad_masks={tuple(prefix_pad_masks.shape)}"
                )
            if tuple(prefix_last_layer.shape[:2]) != tuple(prefix_pad_masks.shape):
                raise ValueError(
                    "SmolVLA context token/mask shape mismatch: "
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
                raise ValueError("Every SmolVLA context must contain a valid token")
            batch_indices = torch.arange(
                prefix_last_layer.shape[0],
                device=prefix_last_layer.device,
            )
            state = (
                prefix_last_layer[
                    batch_indices,
                    last_valid_indices.to(device=prefix_last_layer.device),
                ]
                .float()
                .detach()
                .cpu()
            )
        else:
            raise ValueError(
                f"SmolVLA does not support model variant {model_variant!r}"
            )

        if model_variant in {SMOLVLA_POOLED_PROPRIO, REAL_ROBOT_ALIGNED}:
            if "states" not in env_obs:
                raise KeyError(f"{model_variant} requires env_obs['states']")
            state = append_raw_proprio(state, env_obs["states"])
        return state

    @torch.no_grad()
    def _sample_action_chunk_from_context(
        self,
        context: dict[str, Any],
        policy_noise: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        prefix_pad_masks = context["prefix_pad_masks"]
        past_key_values = context["past_key_values"]

        if policy_noise.ndim != 3:
            raise ValueError(
                f"policy_noise must have shape [B, chunk_size, max_action_dim], got {tuple(policy_noise.shape)}"
            )

        batch_size = int(prefix_pad_masks.shape[0])
        chunk_size = int(self.policy.config.chunk_size)
        max_action_dim = int(self.policy.config.max_action_dim)
        expected_shape = (batch_size, chunk_size, max_action_dim)
        if tuple(policy_noise.shape) != expected_shape:
            raise ValueError(
                f"policy_noise shape must match context batch and policy chunk dims, expected {expected_shape}, got {tuple(policy_noise.shape)}"
            )

        device = prefix_pad_masks.device
        x_t = policy_noise.to(device=device)
        num_steps = int(self.policy.config.num_steps)
        dt = -1.0 / float(num_steps)

        with self._native_expert_autocast():
            for step_idx in range(num_steps):
                time_value = 1.0 + step_idx * dt
                time_tensor = torch.tensor(
                    time_value,
                    dtype=torch.float32,
                    device=device,
                ).expand(batch_size)

                v_t = self.policy.model.denoise_step(
                    x_t=x_t,
                    prefix_pad_masks=prefix_pad_masks,
                    past_key_values=past_key_values,
                    timestep=time_tensor,
                )

                x_t = x_t + dt * v_t

        action_chunk = x_t[:, :, : self.get_action_dim()]

        if self.policy.config.adapt_to_pi_aloha:
            action_chunk = self.policy._pi_aloha_encode_actions(action_chunk)

        return action_chunk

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
        actions = self._postprocess_action(flattened)
        return actions.reshape(*leading_shape, *actions.shape[-2:]).detach().cpu()

    @torch.no_grad()
    def context_to_action_chunks(
        self,
        context: dict[str, Any],
        policy_noise: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        action_chunk = self._sample_action_chunk_from_context(
            context,
            policy_noise=policy_noise,
            **kwargs,
        )
        return self.normalized_action_chunks_to_env(action_chunk)

    def _preprocess_obs_batch(
        self, env_obs: dict[str, Any], device: torch.device
    ) -> dict[str, Any]:
        batch_obs = self._require_model_io_adapter().preprocess_observation(env_obs)
        batch_obs = self.policy_preprocessor(batch_obs)
        policy_dtype = next(self.policy.parameters()).dtype
        state_key = "observation.state"
        if state_key in batch_obs and isinstance(batch_obs[state_key], torch.Tensor):
            if batch_obs[state_key].dtype != policy_dtype:
                batch_obs[state_key] = batch_obs[state_key].to(dtype=policy_dtype)
        return {
            key: value.to(device) if isinstance(value, torch.Tensor) else value
            for key, value in batch_obs.items()
        }
