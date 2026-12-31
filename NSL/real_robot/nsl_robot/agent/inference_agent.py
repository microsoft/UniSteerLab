"""Frozen generator inference with explicit noise and full action chunks."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from loguru import logger

from nsl_robot.config import cfg_get
from nsl_robot.dataset.normalization import DatasetNormalizer
from nsl_robot.model.noise import (
    expand_actor_noise_to_full_torch,
    resolve_dsrl_noise_layout,
)
from nsl_robot.model.OpenPi.openpi_common import (
    sync_normal_policy_horizon,
)
from nsl_robot.model.policy_adapter import build_policy_adapter
from nsl_robot.model.policy_config import resolve_policy_type, resolve_prefix_dim


class InferenceAgent:
    """Thin inference wrapper for runtime-sized VLA action chunks."""

    def __init__(self, cfg: Any, normalizer: DatasetNormalizer | None = None, use_cpu: bool = False):
        self.cfg = cfg
        self.use_cpu = use_cpu
        self.gpu_id = int(getattr(cfg, "gpu_id", 0))
        configured_device = str(getattr(cfg, "device", ""))
        if self.use_cpu or not torch.cuda.is_available():
            self.device = torch.device("cpu")
        elif configured_device:
            self.device = torch.device(configured_device)
        else:
            self.device = torch.device(f"cuda:{self.gpu_id}")

        logger.info(f"Using device: {self.device}")
        self.horizon_steps = int(sync_normal_policy_horizon(cfg))
        self.inference_chunk_size = int(cfg_get(cfg, "inference_chunk_size", self.horizon_steps))
        if self.inference_chunk_size < 1 or self.inference_chunk_size > self.horizon_steps:
            raise ValueError(
                f"inference_chunk_size must be in [1, horizon_steps={self.horizon_steps}], "
                f"got {self.inference_chunk_size}"
            )
        self.normalizer = normalizer if normalizer is not None else DatasetNormalizer.from_config(cfg.data.finetune)
        logger.info("Inference normalization ranges\n" + self.normalizer.normalization_summary_str())

        self.policy_type = resolve_policy_type(cfg)
        self.adapter = build_policy_adapter(
            cfg,
            dataset_statistics=self.normalizer.statistics,
            device=str(self.device),
        )
        self.dsrl_noise_layout = resolve_dsrl_noise_layout(cfg)
        self.dsrl_prefix_rep_dim = resolve_prefix_dim(cfg)
        self.policy, _ = self.adapter.load_policy(getattr(cfg, "inference_checkpoint_path", None))
        self.policy.requires_grad_(False).eval()
        self.adapter.configure_inference(self.policy, chunk_size=self.inference_chunk_size)
        logger.info(
            f"Original {self.policy_type} inference agent is ready "
            f"(horizon_steps={self.horizon_steps}, inference_chunk_size={self.inference_chunk_size})"
        )

    def _expand_actor_noise(self, noise_action: Any, *, batch_size: int) -> torch.Tensor:
        return expand_actor_noise_to_full_torch(
            noise_action,
            layout=self.dsrl_noise_layout,
            batch_size=batch_size,
            target_steps=self.inference_chunk_size,
            device=self.device,
            dtype=torch.float32,
        )


    def build_decode_inputs(
        self,
        *,
        image: torch.Tensor,
        image_wrist: torch.Tensor | None,
        proprio: torch.Tensor,
        task_description: list[str],
    ) -> dict[str, Any]:
        return self.adapter.observation_to_model_batch(
            image=image,
            image_wrist=image_wrist,
            proprio=proprio,
            task_description=task_description,
        )

    def build_decode_context_from_prebuilt_inputs(
        self,
        *,
        inputs: Mapping[str, Any],
        is_pretrain: bool = False,
    ) -> dict[str, Any]:
        if is_pretrain:
            raise ValueError("NSL wrapper only supports finetune/runtime mode, not pretrain mode")
        model_batch = dict(inputs)
        denoise_context = self.adapter.build_denoise_context(
            self.policy,
            model_batch=model_batch,
        )
        return {
            "model_batch": model_batch,
            "batch_size": int(next(value.shape[0] for value in inputs.values() if isinstance(value, torch.Tensor))),
            "denoise_context": denoise_context,
        }

    def decode_action_norm_from_prebuilt_inputs(
        self,
        *,
        inputs: Mapping[str, Any],
        noise_action: Any,
        is_pretrain: bool = False,
    ) -> torch.Tensor:
        if is_pretrain:
            raise ValueError("NSL wrapper only supports finetune/runtime mode, not pretrain mode")
        batch_size = int(next(value.shape[0] for value in inputs.values() if isinstance(value, torch.Tensor)))
        full_noise = self._expand_actor_noise(noise_action, batch_size=batch_size)
        return self.adapter.predict_action_chunk(self.policy, dict(inputs), noise=full_noise)

    def decode_action_norm_from_prebuilt_context(
        self,
        *,
        context: Mapping[str, Any],
        noise_action: Any,
        is_pretrain: bool = False,
    ) -> torch.Tensor:
        if is_pretrain:
            raise ValueError("NSL wrapper only supports finetune/runtime mode, not pretrain mode")
        model_batch = context["model_batch"]
        batch_size = int(context["batch_size"])
        full_noise = self._expand_actor_noise(noise_action, batch_size=batch_size)
        return self.adapter.predict_action_chunk(self.policy, model_batch, noise=full_noise)

    def _build_dsrl_pixels(self, image: torch.Tensor, image_wrist: torch.Tensor | None) -> np.ndarray:
        image_np = image.detach().cpu().numpy() if isinstance(image, torch.Tensor) else np.asarray(image)
        if image_np.ndim != 4:
            raise ValueError(f"DSRL primary image must be [B, C, H, W], got {list(image_np.shape)}")

        if image_wrist is not None:
            wrist_np = image_wrist.detach().cpu().numpy() if isinstance(image_wrist, torch.Tensor) else np.asarray(image_wrist)
            if wrist_np.ndim != 4:
                raise ValueError(f"DSRL wrist image must be [B, C, H, W], got {list(wrist_np.shape)}")
        else:
            wrist_np = None

        include_wrist = bool(getattr(self.cfg, "use_wrist", False))
        pixels = []
        for batch_idx in range(image_np.shape[0]):
            primary = np.transpose(image_np[batch_idx], (1, 2, 0)).astype(np.uint8, copy=False)
            if include_wrist:
                if wrist_np is None:
                    wrist = np.zeros_like(primary, dtype=np.uint8)
                else:
                    wrist = np.transpose(wrist_np[batch_idx], (1, 2, 0)).astype(np.uint8, copy=False)
                pixel = np.concatenate([primary, wrist], axis=-1)
            else:
                pixel = primary
            pixels.append(pixel[..., None])
        return np.stack(pixels, axis=0).astype(np.uint8, copy=False)

    def build_dsrl_pixels(self, *, image: torch.Tensor, image_wrist: torch.Tensor | None) -> np.ndarray:
        pixels_np = self._build_dsrl_pixels(image, image_wrist)
        if pixels_np.shape[0] == 1:
            return pixels_np[0]
        return pixels_np

    def pad_action_chunk_to_internal_noise_dim(self, action_chunk: torch.Tensor) -> torch.Tensor:
        return self.adapter.pad_action_to_internal_noise_dim(action_chunk)

    def denoise_step_from_prebuilt_context(
        self,
        *,
        context: Mapping[str, Any],
        action: torch.Tensor,
        timestep: torch.Tensor,
    ) -> torch.Tensor:
        return self.adapter.denoise_step(
            self.policy,
            context=context["denoise_context"],
            action=action,
            timestep=timestep,
        )

    def get_model_dtype(self) -> torch.dtype:
        return self.adapter.model_dtype(self.policy)

    def get_num_inference_steps(self) -> int:
        return self.adapter.num_inference_steps(self.policy)

    def build_dsrl_observation(
        self,
        *,
        image: torch.Tensor,
        image_wrist: torch.Tensor | None,
        proprio: torch.Tensor,
        task_description: list[str],
    ) -> dict[str, np.ndarray]:
        model_batch = self.build_decode_inputs(
            image=image,
            image_wrist=image_wrist,
            proprio=proprio,
            task_description=task_description,
        )
        with torch.inference_mode():
            state = self.adapter.extract_dsrl_state(
                self.policy,
                model_batch=model_batch,
                raw_proprio=proprio,
            )

        state_np = state.detach().cpu().numpy().astype(np.float32, copy=False)
        if state_np.ndim == 2:
            state_np = state_np[:, :, None]
        elif state_np.ndim != 3:
            raise ValueError(f"Unexpected DSRL state shape from VLA: {list(state_np.shape)}")

        pixels_np = self._build_dsrl_pixels(image, image_wrist)
        if pixels_np.shape[0] != state_np.shape[0]:
            raise ValueError(
                f"DSRL observation batch mismatch: pixels={pixels_np.shape[0]} state={state_np.shape[0]}"
            )

        if pixels_np.shape[0] == 1:
            return {
                "pixels": pixels_np[0],
                "state": state_np[0],
            }
        return {
            "pixels": pixels_np,
            "state": state_np,
        }

    def get_dsrl_state_dim(self) -> int:
        return int(cfg_get(self.cfg, "proprio_dim", 7)) + int(self.dsrl_prefix_rep_dim)

    def get_dsrl_pixel_shape(self) -> tuple[int, int, int, int]:
        image_resolution = cfg_get(self.cfg, "image_resolution", (224, 224))
        image_height = int(image_resolution[0])
        image_width = int(image_resolution[1])
        pixel_channels = 6 if bool(getattr(self.cfg, "use_wrist", False)) else 3
        return (image_height, image_width, pixel_channels, 1)


    def inference_from_noise(
        self,
        *,
        image: torch.Tensor,
        image_wrist: torch.Tensor | None,
        proprio: torch.Tensor,
        task_description: list[str],
        noise_action: Any,
        is_pretrain: bool = False,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        action_pred_norm = self.decode_action_norm_from_prebuilt_inputs(
            inputs=self.build_decode_inputs(
                image=image,
                image_wrist=image_wrist,
                proprio=proprio,
                task_description=task_description,
            ),
            noise_action=noise_action,
            is_pretrain=is_pretrain,
        )
        action_pred = self.adapter.postprocess_action(action_pred_norm)
        return (
            np.asarray(action_pred[0].detach().cpu(), dtype=np.float32),
            {
                "action_pred_norm": np.asarray(action_pred_norm[0].detach().cpu(), dtype=np.float32),
                "inference_chunk_size": np.asarray(self.inference_chunk_size, dtype=np.int32),
            },
        )

    def load_checkpoint(self, path: str, finetuning: bool = True) -> None:
        del finetuning
        root = Path(self.cfg.inference_checkpoint_path).resolve().parent
        candidate = Path(path)
        if candidate.parent.resolve() != root or candidate.name in ("", ".."):
            raise ValueError("Reload requires a sibling of the configured checkpoint")
        checkpoint = root / candidate.name
        if checkpoint.is_symlink() or any(
            (checkpoint / name).is_symlink() for name in ("config.json", "model.safetensors")
        ):
            raise ValueError("Reload requires local checkpoint files, not symlinks")
        self.policy, _ = self.adapter.load_policy(str(checkpoint))
        self.policy.requires_grad_(False).eval()
        self.adapter.configure_inference(self.policy, chunk_size=self.inference_chunk_size)
        logger.info(f"Reloaded original {self.policy_type} checkpoint: {path}")
