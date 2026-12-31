"""Common flow-policy boundary used by training, inference and inverse.

Family adapters supply config/processor factories, cache preparation and velocity
signatures. Policies remain native nn.Modules, including when wrapped in DDP.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar

from lerobot.configs import FeatureType, PreTrainedConfig
from lerobot.utils.constants import ACTION, OBS_STATE
import torch

from nsl_robot.dataset.normalization import DatasetNormalizer
from nsl_robot.config import cfg_get
from nsl_robot.model.OpenPi.openpi_common import (
    TASK_KEY,
    _feature_stats_from_dataset,
    _flatten_state,
    _image_to_float01,
    _pad_or_trim_last_dim,
)


def _feature_key(features, feature_type, default):
    for key, feature in features.items():
        if feature.type == feature_type:
            return key
    return default


@dataclass
class PolicyAdapterBase:
    cfg: Any
    dataset_statistics: dict[str, Any]
    device: str
    family: ClassVar[str]
    _build_config: ClassVar[Callable[..., PreTrainedConfig]]
    _make_processors: ClassVar[Callable]
    _load_original_policy: ClassVar[Callable]
    _make_att_2d_masks: ClassVar[Callable]

    def __post_init__(self):
        raise NotImplementedError

    def checkpoint_config(self):
        return None

    def configure_optimizer(self, policy):
        from nsl_robot.utils.optim import CosineAnnealingWarmupRestarts

        config = self.policy_config
        optimizer = torch.optim.AdamW(
            [p for p in policy.parameters() if p.requires_grad],
            lr=float(config.optimizer_lr),
            betas=tuple(config.optimizer_betas),
            eps=float(config.optimizer_eps),
            weight_decay=float(config.optimizer_weight_decay),
        )
        scheduler = CosineAnnealingWarmupRestarts(
            optimizer,
            first_cycle_steps=int(config.scheduler_decay_steps),
            cycle_mult=1.0,
            max_lr=float(config.optimizer_lr),
            min_lr=float(config.scheduler_decay_lr),
            warmup_steps=int(config.scheduler_warmup_steps),
            gamma=1.0,
        )
        return optimizer, scheduler

    def evaluation_pair(self, policy, processed):
        pred = self.predict_action_chunk(
            policy, {k: v for k, v in processed.items() if k != ACTION}
        )
        return self.postprocess_action(pred), self.postprocess_action(processed[ACTION])

    @staticmethod
    def _state_key_from_config(policy_config: PreTrainedConfig) -> str:
        return _feature_key(policy_config.input_features, FeatureType.STATE, OBS_STATE)

    @staticmethod
    def _visual_keys_from_config(policy_config: PreTrainedConfig) -> list[str]:
        return [
            key
            for key, feature in policy_config.input_features.items()
            if feature.type == FeatureType.VISUAL
        ]

    @staticmethod
    def _action_key_from_config(policy_config: PreTrainedConfig) -> str:
        return _feature_key(policy_config.output_features, FeatureType.ACTION, ACTION)

    def _refresh_processors(self, policy_config: PreTrainedConfig) -> None:
        state_key = self._state_key_from_config(policy_config)
        action_key = self._action_key_from_config(policy_config)
        state_dim = int(policy_config.input_features[state_key].shape[0])
        action_dim = int(policy_config.output_features[action_key].shape[0])
        self.policy_config = policy_config
        bounds = cfg_get(self.cfg, "action_normalization_fixed_bounds", None)
        if bounds and policy_config.normalization_mapping[FeatureType.ACTION].value != "QUANTILES":
            raise ValueError("Fixed per-channel bounds require QUANTILES action normalization")
        self.feature_stats = _feature_stats_from_dataset(
            self.dataset_statistics,
            state_key=state_key,
            state_dim=state_dim,
            action_key=action_key,
            action_dim=action_dim,
            action_fixed_bounds=bounds,
        )
        self.preprocessor, self.postprocessor = self._make_processors(
            self.policy_config,
            dataset_stats=self.feature_stats,
            tokenizer_source=self.tokenizer_source,
        )

    def normalization_state_dict(self):
        return dict(
            mapping={
                getattr(k, "value", k): v.value
                for k, v in self.policy_config.normalization_mapping.items()
            },
            feature_stats={
                key: {name: value.detach().cpu().tolist() for name, value in block.items()}
                for key, block in self.feature_stats.items()
            },
        )

    def verify_checkpoint_normalization(self, checkpoint):
        if checkpoint is not None and "policy_normalization" in checkpoint:
            if checkpoint["policy_normalization"] != self.normalization_state_dict():
                raise ValueError(
                    "Checkpoint normalization differs from the active policy transforms"
                )

    def finetune_batch_to_model_batch(
        self, batch: dict[str, Any], *, normalizer: DatasetNormalizer, include_action: bool
    ) -> dict[str, Any]:
        visual_keys = self._visual_keys_from_config(self.policy_config)
        state_key = self._state_key_from_config(self.policy_config)
        model_batch: dict[str, Any] = {
            # FinetuneDataset yields image chunks as [B, 1, H, W, C]; OpenPI expects [B, C, H, W].
            visual_keys[0]: _image_to_float01(
                batch["image_primary"][:, 0].permute(0, 3, 1, 2).contiguous()
            ),
            state_key: normalizer.denormalize(
                _flatten_state(batch["proprio"]), norm_key="proprio"
            ).to(torch.float32),
            TASK_KEY: list(batch["instruction"]),
        }
        model_batch[state_key] = _pad_or_trim_last_dim(
            model_batch[state_key], int(self.policy_config.input_features[state_key].shape[0])
        )
        if len(visual_keys) > 1 and "image_wrist" in batch and batch["image_wrist"] is not None:
            model_batch[visual_keys[1]] = _image_to_float01(
                batch["image_wrist"][:, 0].permute(0, 3, 1, 2).contiguous()
            )
        if include_action:
            action_key = self._action_key_from_config(self.policy_config)
            model_batch[action_key] = normalizer.denormalize(batch["action"], norm_key="action").to(
                torch.float32
            )
        processed = self.preprocessor(model_batch)
        if include_action and "action_mask" in batch:
            processed["action_mask"] = batch["action_mask"].to(device=self.device)
        return processed

    def observation_to_model_batch(
        self,
        *,
        image: torch.Tensor,
        image_wrist: torch.Tensor | None,
        proprio: torch.Tensor,
        task_description: list[str],
    ) -> dict[str, Any]:
        visual_keys = self._visual_keys_from_config(self.policy_config)
        state_key = self._state_key_from_config(self.policy_config)
        model_batch: dict[str, Any] = {
            visual_keys[0]: _image_to_float01(image),
            state_key: _pad_or_trim_last_dim(
                _flatten_state(proprio).to(torch.float32),
                int(self.policy_config.input_features[state_key].shape[0]),
            ),
            TASK_KEY: list(task_description),
        }
        if len(visual_keys) > 1 and image_wrist is not None:
            model_batch[visual_keys[1]] = _image_to_float01(image_wrist)
        return self.preprocessor(model_batch)

    def postprocess_action(self, action: torch.Tensor) -> torch.Tensor:
        processed = self.postprocessor(action)
        if not isinstance(processed, torch.Tensor):
            raise TypeError(f"Expected tensor action after postprocess, got {type(processed)}")
        return processed

    def dsrl_internal_noise_dim(self) -> int:
        return int(self.policy_config.max_action_dim)

    def pad_action_to_internal_noise_dim(self, action: torch.Tensor) -> torch.Tensor:
        if action.ndim != 3:
            raise ValueError(f"Expected action chunk [B,H,D], got {list(action.shape)}")
        return _pad_or_trim_last_dim(
            action.to(torch.float32), int(self.policy_config.max_action_dim)
        )

    def extract_dsrl_state(
        self, policy: torch.nn.Module, *, model_batch: dict[str, Any], raw_proprio: torch.Tensor
    ) -> torch.Tensor:
        prefix_pad_masks, outputs_embeds, _ = self._encode_prefix(
            policy, model_batch=model_batch, use_cache=False
        )

        prefix_output = outputs_embeds[0]
        valid_lengths = prefix_pad_masks.to(dtype=torch.long).sum(dim=1).clamp_min(1)
        last_valid_idx = valid_lengths - 1
        batch_indices = torch.arange(prefix_output.shape[0], device=prefix_output.device)
        prefix_rep = prefix_output[batch_indices, last_valid_idx, :].to(dtype=torch.float32)

        raw_state = _flatten_state(raw_proprio).to(device=prefix_rep.device, dtype=torch.float32)
        return torch.cat([raw_state, prefix_rep], dim=-1)

    def predict_action_chunk(self, policy, model_batch, *, noise=None):
        if noise is None:
            return policy.predict_action_chunk(model_batch)
        return policy.predict_action_chunk(model_batch, noise=noise)

    def sample_noise(self, policy, *, batch_size: int, chunk_size: int):
        return policy.model.sample_noise(
            (int(batch_size), int(chunk_size), self.dsrl_internal_noise_dim()), self.device
        )

    def model_dtype(self, policy) -> torch.dtype:
        action_proj = getattr(policy.model, "action_in_proj", None)
        if action_proj is not None and hasattr(action_proj, "weight"):
            return action_proj.weight.dtype
        return next(policy.parameters()).dtype
