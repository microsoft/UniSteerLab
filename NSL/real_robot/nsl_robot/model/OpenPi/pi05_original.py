from __future__ import annotations

import copy
from types import MethodType
from typing import Any, Mapping

from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.modeling_pi05 import (
    PI05Policy as NativePI05Policy,
    create_sinusoidal_pos_embedding,
    make_att_2d_masks,
)
from lerobot.policies.pi05.processor_pi05 import Pi05PrepareStateTokenizerProcessorStep
from lerobot.processor import (
    AddBatchDimensionProcessorStep,
    DeviceProcessorStep,
    NormalizerProcessorStep,
    PolicyProcessorPipeline,
    RelativeActionsProcessorStep,
    RenameObservationsProcessorStep,
    TokenizerProcessorStep,
)
from loguru import logger
import torch
import torch.nn.functional as F

from nsl_robot.model.OpenPi.adapter_base import OpenPiAdapterBase, make_processor_pipelines
from nsl_robot.model.OpenPi.openpi_common import TASK_KEY
from nsl_robot.model.OpenPi.openpi_config import openpi_config_kwargs
from nsl_robot.model.OpenPi.openpi_loading import load_openpi_policy
from nsl_robot.model.OpenPi.flow_loss import MaskedFlowLoss


class PI05Policy(MaskedFlowLoss, NativePI05Policy):
    """Supervise the valid actions of each trajectory window."""


def _detach_leaf_tree(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, list):
        return [_detach_leaf_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_detach_leaf_tree(item) for item in value)
    if isinstance(value, dict):
        return {key: _detach_leaf_tree(item) for key, item in value.items()}
    if hasattr(value, "__dict__"):
        cloned = copy.copy(value)
        for key, item in value.__dict__.items():
            setattr(cloned, key, _detach_leaf_tree(item))
        return cloned
    return value


def make_local_pi05_pre_post_processors(
    config: PI05Config,
    *,
    dataset_stats: dict[str, dict[str, torch.Tensor]] | None,
    tokenizer_source: str,
) -> tuple[
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    PolicyProcessorPipeline[torch.Tensor, torch.Tensor],
]:
    relative_step = RelativeActionsProcessorStep(
        enabled=config.use_relative_actions,
        exclude_joints=getattr(config, "relative_exclude_joints", []),
        action_names=getattr(config, "action_feature_names", None),
    )
    input_steps = [
        RenameObservationsProcessorStep(rename_map={}),
        AddBatchDimensionProcessorStep(),
        relative_step,
        NormalizerProcessorStep(
            features={**config.input_features, **config.output_features},
            norm_map=config.normalization_mapping,
            stats=dataset_stats,
        ),
        Pi05PrepareStateTokenizerProcessorStep(
            max_state_dim=config.max_state_dim, task_key=TASK_KEY
        ),
        TokenizerProcessorStep(
            tokenizer_name=tokenizer_source,
            max_length=config.tokenizer_max_length,
            padding_side="right",
            padding="max_length",
        ),
        DeviceProcessorStep(device=config.device),
    ]
    return make_processor_pipelines(
        config, input_steps=input_steps, relative_step=relative_step, dataset_stats=dataset_stats
    )


def build_pi05_config(cfg: Any, *, device: str) -> PI05Config:
    return PI05Config(
        **openpi_config_kwargs(
            cfg,
            device=device,
            family="pi05",
            action_lr_default=2.5e-5,
            action_wd_default=0.01,
            warmup_default=1000,
            min_lr_default=2.5e-6,
            tokenizer_length_default=200,
        )
    )


def load_pi05_policy(cfg: Any, *, device: str, checkpoint_path: str | None = None):
    return load_openpi_policy(
        cfg,
        config=build_pi05_config(cfg, device=device),
        policy_type=PI05Policy,
        config_type=PI05Config,
        family="pi05",
        device=device,
        checkpoint_path=checkpoint_path,
    )


class Pi05OriginalAdapter(OpenPiAdapterBase):
    family = "pi05"
    _build_config = staticmethod(build_pi05_config)
    _make_processors = staticmethod(make_local_pi05_pre_post_processors)
    _load_original_policy = staticmethod(load_pi05_policy)
    _make_att_2d_masks = staticmethod(make_att_2d_masks)

    def configure_inference(self, policy, *, chunk_size: int) -> None:
        model = getattr(policy, "model", None)
        if model is None or not hasattr(model, "embed_suffix"):
            raise TypeError(
                "Expected a pi05 policy with model.embed_suffix for runtime chunk inference"
            )
        if bool(getattr(model, "_nsl_dynamic_suffix_length", False)):
            return
        model.embed_suffix = MethodType(_embed_suffix_dynamic, model)
        model._nsl_dynamic_suffix_length = True
        logger.info("Patched pi05 suffix attention masks to follow runtime action length")

    def build_denoise_context(
        self, policy: PI05Policy, *, model_batch: dict[str, Any]
    ) -> dict[str, Any]:
        prefix_pad_masks, _, past_key_values = self._encode_prefix(
            policy, model_batch=model_batch, use_cache=True
        )
        return {
            "prefix_pad_masks": prefix_pad_masks,
            "past_key_values": _detach_leaf_tree(past_key_values),
        }

    def denoise_step(
        self,
        policy: PI05Policy,
        *,
        context: Mapping[str, Any],
        action: torch.Tensor,
        timestep: torch.Tensor,
    ) -> torch.Tensor:
        return policy.model.denoise_step(
            prefix_pad_masks=context["prefix_pad_masks"],
            past_key_values=context["past_key_values"],
            x_t=action,
            timestep=timestep,
        )


def _embed_suffix_dynamic(model_self: Any, noisy_actions: torch.Tensor, timestep: torch.Tensor):
    embs = []
    pad_masks = []
    att_masks = []

    time_emb = create_sinusoidal_pos_embedding(
        timestep,
        model_self.action_in_proj.out_features,
        min_period=model_self.config.min_period,
        max_period=model_self.config.max_period,
        device=timestep.device,
    )
    time_emb = time_emb.type(dtype=timestep.dtype)

    def action_proj_func(actions: torch.Tensor) -> torch.Tensor:
        return model_self.action_in_proj(actions)

    action_emb = model_self._apply_checkpoint(action_proj_func, noisy_actions)

    def time_mlp_func(time_value: torch.Tensor) -> torch.Tensor:
        hidden = model_self.time_mlp_in(time_value)
        hidden = F.silu(hidden)
        hidden = model_self.time_mlp_out(hidden)
        return F.silu(hidden)

    time_emb = model_self._apply_checkpoint(time_mlp_func, time_emb)
    action_time_emb = action_emb
    adarms_cond = time_emb

    embs.append(action_time_emb)
    batch_size, action_time_dim = action_time_emb.shape[:2]
    action_time_mask = torch.ones(
        batch_size, action_time_dim, dtype=torch.bool, device=action_time_emb.device
    )
    pad_masks.append(action_time_mask)

    # PI05 can denoise any runtime action length; the attention mask must
    # follow the actual noisy_actions length rather than config.chunk_size.
    att_masks += [1] + ([0] * (int(action_time_dim) - 1))

    embs = torch.cat(embs, dim=1)
    pad_masks = torch.cat(pad_masks, dim=1)
    att_masks_tensor = torch.tensor(att_masks, dtype=embs.dtype, device=embs.device)
    att_masks_tensor = att_masks_tensor[None, :].expand(batch_size, len(att_masks))

    return embs, pad_masks, att_masks_tensor, adarms_cond
