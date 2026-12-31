from __future__ import annotations

from typing import Any, Mapping

from lerobot.policies.pi0.configuration_pi0 import PI0Config
from lerobot.policies.pi0.modeling_pi0 import PI0Policy as NativePI0Policy, make_att_2d_masks
from lerobot.policies.pi0.processor_pi0 import Pi0NewLineProcessor
from lerobot.processor import (
    AddBatchDimensionProcessorStep,
    DeviceProcessorStep,
    NormalizerProcessorStep,
    PolicyProcessorPipeline,
    RelativeActionsProcessorStep,
    TokenizerProcessorStep,
)
import torch

from nsl_robot.config import cfg_get
from nsl_robot.model.OpenPi.adapter_base import OpenPiAdapterBase, make_processor_pipelines
from nsl_robot.model.OpenPi.flow_loss import MaskedFlowLoss
from nsl_robot.model.OpenPi.openpi_config import openpi_config_kwargs
from nsl_robot.model.OpenPi.openpi_loading import load_openpi_policy


class PI0Policy(MaskedFlowLoss, NativePI0Policy):
    """Use continuous state conditioning and valid-time action supervision."""


def make_local_pi0_pre_post_processors(
    config: PI0Config,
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
        AddBatchDimensionProcessorStep(),
        Pi0NewLineProcessor(),
        TokenizerProcessorStep(
            tokenizer_name=tokenizer_source,
            max_length=config.tokenizer_max_length,
            padding_side="right",
            padding="max_length",
        ),
        DeviceProcessorStep(device=config.device),
        relative_step,
        NormalizerProcessorStep(
            features={**config.input_features, **config.output_features},
            norm_map=config.normalization_mapping,
            stats=dataset_stats,
        ),
    ]
    return make_processor_pipelines(
        config, input_steps=input_steps, relative_step=relative_step, dataset_stats=dataset_stats
    )


def build_pi0_config(cfg: Any, *, device: str) -> PI0Config:
    return PI0Config(
        **openpi_config_kwargs(
            cfg,
            device=device,
            family="pi0",
            action_lr_default=5e-5,
            action_wd_default=0.0,
            warmup_default=200,
            min_lr_default=1e-8,
            tokenizer_length_default=48,
        ),
        use_amp=bool(cfg_get(cfg, "use_amp", False)),
    )


def load_pi0_policy(cfg: Any, *, device: str, checkpoint_path: str | None = None):
    return load_openpi_policy(
        cfg,
        config=build_pi0_config(cfg, device=device),
        policy_type=PI0Policy,
        config_type=PI0Config,
        family="pi0",
        device=device,
        checkpoint_path=checkpoint_path,
    )


class Pi0OriginalAdapter(OpenPiAdapterBase):
    family = "pi0"
    _build_config = staticmethod(build_pi0_config)
    _make_processors = staticmethod(make_local_pi0_pre_post_processors)
    _load_original_policy = staticmethod(load_pi0_policy)
    _make_att_2d_masks = staticmethod(make_att_2d_masks)

    def configure_inference(self, policy, *, chunk_size: int) -> None:
        if chunk_size != int(self.policy_config.chunk_size):
            raise ValueError(
                f"pi0 requires inference_chunk_size == horizon_steps, got {chunk_size}"
            )

    def build_denoise_context(
        self, policy: PI0Policy, *, model_batch: dict[str, Any]
    ) -> dict[str, Any]:
        state = policy.prepare_state(model_batch)
        prefix_pad_masks, _, past_key_values = self._encode_prefix(
            policy, model_batch=model_batch, use_cache=True
        )
        return {
            "prefix_pad_masks": prefix_pad_masks,
            "past_key_values": past_key_values,
            "state": state,
        }

    def denoise_step(
        self,
        policy: PI0Policy,
        *,
        context: Mapping[str, Any],
        action: torch.Tensor,
        timestep: torch.Tensor,
    ) -> torch.Tensor:
        return policy.model.denoise_step(
            state=context["state"],
            prefix_pad_masks=context["prefix_pad_masks"],
            past_key_values=context["past_key_values"],
            x_t=action,
            timestep=timestep,
        )
