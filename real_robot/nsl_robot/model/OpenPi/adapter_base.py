"""OpenPI-specific loading and prefix encoding."""

from typing import Any

from lerobot.processor import (
    AbsoluteActionsProcessorStep,
    DeviceProcessorStep,
    PolicyProcessorPipeline,
    UnnormalizerProcessorStep,
    policy_action_to_transition,
    transition_to_policy_action,
)
from lerobot.utils.constants import (
    POLICY_POSTPROCESSOR_DEFAULT_NAME,
    POLICY_PREPROCESSOR_DEFAULT_NAME,
)
import torch

from nsl_robot.model.adapter_base import PolicyAdapterBase
from nsl_robot.model.OpenPi.openpi_common import (
    LANGUAGE_ATTENTION_MASK_KEY,
    LANGUAGE_TOKENS_KEY,
    apply_runtime_openpi_surface_config,
    resolve_openpi_tokenizer_source,
    resolve_openpi_train_hparam_source,
)


def make_processor_pipelines(config, *, input_steps, relative_step, dataset_stats):
    output_steps = [
        UnnormalizerProcessorStep(
            features=config.output_features,
            norm_map=config.normalization_mapping,
            stats=dataset_stats,
        ),
        AbsoluteActionsProcessorStep(
            enabled=config.use_relative_actions, relative_step=relative_step
        ),
        DeviceProcessorStep(device="cpu"),
    ]
    return (
        PolicyProcessorPipeline[dict[str, Any], dict[str, Any]](
            steps=input_steps, name=POLICY_PREPROCESSOR_DEFAULT_NAME
        ),
        PolicyProcessorPipeline[torch.Tensor, torch.Tensor](
            steps=output_steps,
            name=POLICY_POSTPROCESSOR_DEFAULT_NAME,
            to_transition=policy_action_to_transition,
            to_output=transition_to_policy_action,
        ),
    )


class OpenPiAdapterBase(PolicyAdapterBase):
    def __post_init__(self) -> None:
        self.policy_config = self._build_config(self.cfg, device=self.device)
        self.tokenizer_source = resolve_openpi_tokenizer_source(self.cfg, family=self.family)
        self._refresh_processors(self.policy_config)

    def load_policy(
        self, checkpoint_path: str | None = None
    ) -> tuple[torch.nn.Module, dict[str, Any] | None]:
        policy, loaded_config, checkpoint = self._load_original_policy(
            self.cfg, device=self.device, checkpoint_path=checkpoint_path
        )
        loaded_config = apply_runtime_openpi_surface_config(
            loaded_config,
            self.policy_config,
            train_hparam_source=resolve_openpi_train_hparam_source(self.cfg),
        )
        self._refresh_processors(loaded_config)
        self.verify_checkpoint_normalization(checkpoint)
        return policy, checkpoint

    def _encode_prefix(self, policy, *, model_batch, use_cache):
        images, img_masks = policy._preprocess_images(model_batch)
        lang_tokens = model_batch[LANGUAGE_TOKENS_KEY]
        lang_masks = model_batch[LANGUAGE_ATTENTION_MASK_KEY]

        prefix_embs, prefix_pad_masks, prefix_att_masks = policy.model.embed_prefix(
            images, img_masks, lang_tokens, lang_masks
        )
        prefix_att_2d_masks = self._make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        prefix_att_2d_masks_4d = policy.model._prepare_attention_masks_4d(prefix_att_2d_masks)
        policy.model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"  # noqa: SLF001

        outputs_embeds, past_key_values = policy.model.paligemma_with_expert.forward(
            attention_mask=prefix_att_2d_masks_4d,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=use_cache,
        )

        return prefix_pad_masks, outputs_embeds, past_key_values

    def num_inference_steps(self, policy) -> int:
        return int(policy.config.num_inference_steps)
