"""SmolVLA's native policy behind the shared inference and inversion boundary."""

import draccus
import torch
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, make_att_2d_masks
from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors
from safetensors.torch import load_file

from nsl_robot.config import cfg_get
from nsl_robot.model.adapter_base import PolicyAdapterBase
from nsl_robot.model.noise import resolve_internal_noise_dim
from nsl_robot.model.OpenPi.openpi_common import (
    LANGUAGE_ATTENTION_MASK_KEY,
    LANGUAGE_TOKENS_KEY,
    _flatten_state,
)
from nsl_robot.model.policy_config import resolve_actor_state_dim, resolve_prefix_dim
from nsl_robot.model.smolvla_config import build_smolvla_config, checkpoint_source, read_smolvla_config


class SmolVLAAdapter(PolicyAdapterBase):
    family = "smolvla"

    def __post_init__(self):
        self.policy_config = build_smolvla_config(self.cfg, device=self.device)
        self.tokenizer_source = self.policy_config.vlm_model_name

    @staticmethod
    def _make_processors(config, *, dataset_stats, tokenizer_source):
        return make_smolvla_pre_post_processors(config, dataset_stats=dataset_stats)

    def load_policy(self, checkpoint_path=None):
        path = checkpoint_source(self.cfg, checkpoint_path)
        pretrained, payload = read_smolvla_config(path)
        config = build_smolvla_config(self.cfg, device=self.device, pretrained=pretrained)
        policy = SmolVLAPolicy(config)
        weights = (
            load_file(str(path / "model.safetensors")) if payload is None else payload["model"]
        )
        weights = {key.replace("_orig_mod.", ""): value for key, value in weights.items()}
        # Keep small optimizer updates when loading FP32 training weights.
        if cfg_get(self.cfg, "model_parameter_dtype") == "float32" or all(
            not value.is_floating_point() or value.dtype == torch.float32
            for value in weights.values()
        ):
            policy.float()
        policy.load_state_dict(weights, strict=True)
        policy.to(self.device).eval()
        self.tokenizer_source = config.vlm_model_name
        self._refresh_processors(config)
        return policy, payload

    def configure_inference(self, policy, *, chunk_size):
        # Native suffix attention masks span the entire trained horizon.
        resolve_actor_state_dim(self.cfg)
        if resolve_internal_noise_dim(self.cfg) != self.dsrl_internal_noise_dim():
            raise ValueError("smolvla_max_action_dim must match the checkpoint noise width")
        expected = resolve_prefix_dim(self.cfg)
        if expected != self.prefix_feature_dim(policy):
            raise ValueError(
                f"mixture.vlm.hidden_size={expected} differs from loaded SmolVLA feature width={self.prefix_feature_dim(policy)}"
            )
        if chunk_size != self.policy_config.chunk_size:
            raise ValueError("SmolVLA requires inference_chunk_size == horizon_steps")

    def num_inference_steps(self, policy):
        return policy.config.num_steps

    def prefix_feature_dim(self, policy):
        return int(policy.model.vlm_with_expert.config.text_config.hidden_size)

    def checkpoint_config(self):
        return draccus.encode(self.policy_config)

    def _encode_prefix(self, policy, *, model_batch, use_cache):
        images, image_masks = policy.prepare_images(model_batch)
        embeddings, valid, blocks = policy.model.embed_prefix(
            images,
            image_masks,
            model_batch[LANGUAGE_TOKENS_KEY],
            model_batch[LANGUAGE_ATTENTION_MASK_KEY],
            state=policy.prepare_state(model_batch),
        )
        outputs, cache = policy.model.vlm_with_expert.forward(
            attention_mask=make_att_2d_masks(valid, blocks),
            position_ids=torch.cumsum(valid, dim=1) - 1,
            past_key_values=None,
            inputs_embeds=[embeddings, None],
            use_cache=use_cache,
            fill_kv_cache=True,
        )
        return valid, outputs, cache

    def extract_dsrl_state(self, policy, *, model_batch, raw_proprio):
        valid, outputs, _ = self._encode_prefix(policy, model_batch=model_batch, use_cache=True)
        # Padding may precede the final state token; count(valid)-1 is not its index.
        positions = torch.arange(valid.shape[1], device=valid.device).expand_as(valid)
        last = positions.masked_fill(~valid, -1).max(dim=1).values
        representation = outputs[0][torch.arange(valid.shape[0], device=valid.device), last].float()
        return torch.cat([_flatten_state(raw_proprio).to(representation), representation], dim=-1)

    def build_denoise_context(self, policy, *, model_batch):
        valid, _, cache = self._encode_prefix(policy, model_batch=model_batch, use_cache=True)
        return dict(prefix_pad_masks=valid, past_key_values=cache)

    def denoise_step(self, policy, *, context, action, timestep):
        return policy.model.denoise_step(**context, x_t=action, timestep=timestep)

    def finetune_batch_to_model_batch(self, batch, *, normalizer, include_action):
        processed = super().finetune_batch_to_model_batch(
            batch, normalizer=normalizer, include_action=include_action
        )
        if include_action and "action_is_pad" in batch:
            processed["action_is_pad"] = batch["action_is_pad"].to(
                device=self.device, dtype=torch.bool
            )
        return processed
