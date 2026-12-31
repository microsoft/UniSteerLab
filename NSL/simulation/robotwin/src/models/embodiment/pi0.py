"""Frozen LeRobot Pi0 generator for RoboTwin absolute joint actions."""

from pathlib import Path

import torch
from lerobot.configs import PreTrainedConfig
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi0.modeling_pi0 import PI0Config, PI0Policy, make_att_2d_masks
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
from safetensors.torch import load_file

from src.envs.robotwin.smolvla_io import RoboTwinPi0IOAdapter


class RoboTwinPi0Generator:
    def __init__(self, model_cfg):
        path = Path(model_cfg.model_path)
        config = PreTrainedConfig.from_pretrained(path, local_files_only=True)
        if not isinstance(config, PI0Config):
            raise ValueError(f"Expected a Pi0 checkpoint, got {config.type}")
        self.model_io_adapter = RoboTwinPi0IOAdapter(config)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_bf16 = self.device.type == "cuda" and model_cfg.precision == "bf16"
        config.device = "cpu"
        config.dtype = "bfloat16" if self.use_bf16 else "float32"
        policy = PI0Policy(config)
        weights = policy._fix_pytorch_state_dict_keys(load_file(path / "model.safetensors"), config)
        policy.load_state_dict(
            {
                key if key.startswith("model.") else f"model.{key}": value
                for key, value in weights.items()
            },
            strict=True,
        )
        self.policy = policy.to(self.device).requires_grad_(False).eval()
        config.device = str(self.device)
        overrides = {"device_processor": {"device": config.device}}
        if model_cfg.get("tokenizer_path"):
            overrides["tokenizer_processor"] = {"tokenizer_name": model_cfg.tokenizer_path}
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            policy_cfg=config, pretrained_path=str(path), preprocessor_overrides=overrides
        )

    def get_dsrl_state_dim(self):
        text = self.policy.model.paligemma_with_expert.paligemma.config.text_config
        return 2 * text.hidden_size + 14

    @torch.inference_mode()
    def obs_to_prefix(self, env_obs):
        raw = self.model_io_adapter.preprocess_observation(env_obs)
        proprio = raw["observation.state"].clone()
        batch = self.preprocessor(raw)
        model = self.policy.model
        images, masks = self.policy._preprocess_images(batch)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16):
            embeddings, valid, att = model.embed_prefix(
                images, masks, batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK]
            )
            backbone = model.paligemma_with_expert
            backbone.paligemma.model.language_model.config._attn_implementation = "eager"
            outputs, cache = backbone(
                attention_mask=model._prepare_attention_masks_4d(make_att_2d_masks(valid, att)),
                position_ids=valid.long().cumsum(dim=1) - 1,
                past_key_values=None,
                inputs_embeds=[embeddings, None],
                use_cache=True,
            )
        hidden = outputs[0].float()
        indices = torch.arange(valid.size(1), device=valid.device)
        last = (indices * valid).amax(dim=1)
        last_token = hidden[torch.arange(len(hidden), device=hidden.device), last]
        mean = (hidden * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
        return {
            "dsrl_state": torch.cat([last_token.cpu(), mean.cpu(), proprio], dim=-1),
            "state": self.policy.prepare_state(batch),
            "prefix_pad_masks": valid,
            "past_key_values": cache,
        }

    def prefix_to_dsrl_state(self, prefix):
        return prefix["dsrl_state"]

    @torch.inference_mode()
    def prefix_to_action_chunks(self, prefix, policy_noise):
        config = self.policy.config
        batch = prefix["state"].shape[0]
        expected = (batch, config.chunk_size, config.max_action_dim)
        if tuple(policy_noise.shape) != expected:
            raise ValueError(f"Expected noise shape {expected}, got {tuple(policy_noise.shape)}")
        x = policy_noise.to(device=self.device, dtype=torch.float32)
        dt = -1.0 / config.num_inference_steps
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16):
            for step in range(config.num_inference_steps):
                velocity = self.policy.model.denoise_step(
                    state=prefix["state"],
                    prefix_pad_masks=prefix["prefix_pad_masks"],
                    past_key_values=prefix["past_key_values"],
                    x_t=x,
                    timestep=torch.full((batch,), 1.0 + step * dt, device=self.device),
                )
                x = x + dt * velocity
        actions = self.postprocessor(x[:, :, :14])
        return self.model_io_adapter.postprocess_action(actions).float().cpu()

    def close(self):
        self.policy = None
