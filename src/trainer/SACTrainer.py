"""Noise-space SAC: simulator losses and update budget on real-robot observations."""

from __future__ import annotations

import copy
import math
from collections import deque
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger

from src.trainer.DSRLTrainer import (
    DSRLConfig, TanhGaussianActor, TwinCritic, _cfg_get,
    _batched_random_crop, _batched_color_transform,
    batch_dsrl_observations_to_torch, normalize_dsrl_observation,
)

SAC_ACTOR_DISTRIBUTION = "scaled_tanh_gaussian"


class SACActor(TanhGaussianActor):
    """Keep the real-robot network; use normalized, scale-corrected log density."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for head in (self.policy.mean_head, self.policy.log_std_head):
            torch.nn.init.zeros_(head.weight)
            torch.nn.init.zeros_(head.bias)

    def sample(self, observation, deterministic=False, *, temperature=1.0):
        mean, log_std = self(observation)
        if deterministic or temperature == 0.0:
            action = self.action_limit * mean.tanh()
            return action, torch.zeros_like(mean[:, :1]), action
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("SAC sampling temperature must be finite and positive")
        normal = torch.distributions.Normal(mean, log_std.exp() * temperature)
        pre_tanh = normal.rsample()
        log_det = math.log(self.action_limit) + 2 * (
            math.log(2.0) - pre_tanh - F.softplus(-2 * pre_tanh)
        )
        logprob = (normal.log_prob(pre_tanh) - log_det).mean(-1, keepdim=True)
        return self.action_limit * pre_tanh.tanh(), logprob, self.action_limit * mean.tanh()


@dataclass
class SACConfig(DSRLConfig):
    actor_lr: float = 1e-5
    critic_lr: float = 2e-5
    init_temperature: float = 0.006
    target_entropy: float = 0.5
    noise_action_limit: float = 1.0
    actor_grad_clip_norm: float = 1.0
    critic_grad_clip_norm: float = 1.0
    save_buffer_in_checkpoint: bool = True
    critic_update_ratio: float = 20.0
    actor_update_interval: int = 2
    mc_loss_weight: float = 0.5
    success_sample_ratio: float = 0.5
    success_replay_capacity: int = 8192
    failure_replay_capacity: int = 8192
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    adam_eps: float = 1e-8
    weight_decay: float = 0.01
    alpha_grad_clip_norm: float = 10.0

    @classmethod
    def from_cfg(cls, cfg: Any) -> "SACConfig":
        section = _cfg_get(cfg, "dsrl", cfg)
        values = asdict(DSRLConfig.from_cfg(cfg))
        # Only the fields explicitly overridden/added above have SAC defaults.
        for name in cls.__annotations__:
            default = getattr(cls(), name)
            values[name] = type(default)(_cfg_get(section, name, default))
        result = cls(**values)
        result.validate()
        return result

    def validate(self):
        if self.batch_size < 2 or not 0 < self.success_sample_ratio < 1:
            raise ValueError("SAC requires a batch containing success and failure samples")
        count = int(self.batch_size * self.success_sample_ratio)
        if count == 0 or count == self.batch_size:
            raise ValueError("SAC replay batch has an empty success/failure side")
        if self.actor_update_interval < 1 or not math.isfinite(self.critic_update_ratio) or self.critic_update_ratio <= 0:
            raise ValueError("SAC update ratio and interval must be positive")
        for name in ("noise_action_limit", "init_temperature", "actor_lr", "critic_lr", "alpha_lr",
                     "actor_grad_clip_norm", "critic_grad_clip_norm", "alpha_grad_clip_norm"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"SAC {name} must be finite and positive")
        if not 0 <= self.discount <= 1 or not 0 < self.tau <= 1 or self.mc_loss_weight < 0:
            raise ValueError("Invalid SAC discount, tau or MC loss weight")
        if self.target_entropy < 0 or not self.learnable_temperature:
            raise ValueError("NSL-SAC requires automatic temperature tuning and target_entropy >= 0")
        if self.critic_reduction != "min" or not self.save_buffer_in_checkpoint:
            raise ValueError("NSL-SAC requires min twin-Q reduction and replay checkpoints")
        if min(self.success_replay_capacity, self.failure_replay_capacity) <= 0:
            raise ValueError("SAC replay capacities must be positive")


class SACReplay:
    """Bounded complete episodes; labels follow buffer membership, never noise magnitude."""

    def __init__(self, cfg: SACConfig, seed: int):
        self.capacities = {True: cfg.success_replay_capacity, False: cfg.failure_replay_capacity}
        self.episodes = {True: deque(), False: deque()}
        self.sizes = {True: 0, False: 0}
        self.cache = {}
        self.success_ratio = cfg.success_sample_ratio
        self.rng = np.random.default_rng(seed)

    @property
    def size(self):
        return sum(self.sizes.values())

    def ready(self):
        return all(self.sizes.values())

    def add(self, episode, success):
        if len(episode) > self.capacities[success]:
            raise ValueError("SAC episode exceeds its replay capacity")
        while self.sizes[success] + len(episode) > self.capacities[success]:
            self.sizes[success] -= len(self.episodes[success].popleft())
        self.episodes[success].append(episode)
        self.sizes[success] += len(episode)
        self.cache.pop(success, None)

    def sample(self, batch_size):
        if not self.ready():
            raise RuntimeError("SAC requires both success and failure replay")
        n_success = int(batch_size * self.success_ratio)
        batch = []
        for label, count in ((True, n_success), (False, batch_size - n_success)):
            if label not in self.cache:
                self.cache[label] = [t for ep in self.episodes[label] for t in ep]
            entries = self.cache[label]
            batch.extend(entries[i] for i in self.rng.integers(len(entries), size=count))
        order = self.rng.permutation(batch_size)
        return [batch[i] for i in order], order < n_success

    def state_dict(self):
        return {"episodes": self.episodes, "rng": self.rng.bit_generator.state}

    def load_state_dict(self, state):
        self.episodes = copy.deepcopy(state["episodes"])
        self.sizes = {label: sum(map(len, eps)) for label, eps in self.episodes.items()}
        if any(self.sizes[label] > self.capacities[label] for label in self.sizes):
            raise ValueError("Saved SAC replay exceeds configured capacity")
        self.cache = {}
        self.rng.bit_generator.state = state["rng"]


def sac_critic_loss(q1, q2, target, returns, mc_weight):
    td = F.mse_loss(q1, target) + F.mse_loss(q2, target)
    mc = F.mse_loss(q1, returns) + F.mse_loss(q2, returns)
    return td + mc_weight * mc, td, mc


class SACTrainer:
    def __init__(self, cfg):
        self.cfg = SACConfig.from_cfg(cfg)
        self.device = torch.device(self.cfg.device)
        self.state_dim = self.cfg.state_dim
        self.noise_action_dim = self.cfg.noise_action_dim
        dims = (self.cfg.pixel_height, self.cfg.pixel_width, self.cfg.pixel_channels)
        if None in (*dims, self.state_dim, self.noise_action_dim):
            raise ValueError("NSL-SAC requires explicit state/noise/pixel dimensions")
        self.pixel_shape = (*dims, 1)
        common = dict(
            pixel_height=dims[0], pixel_width=dims[1], pixel_channels=dims[2],
            state_dim=self.state_dim, action_dim=self.noise_action_dim,
            cnn_features=self.cfg.cnn_features, cnn_strides=self.cfg.cnn_strides,
            cnn_padding=self.cfg.cnn_padding, latent_dim=self.cfg.latent_dim,
            use_bottleneck=self.cfg.use_bottleneck, encoder_type=self.cfg.encoder_type,
        )
        self.actor = SACActor(
            **common, hidden_dims=self.cfg.actor_hidden_dims, action_limit=self.cfg.noise_action_limit,
            log_std_min=self.cfg.log_std_min, log_std_max=self.cfg.log_std_max,
            dropout_rate=self.cfg.dropout_rate,
        ).to(self.device)
        self.critic = TwinCritic(**common, hidden_dims=self.cfg.critic_hidden_dims).to(self.device)
        self.target_critic = copy.deepcopy(self.critic).requires_grad_(False)
        optim = dict(betas=(self.cfg.adam_beta1, self.cfg.adam_beta2),
                     eps=self.cfg.adam_eps, weight_decay=self.cfg.weight_decay)
        self.actor_opt = torch.optim.AdamW(self.actor.parameters(), lr=self.cfg.actor_lr, **optim)
        self.critic_opt = torch.optim.AdamW(self.critic.parameters(), lr=self.cfg.critic_lr, **optim)
        self.base_alpha = torch.tensor(
            math.log(math.expm1(self.cfg.init_temperature)), device=self.device, requires_grad=True
        )
        self.alpha_opt = torch.optim.Adam([self.base_alpha], lr=self.cfg.alpha_lr)
        self.replay_buffer = SACReplay(self.cfg, int(_cfg_get(cfg, "seed", 42)))
        self.update_step = 0  # Actor updates, also used by the existing inference bypass.
        self.critic_update_step = 0
        self.update_budget = 0.0

    @property
    def alpha(self):
        return F.softplus(self.base_alpha)

    @property
    def pending_updates(self):
        return int(math.floor(self.update_budget + 1e-9))

    def ready(self):
        return self.replay_buffer.ready()

    def add_episode(self, transitions, *, success):
        if not transitions:
            raise ValueError("SAC requires complete, nonempty episodes")
        episode = []
        for index, raw in enumerate(transitions):
            obs = normalize_dsrl_observation(raw["observation"])
            nxt = normalize_dsrl_observation(raw["next_observation"])
            for value in (obs, nxt):
                if value["pixels"].shape != self.pixel_shape or value["state"].shape != (self.state_dim, 1):
                    raise ValueError("SAC observation shape mismatch")
                if not np.isfinite(value["state"]).all():
                    raise ValueError("Non-finite SAC state")
            noise = np.asarray(raw["noise_action"], dtype=np.float32).reshape(-1)
            if noise.shape != (self.noise_action_dim,) or not np.isfinite(noise).all():
                raise ValueError("Invalid SAC noise action")
            last = index == len(transitions) - 1
            if float(raw["mask"]) != float(not last):
                raise ValueError("SAC requires exactly one terminal transition at episode end")
            if float(raw["reward"]) != float(success and last):
                raise ValueError("SAC requires binary terminal success rewards")
            if not math.isclose(float(raw["discount"]), self.cfg.discount, abs_tol=1e-12):
                raise ValueError("SAC discount must be per chunk")
            episode.append(dict(observation=obs, next_observation=nxt, noise_action=noise,
                                reward=float(raw["reward"]), mask=float(raw["mask"])))
        running = 0.0
        for transition in reversed(episode):
            running = transition["reward"] + self.cfg.discount * running
            transition["returns"] = running
        self.replay_buffer.add(episode, bool(success))
        self.update_budget += self.cfg.critic_update_ratio * len(episode) / self.cfg.batch_size

    def _sample_batch(self):
        batch, success = self.replay_buffer.sample(self.cfg.batch_size)
        result = {}
        for key in ("observation", "next_observation"):
            stacked = {field: np.stack([t[key][field] for t in batch]) for field in ("pixels", "state")}
            result[key] = batch_dsrl_observations_to_torch(stacked, self.device)
        for key in ("noise_action", "reward", "mask", "returns"):
            result[key] = torch.as_tensor(np.stack([t[key] for t in batch]), device=self.device, dtype=torch.float32)
            if key != "noise_action":
                result[key] = result[key].unsqueeze(-1)
        result["success"] = torch.as_tensor(success, device=self.device)
        return result

    def update(self, num_updates=1):
        if not self.ready() or not 0 < num_updates <= self.pending_updates:
            raise ValueError("SAC update requires split replay and sufficient accumulated budget")
        sums, counts = {}, {}
        for _ in range(int(num_updates)):
            row = self._update_once()
            for key, value in row.items():
                sums[key] = sums.get(key, 0.0) + value
                counts[key] = counts.get(key, 0) + 1
        result = {key: value / counts[key] for key, value in sums.items()}
        for key in ("actor_updates", "critic_updates", "alpha_updates"):
            result[key] = sums[key]
        result.update(step=float(self.update_step), critic_step=float(self.critic_update_step),
                      pending_update_budget=self.update_budget, alpha=float(self.alpha.detach()),
                      success_replay_size=self.replay_buffer.sizes[True],
                      failure_replay_size=self.replay_buffer.sizes[False])
        return result

    def _update_once(self):
        batch = self._sample_batch()
        obs, nxt = batch["observation"], batch["next_observation"]
        obs = self._augment(obs)
        if self.cfg.aug_next:
            nxt = self._augment(nxt)
        with torch.no_grad():
            next_noise, _, _ = self.actor.sample(nxt)
            tq1, tq2 = self.target_critic(nxt, next_noise)
            target = batch["reward"] + batch["mask"] * self.cfg.discount * torch.minimum(tq1, tq2)
        q1, q2 = self.critic(obs, batch["noise_action"])
        loss, td, mc = sac_critic_loss(q1, q2, target, batch["returns"], self.cfg.mc_loss_weight)
        self.critic_opt.zero_grad(set_to_none=True)
        loss.backward()
        q_grad = torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.cfg.critic_grad_clip_norm)
        self.critic_opt.step()
        with torch.no_grad():
            for dest, src in zip(self.target_critic.parameters(), self.critic.parameters()):
                dest.lerp_(src, self.cfg.tau)
        metrics = dict(critic_loss=float(loss.detach()), critic_td_loss=float(td.detach()),
                       critic_mc_aux_loss=float(mc.detach()), q_mean=float(((q1 + q2) / 2).detach().mean()),
                       target_q_mean=float(target.mean()), mc_return_mean=float(batch["returns"].mean()),
                       critic_grad_norm=float(q_grad), critic_updates=1.0, actor_updates=0.0, alpha_updates=0.0)
        # Match simulator: update the actor on critic steps 0, 2, 4, ... across rounds.
        if self.critic_update_step % self.cfg.actor_update_interval == 0:
            noise, logp, _ = self.actor.sample(obs)
            self.critic.requires_grad_(False)
            try:
                aq1, aq2 = self.critic(obs, noise)
                actor_loss = (self.alpha.detach() * logp - torch.minimum(aq1, aq2)).mean()
                self.actor_opt.zero_grad(set_to_none=True)
                actor_loss.backward()
                a_grad = torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.actor_grad_clip_norm)
                self.actor_opt.step()
            finally:
                self.critic.requires_grad_(True)
            entropy = -logp.detach().mean()
            alpha_loss = self.alpha * (entropy - self.cfg.target_entropy)
            self.alpha_opt.zero_grad(set_to_none=True)
            alpha_loss.backward()
            torch.nn.utils.clip_grad_norm_([self.base_alpha], self.cfg.alpha_grad_clip_norm)
            self.alpha_opt.step()
            self.update_step += 1
            metrics.update(actor_loss=float(actor_loss.detach()), actor_entropy=float(entropy),
                           actor_q_mean=float(torch.minimum(aq1, aq2).detach().mean()),
                           actor_grad_norm=float(a_grad), alpha_loss=float(alpha_loss.detach()),
                           sampled_noise_abs_max=float(noise.detach().abs().max()),
                           actor_updates=1.0, alpha_updates=1.0)
        self.critic_update_step += 1
        self.update_budget = max(0.0, self.update_budget - 1.0)
        return metrics

    def _augment(self, observation):
        pixels = _batched_random_crop(observation["pixels"], self.cfg.augmentation_padding)
        pixels = _batched_color_transform(
            pixels, num_cameras=max(1, pixels.shape[1] // 3), enabled=self.cfg.color_jitter,
        )
        return {"pixels": pixels, "state": observation["state"]}

    def state_dict(self):
        return dict(
            algorithm="nsl_sac", actor_distribution=SAC_ACTOR_DISTRIBUTION, cfg=asdict(self.cfg),
            state_dim=self.state_dim, noise_action_dim=self.noise_action_dim, pixel_shape=self.pixel_shape,
            actor=self.actor.state_dict(), critic=self.critic.state_dict(), target_critic=self.target_critic.state_dict(),
            actor_opt=self.actor_opt.state_dict(), critic_opt=self.critic_opt.state_dict(),
            base_alpha=self.base_alpha.detach().cpu(), alpha_opt=self.alpha_opt.state_dict(),
            update_step=self.update_step, critic_update_step=self.critic_update_step, update_budget=self.update_budget,
            replay_buffer=self.replay_buffer.state_dict(), torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
        )

    def save_checkpoint(self, path):
        path = Path(path).expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(self.state_dict(), temporary)
        temporary.replace(path)
        logger.info(f"[nsl_sac] saved {path} actor={self.update_step} critic={self.critic_update_step}")
        return str(path)

    def load_checkpoint(self, path, *, strict=True):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("algorithm") != "nsl_sac":
            raise ValueError("NSL-SAC resume requires an NSL-SAC checkpoint")
        saved_cfg = SACConfig.from_cfg(payload["cfg"])
        for field in fields(self.cfg):
            if field.name != "device" and getattr(saved_cfg, field.name) != getattr(self.cfg, field.name):
                raise ValueError(f"SAC checkpoint configuration mismatch: {field.name}")
        for name in ("actor", "critic", "target_critic", "actor_opt", "critic_opt", "alpha_opt"):
            getattr(self, name).load_state_dict(payload[name])
        with torch.no_grad():
            self.base_alpha.copy_(payload["base_alpha"].to(self.device))
        self.update_step = int(payload["update_step"])
        self.critic_update_step = int(payload["critic_update_step"])
        self.update_budget = float(payload["update_budget"])
        self.replay_buffer.load_state_dict(payload["replay_buffer"])
        torch.set_rng_state(payload["torch_rng"])
        if self.device.type == "cuda" and payload["cuda_rng"] is not None:
            torch.cuda.set_rng_state(payload["cuda_rng"], self.device)


def build_noise_rl_trainer(cfg):
    """Shared selection for the existing server and actor bootstrap command."""
    name = str(_cfg_get(_cfg_get(cfg, "dsrl", {}), "trainer", "dsrl"))
    if name == "nsl_sac":
        return SACTrainer(cfg)
    if name == "nsl_ppo":
        from src.trainer.PPOTrainer import PPOTrainer
        return PPOTrainer(cfg)
    if name == "dsrl":
        from src.trainer.DSRLTrainer import DSRLTrainer
        return DSRLTrainer(cfg)
    raise ValueError(f"Unknown dsrl.trainer: {name!r}")
