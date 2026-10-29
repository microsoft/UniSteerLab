"""Fresh on-policy noise PPO with the real-robot Gaussian actor and AWR value net."""
from __future__ import annotations

import math
import time
import uuid
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch
from loguru import logger

from src.trainer.DSRLTrainer import (
    DSRLConfig, UnsquashedGaussianActor, _cfg_get,
    batch_dsrl_observations_to_torch, normalize_dsrl_observation,
)
from src.trainer.AWRTrainer import DistributionalValueNet


@dataclass
class PPOConfig(DSRLConfig):
    actor_lr: float = 1e-5
    value_lr: float = 2e-5
    ppo_training_mode: str = "fresh_on_policy"
    ppo_update_epochs: int = 2
    gae_lambda: float = 0.95
    ppo_clip: float = 0.2
    max_log_ratio: float = 20.0
    entropy_coef: float = 0.01
    reference_kl_coef: float = 0.005
    advantage_clip: float = 3.0
    adv_norm_eps: float = 1e-8
    grad_clip_norm: float = 1.0
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    adam_eps: float = 1e-8
    weight_decay: float = 0.01
    value_hidden_dim: int = 512
    value_num_layers: int = 4
    value_n_bins: int = 16

    @classmethod
    def from_cfg(cls, cfg):
        section = _cfg_get(cfg, "dsrl", cfg)
        values = asdict(DSRLConfig.from_cfg(cfg))
        defaults = cls()
        for name in cls.__annotations__:
            default = getattr(defaults, name)
            values[name] = type(default)(_cfg_get(section, name, default))
        for inactive in ("critic_update_ratio", "actor_update_ratio", "additional_value_update_ratio", "split_replay"):
            if _cfg_get(section, inactive) is not None:
                raise ValueError(f"{inactive} does not apply to fresh-on-policy PPO")
        result = cls(**values)
        result.validate()
        return result

    def validate(self):
        if self.ppo_training_mode != "fresh_on_policy":
            raise ValueError("NSL-PPO implements fresh_on_policy only")
        if min(self.batch_size, self.ppo_update_epochs, self.value_hidden_dim, self.value_num_layers) < 1 or self.value_n_bins < 2:
            raise ValueError("Invalid PPO batch, epoch or value network size")
        if not 0 <= self.discount <= 1 or not 0 <= self.gae_lambda <= 1 or not 0 < self.ppo_clip < 1:
            raise ValueError("Invalid PPO discount, GAE lambda or clip")
        for name in ("actor_lr", "value_lr", "max_log_ratio", "advantage_clip", "adv_norm_eps", "grad_clip_norm", "adam_eps"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"PPO {name} must be finite and positive")
        for name in ("entropy_coef", "reference_kl_coef", "weight_decay"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"PPO {name} must be finite and non-negative")
        if self.augmentation_padding or self.color_jitter or self.aug_next or self.dropout_rate:
            raise ValueError("PPO requires unchanged actor inputs: disable augmentation and dropout")


def gaussian_statistics(mean, logstd, actions):
    normal = torch.distributions.Normal(mean, logstd.exp())
    logprob = normal.log_prob(actions).sum(-1)
    entropy = normal.entropy().mean(-1)
    mean_kl = 0.5 * mean.square().mean()
    std_kl = (0.5 * logstd.mul(2).exp() - logstd - 0.5).mean()
    return logprob, entropy, mean_kl, std_kl


def ppo_policy_loss(logprob, old_logprob, advantage, *, clip, max_log_ratio):
    log_ratio = (logprob - old_logprob).clamp(-max_log_ratio, max_log_ratio)
    ratio = log_ratio.exp()
    loss = -torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage).mean()
    return loss, ratio, ((ratio - 1) - log_ratio).mean()


def episode_targets(rewards, values, *, gamma, gae_lambda):
    """Completed episode: terminal bootstrap is zero; value fits MC, actor uses GAE."""
    returns, advantages = torch.empty_like(values), torch.empty_like(values)
    mc = gae = next_value = 0.0
    for i in reversed(range(len(rewards))):
        mc = rewards[i] + gamma * mc
        delta = rewards[i] + gamma * next_value - values[i]
        gae = delta + gamma * gae_lambda * gae
        returns[i], advantages[i] = mc, gae
        next_value = values[i]
    return returns, advantages


class RolloutBuffer:
    """Only the current round; never sampled with replacement or retained after updating."""
    def __init__(self):
        self.episodes = []

    @property
    def size(self):
        return sum(len(episode) for episode in self.episodes)

    def clear(self):
        self.episodes.clear()


class PPOTrainer:
    def __init__(self, cfg):
        self.cfg = PPOConfig.from_cfg(cfg)
        self.device = torch.device(self.cfg.device)
        self.state_dim, self.noise_action_dim = self.cfg.state_dim, self.cfg.noise_action_dim
        dims = (self.cfg.pixel_height, self.cfg.pixel_width, self.cfg.pixel_channels)
        if None in (*dims, self.state_dim, self.noise_action_dim):
            raise ValueError("NSL-PPO requires explicit state/noise/pixel dimensions")
        self.pixel_shape = (*dims, 1)
        self.actor = UnsquashedGaussianActor(
            pixel_height=dims[0], pixel_width=dims[1], pixel_channels=dims[2],
            state_dim=self.state_dim, action_dim=self.noise_action_dim,
            hidden_dims=self.cfg.actor_hidden_dims, log_std_min=self.cfg.log_std_min,
            log_std_max=self.cfg.log_std_max, cnn_features=self.cfg.cnn_features,
            cnn_strides=self.cfg.cnn_strides, cnn_padding=self.cfg.cnn_padding,
            latent_dim=self.cfg.latent_dim, dropout_rate=self.cfg.dropout_rate,
            use_bottleneck=self.cfg.use_bottleneck, encoder_type=self.cfg.encoder_type,
            init_log_std=0.0,
        ).to(self.device)
        self.value_net = DistributionalValueNet(
            state_dim=self.state_dim, hidden_dim=self.cfg.value_hidden_dim,
            num_layers=self.cfg.value_num_layers, v_min=0.0, v_max=1.0,
            n_bins=self.cfg.value_n_bins,
        ).to(self.device)
        optim = dict(betas=(self.cfg.adam_beta1, self.cfg.adam_beta2),
                     eps=self.cfg.adam_eps, weight_decay=self.cfg.weight_decay)
        self.actor_opt = torch.optim.AdamW(self.actor.parameters(), lr=self.cfg.actor_lr, **optim)
        self.value_opt = torch.optim.AdamW(self.value_net.parameters(), lr=self.cfg.value_lr, **optim)
        self.rng = np.random.default_rng(int(_cfg_get(cfg, "seed", 42)))
        self.replay_buffer = RolloutBuffer()
        self.update_step = 0
        self.policy_id = uuid.uuid4().hex
        self.consumed_rounds = set()
        self.consumed_episodes = set()
        self._updating = False

    def ready(self):
        return self.replay_buffer.size > 0

    def _observations(self, entries):
        return batch_dsrl_observations_to_torch(
            {key: np.stack([t["observation"][key] for t in entries]) for key in ("pixels", "state")}, self.device,
        )

    def _validate_episodes(self, episodes):
        from src.tool.ppo_rollout import validate_ppo_receipt
        validated = []
        for payload in episodes:
            steps = payload["transitions"]
            if not steps:
                raise ValueError("PPO requires nonempty completed episodes")
            episode = []
            for i, step in enumerate(steps):
                obs = normalize_dsrl_observation(step["observation"])
                noise = np.asarray(step["noise_action"], dtype=np.float32).reshape(-1)
                if obs["pixels"].shape != self.pixel_shape or obs["state"].shape != (self.state_dim, 1):
                    raise ValueError("PPO observation shape mismatch")
                if noise.shape != (self.noise_action_dim,) or not np.isfinite(noise).all() or not np.isfinite(obs["state"]).all():
                    raise ValueError("Invalid PPO noise or state")
                last = i == len(steps) - 1
                if float(step["mask"]) != float(not last) or float(step["reward"]) != float(last and payload["trajectory_success"]):
                    raise ValueError("PPO requires terminal binary-success episodes")
                if not math.isclose(float(step["discount"]), self.cfg.discount, abs_tol=1e-12):
                    raise ValueError("PPO discount must be per chunk")
                try:
                    validate_ppo_receipt(step["ppo"], obs, policy_id=self.policy_id, update_step=self.update_step)
                except (KeyError, ValueError) as exc:
                    raise ValueError(f"Invalid PPO receipt: episode={payload['episode_id']} chunk={i}: {exc}") from exc
                episode.append(dict(observation=obs, noise_action=noise, reward=float(step["reward"]),
                                    behavior_logprob=float(step["ppo"]["old_logprob"])))
            validated.append(episode)
        return validated

    def _prepare_round(self):
        entries = [t for ep in self.replay_buffer.episodes for t in ep]
        values, old_logprobs = [], []
        self.actor.eval()
        self.value_net.eval()
        with torch.no_grad():
            for begin in range(0, len(entries), self.cfg.batch_size):
                batch = entries[begin:begin + self.cfg.batch_size]
                obs = self._observations(batch)
                noise = torch.as_tensor(np.stack([t["noise_action"] for t in batch]), device=self.device)
                mean, logstd = self.actor(obs)
                old_logprobs.append(gaussian_statistics(mean, logstd, noise)[0].cpu())
                values.append(self.value_net.predict_from_logits(self.value_net(obs["state"])).cpu())
        values, old_logprobs = torch.cat(values), torch.cat(old_logprobs)
        recorded = torch.tensor([t["behavior_logprob"] for t in entries])
        # Small CPU/GPU and inference-batch vs train-batch roundoff is allowed, not policy drift.
        if not torch.allclose(old_logprobs, recorded, atol=1e-3, rtol=1e-5):
            raise ValueError(f"PPO behavior log-prob mismatch: max_abs={(old_logprobs - recorded).abs().max().item():.6g}")
        all_returns, raw_advantages = [], []
        offset = 0
        for episode in self.replay_buffer.episodes:
            count = len(episode)
            rewards = torch.tensor([t["reward"] for t in episode])
            returns, adv = episode_targets(rewards, values[offset:offset + count],
                                           gamma=self.cfg.discount, gae_lambda=self.cfg.gae_lambda)
            all_returns.append(returns)
            raw_advantages.append(adv)
            offset += count
        returns, raw_adv = torch.cat(all_returns), torch.cat(raw_advantages)
        advantages = ((raw_adv - raw_adv.mean()) / (raw_adv.std(unbiased=False) + self.cfg.adv_norm_eps)).clamp(
            -self.cfg.advantage_clip, self.cfg.advantage_clip,
        )
        return entries, old_logprobs, returns, raw_adv, advantages

    def train_round(self, round_id, episodes, *, on_update=None):
        if not round_id or round_id == "unknown":
            raise ValueError("PPO requires a stable rollout request_id")
        if self._updating:
            raise RuntimeError("Previous PPO update was interrupted; reload the last completed checkpoint")
        if round_id in self.consumed_rounds:
            return {"actor_updates": 0, "value_updates": 0, "duplicate_round": True, "step": self.update_step}
        ids = [str(ep["episode_id"]) for ep in episodes]
        if not ids or len(set(ids)) != len(ids) or self.consumed_episodes.intersection(ids):
            raise ValueError("PPO round contains no episodes, duplicates or previously consumed episodes")
        self.replay_buffer.episodes = self._validate_episodes(episodes)
        try:
            entries, old_logprobs, returns, raw_adv, advantages = self._prepare_round()
        except Exception:
            self.replay_buffer.clear()
            raise
        self._updating = True
        started = time.monotonic()
        rows = []
        total = self.cfg.ppo_update_epochs * math.ceil(len(entries) / self.cfg.batch_size)
        for epoch in range(self.cfg.ppo_update_epochs):
            order = self.rng.permutation(len(entries))
            for begin in range(0, len(entries), self.cfg.batch_size):
                indices = order[begin:begin + self.cfg.batch_size]
                batch = [entries[i] for i in indices]
                obs = self._observations(batch)
                noise = torch.as_tensor(np.stack([t["noise_action"] for t in batch]), device=self.device)
                target = returns[indices].to(self.device)
                mean, logstd = self.actor(obs)
                logp, entropy, mean_kl, std_kl = gaussian_statistics(mean, logstd, noise)
                policy_loss, ratio, approx_kl = ppo_policy_loss(
                    logp, old_logprobs[indices].to(self.device), advantages[indices].to(self.device),
                    clip=self.cfg.ppo_clip, max_log_ratio=self.cfg.max_log_ratio,
                )
                loss = policy_loss - self.cfg.entropy_coef * entropy.mean() + self.cfg.reference_kl_coef * (mean_kl + std_kl)
                logits = self.value_net(obs["state"])
                value_pred = self.value_net.predict_from_logits(logits)
                value_loss = self.value_net.compute_loss_from_logits(logits, target)
                self.actor_opt.zero_grad(set_to_none=True)
                loss.backward()
                actor_grad = torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.grad_clip_norm)
                self.actor_opt.step()
                self.value_opt.zero_grad(set_to_none=True)
                value_loss.backward()
                value_grad = torch.nn.utils.clip_grad_norm_(self.value_net.parameters(), self.cfg.grad_clip_norm)
                self.value_opt.step()
                self.update_step += 1
                row = dict(
                    step=self.update_step, ppo_epoch=epoch + 1, round_update=len(rows) + 1, total_updates=total,
                    batch_size=len(indices), actor_loss=float(loss.detach()), policy_loss=float(policy_loss.detach()),
                    value_loss=float(value_loss.detach()), value_mse=float((value_pred - target).square().detach().mean()),
                    value_pred_mean=float(value_pred.detach().mean()), value_target_mean=float(target.mean()),
                    entropy=float(entropy.detach().mean()), reference_kl=float((mean_kl + std_kl).detach()),
                    reference_kl_mean_term=float(mean_kl.detach()), reference_kl_std_term=float(std_kl.detach()),
                    approx_kl=float(approx_kl.detach()), ratio_mean=float(ratio.detach().mean()),
                    ratio_abs_delta=float((ratio - 1).abs().detach().mean()),
                    clip_fraction=float(((ratio - 1).abs() > self.cfg.ppo_clip).float().mean()),
                    actor_mean_abs=float(mean.detach().abs().mean()), actor_std_mean=float(logstd.detach().exp().mean()),
                    actor_grad_norm=float(actor_grad), value_grad_norm=float(value_grad),
                    wall_elapsed_sec=time.monotonic() - started,
                )
                rows.append(row)
                if on_update:
                    on_update(row)
        weights = np.asarray([row["batch_size"] for row in rows])
        metrics = {key: float(np.average([row[key] for row in rows], weights=weights)) for key in rows[0]}
        metrics.update(actor_updates=total, value_updates=total, step=self.update_step,
                       ppo_epoch=self.cfg.ppo_update_epochs, round_update=total, batch_size=self.cfg.batch_size,
                       last_minibatch_size=rows[-1]["batch_size"],
                       num_chunks=len(entries), samples_processed=int(weights.sum()),
                       advantage_raw_mean=float(raw_adv.mean()), advantage_raw_std=float(raw_adv.std(unbiased=False)),
                       ratio_update0=rows[0]["ratio_mean"], ratio_update0_abs_delta=rows[0]["ratio_abs_delta"],
                       replay_size=0, wall_elapsed_sec=time.monotonic() - started)
        self.consumed_rounds.add(round_id)
        self.consumed_episodes.update(ids)
        self.policy_id = uuid.uuid4().hex
        self.replay_buffer.clear()
        self._updating = False
        return metrics

    def state_dict(self):
        if self._updating or self.replay_buffer.size:
            raise RuntimeError("Save PPO only at a completed round boundary")
        return dict(algorithm="nsl_ppo", actor_distribution="gaussian", cfg=asdict(self.cfg),
                    state_dim=self.state_dim, noise_action_dim=self.noise_action_dim, pixel_shape=self.pixel_shape,
                    actor=self.actor.state_dict(), value_net=self.value_net.state_dict(),
                    actor_opt=self.actor_opt.state_dict(), value_opt=self.value_opt.state_dict(),
                    update_step=self.update_step, policy_id=self.policy_id,
                    consumed_rounds=sorted(self.consumed_rounds), consumed_episodes=sorted(self.consumed_episodes),
                    shuffle_rng=self.rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None)

    def save_checkpoint(self, path):
        path = Path(path).expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(self.state_dict(), temporary)
        temporary.replace(path)
        logger.info(f"[nsl_ppo] saved {path} step={self.update_step} completed_rounds={len(self.consumed_rounds)}")
        return str(path)

    def load_checkpoint(self, path):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("algorithm") != "nsl_ppo":
            raise ValueError("NSL-PPO requires a full NSL-PPO checkpoint")
        saved = PPOConfig.from_cfg(payload["cfg"])
        for field in fields(self.cfg):
            if field.name != "device" and getattr(saved, field.name) != getattr(self.cfg, field.name):
                raise ValueError(f"PPO checkpoint configuration mismatch: {field.name}")
        for name in ("actor", "value_net", "actor_opt", "value_opt"):
            getattr(self, name).load_state_dict(payload[name])
        self.update_step, self.policy_id = int(payload["update_step"]), payload["policy_id"]
        self.consumed_rounds = set(payload["consumed_rounds"])
        self.consumed_episodes = set(payload["consumed_episodes"])
        self.rng.bit_generator.state = payload["shuffle_rng"]
        torch.set_rng_state(payload["torch_rng"])
        if self.device.type == "cuda" and payload["cuda_rng"] is not None:
            torch.cuda.set_rng_state(payload["cuda_rng"], self.device)
        self.replay_buffer.clear()
        self._updating = False
