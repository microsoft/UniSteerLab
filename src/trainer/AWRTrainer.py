"""Standalone real-robot AWR trainer aligned with eai-sim-rl DSRL-AWR."""

from __future__ import annotations

import math
import threading
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Deque, Dict, Mapping, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger
from src.utils.checkpoint import load_checkpoint_state, save_checkpoint_state

from src.trainer.DSRLTrainer import (
    DSRLConfig,
    UnsquashedGaussianActor,
    batch_dsrl_observations_to_torch,
    normalize_dsrl_observation,
)


AWR_ACTOR_DISTRIBUTION = "gaussian"
AWR_LOSS_MODES = ("standard", "success_label_active_mean")


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    if isinstance(cfg, Mapping):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


@dataclass
class AWRConfig:
    device: str = "cuda"
    actor_distribution: str = AWR_ACTOR_DISTRIBUTION
    init_actor_log_std: float = 0.0
    gamma: float = 0.99
    batch_size: int = 256
    actor_lr: float = 1e-5
    value_lr: float = 2e-5
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    adam_eps: float = 1e-8
    weight_decay: float = 0.01
    grad_clip_norm: float = 1.0

    awr_loss_mode: str = "standard"
    beta: float = 0.5
    weight_clip_min: float = -20.0
    weight_clip_max: float = 20.0
    max_weight: float = 20.0
    entropy_coef: float = 0.0
    advantage_clip: float = 3.0
    adv_norm_eps: float = 1e-8

    actor_update_ratio: float = 20.0
    additional_value_update_ratio: float = 20.0
    success_sample_ratio: float = 0.5
    success_replay_capacity: int = 4096
    failure_replay_capacity: int = 4096

    value_hidden_dim: int = 512
    value_num_layers: int = 4
    value_v_min: float = 0.0
    value_v_max: float = 1.0
    value_n_bins: int = 16
    save_replay_in_checkpoint: bool = True

    @classmethod
    def from_cfg(cls, cfg: Any) -> "AWRConfig":
        section = _cfg_get(cfg, "awr", cfg)
        result = cls(
            device=str(_cfg_get(section, "device", _cfg_get(cfg, "device", "cuda"))),
            actor_distribution=str(
                _cfg_get(section, "actor_distribution", AWR_ACTOR_DISTRIBUTION)
            ),
            init_actor_log_std=float(_cfg_get(section, "init_actor_log_std", 0.0)),
            gamma=float(_cfg_get(section, "gamma", 0.99)),
            batch_size=int(_cfg_get(section, "batch_size", 256)),
            actor_lr=float(_cfg_get(section, "actor_lr", 1e-5)),
            value_lr=float(_cfg_get(section, "value_lr", 2e-5)),
            adam_beta1=float(_cfg_get(section, "adam_beta1", 0.9)),
            adam_beta2=float(_cfg_get(section, "adam_beta2", 0.95)),
            adam_eps=float(_cfg_get(section, "adam_eps", 1e-8)),
            weight_decay=float(_cfg_get(section, "weight_decay", 0.01)),
            grad_clip_norm=float(_cfg_get(section, "grad_clip_norm", 1.0)),
            awr_loss_mode=str(_cfg_get(section, "awr_loss_mode", "standard")),
            beta=float(_cfg_get(section, "beta", 0.5)),
            weight_clip_min=float(_cfg_get(section, "weight_clip_min", -20.0)),
            weight_clip_max=float(_cfg_get(section, "weight_clip_max", 20.0)),
            max_weight=float(_cfg_get(section, "max_weight", 20.0)),
            entropy_coef=float(_cfg_get(section, "entropy_coef", 0.0)),
            advantage_clip=float(_cfg_get(section, "advantage_clip", 3.0)),
            adv_norm_eps=float(_cfg_get(section, "adv_norm_eps", 1e-8)),
            actor_update_ratio=float(_cfg_get(section, "actor_update_ratio", 20.0)),
            additional_value_update_ratio=float(
                _cfg_get(section, "additional_value_update_ratio", 20.0)
            ),
            success_sample_ratio=float(_cfg_get(section, "success_sample_ratio", 0.5)),
            success_replay_capacity=int(_cfg_get(section, "success_replay_capacity", 4096)),
            failure_replay_capacity=int(_cfg_get(section, "failure_replay_capacity", 4096)),
            value_hidden_dim=int(_cfg_get(section, "value_hidden_dim", 512)),
            value_num_layers=int(_cfg_get(section, "value_num_layers", 4)),
            value_v_min=float(_cfg_get(section, "value_v_min", 0.0)),
            value_v_max=float(_cfg_get(section, "value_v_max", 1.0)),
            value_n_bins=int(_cfg_get(section, "value_n_bins", 16)),
            save_replay_in_checkpoint=bool(_cfg_get(section, "save_replay_in_checkpoint", True)),
        )
        result.validate()
        return result

    def validate(self) -> None:
        if self.awr_loss_mode not in AWR_LOSS_MODES:
            raise ValueError(f"Unknown awr.awr_loss_mode: {self.awr_loss_mode!r}")
        if self.actor_distribution != AWR_ACTOR_DISTRIBUTION:
            raise ValueError(
                "Standalone AWR requires actor_distribution='gaussian', got "
                f"{self.actor_distribution!r}"
            )
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError(f"awr.gamma must be in [0, 1], got {self.gamma}")
        if self.batch_size <= 1:
            raise ValueError(f"awr.batch_size must be > 1, got {self.batch_size}")
        if self.beta <= 0.0:
            raise ValueError(f"awr.beta must be > 0, got {self.beta}")
        if self.weight_clip_min > self.weight_clip_max:
            raise ValueError("awr.weight_clip_min must be <= awr.weight_clip_max")
        if self.max_weight < 0.0:
            raise ValueError(f"awr.max_weight must be >= 0, got {self.max_weight}")
        if self.grad_clip_norm <= 0.0:
            raise ValueError(f"awr.grad_clip_norm must be > 0, got {self.grad_clip_norm}")
        if self.actor_update_ratio <= 0.0 or self.additional_value_update_ratio < 0.0:
            raise ValueError(
                "AWR update ratios must be non-negative and actor_update_ratio must be positive"
            )
        if not 0.0 < self.success_sample_ratio < 1.0:
            raise ValueError("awr.success_sample_ratio must be in (0, 1)")
        success_count = int(self.batch_size * self.success_sample_ratio)
        failure_count = self.batch_size - success_count
        if success_count <= 0 or failure_count <= 0:
            raise ValueError("AWR batch split must contain both success and failure samples")
        if math.isclose(self.success_sample_ratio, 0.5) and success_count != failure_count:
            raise ValueError("awr.success_sample_ratio=0.5 requires an even batch_size")
        if self.success_replay_capacity <= 0 or self.failure_replay_capacity <= 0:
            raise ValueError("AWR replay capacities must be positive")
        if self.value_num_layers <= 0 or self.value_n_bins <= 1:
            raise ValueError("AWR value_num_layers must be positive and value_n_bins must be > 1")
        if self.value_v_max <= self.value_v_min:
            raise ValueError("awr.value_v_max must be greater than awr.value_v_min")


@dataclass
class AWRTransition:
    observation: Dict[str, np.ndarray]
    noise_action: np.ndarray
    reward: float
    returns: float
    source: str

    def state_dict(self) -> Dict[str, Any]:
        return {
            "observation": self.observation,
            "noise_action": self.noise_action,
            "reward": float(self.reward),
            "returns": float(self.returns),
            "source": self.source,
        }

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> "AWRTransition":
        observation = normalize_dsrl_observation(state["observation"])
        return cls(
            observation=observation,
            noise_action=np.asarray(state["noise_action"], dtype=np.float32).reshape(-1),
            reward=float(state["reward"]),
            returns=float(state["returns"]),
            source=str(state["source"]),
        )


class CompletedEpisodeBuffer:
    transition_type = AWRTransition

    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self.episodes: Deque[list[AWRTransition]] = deque()
        self.num_transitions = 0
        self._flat_cache: Optional[list[AWRTransition]] = None

    def __len__(self) -> int:
        return self.num_transitions

    def add_episode(self, episode: Sequence[AWRTransition]) -> None:
        stored = list(episode)
        if not stored:
            raise ValueError("AWR episode must contain at least one transition")
        if len(stored) > self.capacity:
            raise ValueError(
                f"AWR episode length {len(stored)} exceeds replay capacity {self.capacity}"
            )
        self.episodes.append(stored)
        self.num_transitions += len(stored)
        while self.num_transitions > self.capacity:
            self.num_transitions -= len(self.episodes.popleft())
        self._flat_cache = None

    def sample(self, batch_size: int, rng: np.random.Generator) -> list[AWRTransition]:
        if self.num_transitions == 0:
            raise RuntimeError("Cannot sample from an empty completed-episode replay")
        if self._flat_cache is None:
            self._flat_cache = [transition for episode in self.episodes for transition in episode]
        indices = rng.integers(0, len(self._flat_cache), size=int(batch_size))
        return [self._flat_cache[int(index)] for index in indices]

    def state_dict(self) -> Dict[str, Any]:
        return {
            "capacity": self.capacity,
            "episodes": [
                [transition.state_dict() for transition in episode]
                for episode in self.episodes
            ],
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if int(state["capacity"]) != self.capacity:
            raise ValueError(
                "AWR replay capacity mismatch: "
                f"checkpoint={state['capacity']} current={self.capacity}"
            )
        self.episodes = deque(
            [self.transition_type.from_state_dict(item) for item in episode]
            for episode in state["episodes"]
        )
        self.num_transitions = sum(len(episode) for episode in self.episodes)
        self._flat_cache = None


class SuccessFailureReplayBuffer:
    def __init__(
        self,
        *,
        success_capacity: int,
        failure_capacity: int,
        success_sample_ratio: float,
        seed: int,
    ):
        self.success_buffer = CompletedEpisodeBuffer(success_capacity)
        self.failure_buffer = CompletedEpisodeBuffer(failure_capacity)
        self.success_sample_ratio = float(success_sample_ratio)
        self.rng = np.random.default_rng(int(seed))
        self.lock = threading.Lock()

    @property
    def size(self) -> int:
        return len(self.success_buffer) + len(self.failure_buffer)

    def ready(self) -> bool:
        return len(self.success_buffer) > 0 and len(self.failure_buffer) > 0

    def add_episode(
        self,
        *,
        observations: Sequence[Mapping[str, Any]],
        noise_actions: Sequence[Any],
        success: bool,
        gamma: float,
        source: str,
    ) -> int:
        if len(observations) != len(noise_actions) or not observations:
            raise ValueError(
                "AWR episode observation/action mismatch: "
                f"{len(observations)} vs {len(noise_actions)}"
            )

        rewards, returns = binary_episode_returns(len(observations), success=success, gamma=gamma)

        if success:
            expected = [float(gamma ** (len(rewards) - 1 - index)) for index in range(len(rewards))]
        else:
            expected = [0.0] * len(rewards)
        if not np.allclose(returns, expected, rtol=0.0, atol=1e-7):
            raise AssertionError(
                f"AWR Monte Carlo return mismatch: actual={returns} expected={expected}"
            )

        episode = [
            AWRTransition(
                observation=normalize_dsrl_observation(observation),
                noise_action=np.asarray(noise_action, dtype=np.float32).reshape(-1),
                reward=float(reward),
                returns=float(return_value),
                source=str(source),
            )
            for observation, noise_action, reward, return_value in zip(
                observations,
                noise_actions,
                rewards,
                returns,
            )
        ]
        with self.lock:
            target = self.success_buffer if success else self.failure_buffer
            target.add_episode(episode)
        return len(episode)

    def sample(self, batch_size: int) -> tuple[list[AWRTransition], np.ndarray]:
        success_count = int(int(batch_size) * self.success_sample_ratio)
        failure_count = int(batch_size) - success_count
        if success_count <= 0 or failure_count <= 0:
            raise ValueError(
                "AWR balanced replay produced an empty side: "
                f"success={success_count} failure={failure_count}"
            )
        with self.lock:
            if not self.ready():
                raise RuntimeError("AWR requires both success and failure replay before training")
            batch = self.success_buffer.sample(success_count, self.rng)
            batch.extend(self.failure_buffer.sample(failure_count, self.rng))
            order = self.rng.permutation(len(batch))
            # Buffer membership is the episode label, independent of return or source.
            success_mask = order < success_count
            return [batch[int(index)] for index in order], success_mask

    def state_dict(self) -> Dict[str, Any]:
        with self.lock:
            return {
                "success_sample_ratio": self.success_sample_ratio,
                "success_buffer": self.success_buffer.state_dict(),
                "failure_buffer": self.failure_buffer.state_dict(),
                "rng_state": self.rng.bit_generator.state,
            }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if not math.isclose(float(state["success_sample_ratio"]), self.success_sample_ratio):
            raise ValueError("AWR success_sample_ratio mismatch")
        with self.lock:
            self.success_buffer.load_state_dict(state["success_buffer"])
            self.failure_buffer.load_state_dict(state["failure_buffer"])
            self.rng.bit_generator.state = state["rng_state"]


class DistributionalValueNet(nn.Module):
    def __init__(
        self,
        *,
        state_dim: int,
        hidden_dim: int,
        num_layers: int,
        v_min: float,
        v_max: float,
        n_bins: int,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        input_dim = int(state_dim)
        for _ in range(int(num_layers)):
            layers.extend([nn.Linear(input_dim, int(hidden_dim)), nn.ReLU()])
            input_dim = int(hidden_dim)
        layers.append(nn.Linear(input_dim, int(n_bins)))
        self.net = nn.Sequential(*layers)
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.n_bins = int(n_bins)
        self.register_buffer(
            "bin_centers",
            torch.linspace(self.v_min, self.v_max, self.n_bins, dtype=torch.float32),
            persistent=False,
        )

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.net(states)

    def predict_from_logits(self, logits: torch.Tensor) -> torch.Tensor:
        probabilities = torch.softmax(logits.float(), dim=-1)
        return torch.sum(probabilities * self.bin_centers.unsqueeze(0), dim=-1)

    def target_bin_indices(self, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.float().clamp(min=self.v_min, max=self.v_max)
        distances = torch.abs(targets.unsqueeze(-1) - self.bin_centers.unsqueeze(0))
        return torch.argmin(distances, dim=-1)

    def compute_loss_from_logits(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits.float(), self.target_bin_indices(targets))


def compute_awr_weights(
    advantages: torch.Tensor,
    *,
    beta: float,
    weight_clip_min: float,
    weight_clip_max: float,
    max_weight: float,
) -> torch.Tensor:
    scaled = torch.clamp(
        advantages.float() / float(beta),
        min=float(weight_clip_min),
        max=float(weight_clip_max),
    )
    weights = torch.exp(scaled)
    if max_weight > 0.0:
        weights = torch.clamp(weights, max=float(max_weight))
    return weights


def compute_awr_actor_loss(
    *,
    logprob: torch.Tensor,
    weights: torch.Tensor,
    entropy: torch.Tensor,
    entropy_coef: float,
    success_mask: torch.Tensor,
    loss_mode: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not (logprob.shape == weights.shape == entropy.shape == success_mask.shape):
        raise ValueError("AWR actor-loss inputs must have the same shape")
    if loss_mode == "standard":
        active_mask = torch.ones_like(success_mask, dtype=torch.bool)
    elif loss_mode == "success_label_active_mean":
        active_mask = success_mask.bool()
    else:
        raise ValueError(f"Unknown AWR loss mode: {loss_mode!r}")
    if not bool(active_mask.any()):
        raise ValueError("AWR actor batch contains no active samples")

    # Average over active samples, not the full batch or the sum of weights.
    weighted_bc = weights.detach() * logprob.float()
    actor_loss = -weighted_bc[active_mask].mean()
    actor_loss = actor_loss - float(entropy_coef) * entropy.float()[active_mask].mean()
    return actor_loss, active_mask


def _round_nonnegative_count(value: float, *, min_count: int) -> int:
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"AWR update count must be finite and non-negative, got {value}")
    return max(int(min_count), int(math.floor(value + 0.5)))


def binary_episode_returns(length: int, *, success: bool, gamma: float):
    if length <= 0 or not 0.0 <= gamma <= 1.0:
        raise ValueError("Invalid episode length or discount")
    rewards = [0.0] * length
    rewards[-1] = float(success)
    returns = [0.0] * length
    running = 0.0
    for index in reversed(range(length)):
        running = rewards[index] + gamma * running
        returns[index] = running
    return rewards, returns


def awr_update_counts(num_new_transitions: int, *, batch_size: int,
                      actor_ratio: float, additional_value_ratio: float) -> tuple[int, int]:
    scale = float(num_new_transitions) / float(batch_size)
    return (
        _round_nonnegative_count(actor_ratio * scale, min_count=1),
        _round_nonnegative_count(additional_value_ratio * scale, min_count=0),
    )


class AWRTrainer:
    def __init__(
        self,
        cfg: Any,
        *,
        actor_checkpoint_path: str | Path,
        seed: int = 42,
    ):
        self.cfg = AWRConfig.from_cfg(cfg)
        self.device = torch.device(self.cfg.device)
        self.replay_buffer = SuccessFailureReplayBuffer(
            success_capacity=self.cfg.success_replay_capacity,
            failure_capacity=self.cfg.failure_replay_capacity,
            success_sample_ratio=self.cfg.success_sample_ratio,
            seed=int(seed),
        )
        self.actor_cfg: DSRLConfig
        self.state_dim: int
        self.noise_action_dim: int
        self.pixel_shape: tuple[int, int, int, int]
        self.actor = self._load_actor(actor_checkpoint_path)
        self.value_net = DistributionalValueNet(
            state_dim=self.state_dim,
            hidden_dim=self.cfg.value_hidden_dim,
            num_layers=self.cfg.value_num_layers,
            v_min=self.cfg.value_v_min,
            v_max=self.cfg.value_v_max,
            n_bins=self.cfg.value_n_bins,
        ).to(self.device)

        optimizer_kwargs = {
            "betas": (self.cfg.adam_beta1, self.cfg.adam_beta2),
            "eps": self.cfg.adam_eps,
            "weight_decay": self.cfg.weight_decay,
        }
        self.actor_opt = torch.optim.AdamW(
            self.actor.parameters(),
            lr=self.cfg.actor_lr,
            **optimizer_kwargs,
        )
        self.value_opt = torch.optim.AdamW(
            self.value_net.parameters(),
            lr=self.cfg.value_lr,
            **optimizer_kwargs,
        )
        self.update_step = 0
        logger.info(f"[awr] actor loss mode={self.cfg.awr_loss_mode}")

    def _load_actor(self, checkpoint_path: str | Path) -> UnsquashedGaussianActor:
        path = Path(checkpoint_path).expanduser().resolve()
        payload = load_checkpoint_state(path)
        for key in (
            "actor_distribution",
            "cfg",
            "state_dim",
            "noise_action_dim",
            "pixel_shape",
            "actor",
        ):
            if key not in payload:
                raise KeyError(f"Actor checkpoint {path} is missing {key!r}")
        if payload["actor_distribution"] != self.cfg.actor_distribution:
            raise ValueError(
                "AWR actor distribution mismatch: "
                f"checkpoint={payload['actor_distribution']!r} "
                f"config={self.cfg.actor_distribution!r}"
            )

        self.actor_cfg = DSRLConfig.from_cfg(payload["cfg"])
        self.state_dim = int(payload["state_dim"])
        self.noise_action_dim = int(payload["noise_action_dim"])
        self.pixel_shape = tuple(int(value) for value in payload["pixel_shape"])
        actor = UnsquashedGaussianActor(
            pixel_height=self.pixel_shape[0],
            pixel_width=self.pixel_shape[1],
            pixel_channels=self.pixel_shape[2],
            state_dim=self.state_dim,
            action_dim=self.noise_action_dim,
            hidden_dims=self.actor_cfg.actor_hidden_dims,
            log_std_min=self.actor_cfg.log_std_min,
            log_std_max=self.actor_cfg.log_std_max,
            cnn_features=self.actor_cfg.cnn_features,
            cnn_strides=self.actor_cfg.cnn_strides,
            cnn_padding=self.actor_cfg.cnn_padding,
            latent_dim=self.actor_cfg.latent_dim,
            dropout_rate=self.actor_cfg.dropout_rate,
            use_bottleneck=self.actor_cfg.use_bottleneck,
            encoder_type=self.actor_cfg.encoder_type,
            init_log_std=self.cfg.init_actor_log_std,
        )
        actor.load_state_dict(payload["actor"])
        actor.to(self.device)
        logger.info(
            f"[awr] loaded actor initialization from {path} "
            f"state_dim={self.state_dim} noise_action_dim={self.noise_action_dim} "
            f"pixel_shape={self.pixel_shape} actor_distribution={self.cfg.actor_distribution}"
        )
        return actor

    def ready(self) -> bool:
        return self.replay_buffer.ready()

    def add_episode(
        self,
        *,
        observations: Sequence[Mapping[str, Any]],
        noise_actions: Sequence[Any],
        success: bool,
        source: str,
    ) -> int:
        source = str(source)
        if source not in {"model", "human"}:
            raise ValueError(f"Unsupported AWR episode source: {source!r}")
        for observation in observations:
            normalized = normalize_dsrl_observation(observation)
            if normalized["state"].shape != (self.state_dim, 1):
                raise ValueError(
                    f"AWR state shape mismatch: got={normalized['state'].shape} "
                    f"expected={(self.state_dim, 1)}"
                )
            if normalized["pixels"].shape != self.pixel_shape:
                raise ValueError(
                    "AWR pixel shape mismatch: "
                    f"got={normalized['pixels'].shape} expected={self.pixel_shape}"
                )
        replay_noise_actions: list[np.ndarray] = []
        for action in noise_actions:
            action_array = np.asarray(action, dtype=np.float32).reshape(-1)
            if action_array.size != self.noise_action_dim:
                raise ValueError(
                    "AWR noise action dim mismatch: "
                    f"got={action_array.size} expected={self.noise_action_dim}"
                )
            if not bool(np.all(np.isfinite(action_array))):
                raise ValueError("AWR replay noise action contains non-finite values")
            replay_noise_actions.append(np.ascontiguousarray(action_array))

        return self.replay_buffer.add_episode(
            observations=observations,
            noise_actions=replay_noise_actions,
            success=bool(success),
            gamma=self.cfg.gamma,
            source=source,
        )

    def update_counts(self, num_new_transitions: int) -> tuple[int, int]:
        return awr_update_counts(
            num_new_transitions, batch_size=self.cfg.batch_size,
            actor_ratio=self.cfg.actor_update_ratio,
            additional_value_ratio=self.cfg.additional_value_update_ratio,
        )

    def _sample_batch(
        self,
    ) -> tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor, list[str], torch.Tensor]:
        batch, success_mask = self.replay_buffer.sample(self.cfg.batch_size)
        observations = {
            "pixels": np.stack([item.observation["pixels"] for item in batch], axis=0),
            "state": np.stack([item.observation["state"] for item in batch], axis=0),
        }
        observations_t = batch_dsrl_observations_to_torch(observations, self.device)
        actions_t = torch.as_tensor(
            np.stack([item.noise_action for item in batch], axis=0),
            device=self.device,
            dtype=torch.float32,
        )
        returns_t = torch.as_tensor(
            [item.returns for item in batch],
            device=self.device,
            dtype=torch.float32,
        )
        success_mask_t = torch.as_tensor(success_mask, device=self.device, dtype=torch.bool)
        return observations_t, actions_t, returns_t, [item.source for item in batch], success_mask_t

    def _value_update(self) -> Dict[str, float]:
        observations, _, returns, _, _ = self._sample_batch()
        logits = self.value_net(observations["state"])
        loss = self.value_net.compute_loss_from_logits(logits, returns)
        self.value_opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(
                self.value_net.parameters(), self.cfg.grad_clip_norm
            ).item()
        )
        self.value_opt.step()
        return {"value_loss": float(loss.detach().item()), "value_grad_norm": grad_norm}

    def update(self, *, actor_updates: int, additional_value_updates: int) -> Dict[str, float]:
        if not self.ready():
            raise RuntimeError("AWR requires both success and failure replay before training")
        if actor_updates <= 0 or additional_value_updates < 0:
            raise ValueError("Invalid AWR update counts")

        additional_value_loss = 0.0
        additional_value_grad_norm = 0.0
        for _ in range(int(additional_value_updates)):
            metrics = self._value_update()
            additional_value_loss += metrics["value_loss"]
            additional_value_grad_norm += metrics["value_grad_norm"]

        sums: Dict[str, float] = {}
        for _ in range(int(actor_updates)):
            observations, actions, returns, sources, success_mask = self._sample_batch()
            new_logprob, entropy = self.actor.evaluate_actions(
                observations,
                actions,
                average_entropy=True,
            )
            value_logits = self.value_net(observations["state"])
            value_pred = self.value_net.predict_from_logits(value_logits)
            raw_advantage = returns - value_pred.detach()
            normalized_advantage = (raw_advantage - raw_advantage.mean()) / (
                raw_advantage.std(unbiased=False) + self.cfg.adv_norm_eps
            )
            normalized_advantage = torch.clamp(
                normalized_advantage,
                min=-self.cfg.advantage_clip,
                max=self.cfg.advantage_clip,
            )
            weights = compute_awr_weights(
                raw_advantage,
                beta=self.cfg.beta,
                weight_clip_min=self.cfg.weight_clip_min,
                weight_clip_max=self.cfg.weight_clip_max,
                max_weight=self.cfg.max_weight,
            )
            actor_loss, active_mask = compute_awr_actor_loss(
                logprob=new_logprob,
                weights=weights,
                entropy=entropy,
                entropy_coef=self.cfg.entropy_coef,
                success_mask=success_mask,
                loss_mode=self.cfg.awr_loss_mode,
            )
            value_loss = self.value_net.compute_loss_from_logits(value_logits, returns)
            value_mse = F.mse_loss(value_pred.float(), returns.float())

            self.actor_opt.zero_grad(set_to_none=True)
            actor_loss.backward()
            actor_grad_norm = float(
                torch.nn.utils.clip_grad_norm_(
                    self.actor.parameters(), self.cfg.grad_clip_norm
                ).item()
            )
            self.actor_opt.step()

            self.value_opt.zero_grad(set_to_none=True)
            value_loss.backward()
            value_grad_norm = float(
                torch.nn.utils.clip_grad_norm_(
                    self.value_net.parameters(), self.cfg.grad_clip_norm
                ).item()
            )
            self.value_opt.step()
            self.update_step += 1

            batch_metrics = {
                "actor_loss": float(actor_loss.detach().item()),
                "value_loss": float(value_loss.detach().item()),
                "value_mse": float(value_mse.detach().item()),
                "entropy": float(entropy.detach().mean().item()),
                "new_logprob_mean": float(new_logprob.detach().mean().item()),
                "advantage_raw_mean": float(raw_advantage.detach().mean().item()),
                "advantage_raw_std": float(raw_advantage.detach().std(unbiased=False).item()),
                "advantage_raw_min": float(raw_advantage.detach().min().item()),
                "advantage_raw_max": float(raw_advantage.detach().max().item()),
                "advantage_pos_frac": float((raw_advantage.detach() > 0.0).float().mean().item()),
                "advantage_mean": float(normalized_advantage.detach().mean().item()),
                "advantage_std": float(normalized_advantage.detach().std(unbiased=False).item()),
                "awr_weight_mean": float(weights.detach().mean().item()),
                "awr_weight_std": float(weights.detach().std(unbiased=False).item()),
                "awr_weight_min": float(weights.detach().min().item()),
                "awr_weight_max": float(weights.detach().max().item()),
                "value_pred_mean": float(value_pred.detach().mean().item()),
                "value_pred_min": float(value_pred.detach().min().item()),
                "value_pred_max": float(value_pred.detach().max().item()),
                "value_target_mean": float(returns.detach().mean().item()),
                "value_target_min": float(returns.detach().min().item()),
                "value_target_max": float(returns.detach().max().item()),
                "actor_grad_norm": actor_grad_norm,
                "value_grad_norm": value_grad_norm,
                "actor_active_fraction": float(active_mask.float().mean().item()),
                "model_sample_fraction": float(
                    sum(source == "model" for source in sources) / len(sources)
                ),
                "human_sample_fraction": float(
                    sum(source == "human" for source in sources) / len(sources)
                ),
            }
            for label, mask in (("success", success_mask), ("failure", ~success_mask)):
                for name, values in (
                    ("value_pred", value_pred),
                    ("advantage_raw", raw_advantage),
                    ("awr_weight", weights),
                ):
                    # These are raw AWR weights; active_fraction records the loss mask.
                    batch_metrics[f"{label}_{name}_mean"] = float(
                        values.detach()[mask].mean().item()
                    )
                batch_metrics[f"{label}_actor_active_fraction"] = float(
                    active_mask[mask].float().mean().item()
                )
            for key, value in batch_metrics.items():
                sums[key] = sums.get(key, 0.0) + value

        result = {key: value / float(actor_updates) for key, value in sums.items()}
        result.update(
            {
                "step": float(self.update_step),
                "actor_updates": float(actor_updates),
                "additional_value_updates": float(additional_value_updates),
                "additional_value_loss": (
                    additional_value_loss / float(additional_value_updates)
                    if additional_value_updates > 0
                    else 0.0
                ),
                "additional_value_grad_norm": (
                    additional_value_grad_norm / float(additional_value_updates)
                    if additional_value_updates > 0
                    else 0.0
                ),
                "success_replay_size": float(len(self.replay_buffer.success_buffer)),
                "failure_replay_size": float(len(self.replay_buffer.failure_buffer)),
                "replay_size": float(self.replay_buffer.size),
            }
        )
        return result

    def state_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "algorithm": "awr",
            "actor_distribution": self.cfg.actor_distribution,
            "cfg": asdict(self.actor_cfg),
            "awr_cfg": asdict(self.cfg),
            "state_dim": self.state_dim,
            "noise_action_dim": self.noise_action_dim,
            "pixel_shape": list(self.pixel_shape),
            "actor": self.actor.state_dict(),
            "value": self.value_net.state_dict(),
            "actor_opt": self.actor_opt.state_dict(),
            "value_opt": self.value_opt.state_dict(),
            "update_step": self.update_step,
        }
        if self.cfg.save_replay_in_checkpoint:
            payload["replay_buffer"] = self.replay_buffer.state_dict()
        return payload

    def actor_state_dict(self) -> Dict[str, Any]:
        return {
            "algorithm": "awr_actor",
            "actor_distribution": self.cfg.actor_distribution,
            "cfg": asdict(self.actor_cfg),
            "state_dim": self.state_dim,
            "noise_action_dim": self.noise_action_dim,
            "pixel_shape": list(self.pixel_shape),
            "actor": self.actor.state_dict(),
            "update_step": self.update_step,
        }

    def save_checkpoint(self, path: str | Path) -> str:
        checkpoint_path = Path(path).expanduser().resolve()
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        save_checkpoint_state(self.state_dict(), checkpoint_path)
        logger.info(f"[awr] saved checkpoint to {checkpoint_path}")
        return str(checkpoint_path)

    def save_actor_checkpoint(self, path: str | Path) -> str:
        checkpoint_path = Path(path).expanduser().resolve()
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        save_checkpoint_state(self.actor_state_dict(), checkpoint_path)
        logger.info(f"[awr] saved inference actor checkpoint to {checkpoint_path}")
        return str(checkpoint_path)

    def load_checkpoint(self, path: str | Path) -> None:
        checkpoint_path = Path(path).expanduser().resolve()
        payload = load_checkpoint_state(checkpoint_path)
        if payload.get("algorithm") != "awr":
            raise ValueError(f"Not an AWR checkpoint: {checkpoint_path}")
        if payload.get("actor_distribution") != self.cfg.actor_distribution:
            raise ValueError(
                "AWR checkpoint actor distribution mismatch: "
                f"checkpoint={payload.get('actor_distribution')!r} "
                f"config={self.cfg.actor_distribution!r}"
            )
        if int(payload["state_dim"]) != self.state_dim:
            raise ValueError("AWR checkpoint state_dim mismatch")
        if int(payload["noise_action_dim"]) != self.noise_action_dim:
            raise ValueError("AWR checkpoint noise_action_dim mismatch")
        if tuple(int(value) for value in payload["pixel_shape"]) != self.pixel_shape:
            raise ValueError("AWR checkpoint pixel_shape mismatch")
        checkpoint_cfg = AWRConfig.from_cfg({"awr": payload["awr_cfg"]})
        if checkpoint_cfg.awr_loss_mode != self.cfg.awr_loss_mode:
            raise ValueError(
                "AWR checkpoint loss mode mismatch: "
                f"checkpoint={checkpoint_cfg.awr_loss_mode!r} config={self.cfg.awr_loss_mode!r}. "
                "Use the actor checkpoint to initialize a new experiment with a different loss."
            )
        for key in (
            "value_hidden_dim",
            "value_num_layers",
            "value_v_min",
            "value_v_max",
            "value_n_bins",
        ):
            if getattr(checkpoint_cfg, key) != getattr(self.cfg, key):
                raise ValueError(f"AWR checkpoint value configuration mismatch for {key}")

        self.actor.load_state_dict(payload["actor"])
        self.value_net.load_state_dict(payload["value"])
        self.actor_opt.load_state_dict(payload["actor_opt"])
        self.value_opt.load_state_dict(payload["value_opt"])
        self.update_step = int(payload["update_step"])
        if self.cfg.save_replay_in_checkpoint:
            if "replay_buffer" not in payload:
                raise KeyError(f"AWR checkpoint has no replay_buffer: {checkpoint_path}")
            self.replay_buffer.load_state_dict(payload["replay_buffer"])
        logger.info(
            f"[awr] resumed checkpoint {checkpoint_path} step={self.update_step} "
            f"replay_size={self.replay_buffer.size}"
        )


__all__ = [
    "AWR_ACTOR_DISTRIBUTION",
    "AWR_LOSS_MODES",
    "AWRConfig",
    "AWRTrainer",
    "AWRTransition",
    "DistributionalValueNet",
    "SuccessFailureReplayBuffer",
    "compute_awr_actor_loss",
    "compute_awr_weights",
]
