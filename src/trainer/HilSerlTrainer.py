"""
Official-HIL-SERL-style trainer on top of the repo's original OpenPI wrappers.

This path intentionally treats OpenPI as a frozen representation backbone only:

- OpenPI pi0/pi05 provides observation -> state representation.
- A separate Gaussian action-chunk actor implements the official HIL-SERL/SAC
  action-space policy.
- Twin critics operate on [state_rep, flattened_action_chunk].

This keeps the algorithm aligned with the official HIL-SERL codebase instead of
reusing the project's older PiZeroEmbodimentContext-specific RL actor path.
"""

from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from loguru import logger
from torch import nn

from src.dataset.dataset import FinetuneDataset
from src.model.OpenPi.openpi_adapter import build_openpi_adapter
from src.model.OpenPi.openpi_common import _cfg_get, resolve_openpi_policy_type, sync_normal_policy_horizon
from src.utils.optim import optimizer_to
from src.utils.checkpoint import load_checkpoint_state, save_checkpoint_state


def _to_numpy(value: Any, *, dtype: Optional[np.dtype] = None) -> np.ndarray:
    if isinstance(value, np.ndarray):
        arr = value
    elif isinstance(value, torch.Tensor):
        tensor = value.detach().cpu()
        if tensor.is_floating_point():
            tensor = tensor.to(dtype=torch.float32)
        arr = tensor.numpy()
    else:
        arr = np.asarray(value)
    if dtype is not None:
        arr = arr.astype(dtype, copy=False)
    return arr


def _to_tensor(value: Any, *, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value if dtype is None else value.to(dtype=dtype)
    if isinstance(value, np.ndarray):
        tensor = torch.from_numpy(value)
        return tensor if dtype is None else tensor.to(dtype=dtype)
    return torch.tensor(value, dtype=dtype) if dtype is not None else torch.tensor(value)


def _ensure_time_dim(arr: np.ndarray, *, name: str) -> np.ndarray:
    if arr.ndim == 3:
        return arr[None, ...]
    if arr.ndim != 4:
        raise ValueError(f"{name} must have shape [T, H, W, C] or [H, W, C], got {list(arr.shape)}")
    return arr


def _normalize_observation_sample(observation: Mapping[str, Any]) -> Dict[str, Any]:
    if not isinstance(observation, Mapping):
        raise TypeError(f"HIL-SERL observation must be a mapping, got {type(observation).__name__}")

    required = ("image_primary", "proprio", "state_mask", "action_mask", "instruction")
    missing = [key for key in required if key not in observation]
    if missing:
        raise KeyError(f"HIL-SERL observation is missing keys: {missing}")

    image_primary = _ensure_time_dim(_to_numpy(observation["image_primary"], dtype=np.uint8), name="image_primary")

    image_wrist_raw = observation.get("image_wrist", None)
    image_wrist = None
    if image_wrist_raw is not None:
        image_wrist = _ensure_time_dim(_to_numpy(image_wrist_raw, dtype=np.uint8), name="image_wrist")
        if image_wrist.shape != image_primary.shape:
            raise ValueError(
                f"image_wrist shape mismatch: {list(image_wrist.shape)} vs image_primary {list(image_primary.shape)}"
            )

    proprio = _to_numpy(observation["proprio"], dtype=np.float32)
    if proprio.ndim == 1:
        proprio = proprio[None, :]
    elif proprio.ndim != 2:
        raise ValueError(f"proprio must have shape [T, D] or [D], got {list(proprio.shape)}")

    state_mask = _to_numpy(observation["state_mask"], dtype=np.bool_)
    if state_mask.ndim == 0:
        state_mask = state_mask.reshape(1)
    elif state_mask.ndim != 1:
        raise ValueError(f"state_mask must have shape [T] or scalar, got {list(state_mask.shape)}")

    action_mask = _to_numpy(observation["action_mask"], dtype=np.bool_)
    if action_mask.ndim == 0:
        action_mask = action_mask.reshape(1)
    elif action_mask.ndim != 1:
        raise ValueError(f"action_mask must have shape [H] or scalar, got {list(action_mask.shape)}")

    instruction = str(observation["instruction"])

    return {
        "image_primary": np.ascontiguousarray(image_primary),
        "image_wrist": None if image_wrist is None else np.ascontiguousarray(image_wrist),
        "proprio": np.ascontiguousarray(proprio),
        "state_mask": np.ascontiguousarray(state_mask),
        "action_mask": np.ascontiguousarray(action_mask),
        "instruction": instruction,
    }


def _normalize_action_chunk(action: Any) -> np.ndarray:
    arr = _to_numpy(action, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"HIL-SERL action chunk must have shape [H, D], got {list(arr.shape)}")
    return np.ascontiguousarray(arr)


@dataclass
class HilSerlConfig:
    device: str = "cuda"
    batch_size: int = 256
    replay_capacity: int = 200_000
    demo_capacity: int = 200_000
    training_starts: int = 100
    cta_ratio: int = 2

    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    alpha_lr: float = 3e-4
    max_grad_norm: float = 1.0

    discount: float = 0.97
    tau: float = 0.005
    init_temperature: float = 1e-2
    target_entropy: Optional[float] = None
    reward_bias: float = 0.0

    actor_hidden_dims: Tuple[int, ...] = (256, 256)
    critic_hidden_dims: Tuple[int, ...] = (256, 256)
    use_amp: bool = True
    use_bf16: bool = True
    use_torch_compile: bool = False
    train_vlm: bool = False

    @classmethod
    def from_cfg(cls, cfg: Any) -> "HilSerlConfig":
        section = _cfg_get(cfg, "hil_serl", {}) or {}
        return cls(
            device=str(_cfg_get(section, "device", f"cuda:{int(_cfg_get(cfg, 'gpu_id', 0))}")),
            batch_size=int(_cfg_get(section, "batch_size", _cfg_get(cfg, "global_batch_size", 256))),
            replay_capacity=int(_cfg_get(section, "replay_capacity", 200_000)),
            demo_capacity=int(_cfg_get(section, "demo_capacity", 200_000)),
            training_starts=int(_cfg_get(section, "training_starts", 100)),
            cta_ratio=int(_cfg_get(section, "cta_ratio", 2)),
            actor_lr=float(_cfg_get(section, "actor_lr", 3e-4)),
            critic_lr=float(_cfg_get(section, "critic_lr", 3e-4)),
            alpha_lr=float(_cfg_get(section, "alpha_lr", 3e-4)),
            max_grad_norm=float(_cfg_get(section, "max_grad_norm", _cfg_get(cfg, "max_grad_norm", 1.0))),
            discount=float(_cfg_get(section, "discount", 0.97)),
            tau=float(_cfg_get(section, "tau", 0.005)),
            init_temperature=float(_cfg_get(section, "init_temperature", 1e-2)),
            target_entropy=_cfg_get(section, "target_entropy", None),
            reward_bias=float(_cfg_get(section, "reward_bias", 0.0)),
            actor_hidden_dims=tuple(int(v) for v in _cfg_get(section, "actor_hidden_dims", (256, 256))),
            critic_hidden_dims=tuple(int(v) for v in _cfg_get(section, "critic_hidden_dims", (256, 256))),
            use_amp=bool(_cfg_get(section, "use_amp", _cfg_get(cfg, "use_amp", True))),
            use_bf16=bool(_cfg_get(section, "use_bf16", _cfg_get(cfg, "use_bf16", True))),
            use_torch_compile=bool(_cfg_get(section, "use_torch_compile", _cfg_get(cfg, "use_torch_compile", False))),
            train_vlm=bool(_cfg_get(section, "train_vlm", False)),
        )


class ReplayBuffer:
    """Fixed-capacity ring buffer storing decision-level transitions."""

    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self.size = 0
        self.ptr = 0
        self.lock = threading.Lock()

        self.obs_image_primary: Optional[np.ndarray] = None
        self.obs_image_wrist: Optional[np.ndarray] = None
        self.obs_has_wrist: Optional[bool] = None
        self.obs_proprio: Optional[np.ndarray] = None
        self.obs_state_mask: Optional[np.ndarray] = None
        self.obs_action_mask: Optional[np.ndarray] = None

        self.next_obs_image_primary: Optional[np.ndarray] = None
        self.next_obs_image_wrist: Optional[np.ndarray] = None
        self.next_obs_proprio: Optional[np.ndarray] = None
        self.next_obs_state_mask: Optional[np.ndarray] = None
        self.next_obs_action_mask: Optional[np.ndarray] = None

        self.instructions: List[Optional[str]] = [None] * self.capacity
        self.next_instructions: List[Optional[str]] = [None] * self.capacity

        self.actions: Optional[np.ndarray] = None
        self.rewards: Optional[np.ndarray] = None
        self.masks: Optional[np.ndarray] = None
        self.dones: Optional[np.ndarray] = None

    def _maybe_init(
        self,
        observation: Mapping[str, Any],
        next_observation: Mapping[str, Any],
        action: np.ndarray,
    ) -> None:
        if self.obs_image_primary is not None:
            return

        obs = _normalize_observation_sample(observation)
        next_obs = _normalize_observation_sample(next_observation)

        if obs["image_primary"].shape != next_obs["image_primary"].shape:
            raise ValueError(
                f"Observation primary image shape mismatch: {obs['image_primary'].shape} vs {next_obs['image_primary'].shape}"
            )
        if obs["proprio"].shape != next_obs["proprio"].shape:
            raise ValueError(f"Observation proprio shape mismatch: {obs['proprio'].shape} vs {next_obs['proprio'].shape}")
        if obs["state_mask"].shape != next_obs["state_mask"].shape:
            raise ValueError(
                f"Observation state_mask shape mismatch: {obs['state_mask'].shape} vs {next_obs['state_mask'].shape}"
            )
        if obs["action_mask"].shape != next_obs["action_mask"].shape:
            raise ValueError(
                f"Observation action_mask shape mismatch: {obs['action_mask'].shape} vs {next_obs['action_mask'].shape}"
            )
        if (obs["image_wrist"] is None) != (next_obs["image_wrist"] is None):
            raise ValueError("Current / next observation wrist-camera presence mismatch")

        self.obs_has_wrist = obs["image_wrist"] is not None
        self.obs_image_primary = np.empty((self.capacity, *obs["image_primary"].shape), dtype=np.uint8)
        if self.obs_has_wrist:
            assert obs["image_wrist"] is not None
            self.obs_image_wrist = np.empty((self.capacity, *obs["image_wrist"].shape), dtype=np.uint8)
        self.obs_proprio = np.empty((self.capacity, *obs["proprio"].shape), dtype=np.float32)
        self.obs_state_mask = np.empty((self.capacity, *obs["state_mask"].shape), dtype=np.bool_)
        self.obs_action_mask = np.empty((self.capacity, *obs["action_mask"].shape), dtype=np.bool_)

        self.next_obs_image_primary = np.empty((self.capacity, *next_obs["image_primary"].shape), dtype=np.uint8)
        if self.obs_has_wrist:
            assert next_obs["image_wrist"] is not None
            self.next_obs_image_wrist = np.empty((self.capacity, *next_obs["image_wrist"].shape), dtype=np.uint8)
        self.next_obs_proprio = np.empty((self.capacity, *next_obs["proprio"].shape), dtype=np.float32)
        self.next_obs_state_mask = np.empty((self.capacity, *next_obs["state_mask"].shape), dtype=np.bool_)
        self.next_obs_action_mask = np.empty((self.capacity, *next_obs["action_mask"].shape), dtype=np.bool_)

        self.actions = np.empty((self.capacity, *action.shape), dtype=np.float32)
        self.rewards = np.empty((self.capacity, 1), dtype=np.float32)
        self.masks = np.empty((self.capacity, 1), dtype=np.float32)
        self.dones = np.empty((self.capacity, 1), dtype=np.float32)

    def add(
        self,
        *,
        observation: Mapping[str, Any],
        next_observation: Mapping[str, Any],
        action: Any,
        reward: float,
        mask: float,
        done: float,
    ) -> None:
        obs = _normalize_observation_sample(observation)
        next_obs = _normalize_observation_sample(next_observation)
        action_np = _normalize_action_chunk(action)

        with self.lock:
            self._maybe_init(obs, next_obs, action_np)
            assert self.obs_image_primary is not None
            assert self.obs_proprio is not None
            assert self.obs_state_mask is not None
            assert self.obs_action_mask is not None
            assert self.next_obs_image_primary is not None
            assert self.next_obs_proprio is not None
            assert self.next_obs_state_mask is not None
            assert self.next_obs_action_mask is not None
            assert self.actions is not None
            assert self.rewards is not None
            assert self.masks is not None
            assert self.dones is not None

            idx = self.ptr
            self.obs_image_primary[idx] = obs["image_primary"]
            if self.obs_has_wrist:
                assert self.obs_image_wrist is not None
                assert self.next_obs_image_wrist is not None
                assert obs["image_wrist"] is not None
                assert next_obs["image_wrist"] is not None
                self.obs_image_wrist[idx] = obs["image_wrist"]
                self.next_obs_image_wrist[idx] = next_obs["image_wrist"]
            self.obs_proprio[idx] = obs["proprio"]
            self.obs_state_mask[idx] = obs["state_mask"]
            self.obs_action_mask[idx] = obs["action_mask"]
            self.next_obs_image_primary[idx] = next_obs["image_primary"]
            self.next_obs_proprio[idx] = next_obs["proprio"]
            self.next_obs_state_mask[idx] = next_obs["state_mask"]
            self.next_obs_action_mask[idx] = next_obs["action_mask"]
            self.instructions[idx] = obs["instruction"]
            self.next_instructions[idx] = next_obs["instruction"]

            self.actions[idx] = action_np
            self.rewards[idx, 0] = float(reward)
            self.masks[idx, 0] = float(mask)
            self.dones[idx, 0] = float(done)

            self.ptr = (self.ptr + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> Dict[str, Any]:
        with self.lock:
            if self.size == 0:
                raise RuntimeError("ReplayBuffer is empty")
            assert self.obs_image_primary is not None
            assert self.obs_proprio is not None
            assert self.obs_state_mask is not None
            assert self.obs_action_mask is not None
            assert self.next_obs_image_primary is not None
            assert self.next_obs_proprio is not None
            assert self.next_obs_state_mask is not None
            assert self.next_obs_action_mask is not None
            assert self.actions is not None
            assert self.rewards is not None
            assert self.masks is not None
            assert self.dones is not None

            indices = np.random.randint(0, self.size, size=int(batch_size))
            obs: Dict[str, Any] = {
                "image_primary": self.obs_image_primary[indices],
                "proprio": self.obs_proprio[indices],
                "state_mask": self.obs_state_mask[indices],
                "action_mask": self.obs_action_mask[indices],
                "instruction": [str(self.instructions[int(i)]) for i in indices],
            }
            next_obs: Dict[str, Any] = {
                "image_primary": self.next_obs_image_primary[indices],
                "proprio": self.next_obs_proprio[indices],
                "state_mask": self.next_obs_state_mask[indices],
                "action_mask": self.next_obs_action_mask[indices],
                "instruction": [str(self.next_instructions[int(i)]) for i in indices],
            }
            if self.obs_has_wrist:
                assert self.obs_image_wrist is not None
                assert self.next_obs_image_wrist is not None
                obs["image_wrist"] = self.obs_image_wrist[indices]
                next_obs["image_wrist"] = self.next_obs_image_wrist[indices]

            return {
                "observations": obs,
                "next_observations": next_obs,
                "actions": self.actions[indices],
                "rewards": self.rewards[indices],
                "masks": self.masks[indices],
                "dones": self.dones[indices],
            }


class MLPBackbone(nn.Module):
    def __init__(self, *, input_dim: int, hidden_dims: Sequence[int]):
        super().__init__()
        dims = [int(input_dim), *[int(v) for v in hidden_dims]]
        layers: List[nn.Module] = []
        for in_dim, out_dim in zip(dims[:-1], dims[1:]):
            linear = nn.Linear(in_dim, out_dim)
            nn.init.xavier_normal_(linear.weight)
            nn.init.zeros_(linear.bias)
            layers.append(linear)
            layers.append(nn.LayerNorm(out_dim))
            layers.append(nn.Tanh())
        self.net = nn.Sequential(*layers)
        self.output_dim = int(dims[-1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class QNetwork(nn.Module):
    def __init__(self, *, state_dim: int, action_dim: int, hidden_dims: Sequence[int]):
        super().__init__()
        self.backbone = MLPBackbone(input_dim=int(state_dim + action_dim), hidden_dims=hidden_dims)
        self.head = nn.Linear(self.backbone.output_dim, 1)
        nn.init.xavier_normal_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, state_features: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        x = torch.cat([state_features, actions], dim=-1)
        return self.head(self.backbone(x)).squeeze(-1)


class TwinCritic(nn.Module):
    def __init__(self, *, state_dim: int, action_dim: int, hidden_dims: Sequence[int]):
        super().__init__()
        self.q1 = QNetwork(state_dim=state_dim, action_dim=action_dim, hidden_dims=hidden_dims)
        self.q2 = QNetwork(state_dim=state_dim, action_dim=action_dim, hidden_dims=hidden_dims)

    def forward(self, state_features: torch.Tensor, actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.q1(state_features, actions), self.q2(state_features, actions)


class GaussianChunkActor(nn.Module):
    def __init__(
        self,
        *,
        state_dim: int,
        flat_action_dim: int,
        hidden_dims: Sequence[int],
        log_std_min: float = -11.5,
        log_std_max: float = 1.6,
    ):
        super().__init__()
        self.backbone = MLPBackbone(input_dim=state_dim, hidden_dims=hidden_dims)
        self.mean_head = nn.Linear(self.backbone.output_dim, flat_action_dim)
        self.log_std_head = nn.Linear(self.backbone.output_dim, flat_action_dim)
        nn.init.xavier_normal_(self.mean_head.weight)
        nn.init.zeros_(self.mean_head.bias)
        nn.init.xavier_normal_(self.log_std_head.weight)
        nn.init.zeros_(self.log_std_head.bias)
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)

    def _stats(self, state_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        hidden = self.backbone(state_features)
        mean = self.mean_head(hidden)
        log_std = self.log_std_head(hidden).clamp(min=self.log_std_min, max=self.log_std_max)
        return mean, log_std

    def sample_and_log_prob(
        self,
        state_features: torch.Tensor,
        *,
        flat_action_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = self._stats(state_features)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        pre_tanh = normal.rsample()
        action = torch.tanh(pre_tanh)
        log_prob_per_dim = normal.log_prob(pre_tanh) - torch.log1p(-action.pow(2) + 1e-6)
        if flat_action_mask is not None:
            log_prob = (log_prob_per_dim * flat_action_mask).sum(dim=-1)
        else:
            log_prob = log_prob_per_dim.sum(dim=-1)
        return action, log_prob

    def log_prob(
        self,
        state_features: torch.Tensor,
        flat_actions: torch.Tensor,
        *,
        flat_action_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        mean, log_std = self._stats(state_features)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        clipped_actions = flat_actions.clamp(min=-1.0 + 1e-6, max=1.0 - 1e-6)
        pre_tanh = torch.atanh(clipped_actions)
        log_prob_per_dim = normal.log_prob(pre_tanh) - torch.log1p(-clipped_actions.pow(2) + 1e-6)
        if flat_action_mask is not None:
            return (log_prob_per_dim * flat_action_mask).sum(dim=-1)
        return log_prob_per_dim.sum(dim=-1)

    def mode(self, state_features: torch.Tensor) -> torch.Tensor:
        mean, _ = self._stats(state_features)
        return torch.tanh(mean)


class HilSerlTrainer:
    def __init__(self, cfg: Any):
        self.raw_cfg = cfg
        self.cfg = HilSerlConfig.from_cfg(cfg)
        self.device = torch.device(self.cfg.device)
        self.use_amp = bool(self.cfg.use_amp and self.device.type == "cuda")
        self.backbone_dtype = torch.bfloat16 if bool(self.cfg.use_bf16) else torch.float32
        self.policy_type = resolve_openpi_policy_type(cfg)
        self.horizon_steps = int(sync_normal_policy_horizon(cfg))
        self.action_dim = int(_cfg_get(cfg, "action_dim", 7))
        self.flat_action_dim = int(self.horizon_steps * self.action_dim)
        state_hist_size = int(_cfg_get(self.raw_cfg.data.finetune, "state_hist_size", 1))  # type: ignore[attr-defined]

        if state_hist_size != 1:
            raise ValueError(
                "Official HIL-SERL reproduction path currently assumes state_hist_size=1 so that "
                "the frozen OpenPI backbone consumes the same single-step observation context used by the RL actor."
            )
        if self.cfg.train_vlm:
            raise ValueError(
                "Official HIL-SERL reproduction on original OpenPI uses OpenPI as a frozen representation "
                "backbone only; hil_serl.train_vlm must be false."
            )
        actor_bc_loss_weight = float(_cfg_get(_cfg_get(cfg, "hil_serl", {}), "actor_bc_loss_weight", 0.0))
        if abs(actor_bc_loss_weight) > 1e-12:
            raise ValueError(
                "Official HIL-SERL reproduction path does not support actor_bc_loss_weight. "
                "Use pure action-space actor-critic + demo replay."
            )

        self.base_dataset: Optional[FinetuneDataset] = None
        self.adapter: Any = None
        self.policy: Optional[nn.Module] = None
        self.state_dim: Optional[int] = None

        self.actor: Optional[GaussianChunkActor] = None
        self.critic: Optional[TwinCritic] = None
        self.target_critic: Optional[TwinCritic] = None

        self.actor_optimizer: Optional[torch.optim.Optimizer] = None
        self.critic_optimizer: Optional[torch.optim.Optimizer] = None
        self.alpha_optimizer: Optional[torch.optim.Optimizer] = None
        self.log_alpha = torch.tensor(
            np.log(max(self.cfg.init_temperature, 1e-6)),
            device=self.device,
            dtype=torch.float32,
            requires_grad=True,
        )

        self.update_step = 0
        self.gradient_step = 0
        self.last_train_metrics: Dict[str, float] = {}

        self._setup_openpi_backbone()
        self._infer_state_dim()
        self._build_rl_modules()
        self._build_optimizers()
        self._maybe_load_initial_checkpoint()
        self._maybe_compile_modules()

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    def _setup_openpi_backbone(self) -> None:
        finetune_cfg = self.raw_cfg.data.finetune  # type: ignore[attr-defined]
        self.base_dataset = FinetuneDataset(finetune_cfg, train=True)
        self.adapter = build_openpi_adapter(
            self.raw_cfg,
            dataset_statistics=self.base_dataset.dataset_statistics,
            device=str(self.device),
        )
        policy, _ = self.adapter.load_policy()
        policy.to(self.device)
        policy.eval()
        for param in policy.parameters():
            param.requires_grad_(False)
        self.policy = policy

    def _sample_dataset_observation(self) -> Dict[str, Any]:
        assert self.base_dataset is not None
        if not self.base_dataset.metadata:
            raise RuntimeError("FinetuneDataset is empty; cannot infer HIL-SERL state_dim")
        sample_meta = self.base_dataset.metadata[0]
        sample = self.base_dataset._get_data(sample_meta, 0)
        observation = {
            "image_primary": np.asarray(sample["image_primary"], dtype=np.uint8),
            "proprio": np.asarray(sample["proprio"], dtype=np.float32),
            "state_mask": np.asarray(sample["state_mask"], dtype=bool),
            "action_mask": np.asarray(sample["action_mask"], dtype=bool),
            "instruction": str(sample["instruction"]),
        }
        if "image_wrist" in sample and sample["image_wrist"] is not None:
            observation["image_wrist"] = np.asarray(sample["image_wrist"], dtype=np.uint8)
        return observation

    def _build_openpi_model_batch(self, observation_batch: Mapping[str, Any]) -> Dict[str, Any]:
        assert self.adapter is not None
        images = _to_tensor(observation_batch["image_primary"], dtype=torch.uint8)
        if images.ndim == 4:
            images = images.unsqueeze(0)
        elif images.ndim != 5:
            raise ValueError(f"image_primary batch must have shape [B, T, H, W, C], got {list(images.shape)}")
        primary = images[:, 0].permute(0, 3, 1, 2).contiguous()

        image_wrist = None
        if "image_wrist" in observation_batch and observation_batch["image_wrist"] is not None:
            wrist = _to_tensor(observation_batch["image_wrist"], dtype=torch.uint8)
            if wrist.ndim == 4:
                wrist = wrist.unsqueeze(0)
            elif wrist.ndim != 5:
                raise ValueError(f"image_wrist batch must have shape [B, T, H, W, C], got {list(wrist.shape)}")
            image_wrist = wrist[:, 0].permute(0, 3, 1, 2).contiguous()

        proprio = _to_tensor(observation_batch["proprio"], dtype=torch.float32)
        if proprio.ndim == 2:
            proprio = proprio.unsqueeze(0)
        elif proprio.ndim != 3:
            raise ValueError(f"proprio batch must have shape [B, T, D], got {list(proprio.shape)}")

        task_description = [str(item) for item in observation_batch["instruction"]]
        return self.adapter.observation_to_model_batch(
            image=primary,
            image_wrist=image_wrist,
            proprio=proprio,
            task_description=task_description,
        )

    def _encode_observations(self, observation_batch: Mapping[str, Any]) -> torch.Tensor:
        assert self.policy is not None
        model_batch = self._build_openpi_model_batch(observation_batch)
        raw_proprio = _to_tensor(observation_batch["proprio"], dtype=torch.float32)
        if raw_proprio.ndim == 2:
            raw_proprio = raw_proprio.unsqueeze(0)
        # The OpenPI backbone is frozen, but the resulting state features feed
        # the trainable HIL-SERL actor/critic. Use no_grad() instead of
        # inference_mode() so the returned tensor can safely participate in
        # later autograd-tracked computation.
        with torch.no_grad():
            with torch.autocast(
                device_type=self.device.type,
                dtype=self.backbone_dtype,
                enabled=self.use_amp,
            ):
                state_features = self.adapter.extract_dsrl_state(
                    self.policy,
                    model_batch=model_batch,
                    raw_proprio=raw_proprio.to(device=self.device, dtype=torch.float32),
                )
        return state_features.to(dtype=torch.float32).detach().clone()

    def _infer_state_dim(self) -> None:
        sample_observation = self._sample_dataset_observation()
        batch = {
            "image_primary": sample_observation["image_primary"][None, ...],
            "proprio": sample_observation["proprio"][None, ...],
            "state_mask": sample_observation["state_mask"][None, ...],
            "action_mask": sample_observation["action_mask"][None, ...],
            "instruction": [sample_observation["instruction"]],
        }
        if "image_wrist" in sample_observation:
            batch["image_wrist"] = sample_observation["image_wrist"][None, ...]
        state_features = self._encode_observations(batch)
        self.state_dim = int(state_features.shape[-1])

    def _build_rl_modules(self) -> None:
        assert self.state_dim is not None
        self.actor = GaussianChunkActor(
            state_dim=self.state_dim,
            flat_action_dim=self.flat_action_dim,
            hidden_dims=self.cfg.actor_hidden_dims,
        ).to(self.device)
        self.critic = TwinCritic(
            state_dim=self.state_dim,
            action_dim=self.flat_action_dim,
            hidden_dims=self.cfg.critic_hidden_dims,
        ).to(self.device)
        self.target_critic = TwinCritic(
            state_dim=self.state_dim,
            action_dim=self.flat_action_dim,
            hidden_dims=self.cfg.critic_hidden_dims,
        ).to(self.device)
        self.target_critic.load_state_dict(self.critic.state_dict())

    def _build_optimizers(self) -> None:
        assert self.actor is not None
        assert self.critic is not None
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.cfg.actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.cfg.critic_lr)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=self.cfg.alpha_lr)

    def _maybe_load_initial_checkpoint(self) -> None:
        resume_path = _cfg_get(_cfg_get(self.raw_cfg, "hil_serl", {}), "resume_checkpoint_path", None)
        if resume_path:
            self.load_checkpoint(resume_path, resume_optimizer=True)

    def _maybe_compile_modules(self) -> None:
        if not self.cfg.use_torch_compile:
            return
        assert self.actor is not None
        assert self.critic is not None
        assert self.target_critic is not None
        self.actor = torch.compile(self.actor, mode="default")
        self.critic = torch.compile(self.critic, mode="default")
        self.target_critic = torch.compile(self.target_critic, mode="default")

    def _flat_action_mask(self, action_mask: torch.Tensor) -> torch.Tensor:
        if action_mask.ndim != 2:
            raise ValueError(f"action_mask must have shape [B, H], got {list(action_mask.shape)}")
        return action_mask.to(device=self.device, dtype=torch.float32).repeat_interleave(self.action_dim, dim=-1)

    def _flatten_action(self, action_chunk: torch.Tensor, action_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if action_chunk.ndim != 3:
            raise ValueError(f"action_chunk must have shape [B, H, D], got {list(action_chunk.shape)}")
        if action_mask is not None:
            if action_mask.ndim != 2:
                raise ValueError(f"action_mask must have shape [B, H], got {list(action_mask.shape)}")
            action_chunk = action_chunk * action_mask.to(dtype=action_chunk.dtype, device=action_chunk.device).unsqueeze(-1)
        return action_chunk.reshape(action_chunk.shape[0], -1)

    def _unflatten_action(self, flat_actions: torch.Tensor) -> torch.Tensor:
        if flat_actions.ndim != 2:
            raise ValueError(f"flat_actions must have shape [B, H*D], got {list(flat_actions.shape)}")
        return flat_actions.view(flat_actions.shape[0], self.horizon_steps, self.action_dim)

    def sample_action_chunk(
        self,
        observation_batch: Mapping[str, Any],
        *,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        assert self.actor is not None
        state_features = self._encode_observations(observation_batch)
        action_mask = _to_tensor(observation_batch["action_mask"], dtype=torch.bool)
        if action_mask.ndim == 1:
            action_mask = action_mask.unsqueeze(0)
        flat_mask = self._flat_action_mask(action_mask)
        if deterministic:
            flat_actions = self.actor.mode(state_features)
            log_prob = torch.zeros((flat_actions.shape[0],), device=self.device, dtype=torch.float32)
        else:
            flat_actions, log_prob = self.actor.sample_and_log_prob(state_features, flat_action_mask=flat_mask)
        action_chunk = self._unflatten_action(flat_actions)
        action_chunk = action_chunk * action_mask.to(device=action_chunk.device, dtype=action_chunk.dtype).unsqueeze(-1)
        return action_chunk, log_prob.float()

    def add_transition(
        self,
        replay_buffer: ReplayBuffer,
        *,
        observation: Mapping[str, Any],
        next_observation: Mapping[str, Any],
        action: Any,
        reward: float,
        mask: float,
        done: float,
    ) -> None:
        replay_buffer.add(
            observation=observation,
            next_observation=next_observation,
            action=action,
            reward=reward,
            mask=mask,
            done=done,
        )

    def ready(self, replay_size: int, demo_size: int) -> bool:
        return int(replay_size) >= int(self.cfg.training_starts) and int(demo_size) > 0

    def bc_ready(self, demo_size: int) -> bool:
        return int(demo_size) > 0

    def _sample_buffer_batch(self, replay_buffer: ReplayBuffer, batch_size: int) -> Dict[str, Any]:
        batch_np = replay_buffer.sample(batch_size)
        return {
            "observations": batch_np["observations"],
            "next_observations": batch_np["next_observations"],
            "actions": torch.from_numpy(batch_np["actions"]).to(self.device, dtype=torch.float32),
            "rewards": torch.from_numpy(batch_np["rewards"]).to(self.device, dtype=torch.float32),
            "masks": torch.from_numpy(batch_np["masks"]).to(self.device, dtype=torch.float32),
            "dones": torch.from_numpy(batch_np["dones"]).to(self.device, dtype=torch.float32),
        }

    def _concat_batches(self, lhs: Any, rhs: Any) -> Any:
        if isinstance(lhs, Mapping):
            return {key: self._concat_batches(lhs[key], rhs[key]) for key in lhs.keys()}
        if isinstance(lhs, list):
            return list(lhs) + list(rhs)
        if isinstance(lhs, torch.Tensor):
            return torch.cat([lhs, rhs], dim=0)
        if isinstance(lhs, np.ndarray):
            return np.concatenate([lhs, rhs], axis=0)
        raise TypeError(f"Unsupported batch leaf type: {type(lhs).__name__}")

    def _mixed_batch(self, replay_buffer: ReplayBuffer, demo_buffer: ReplayBuffer) -> Dict[str, Any]:
        if int(self.cfg.batch_size) % 2 != 0:
            raise ValueError("hil_serl.batch_size must be even for 50/50 mixed sampling")
        half = int(self.cfg.batch_size) // 2
        replay_batch = self._sample_buffer_batch(replay_buffer, half)
        demo_batch = self._sample_buffer_batch(demo_buffer, half)
        return self._concat_batches(replay_batch, demo_batch)

    def _grad_norm(self, parameters: Sequence[nn.Parameter]) -> float:
        total_sq_norm = 0.0
        has_grad = False
        for param in parameters:
            if param.grad is None:
                continue
            has_grad = True
            grad_norm = param.grad.detach().norm(2)
            total_sq_norm += float(grad_norm.item() ** 2)
        if not has_grad:
            return 0.0
        return float(total_sq_norm ** 0.5)

    def _soft_update(self, source: nn.Module, target: nn.Module) -> None:
        with torch.no_grad():
            for target_param, param in zip(target.parameters(), source.parameters()):
                target_param.data.mul_(1.0 - self.cfg.tau).add_(param.data, alpha=self.cfg.tau)

    def _target_entropy(self, flat_action_mask: torch.Tensor) -> torch.Tensor:
        if self.cfg.target_entropy is not None:
            return torch.full(
                (flat_action_mask.shape[0],),
                float(self.cfg.target_entropy),
                device=self.device,
                dtype=torch.float32,
            )
        return -0.5 * flat_action_mask.sum(dim=-1)

    def _update_once(self, batch: Dict[str, Any], *, update_actor: bool, update_temperature: bool) -> Dict[str, float]:
        assert self.actor is not None
        assert self.critic is not None
        assert self.target_critic is not None
        assert self.actor_optimizer is not None
        assert self.critic_optimizer is not None
        assert self.alpha_optimizer is not None

        state_features = self._encode_observations(batch["observations"])
        next_state_features = self._encode_observations(batch["next_observations"])

        action_mask = _to_tensor(batch["observations"]["action_mask"], dtype=torch.bool)
        if action_mask.ndim == 1:
            action_mask = action_mask.unsqueeze(0)
        next_action_mask = _to_tensor(batch["next_observations"]["action_mask"], dtype=torch.bool)
        if next_action_mask.ndim == 1:
            next_action_mask = next_action_mask.unsqueeze(0)

        replay_actions = self._flatten_action(batch["actions"], action_mask)
        flat_action_mask = self._flat_action_mask(action_mask)
        next_flat_action_mask = self._flat_action_mask(next_action_mask)
        rewards = batch["rewards"].squeeze(-1) + float(self.cfg.reward_bias)
        masks = batch["masks"].squeeze(-1)

        with torch.no_grad():
            next_actions_flat, _ = self.actor.sample_and_log_prob(
                next_state_features,
                flat_action_mask=next_flat_action_mask,
            )
            target_q1, target_q2 = self.target_critic(next_state_features, next_actions_flat)
            target_min_q = torch.min(target_q1, target_q2)
            target_q = rewards + float(self.cfg.discount) * masks * target_min_q

        current_q1, current_q2 = self.critic(state_features, replay_actions)
        critic_loss = 0.5 * (
            (current_q1 - target_q).pow(2).mean()
            + (current_q2 - target_q).pow(2).mean()
        )

        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        critic_grad_norm = self._grad_norm(list(self.critic.parameters()))
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.cfg.max_grad_norm)
        self.critic_optimizer.step()

        actor_loss_value = torch.tensor(0.0, device=self.device)
        actor_grad_norm = 0.0
        entropy_value = 0.0
        actor_q_mean = 0.0

        if update_actor:
            sampled_actions_flat, log_prob = self.actor.sample_and_log_prob(
                state_features,
                flat_action_mask=flat_action_mask,
            )
            q1_pi, q2_pi = self.critic(state_features, sampled_actions_flat)
            predicted_q = torch.min(q1_pi, q2_pi)
            actor_loss = (self.alpha.detach() * log_prob - predicted_q).mean()

            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            actor_grad_norm = self._grad_norm(list(self.actor.parameters()))
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.max_grad_norm)
            self.actor_optimizer.step()

            actor_loss_value = actor_loss.detach()
            entropy_value = float((-log_prob.mean()).item())
            actor_q_mean = float(predicted_q.mean().item())

        alpha_loss_value = torch.tensor(0.0, device=self.device)
        if update_temperature:
            _, next_log_prob_for_alpha = self.actor.sample_and_log_prob(
                next_state_features,
                flat_action_mask=next_flat_action_mask,
            )
            target_entropy = self._target_entropy(next_flat_action_mask)
            alpha_loss = (self.alpha * (-next_log_prob_for_alpha.detach() - target_entropy)).mean()
            self.alpha_optimizer.zero_grad(set_to_none=True)
            alpha_loss.backward()
            self.alpha_optimizer.step()
            alpha_loss_value = alpha_loss.detach()

        self._soft_update(self.critic, self.target_critic)
        self.gradient_step += 1

        return {
            "gradient_step": float(self.gradient_step),
            "critic_loss": float(critic_loss.item()),
            "actor_loss": float(actor_loss_value.item()),
            "temperature_loss": float(alpha_loss_value.item()),
            "temperature": float(self.alpha.detach().item()),
            "entropy": float(entropy_value),
            "predicted_qs": float(0.5 * (current_q1.mean().item() + current_q2.mean().item())),
            "target_qs": float(target_q.mean().item()),
            "actor_q_mean": float(actor_q_mean),
            "rewards": float(rewards.mean().item()),
            "critic_grad_norm": float(critic_grad_norm),
            "actor_grad_norm": float(actor_grad_norm),
        }

    def _update_bc_once(self, batch: Dict[str, Any]) -> Dict[str, float]:
        assert self.actor is not None
        assert self.actor_optimizer is not None

        state_features = self._encode_observations(batch["observations"])
        action_mask = _to_tensor(batch["observations"]["action_mask"], dtype=torch.bool)
        if action_mask.ndim == 1:
            action_mask = action_mask.unsqueeze(0)
        flat_action_mask = self._flat_action_mask(action_mask)
        target_actions = self._flatten_action(batch["actions"], action_mask)

        log_prob = self.actor.log_prob(
            state_features,
            target_actions,
            flat_action_mask=flat_action_mask,
        )
        mode_actions = self.actor.mode(state_features)
        masked_sq_error = (mode_actions - target_actions).pow(2) * flat_action_mask
        mse = masked_sq_error.sum(dim=-1).mean()
        actor_loss = -log_prob.mean()

        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        actor_grad_norm = self._grad_norm(list(self.actor.parameters()))
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.max_grad_norm)
        self.actor_optimizer.step()

        self.gradient_step += 1
        return {
            "gradient_step": float(self.gradient_step),
            "update_step": float(self.update_step),
            "actor_bc_loss": float(actor_loss.item()),
            "bc_log_prob": float(log_prob.mean().item()),
            "bc_mse": float(mse.item()),
            "actor_grad_norm": float(actor_grad_norm),
        }

    def update_behavior_cloning(self, demo_buffer: ReplayBuffer, *, num_steps: Optional[int] = None) -> Dict[str, float]:
        if num_steps is None:
            num_steps = 1
        if not self.bc_ready(demo_buffer.size):
            raise RuntimeError(f"HIL-SERL BC trainer not ready: demo_size={demo_buffer.size}")

        total_steps = int(num_steps)
        log_interval = max(1, min(10, total_steps // 10 if total_steps > 10 else 1))
        start_time = time.time()
        logger.info(
            "[hil_serl_bc] start updates: "
            f"num_steps={total_steps} batch_size={int(self.cfg.batch_size)} "
            f"demo_size={int(demo_buffer.size)}"
        )

        metrics: Dict[str, float] = {}
        for step_idx in range(total_steps):
            batch = self._sample_buffer_batch(demo_buffer, int(self.cfg.batch_size))
            metrics = self._update_bc_once(batch)
            self.update_step += 1
            metrics["update_step"] = float(self.update_step)
            metrics["demo_size"] = float(demo_buffer.size)
            if (
                (step_idx + 1) == total_steps
                or (step_idx + 1) == 1
                or ((step_idx + 1) % log_interval == 0)
            ):
                elapsed = time.time() - start_time
                logger.info(
                    "[hil_serl_bc] progress "
                    f"{step_idx + 1}/{total_steps} "
                    f"actor_bc_loss={metrics.get('actor_bc_loss', 0.0):.6f} "
                    f"bc_log_prob={metrics.get('bc_log_prob', 0.0):.6f} "
                    f"bc_mse={metrics.get('bc_mse', 0.0):.6f} "
                    f"elapsed={elapsed:.1f}s"
                )
        self.last_train_metrics = dict(metrics)
        return metrics

    def update_mixed(self, replay_buffer: ReplayBuffer, demo_buffer: ReplayBuffer, *, num_steps: Optional[int] = None) -> Dict[str, float]:
        if num_steps is None:
            num_steps = 1
        if not self.ready(replay_buffer.size, demo_buffer.size):
            raise RuntimeError(
                f"HIL-SERL trainer not ready: replay_size={replay_buffer.size} "
                f"demo_size={demo_buffer.size} training_starts={self.cfg.training_starts}"
            )

        total_steps = int(num_steps)
        log_interval = max(1, min(10, total_steps // 10 if total_steps > 10 else 1))
        start_time = time.time()
        logger.info(
            "[hil_serl] start updates: "
            f"num_steps={total_steps} batch_size={int(self.cfg.batch_size)} "
            f"cta_ratio={int(self.cfg.cta_ratio)} replay_size={int(replay_buffer.size)} "
            f"demo_size={int(demo_buffer.size)}"
        )

        metrics: Dict[str, float] = {}
        for step_idx in range(total_steps):
            for _ in range(max(0, int(self.cfg.cta_ratio) - 1)):
                critic_batch = self._mixed_batch(replay_buffer, demo_buffer)
                metrics = self._update_once(critic_batch, update_actor=False, update_temperature=False)
            full_batch = self._mixed_batch(replay_buffer, demo_buffer)
            metrics = self._update_once(full_batch, update_actor=True, update_temperature=True)
            self.update_step += 1
            metrics["update_step"] = float(self.update_step)
            metrics["replay_size"] = float(replay_buffer.size)
            metrics["demo_size"] = float(demo_buffer.size)
            if (
                (step_idx + 1) == total_steps
                or (step_idx + 1) == 1
                or ((step_idx + 1) % log_interval == 0)
            ):
                elapsed = time.time() - start_time
                logger.info(
                    "[hil_serl] progress "
                    f"{step_idx + 1}/{total_steps} "
                    f"critic_loss={metrics.get('critic_loss', 0.0):.6f} "
                    f"actor_loss={metrics.get('actor_loss', 0.0):.6f} "
                    f"actor_q_mean={metrics.get('actor_q_mean', 0.0):.6f} "
                    f"predicted_qs={metrics.get('predicted_qs', 0.0):.6f} "
                    f"target_qs={metrics.get('target_qs', 0.0):.6f} "
                    f"rewards={metrics.get('rewards', 0.0):.6f} "
                    f"entropy={metrics.get('entropy', 0.0):.6f} "
                    f"temperature={metrics.get('temperature', 0.0):.6f} "
                    f"elapsed={elapsed:.1f}s"
                )
        self.last_train_metrics = dict(metrics)
        return metrics

    def state_dict(self) -> Dict[str, Any]:
        if self.actor is None or self.critic is None or self.target_critic is None or self.policy is None:
            raise RuntimeError("HilSerlTrainer is not initialized yet")
        return {
            "cfg": asdict(self.cfg),
            "policy_type": self.policy_type,
            "horizon_steps": int(self.horizon_steps),
            "action_dim": int(self.action_dim),
            "cnt_update": int(self.update_step),
            "gradient_step": int(self.gradient_step),
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "target_critic": self.target_critic.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict() if self.actor_optimizer is not None else None,
            "critic_optimizer": self.critic_optimizer.state_dict() if self.critic_optimizer is not None else None,
            "alpha_optimizer": self.alpha_optimizer.state_dict() if self.alpha_optimizer is not None else None,
            "log_alpha": self.log_alpha.detach().cpu(),
            "last_train_metrics": dict(self.last_train_metrics),
        }

    def load_state_dict(self, state: Mapping[str, Any], *, resume_optimizer: bool) -> None:
        assert self.actor is not None
        assert self.critic is not None
        assert self.target_critic is not None

        self.actor.load_state_dict(state["actor"], strict=True)
        self.critic.load_state_dict(state["critic"], strict=True)
        self.target_critic.load_state_dict(state["target_critic"], strict=True)
        self.update_step = int(state.get("cnt_update", state.get("update_step", 0)))
        self.gradient_step = int(state.get("gradient_step", 0))
        self.last_train_metrics = dict(state.get("last_train_metrics", {}))

        log_alpha = state.get("log_alpha")
        if log_alpha is not None:
            self.log_alpha = torch.as_tensor(log_alpha, device=self.device, dtype=torch.float32).requires_grad_(True)
            self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=self.cfg.alpha_lr)

        if resume_optimizer:
            if self.actor_optimizer is not None and state.get("actor_optimizer") is not None:
                self.actor_optimizer.load_state_dict(state["actor_optimizer"])
                optimizer_to(self.actor_optimizer, self.device)
            if self.critic_optimizer is not None and state.get("critic_optimizer") is not None:
                self.critic_optimizer.load_state_dict(state["critic_optimizer"])
                optimizer_to(self.critic_optimizer, self.device)
            if self.alpha_optimizer is not None and state.get("alpha_optimizer") is not None:
                self.alpha_optimizer.load_state_dict(state["alpha_optimizer"])
                optimizer_to(self.alpha_optimizer, self.device)

    def save_checkpoint(self, path: str | Path) -> str:
        ckpt_path = str(Path(path).expanduser().resolve())
        Path(ckpt_path).parent.mkdir(parents=True, exist_ok=True)
        save_checkpoint_state(self.state_dict(), ckpt_path)
        logger.info(f"Saved HIL-SERL checkpoint to {ckpt_path}")
        return ckpt_path

    def load_checkpoint(self, path: str | Path, *, resume_optimizer: bool = False) -> None:
        ckpt_path = str(Path(path).expanduser().resolve())
        payload = load_checkpoint_state(ckpt_path)
        if not isinstance(payload, Mapping):
            raise TypeError(f"Invalid HIL-SERL checkpoint payload in {ckpt_path}")
        self.load_state_dict(payload, resume_optimizer=resume_optimizer)
        logger.info(
            f"Loaded HIL-SERL checkpoint from {ckpt_path} "
            f"(cnt_update={self.update_step}, gradient_step={self.gradient_step})"
        )
