"""Validate observation shapes, units and episode boundaries before replay."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, NotRequired, Optional, TypedDict

import numpy as np
import torch

from nsl_robot.config import require_finite


class NoiseObservation(TypedDict):
    pixels: np.ndarray  # uint8 [height, width, 3 * cameras, 1]
    state: np.ndarray  # float32 [state_dim, 1], proprio + frozen features


class NoiseTransition(TypedDict):
    observation: NoiseObservation
    noise_action: np.ndarray  # float32 [actor_noise_dim], dimensionless
    reward: float
    mask: float  # bootstrap multiplier, not a padding mask
    discount: float  # per decision, not per control frame
    next_observation: NotRequired[NoiseObservation]
    ppo: NotRequired[dict]


class NoiseEpisode(TypedDict):
    episode_id: str
    trajectory_success: bool
    transitions: list[NoiseTransition]


def to_numpy(value: Any, *, dtype: Optional[np.dtype] = None) -> np.ndarray:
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


def _normalize_state_array(state: Any) -> np.ndarray:
    arr = to_numpy(state, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, None]
    elif arr.ndim == 2 and arr.shape[-1] == 1:
        pass
    else:
        raise ValueError(f"DSRL state must have shape [D] or [D, 1], got {list(arr.shape)}")
    if arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError("DSRL state must be nonempty and finite")
    return np.ascontiguousarray(arr, dtype=np.float32)


def _normalize_pixels_array(pixels: Any) -> np.ndarray:
    arr = to_numpy(pixels)
    if arr.ndim == 3:
        arr = arr[..., None]
    elif arr.ndim == 4 and arr.shape[-1] == 1:
        pass
    else:
        raise ValueError(
            f"DSRL pixels must have shape [H, W, C] or [H, W, C, 1], got {list(arr.shape)}"
        )
    if arr.size == 0 or arr.shape[2] % 3:
        raise ValueError("DSRL pixels require nonempty RGB camera channels")
    return _pixel_values_to_uint8(arr)


def _pixel_values_to_uint8(arr: np.ndarray) -> np.ndarray:
    """Check intensity units before conversion; never wrap overflow into uint8."""
    if arr.dtype != np.uint8 and (not np.isfinite(arr).all() or arr.min() < 0 or arr.max() > 255):
        raise ValueError("DSRL pixels must be finite intensities in [0, 255]")
    return np.ascontiguousarray(arr.astype(np.uint8, copy=False))


def normalize_dsrl_observation(observation: Mapping[str, Any]) -> NoiseObservation:
    if not isinstance(observation, Mapping):
        raise TypeError(f"DSRL observation must be a mapping, got {type(observation).__name__}")
    if "pixels" not in observation or "state" not in observation:
        raise KeyError("DSRL observation must contain 'pixels' and 'state'")
    return {
        "pixels": _normalize_pixels_array(observation["pixels"]),
        "state": _normalize_state_array(observation["state"]),
    }


@dataclass(frozen=True)
class NoiseDataSpec:
    """Resolved actor dimensions; None permits DSRL's first-sample initialization."""

    state_dim: int | None = None
    noise_dim: int | None = None
    pixel_shape: tuple[int, int, int, int] | None = None

    def observation(self, raw: Mapping[str, Any]) -> NoiseObservation:
        obs = normalize_dsrl_observation(raw)
        if self.state_dim is not None and obs["state"].shape != (self.state_dim, 1):
            raise ValueError(
                f"state shape mismatch: expected {(self.state_dim, 1)}, got {obs['state'].shape}"
            )
        if self.pixel_shape is not None and obs["pixels"].shape != self.pixel_shape:
            raise ValueError(
                f"pixels shape mismatch: expected {self.pixel_shape}, got {obs['pixels'].shape}"
            )
        return obs

    def noise(self, raw: Any) -> np.ndarray:
        noise = to_numpy(raw, dtype=np.float32).reshape(-1)
        if self.noise_dim is not None and noise.shape != (self.noise_dim,):
            raise ValueError(
                f"noise shape mismatch: expected {(self.noise_dim,)}, got {noise.shape}"
            )
        if noise.size == 0 or not np.isfinite(noise).all():
            raise ValueError("noise must be nonempty and finite")
        return np.ascontiguousarray(noise)


def parse_noise_transition(
    raw: Mapping[str, Any], spec: NoiseDataSpec, *, require_next: bool
) -> NoiseTransition:
    """Validate a complete transition before mutating trainer or replay state."""
    result: NoiseTransition = dict(
        observation=spec.observation(raw["observation"]),
        noise_action=spec.noise(raw["noise_action"]),
        reward=float(raw["reward"]),
        mask=float(raw["mask"]),
        discount=float(raw["discount"]),
    )
    require_finite("reward", result["reward"])
    for name in ("mask", "discount"):
        require_finite(name, result[name], minimum=0, maximum=1)
    if require_next:
        nxt = spec.observation(raw["next_observation"])
        if any(nxt[key].shape != result["observation"][key].shape for key in ("pixels", "state")):
            raise ValueError("observation and next_observation shapes must match")
        result["next_observation"] = nxt
    if "ppo" in raw:
        result["ppo"] = raw["ppo"]
    return result


def parse_binary_episode(
    transitions, *, spec: NoiseDataSpec, success: bool, discount: float, require_next: bool
) -> list[NoiseTransition]:
    """NSL PPO/SAC: one terminal chunk, binary terminal reward, fixed chunk discount."""
    if not transitions:
        raise ValueError("NSL requires nonempty completed episodes")
    episode = []
    for index, raw in enumerate(transitions):
        step = parse_noise_transition(raw, spec, require_next=require_next)
        last = index == len(transitions) - 1
        if step["mask"] != float(not last) or step["reward"] != float(success and last):
            raise ValueError("NSL requires terminal binary-success episodes")
        if not math.isclose(step["discount"], discount, abs_tol=1e-12):
            raise ValueError("NSL discount must be per chunk")
        episode.append(step)
    return episode
