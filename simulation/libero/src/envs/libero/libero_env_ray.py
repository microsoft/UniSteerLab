from __future__ import annotations

import math
import os
import time
from typing import Any

import numpy as np
import torch
from omegaconf import OmegaConf

from src.envs.libero.libero_env_lerobot_adapter import (
    LiberoEnvLerobotSyncParallel,
)

try:
    import ray
except Exception:  # pragma: no cover - handled at runtime
    ray = None


def _sanitize_empty_cuda_visible_devices() -> None:
    cuda_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cuda_visible_devices == "":
        del os.environ["CUDA_VISIBLE_DEVICES"]


def _build_ray_env_vars() -> dict[str, str]:
    ray_env_vars = {
        "MUJOCO_GL": os.environ.get("MUJOCO_GL", "egl"),
        "PYOPENGL_PLATFORM": os.environ.get("PYOPENGL_PLATFORM", "egl"),
        "ROBOT_PLATFORM": os.environ.get("ROBOT_PLATFORM", "LIBERO"),
    }
    cuda_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cuda_visible_devices:
        ray_env_vars["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
    if "LIBERO_CONFIG_PATH" in os.environ:
        ray_env_vars["LIBERO_CONFIG_PATH"] = os.environ["LIBERO_CONFIG_PATH"]
    return ray_env_vars


def _global_env_instance_index(worker_rank: int, local_num_envs: int, local_env_index: int) -> int:
    if worker_rank < 0:
        raise ValueError(f"worker_rank must be >= 0, got {worker_rank}")
    if local_num_envs <= 0:
        raise ValueError(f"local_num_envs must be > 0, got {local_num_envs}")
    if local_env_index < 0 or local_env_index >= local_num_envs:
        raise ValueError(
            f"local_env_index={local_env_index} is out of range for local_num_envs={local_num_envs}"
        )
    return worker_rank * local_num_envs + local_env_index


def _merge_values(values: list[Any]) -> Any:
    first = values[0]
    if first is None:
        return None
    if torch.is_tensor(first):
        return torch.cat(values, dim=0)
    if isinstance(first, np.ndarray):
        return np.concatenate(values, axis=0)
    if isinstance(first, dict):
        return {key: _merge_values([value[key] for value in values]) for key in first.keys()}
    return values


def _merge_obs_batch(obs_list: list[dict[str, Any]]) -> dict[str, Any]:
    keys = obs_list[0].keys()
    merged: dict[str, Any] = {}
    for key in keys:
        values = [obs[key] for obs in obs_list]
        if key == "task_descriptions":
            merged[key] = [item for sublist in values for item in sublist]
        else:
            merged[key] = _merge_values(values)
    return merged


def _merge_reset_events(actor_infos: list[dict[str, Any]]) -> list[dict[str, int | str]]:
    merged_events: list[dict[str, int | str]] = []
    for actor_env_idx, actor_info in enumerate(actor_infos):
        reset_events = actor_info.get("reset_events", []) if isinstance(actor_info, dict) else []
        for event in reset_events:
            merged_events.append(
                {
                    "env_idx": int(actor_env_idx),
                    "reset_id": int(event["reset_id"]),
                    "source": str(event.get("source", "unknown")),
                }
            )
    return merged_events


if ray is not None:

    @ray.remote(num_cpus=1)
    class _LiberoEnvRayActorParallel:
        def __init__(
            self,
            env_cfg_container: dict[str, Any],
            seed_offset: int,
            total_num_processes: int,
            episode_index_base: int,
            episode_index_stride: int,
            worker_rank: int,
            local_env_index: int,
            visible_gpu_ids: list[int],
        ):
            _sanitize_empty_cuda_visible_devices()
            if visible_gpu_ids:
                # Spread EGL rendering load across visible GPUs instead of defaulting to GPU0.
                assigned_gpu_id = visible_gpu_ids[(worker_rank + local_env_index) % len(visible_gpu_ids)]
                os.environ["MUJOCO_EGL_DEVICE_ID"] = str(int(assigned_gpu_id))
            env_cfg = OmegaConf.create(env_cfg_container)
            self.env = LiberoEnvLerobotSyncParallel(
                cfg=env_cfg,
                num_envs=1,
                seed_offset=seed_offset,
                total_num_processes=total_num_processes,
                worker_info=None,
                episode_index_base=episode_index_base,
                episode_index_stride=episode_index_stride,
            )

        def reset(self, reset_state_id: int | None = None):
            reset_state_ids = None if reset_state_id is None else [int(reset_state_id)]
            obs, info = self.env.reset(reset_state_ids=reset_state_ids)
            return obs, info

        def reset_scheduler_state_dict(self):
            return self.env.reset_scheduler_state_dict()

        def load_reset_scheduler_state_dict(self, state):
            self.env.load_reset_scheduler_state_dict(state)
            return True

        def chunk_step(
            self,
            chunk_actions: np.ndarray,
            is_skip: bool = False,
            return_full_observations: bool = True,
            observation_indices: tuple[int, ...] | None = None,
        ):
            if chunk_actions.ndim != 2:
                raise ValueError(
                    f"Expected chunk_actions shape [chunk, action_dim], got {chunk_actions.shape}"
                )
            chunk_actions_tensor = torch.from_numpy(chunk_actions).float().unsqueeze(0)
            return self.env.chunk_step(
                chunk_actions_tensor,
                is_skip=torch.tensor([bool(is_skip)], dtype=torch.bool),
                return_full_observations=bool(return_full_observations),
                observation_indices=observation_indices,
            )

        def close(self):
            self.env.close()
            return True

else:
    _LiberoEnvRayActorParallel = None


class LiberoEnvRayParallel:
    def __init__(self, cfg, num_envs, seed_offset, total_num_processes, worker_info):
        del worker_info
        if ray is None:
            raise RuntimeError("ray is not available in current environment")
        self.cfg = cfg
        self.num_envs = int(num_envs)
        self.seed_offset = int(seed_offset)
        self.total_num_processes = int(total_num_processes)

        if not ray.is_initialized():
            os.environ.setdefault("RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO", "0")
            object_store_memory_gb = float(
                os.environ.get("RLINF_RAY_OBJECT_STORE_MEMORY_GB", "16")
            )
            if not math.isfinite(object_store_memory_gb) or object_store_memory_gb <= 0:
                raise ValueError(
                    "RLINF_RAY_OBJECT_STORE_MEMORY_GB must be finite and > 0, got "
                    f"{object_store_memory_gb}"
                )
            object_store_memory = int(object_store_memory_gb * 1024**3)
            ray.init(
                ignore_reinit_error=True,
                include_dashboard=False,
                log_to_driver=False,
                object_store_memory=object_store_memory,
                runtime_env={"env_vars": _build_ray_env_vars()},
            )
            print(
                "[ray][libero] initialized local object store "
                f"capacity_gib={object_store_memory / 1024**3:.3f}",
                flush=True,
            )

        visible_gpu_ids = self._parse_visible_gpu_ids()
        env_cfg_container = OmegaConf.to_container(cfg, resolve=True)
        self.actors = [
            _LiberoEnvRayActorParallel.remote(
                env_cfg_container=env_cfg_container,
                seed_offset=self.seed_offset + env_idx,
                total_num_processes=self.total_num_processes,
                episode_index_base=_global_env_instance_index(
                    self.seed_offset, self.num_envs, env_idx
                ),
                episode_index_stride=self.num_envs,
                worker_rank=self.seed_offset,
                local_env_index=env_idx,
                visible_gpu_ids=visible_gpu_ids,
            )
            for env_idx in range(self.num_envs)
        ]

    @staticmethod
    def _parse_visible_gpu_ids() -> list[int]:
        raw_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if not raw_visible:
            return []
        gpu_ids = []
        for token in raw_visible.split(","):
            token = token.strip()
            if token == "":
                continue
            gpu_ids.append(int(token))
        return gpu_ids

    @property
    def elapsed_steps(self):
        return np.zeros(self.num_envs, dtype=np.int32)

    @property
    def info_logging_keys(self):
        return []

    @staticmethod
    def _env_seconds(name: str, default: str = "0") -> float:
        raw_value = os.environ.get(name, default)
        try:
            interval = float(raw_value)
        except ValueError as exc:
            raise ValueError(
                f"{name} must be a float >= 0, got {raw_value!r}"
            ) from exc
        if interval < 0.0:
            raise ValueError(
                f"{name} must be >= 0, got {interval}"
            )
        return interval

    @classmethod
    def _wait_debug_interval_seconds(cls) -> float:
        return cls._env_seconds("RLINF_RAY_RESET_WAIT_LOG_SEC")

    @classmethod
    def _chunk_step_wait_debug_interval_seconds(cls) -> float:
        return cls._env_seconds("RLINF_RAY_CHUNK_STEP_WAIT_LOG_SEC")

    @classmethod
    def _chunk_step_timeout_seconds(cls) -> float:
        return cls._env_seconds("RLINF_RAY_CHUNK_STEP_TIMEOUT_SEC")

    def reset(self, env_idx=None, reset_state_ids=None):
        if env_idx is not None:
            raise NotImplementedError("partial Ray LIBERO reset is not supported")
        if reset_state_ids is None:
            requested_reset_ids = [None] * self.num_envs
        else:
            requested_reset_ids = np.asarray(reset_state_ids, dtype=np.int64).reshape(-1).tolist()
            if len(requested_reset_ids) != self.num_envs:
                raise ValueError(
                    "reset_state_ids must contain exactly one ID per Ray actor, "
                    f"got {len(requested_reset_ids)}, expected {self.num_envs}"
                )
        reset_futures = [
            actor.reset.remote(requested_reset_ids[env_index])
            for env_index, actor in enumerate(self.actors)
        ]
        wait_debug_interval = self._wait_debug_interval_seconds()
        if wait_debug_interval <= 0.0:
            reset_results = ray.get(reset_futures)
        else:
            start_time = time.monotonic()
            future_to_env_idx = {
                future: env_idx for env_idx, future in enumerate(reset_futures)
            }
            pending = list(reset_futures)
            completed: dict[int, tuple[dict[str, Any], dict[str, Any]]] = {}
            while pending:
                ready, pending = ray.wait(
                    pending,
                    num_returns=1,
                    timeout=wait_debug_interval,
                )
                if not ready:
                    pending_envs = sorted(future_to_env_idx[future] for future in pending)
                    elapsed_sec = time.monotonic() - start_time
                    print(
                        "[ray][libero_env][reset-wait] "
                        f"pending={len(pending)} envs={pending_envs} elapsed_sec={elapsed_sec:.1f}",
                        flush=True,
                    )
                    continue
                for future in ready:
                    completed[future_to_env_idx[future]] = ray.get(future)
            reset_results = [completed[env_idx] for env_idx in range(self.num_envs)]
        obs_per_env = [result[0] for result in reset_results]
        info_per_env = [result[1] for result in reset_results]
        return _merge_obs_batch(obs_per_env), {
            "ray_actor_info": info_per_env,
            "reset_events": _merge_reset_events(info_per_env),
        }

    def reset_scheduler_state_dict(self) -> dict[str, Any]:
        return {
            "num_envs": int(self.num_envs),
            "actor_states": ray.get(
                [actor.reset_scheduler_state_dict.remote() for actor in self.actors]
            ),
        }

    def load_reset_scheduler_state_dict(self, state: Any) -> None:
        if not isinstance(state, dict):
            raise TypeError("Ray reset-scheduler state must be a mapping")
        if int(state.get("num_envs", -1)) != self.num_envs:
            raise ValueError("Ray reset-scheduler num_envs mismatch")
        actor_states = state.get("actor_states")
        if not isinstance(actor_states, list) or len(actor_states) != self.num_envs:
            raise ValueError("Ray reset-scheduler actor-state count mismatch")
        ray.get(
            [
                actor.load_reset_scheduler_state_dict.remote(actor_state)
                for actor, actor_state in zip(self.actors, actor_states, strict=True)
            ]
        )

    def chunk_step(
        self,
        chunk_actions,
        is_skip=None,
        *,
        return_full_observations: bool = True,
        observation_indices: tuple[int, ...] | None = None,
    ):
        if isinstance(chunk_actions, torch.Tensor):
            chunk_actions_np = chunk_actions.detach().float().cpu().numpy()
        else:
            chunk_actions_np = np.asarray(chunk_actions)

        if chunk_actions_np.shape[0] != self.num_envs:
            raise ValueError(
                f"Expected first dim == num_envs ({self.num_envs}), got {chunk_actions_np.shape}"
            )

        if is_skip is None:
            skip_by_env = np.zeros((self.num_envs,), dtype=bool)
        else:
            skip_by_env = np.asarray(is_skip, dtype=bool).reshape(-1)
            if skip_by_env.shape != (self.num_envs,):
                raise ValueError(
                    f"is_skip must have shape ({self.num_envs},), got {skip_by_env.shape}"
                )

        futures = [
            actor.chunk_step.remote(
                chunk_actions_np[env_idx],
                bool(skip_by_env[env_idx]),
                bool(return_full_observations),
                observation_indices,
            )
            for env_idx, actor in enumerate(self.actors)
        ]
        wait_debug_interval = self._chunk_step_wait_debug_interval_seconds()
        timeout_seconds = self._chunk_step_timeout_seconds()
        if wait_debug_interval <= 0.0 and timeout_seconds <= 0.0:
            results = ray.get(futures)
        else:
            start_time = time.monotonic()
            future_to_env_idx = {future: env_idx for env_idx, future in enumerate(futures)}
            pending = list(futures)
            completed: dict[int, Any] = {}
            wait_interval = wait_debug_interval if wait_debug_interval > 0.0 else min(timeout_seconds, 30.0)
            while pending:
                ready, pending = ray.wait(
                    pending,
                    num_returns=1,
                    timeout=wait_interval,
                )
                elapsed_sec = time.monotonic() - start_time
                if not ready:
                    pending_envs = sorted(future_to_env_idx[future] for future in pending)
                    print(
                        "[ray][libero_env][chunk-step-wait] "
                        f"pending={len(pending)} envs={pending_envs} elapsed_sec={elapsed_sec:.1f} "
                        f"timeout_sec={timeout_seconds:.1f}",
                        flush=True,
                    )
                    if timeout_seconds > 0.0 and elapsed_sec >= timeout_seconds:
                        for future in pending:
                            ray.cancel(future, force=True)
                        raise TimeoutError(
                            "Timed out waiting for Ray LIBERO chunk_step actors: "
                            f"pending_envs={pending_envs}, elapsed_sec={elapsed_sec:.1f}, "
                            f"timeout_sec={timeout_seconds:.1f}"
                        )
                    continue
                for future in ready:
                    completed[future_to_env_idx[future]] = ray.get(future)
            results = [completed[env_idx] for env_idx in range(self.num_envs)]

        chunk_size = int(chunk_actions_np.shape[1])
        observation_step_count = (
            len(observation_indices) if observation_indices is not None
            else chunk_size if return_full_observations else 1
        )
        obs_list = []
        infos_list = []
        for step_idx in range(observation_step_count):
            obs_per_env = [result[0][step_idx] for result in results]
            obs_list.append(_merge_obs_batch(obs_per_env))

        for step_idx in range(chunk_size):
            infos_per_env = [result[4][step_idx] for result in results]
            infos_list.append(
                {
                    "ray_actor_info": infos_per_env,
                    "reset_events": _merge_reset_events(infos_per_env),
                }
            )

        chunk_rewards = torch.cat([result[1] for result in results], dim=0)
        chunk_terminations = torch.cat([result[2] for result in results], dim=0)
        chunk_truncations = torch.cat([result[3] for result in results], dim=0)

        return obs_list, chunk_rewards, chunk_terminations, chunk_truncations, infos_list

    def close(self):
        actors = list(self.actors)
        if not actors:
            return
        ray.get([actor.close.remote() for actor in actors])
        for actor in actors:
            ray.kill(actor)
        self.actors = []
