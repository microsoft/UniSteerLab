from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Optional, Union

import gymnasium as gym
import numpy as np
import torch
from gymnasium.vector.utils import concatenate, iterate

from src.envs.libero.reward_shaping import (
    apply_env_time_penalty,
    resolve_env_time_penalty_per_step,
)
from src.utils.reset_id_logging import build_reset_events


def configure_libero_assets() -> None:
    from libero import libero

    # hf-libero 0.1.4 resolves scene paths through this process-local cache.
    assets = Path(libero.get_libero_path("assets"))
    if not assets.is_dir():
        raise FileNotFoundError(f"LIBERO assets directory not found: {assets}")
    libero._assets_path_cache = str(assets)


class _PerEnvResetScheduler:
    def __init__(
        self,
        *,
        num_init_states: int,
        seed: int,
        use_fixed_reset_state_ids: bool,
        use_ordered_reset_state_ids: bool,
        specific_reset_id: int | None,
    ):
        self.num_init_states = int(num_init_states)
        if self.num_init_states <= 0:
            raise ValueError(f"num_init_states must be > 0, got {self.num_init_states}")
        if use_fixed_reset_state_ids and use_ordered_reset_state_ids:
            raise ValueError("fixed and ordered reset-state modes are mutually exclusive")

        self.use_fixed_reset_state_ids = bool(use_fixed_reset_state_ids)
        self.use_ordered_reset_state_ids = bool(use_ordered_reset_state_ids)
        self.specific_reset_id = None if specific_reset_id is None else int(specific_reset_id)
        self._rng = np.random.default_rng(seed)
        self._ordered_ids: np.ndarray | None = None
        self._ordered_index = 0

        if self.use_fixed_reset_state_ids:
            if self.specific_reset_id is None:
                raise ValueError(
                    "specific_reset_id must be set when use_fixed_reset_state_ids is true"
                )
            if self.specific_reset_id < 0 or self.specific_reset_id >= self.num_init_states:
                raise ValueError(
                    f"specific_reset_id={self.specific_reset_id} is out of range for "
                    f"num_init_states={self.num_init_states}"
                )
        elif self.use_ordered_reset_state_ids:
            self._reshuffle()

    def _reshuffle(self) -> None:
        self._ordered_ids = self._rng.permutation(self.num_init_states).astype(np.int64)
        self._ordered_index = 0

    def next_reset_id(self) -> int:
        if self.use_fixed_reset_state_ids:
            assert self.specific_reset_id is not None
            return self.specific_reset_id
        if self.use_ordered_reset_state_ids:
            if self._ordered_ids is None or self._ordered_index >= self.num_init_states:
                self._reshuffle()
            assert self._ordered_ids is not None
            reset_id = int(self._ordered_ids[self._ordered_index])
            self._ordered_index += 1
            return reset_id
        return int(self._rng.integers(low=0, high=self.num_init_states))

    def state_dict(self) -> dict[str, Any]:
        return {
            "num_init_states": int(self.num_init_states),
            "use_fixed_reset_state_ids": bool(self.use_fixed_reset_state_ids),
            "use_ordered_reset_state_ids": bool(self.use_ordered_reset_state_ids),
            "specific_reset_id": self.specific_reset_id,
            "rng_bit_generator": type(self._rng.bit_generator).__name__,
            "rng_state": deepcopy(self._rng.bit_generator.state),
            "ordered_ids": (
                None if self._ordered_ids is None else self._ordered_ids.copy()
            ),
            "ordered_index": int(self._ordered_index),
        }

    def load_state_dict(self, state: Any) -> None:
        if not isinstance(state, dict):
            raise TypeError("reset scheduler state must be a mapping")
        expected = {
            "num_init_states": self.num_init_states,
            "use_fixed_reset_state_ids": self.use_fixed_reset_state_ids,
            "use_ordered_reset_state_ids": self.use_ordered_reset_state_ids,
            "specific_reset_id": self.specific_reset_id,
            "rng_bit_generator": type(self._rng.bit_generator).__name__,
        }
        for key, expected_value in expected.items():
            if state.get(key) != expected_value:
                raise ValueError(
                    f"reset scheduler {key} mismatch: "
                    f"checkpoint={state.get(key)!r}, current={expected_value!r}"
                )
        ordered_ids = state.get("ordered_ids")
        if ordered_ids is not None:
            ordered_ids = np.asarray(ordered_ids, dtype=np.int64).copy()
            if ordered_ids.shape != (self.num_init_states,):
                raise ValueError(
                    f"ordered reset IDs have invalid shape {ordered_ids.shape}"
                )
        ordered_index = int(state.get("ordered_index", -1))
        if ordered_index < 0 or ordered_index > self.num_init_states:
            raise ValueError(f"ordered reset index is invalid: {ordered_index}")
        self._rng.bit_generator.state = deepcopy(state.get("rng_state"))
        self._ordered_ids = ordered_ids
        self._ordered_index = ordered_index


def _quat2axisangle(quat: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat, dtype=np.float32)
    den = np.sqrt(np.clip(1.0 - quat[..., 3] * quat[..., 3], a_min=0.0, a_max=None))
    result = np.zeros(quat.shape[:-1] + (3,), dtype=np.float32)
    mask = den > 1e-10
    if np.any(mask):
        angle = 2.0 * np.arccos(np.clip(quat[..., 3][mask], -1.0, 1.0))
        axis = quat[..., :3][mask] / den[mask][..., None]
        result[mask] = axis * angle[..., None]
    return result


def _copy_raw_obs_value(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    return np.asarray(value).copy()


def _as_npz_string(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def _load_custom_init_state_subset_from_cfg(cfg) -> tuple[list[str], list[np.ndarray]] | None:
    path_value = cfg.get("custom_init_states_npz", None)
    if path_value is None:
        return None

    path = Path(str(path_value)).expanduser()
    with np.load(path, allow_pickle=False) as payload:
        required = {"cream_pos_ids", "init_states"}
        missing = required - set(payload.files)
        if missing:
            raise ValueError(f"Missing arrays in custom init-state npz {path}: {sorted(missing)}")
        cream_pos_ids = [_as_npz_string(value) for value in payload["cream_pos_ids"].tolist()]
        init_states = np.asarray(payload["init_states"], dtype=np.float64)

    if init_states.ndim != 2:
        raise ValueError(f"Expected custom init_states to be 2D, got shape={init_states.shape}")
    if len(cream_pos_ids) != init_states.shape[0]:
        raise ValueError(
            f"cream_pos_ids length {len(cream_pos_ids)} does not match init_states rows {init_states.shape[0]}"
        )

    requested_ids_value = cfg.get("custom_cream_pos_ids", None)
    if requested_ids_value is None:
        selected_ids = list(cream_pos_ids)
    else:
        selected_ids = [str(value) for value in requested_ids_value]
    if not selected_ids:
        raise ValueError("custom_cream_pos_ids must select at least one custom init state")

    state_index_by_id = {cream_pos_id: index for index, cream_pos_id in enumerate(cream_pos_ids)}
    if len(state_index_by_id) != len(cream_pos_ids):
        raise ValueError(f"Duplicate cream_pos_ids in custom init-state npz {path}")
    unknown_ids = [cream_pos_id for cream_pos_id in selected_ids if cream_pos_id not in state_index_by_id]
    if unknown_ids:
        raise ValueError(
            f"Unknown custom_cream_pos_ids={unknown_ids}; valid ids={cream_pos_ids}"
        )

    selected_states = [
        np.asarray(init_states[state_index_by_id[cream_pos_id]], dtype=np.float64).copy()
        for cream_pos_id in selected_ids
    ]
    return selected_ids, selected_states


def _extract_scene_objects_from_raw_obs(raw_obs: dict[str, Any]) -> dict[str, dict[str, np.ndarray]]:
    objects: dict[str, dict[str, np.ndarray]] = {}
    suffixes = (
        "_to_robot0_eef_pos",
        "_to_robot0_eef_quat",
        "_pos",
        "_quat",
    )
    for key, value in raw_obs.items():
        if key.endswith("_image") or key == "object-state" or key.startswith("robot0_"):
            continue
        for suffix in suffixes:
            if not key.endswith(suffix):
                continue
            object_name = key[: -len(suffix)]
            objects.setdefault(object_name, {})[suffix[1:]] = _copy_raw_obs_value(value)
            break
    return objects


class _LiberoEnvLerobotBaseParallel(gym.Env):
    def __init__(
        self,
        cfg,
        num_envs,
        seed_offset,
        total_num_processes,
        worker_info,
        env_cls,
        episode_index_base: int = 0,
        episode_index_stride: int | None = None,
    ):
        self.cfg = cfg
        self.num_envs = int(num_envs)
        self.seed_offset = int(seed_offset)
        self.total_num_processes = int(total_num_processes)
        self.worker_info = worker_info
        self.episode_index_base = int(episode_index_base)
        self.episode_index_stride = (
            int(episode_index_stride) if episode_index_stride is not None else self.num_envs
        )

        self.seed = int(cfg.seed) + self.seed_offset
        self.auto_reset = bool(cfg.auto_reset)
        self.max_episode_steps = int(cfg.max_episode_steps)
        self.env_time_penalty_per_step = resolve_env_time_penalty_per_step(cfg)
        self._elapsed_steps = np.zeros(self.num_envs, dtype=np.int32)

        task_ids = cfg.get("task_ids", None)
        if task_ids is None:
            suite_task_num = {
                "libero_spatial": 10,
                "libero_object": 10,
                "libero_goal": 10,
                "libero_10": 10,
                "libero_90": 90,
            }
            total_tasks = suite_task_num.get(str(cfg.task_suite_name), 10)
            task_ids = list(range(total_tasks))
        task_ids = [int(task_id) for task_id in task_ids]

        if cfg.get("specific_task_id", None) is not None:
            selected_task_id = int(cfg.specific_task_id)
        else:
            selected_task_id = task_ids[self.seed_offset % len(task_ids)]

        init_params = dict(cfg.get("init_params", {}))
        gym_kwargs = {}
        if "camera_heights" in init_params:
            gym_kwargs["observation_height"] = int(init_params["camera_heights"])
        if "camera_widths" in init_params:
            gym_kwargs["observation_width"] = int(init_params["camera_widths"])
        if "observation_height" in init_params:
            gym_kwargs["observation_height"] = int(init_params["observation_height"])
        if "observation_width" in init_params:
            gym_kwargs["observation_width"] = int(init_params["observation_width"])
        gym_kwargs["obs_type"] = str(cfg.get("obs_type", "pixels_agent_pos"))
        gym_kwargs["render_mode"] = str(cfg.get("render_mode", "rgb_array"))

        configure_libero_assets()
        from lerobot.envs.libero import create_libero_envs

        env_map = create_libero_envs(
            task=str(cfg.task_suite_name),
            n_envs=self.num_envs,
            gym_kwargs={**gym_kwargs, "task_ids": [selected_task_id]},
            camera_name=cfg.get("camera_name", "agentview_image,robot0_eye_in_hand_image"),
            init_states=True,
            env_cls=env_cls,
            control_mode=cfg.get("control_mode", "relative"),
            episode_length=int(cfg.max_episode_steps),
        )
        self.env = env_map[str(cfg.task_suite_name)][selected_task_id]
        self.task_ids = np.full((self.num_envs,), selected_task_id, dtype=np.int32)

        self._reset_schedulers: list[_PerEnvResetScheduler] = []
        self._pending_reset_state_ids = np.zeros(self.num_envs, dtype=np.int64)
        self._sub_envs = self._resolve_sub_envs()
        self.custom_init_state_ids: list[str] = []
        self._install_custom_init_states_from_cfg()
        self._init_reset_schedulers()

    @property
    def elapsed_steps(self):
        return self._elapsed_steps

    @property
    def info_logging_keys(self):
        return []

    def _resolve_sub_envs(self) -> list[Any]:
        if not hasattr(self.env, "envs"):
            raise RuntimeError(
                "LIBERO parallel adapter requires direct sub-env access for reset scheduling"
            )
        sub_envs = list(self.env.envs)
        if len(sub_envs) != self.num_envs:
            raise ValueError(
                f"Expected {self.num_envs} sub-envs, got {len(sub_envs)} from vector env"
            )
        return sub_envs

    def _install_custom_init_states_from_cfg(self) -> None:
        custom_selection = _load_custom_init_state_subset_from_cfg(self.cfg)
        if custom_selection is None:
            return
        custom_init_state_ids, custom_states = custom_selection
        for sub_env in self._sub_envs:
            if getattr(sub_env, "_init_states", None) is None:
                raise AttributeError("Expected lerobot LIBERO sub-env to expose _init_states")
            sub_env._init_states = custom_states
        self.custom_init_state_ids = custom_init_state_ids

    def _init_reset_schedulers(self) -> None:
        specific_reset_id = self.cfg.get("specific_reset_id", None)
        for local_idx, sub_env in enumerate(self._sub_envs):
            if not hasattr(sub_env, "init_state_id") or not hasattr(sub_env, "_reset_stride"):
                raise AttributeError(
                    "Expected lerobot LIBERO sub-env to expose init_state_id and _reset_stride"
                )
            init_states = getattr(sub_env, "_init_states", None)
            if init_states is None:
                raise AttributeError("Expected lerobot LIBERO sub-env to expose non-empty _init_states")
            seed_sequence = np.random.SeedSequence(
                [int(self.seed), int(self.episode_index_base + local_idx)]
            )
            scheduler = _PerEnvResetScheduler(
                num_init_states=len(init_states),
                seed=seed_sequence,
                use_fixed_reset_state_ids=bool(self.cfg.get("use_fixed_reset_state_ids", False)),
                use_ordered_reset_state_ids=bool(
                    self.cfg.get("use_ordered_reset_state_ids", False)
                ),
                specific_reset_id=specific_reset_id,
            )
            self._reset_schedulers.append(scheduler)
            self._pending_reset_state_ids[local_idx] = scheduler.next_reset_id()
        self._apply_pending_reset_state_ids(np.arange(self.num_envs))

    def _apply_pending_reset_state_ids(
        self, env_indices: int | list[int] | np.ndarray | None = None
    ) -> None:
        if env_indices is None:
            env_indices_array = np.arange(self.num_envs, dtype=np.int64)
        else:
            env_indices_array = np.asarray(env_indices, dtype=np.int64).reshape(-1)
        for env_index in env_indices_array.tolist():
            sub_env = self._sub_envs[env_index]
            sub_env.init_state_id = int(self._pending_reset_state_ids[env_index])
            sub_env._reset_stride = 0

    def _advance_pending_reset_state_ids(self, env_indices: int | list[int] | np.ndarray) -> None:
        env_indices_array = np.asarray(env_indices, dtype=np.int64).reshape(-1)
        if env_indices_array.size == 0:
            return
        for env_index in env_indices_array.tolist():
            self._pending_reset_state_ids[env_index] = self._reset_schedulers[
                env_index
            ].next_reset_id()
        self._apply_pending_reset_state_ids(env_indices_array)

    def _convert_observation(self, observation: dict[str, Any]) -> dict[str, Any]:
        pixels = observation["pixels"]
        main_images = torch.from_numpy(pixels["image"]).contiguous()
        wrist_images = None
        if "image2" in pixels:
            wrist_images = torch.from_numpy(pixels["image2"]).contiguous()

        robot_state = observation["robot_state"]
        eef_pos = np.asarray(robot_state["eef"]["pos"], dtype=np.float32)
        eef_quat = np.asarray(robot_state["eef"]["quat"], dtype=np.float32)
        gripper_qpos = np.asarray(robot_state["gripper"]["qpos"], dtype=np.float32)

        states = np.concatenate([eef_pos, _quat2axisangle(eef_quat), gripper_qpos], axis=-1)
        states_tensor = torch.from_numpy(states).contiguous()

        task_descriptions = self.env.call("task_description")
        if isinstance(task_descriptions, tuple):
            task_descriptions = list(task_descriptions)

        return {
            "main_images": main_images,
            "wrist_images": wrist_images,
            "states": states_tensor,
            "task_descriptions": [str(task_desc) for task_desc in task_descriptions],
            "pixels": pixels,
            "robot_state": robot_state,
        }

    def reset(
        self,
        env_idx: Optional[Union[int, list[int], np.ndarray]] = None,
        reset_state_ids=None,
    ):
        if env_idx is not None:
            raise NotImplementedError("partial LIBERO reset is not supported")
        if reset_state_ids is not None:
            requested_ids = np.asarray(reset_state_ids, dtype=np.int64).reshape(-1)
            if requested_ids.shape != (self.num_envs,):
                raise ValueError(
                    "reset_state_ids must contain exactly one ID per environment, "
                    f"got shape={requested_ids.shape}, num_envs={self.num_envs}"
                )
            for env_index, reset_id in enumerate(requested_ids.tolist()):
                num_init_states = self._reset_schedulers[env_index].num_init_states
                if reset_id < 0 or reset_id >= num_init_states:
                    raise ValueError(
                        f"reset_state_ids[{env_index}]={reset_id} is outside "
                        f"[0, {num_init_states})"
                    )
            self._pending_reset_state_ids[:] = requested_ids
        seeds = [self.seed + i for i in range(self.num_envs)]
        used_reset_state_ids = self._pending_reset_state_ids.astype(np.int64).tolist()
        self._apply_pending_reset_state_ids()
        observation, _ = self.env.reset(seed=seeds)
        self._elapsed_steps[:] = 0
        self._advance_pending_reset_state_ids(np.arange(self.num_envs))
        return self._convert_observation(observation), {
            "used_init_state_ids": used_reset_state_ids,
            "reset_events": build_reset_events(used_reset_state_ids, source="reset"),
        }

    def reset_scheduler_state_dict(self) -> dict[str, Any]:
        return {
            "num_envs": int(self.num_envs),
            "elapsed_steps": self._elapsed_steps.copy(),
            "pending_reset_state_ids": self._pending_reset_state_ids.copy(),
            "schedulers": [scheduler.state_dict() for scheduler in self._reset_schedulers],
        }

    def load_reset_scheduler_state_dict(self, state: Any) -> None:
        if not isinstance(state, dict):
            raise TypeError("environment reset-scheduler state must be a mapping")
        if int(state.get("num_envs", -1)) != self.num_envs:
            raise ValueError("environment reset-scheduler num_envs mismatch")
        elapsed_steps = np.asarray(state.get("elapsed_steps"), dtype=np.int32)
        pending_reset_state_ids = np.asarray(
            state.get("pending_reset_state_ids"),
            dtype=np.int64,
        )
        scheduler_states = state.get("schedulers")
        if elapsed_steps.shape != (self.num_envs,):
            raise ValueError("environment elapsed_steps shape mismatch")
        if pending_reset_state_ids.shape != (self.num_envs,):
            raise ValueError("environment pending reset-ID shape mismatch")
        if not isinstance(scheduler_states, list) or len(scheduler_states) != self.num_envs:
            raise ValueError("environment scheduler state count mismatch")
        for scheduler, scheduler_state in zip(
            self._reset_schedulers,
            scheduler_states,
            strict=True,
        ):
            scheduler.load_state_dict(scheduler_state)
        self._elapsed_steps[:] = elapsed_steps
        self._pending_reset_state_ids[:] = pending_reset_state_ids
        self._apply_pending_reset_state_ids()

    def close(self):
        if hasattr(self.env, "close"):
            self.env.close()

    def _extract_trace_snapshot_from_sub_env(self, env_index: int) -> dict[str, Any]:
        if not hasattr(self.env, "envs"):
            raise AttributeError("Expected synchronous vector env to expose envs for trace capture")
        sub_env = self.env.envs[env_index]
        base_env = getattr(sub_env, "_env", None)
        if base_env is None:
            raise AttributeError("Expected lerobot LIBERO sub-env to expose _env")
        raw_env = getattr(base_env, "env", base_env)
        if not hasattr(raw_env, "_get_observations"):
            raise AttributeError("Expected LIBERO raw env to expose _get_observations")

        raw_obs = raw_env._get_observations()
        return {
            "objects": _extract_scene_objects_from_raw_obs(raw_obs),
            "object_state": _copy_raw_obs_value(raw_obs.get("object-state")),
            "robot_raw": {
                "eef_pos": _copy_raw_obs_value(raw_obs.get("robot0_eef_pos")),
                "eef_quat": _copy_raw_obs_value(raw_obs.get("robot0_eef_quat")),
                "gripper_qpos": _copy_raw_obs_value(raw_obs.get("robot0_gripper_qpos")),
                "gripper_qvel": _copy_raw_obs_value(raw_obs.get("robot0_gripper_qvel")),
                "joint_pos": _copy_raw_obs_value(raw_obs.get("robot0_joint_pos")),
                "joint_vel": _copy_raw_obs_value(raw_obs.get("robot0_joint_vel")),
            },
        }

class LiberoEnvLerobotSyncParallel(_LiberoEnvLerobotBaseParallel):
    def __init__(
        self,
        cfg,
        num_envs,
        seed_offset,
        total_num_processes,
        worker_info,
        episode_index_base: int = 0,
        episode_index_stride: int | None = None,
    ):
        super().__init__(
            cfg=cfg,
            num_envs=num_envs,
            seed_offset=seed_offset,
            total_num_processes=total_num_processes,
            worker_info=worker_info,
            env_cls=gym.vector.SyncVectorEnv,
            episode_index_base=episode_index_base,
            episode_index_stride=episode_index_stride,
        )

    def gym_step(self, actions, is_skip):
        def _resolve_env_buffer(*names: str):
            for name in names:
                if hasattr(self.env, name):
                    return name, getattr(self.env, name)
            raise AttributeError(
                f"SyncVectorEnv is missing expected buffers {names}; available attrs changed"
            )

        actions = iterate(self.env.action_space, actions)

        obs_attr, observations_buffer = _resolve_env_buffer("_observations", "observations")
        reward_attr, rewards_buffer = _resolve_env_buffer("_rewards", "rewards")
        term_attr, terminations_buffer = _resolve_env_buffer("_terminations", "_terminateds")
        trunc_attr, truncations_buffer = _resolve_env_buffer("_truncations", "_truncateds")

        def _slice_obs(obs, env_idx):
            if isinstance(obs, dict):
                return {key: _slice_obs(value, env_idx) for key, value in obs.items()}
            if isinstance(obs, tuple):
                return tuple(_slice_obs(value, env_idx) for value in obs)
            return obs[env_idx]

        observations, infos = [], {}
        trace_by_env: list[dict[str, Any] | None] = [None] * self.num_envs
        for i, action in enumerate(actions):
            if is_skip[i]:
                env_obs = _slice_obs(observations_buffer, i)
                rewards_buffer[i] = 0.0
                terminations_buffer[i] = False
                truncations_buffer[i] = False
                env_info = {}
            else:
                (
                    env_obs,
                    rewards_buffer[i],
                    terminations_buffer[i],
                    truncations_buffer[i],
                    env_info,
                ) = self.env.envs[i].step(action)
                trace_by_env[i] = self._extract_trace_snapshot_from_sub_env(i)

            observations.append(env_obs)
            infos = self.env._add_info(infos, env_info, i)

        observations_buffer = concatenate(
            self.env.single_observation_space,
            observations,
            observations_buffer,
        )
        setattr(self.env, obs_attr, observations_buffer)
        setattr(self.env, reward_attr, rewards_buffer)
        setattr(self.env, term_attr, terminations_buffer)
        setattr(self.env, trunc_attr, truncations_buffer)

        return (
            deepcopy(observations_buffer),
            np.copy(rewards_buffer),
            np.copy(terminations_buffer),
            np.copy(truncations_buffer),
            infos,
            trace_by_env,
        )

    def step(self, actions=None, is_skip=None):
        if isinstance(actions, torch.Tensor):
            actions = actions.detach().cpu().float().numpy()

        if is_skip is None:
            is_skip = np.zeros((self.num_envs,), dtype=bool)
        else:
            if isinstance(is_skip, torch.Tensor):
                is_skip = is_skip.detach().cpu().numpy()

        observation, reward, terminations, truncations, infos, trace_by_env = self.gym_step(
            actions, is_skip
        )
        reward = apply_env_time_penalty(
            reward=reward,
            terminations=terminations,
            is_skip=is_skip,
            env_time_penalty_per_step=self.env_time_penalty_per_step,
        )
        self._elapsed_steps[~is_skip] += 1
        reached_time_limit = np.logical_and(
            self._elapsed_steps >= self.max_episode_steps,
            np.logical_not(is_skip),
        )
        truncations = np.logical_or(
            truncations,
            np.logical_and(reached_time_limit, np.logical_not(terminations)),
        )

        infos_dict = dict(infos) if isinstance(infos, dict) else {}

        dones = np.logical_or(terminations, truncations)
        self._elapsed_steps[dones] = 0

        return (
            self._convert_observation(observation),
            torch.as_tensor(reward, dtype=torch.float32),
            torch.as_tensor(terminations, dtype=torch.bool),
            torch.as_tensor(truncations, dtype=torch.bool),
            {
                "trace_by_env": trace_by_env,
                "vector_env_info": infos_dict,
                "used_init_state_ids_after_dones": [None] * self.num_envs,
                "reset_events": [],
            },
        )

    def chunk_step(
        self,
        chunk_actions,
        is_skip=None,
        *,
        return_full_observations: bool = True,
        observation_indices: tuple[int, ...] | None = None,
    ):
        chunk_size = int(chunk_actions.shape[1])
        if observation_indices is not None:
            if (
                not return_full_observations
                or not observation_indices
                or tuple(sorted(set(observation_indices))) != tuple(observation_indices)
                or observation_indices[0] < 0
                or observation_indices[-1] != chunk_size - 1
            ):
                raise ValueError("observation_indices must be ordered, unique, in range and include the last step")
        obs_list = []
        infos_list = []
        chunk_rewards = []
        chunk_terminations = []
        chunk_truncations = []

        if is_skip is None:
            done_in_chunk = torch.zeros(self.num_envs, dtype=torch.bool)
        else:
            done_in_chunk = torch.as_tensor(is_skip, dtype=torch.bool).clone()
            if done_in_chunk.shape != (self.num_envs,):
                raise ValueError(
                    f"is_skip must have shape ({self.num_envs},), got {tuple(done_in_chunk.shape)}"
                )

        for step_index in range(chunk_size):
            actions = chunk_actions[:, step_index]

            obs, step_reward, terminations, truncations, infos = self.step(
                actions, is_skip=done_in_chunk
            )
            done_in_chunk = torch.logical_or(torch.logical_or(terminations, truncations), done_in_chunk)

            if observation_indices is None or step_index in observation_indices:
                obs_list.append(obs)
            infos_list.append(infos)
            chunk_rewards.append(step_reward)
            chunk_terminations.append(terminations)
            chunk_truncations.append(truncations)

        chunk_rewards = torch.stack(chunk_rewards, dim=1)
        chunk_terminations = torch.stack(chunk_terminations, dim=1)
        chunk_truncations = torch.stack(chunk_truncations, dim=1)

        returned_observations = (
            obs_list if return_full_observations else obs_list[-1:]
        )
        return (
            returned_observations,
            chunk_rewards,
            chunk_terminations,
            chunk_truncations,
            infos_list,
        )
