from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Any, Callable

import numpy as np
import torch
from omegaconf import OmegaConf

from src.envs.robotwin.robotwin_env import RoboTwinEnv

try:
    import ray
except ImportError:  # pragma: no cover - validated when the native runtime starts
    ray = None


def _positive_int(value: Any, *, name: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive integer, got {value!r}") from exc
    if parsed <= 0:
        raise ValueError(f"{name} must be a positive integer, got {parsed}")
    return parsed


def _nonnegative_int(value: Any, *, name: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}") from exc
    if parsed < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {parsed}")
    return parsed


class RobotwinActorResetUnstableError(RuntimeError):
    def __init__(self, seed: int, max_attempts: int, detail: str) -> None:
        self.seed = int(seed)
        self.max_attempts = int(max_attempts)
        self.detail = str(detail)
        super().__init__(
            "RoboTwin reset remained unstable after "
            f"{self.max_attempts} attempts for seed={self.seed}: {self.detail}"
        )

    def __reduce__(self):
        return type(self), (self.seed, self.max_attempts, self.detail)


class RobotwinResetSeedExhaustedError(RuntimeError):
    def __init__(
        self,
        task_name: str,
        seed: int,
        env_index: int,
        actor_rebuild_attempts: int,
        detail: str,
    ) -> None:
        self.task_name = str(task_name)
        self.seed = int(seed)
        self.env_index = int(env_index)
        self.actor_rebuild_attempts = int(actor_rebuild_attempts)
        self.detail = str(detail)
        actor_lifetimes = self.actor_rebuild_attempts + 1
        super().__init__(
            "RoboTwin reset exhausted actor rebuilds: "
            f"task={self.task_name} seed={self.seed} env_index={self.env_index} "
            f"actor_lifetimes={actor_lifetimes} detail={self.detail}"
        )

    def __reduce__(self):
        return type(self), (
            self.task_name,
            self.seed,
            self.env_index,
            self.actor_rebuild_attempts,
            self.detail,
        )


def _unstable_reset_error(exc: BaseException) -> BaseException | None:
    pending: list[BaseException] = [exc]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, RobotwinActorResetUnstableError):
            return current
        if "RobotwinActorResetUnstableError" in type(current).__name__:
            return current
        for attribute in ("cause", "__cause__", "__context__"):
            nested = getattr(current, attribute, None)
            if isinstance(nested, BaseException):
                pending.append(nested)
        as_instanceof_cause = getattr(current, "as_instanceof_cause", None)
        if callable(as_instanceof_cause):
            try:
                nested = as_instanceof_cause()
            except Exception:
                nested = None
            if isinstance(nested, BaseException) and nested is not current:
                pending.append(nested)
    return None


def _ray_actor_lifecycle_error(exc: BaseException) -> BaseException | None:
    actor_error_names = {
        "ActorDiedError",
        "ActorUnavailableError",
        "RayActorError",
    }
    actor_error_types: tuple[type[BaseException], ...] = ()
    ray_exceptions = getattr(ray, "exceptions", None)
    if ray_exceptions is not None:
        actor_error_types = tuple(
            error_type
            for name in actor_error_names
            if isinstance(
                error_type := getattr(ray_exceptions, name, None),
                type,
            )
            and issubclass(error_type, BaseException)
        )

    pending: list[BaseException] = [exc]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if actor_error_types and isinstance(current, actor_error_types):
            return current
        if type(current).__name__ in actor_error_names:
            return current
        for attribute in ("cause", "__cause__", "__context__"):
            nested = getattr(current, attribute, None)
            if isinstance(nested, BaseException):
                pending.append(nested)
        as_instanceof_cause = getattr(current, "as_instanceof_cause", None)
        if callable(as_instanceof_cause):
            try:
                nested = as_instanceof_cause()
            except Exception:
                nested = None
            if isinstance(nested, BaseException) and nested is not current:
                pending.append(nested)
    return None


def _available_cpu_count() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def _default_ray_num_cpus(num_envs: int, world_size: int) -> int:
    return max(num_envs, max(1, _available_cpu_count() // world_size))


def _reset_with_retries(
    reset_fn: Callable[[int, str], dict[str, Any]],
    *,
    seed: int,
    instruction: str,
    max_attempts: int,
) -> dict[str, Any]:
    for attempt in range(1, max_attempts + 1):
        try:
            return reset_fn(seed, instruction)
        except Exception as exc:
            is_unstable = (
                type(exc).__name__ == "UnStableError"
                and type(exc).__module__.endswith("create_actor")
            )
            if not is_unstable or attempt >= max_attempts:
                if is_unstable:
                    raise RobotwinActorResetUnstableError(
                        seed=seed,
                        max_attempts=max_attempts,
                        detail=str(exc),
                    ) from exc
                raise

    raise AssertionError("unreachable")


def _cancel_ray_futures(futures: list[Any], *, operation: str, rank: int) -> None:
    if ray is None:
        return
    for future in futures:
        try:
            ray.cancel(future)
        except Exception as exc:
            print(
                f"[ray][robotwin][{operation}-cancel-warning] "
                f"rank={rank} error={type(exc).__name__}: {exc}",
                flush=True,
            )


def _merge_observations(observations: list[dict[str, Any]]) -> dict[str, Any]:
    if not observations:
        raise ValueError("Cannot merge an empty RoboTwin observation batch")
    pixel_keys = tuple(observations[0]["pixels"])
    if any(tuple(observation["pixels"]) != pixel_keys for observation in observations):
        raise ValueError("RoboTwin camera keys differ across simulator actors")
    return {
        "pixels": {
            key: np.concatenate(
                [observation["pixels"][key] for observation in observations], axis=0
            )
            for key in pixel_keys
        },
        "states": np.concatenate(
            [observation["states"] for observation in observations], axis=0
        ),
        "task_descriptions": [
            task
            for observation in observations
            for task in observation["task_descriptions"]
        ],
    }


if ray is not None:

    @ray.remote(num_cpus=1, num_gpus=0)
    class _RoboTwinEnvRayActor:
        def __init__(
            self,
            task_name: str,
            robotwin_root: str,
            planner_mode: str,
            task_config: str,
            runtime_eval_mode: bool,
            is_test: bool,
            expected_horizon: int | None,
            reset_max_attempts: int,
        ) -> None:
            robotwin_root = os.path.realpath(robotwin_root)
            if not os.path.isdir(os.path.join(robotwin_root, "envs")):
                raise ValueError(f"Invalid RoboTwin root: {robotwin_root}")
            os.chdir(robotwin_root)
            self.env = RoboTwinEnv(
                task_name,
                planner_mode=planner_mode,
                task_config=task_config,
                runtime_eval_mode=runtime_eval_mode,
                is_test=is_test,
                robotwin_root=robotwin_root,
                expected_horizon=expected_horizon,
            )
            self._reset_max_attempts = int(reset_max_attempts)

        def _reset(self, seed: int, instruction: str):
            return _reset_with_retries(
                self.env.reset,
                seed=int(seed),
                instruction=str(instruction),
                max_attempts=self._reset_max_attempts,
            )

        def reset(self, seed: int, instruction: str):
            return self._reset(seed, instruction)

        def chunk_step(
            self,
            actions: list[list[float]],
            autoreset_seed: int | None,
            autoreset_instruction: str | None,
            autoreset: bool = True,
        ):
            result = self.env.chunk_step(
                np.asarray(actions, dtype=np.float32),
                return_terminal_observation=not autoreset,
            )
            done = np.logical_or(
                np.asarray(result["terminations"], dtype=bool),
                np.asarray(result["truncations"], dtype=bool),
            )
            if done.size == 0:
                raise ValueError("RoboTwin chunk returned no terminal values")
            if bool(done[-1]) and autoreset:
                if autoreset_seed is None or autoreset_instruction is None:
                    raise ValueError("RoboTwin autoreset requires seed and instruction")
                result["autoreset_observation"] = self._reset(
                    int(autoreset_seed),
                    str(autoreset_instruction),
                )
                result["autoreset_seed"] = int(autoreset_seed)
            else:
                result["autoreset_observation"] = None
                result["autoreset_seed"] = None
            return result

        def close(self):
            self.env.close()
            return True

else:
    _RoboTwinEnvRayActor = None


class RoboTwinEnvRayParallel:
    generator_kind = "native"

    def __init__(
        self,
        cfg: Any,
        num_envs: int,
        seed_offset: int,
        total_num_processes: int,
        worker_info: Any,
        *,
        actor_factory: Callable[[int], Any] | None = None,
    ) -> None:
        del worker_info
        self.num_envs = int(num_envs)
        self._rank = int(seed_offset)
        self._world_size = int(total_num_processes)
        if self.num_envs <= 0 or self._rank < 0 or self._world_size <= 0:
            raise ValueError("Invalid RoboTwin Ray topology")
        self._schedule_stride = self._world_size * self.num_envs
        self._task_name = str(cfg.task_name)
        self._task_config = str(cfg.get("task_config", "demo_clean"))
        self._runtime_eval_mode = bool(cfg.get("runtime_eval_mode", True))
        self._is_test = bool(cfg.get("is_test", True))
        expected_horizon_raw = cfg.get("expected_horizon", None)
        self._expected_horizon = (
            None if expected_horizon_raw is None else int(expected_horizon_raw)
        )
        self._reset_max_attempts = _positive_int(
            cfg.get(
                "reset_max_attempts",
                os.environ.get("ROBOTWIN_RESET_MAX_ATTEMPTS", "2"),
            ),
            name="ROBOTWIN_RESET_MAX_ATTEMPTS",
        )
        self._reset_actor_rebuild_attempts = _nonnegative_int(
            cfg.get(
                "reset_actor_rebuild_attempts",
                os.environ.get("ROBOTWIN_RESET_ACTOR_REBUILD_ATTEMPTS", "2"),
            ),
            name="ROBOTWIN_RESET_ACTOR_REBUILD_ATTEMPTS",
        )
        schedule = OmegaConf.to_container(cfg.reset_schedule, resolve=True)
        if not isinstance(schedule, list) or not schedule:
            raise ValueError("RoboTwin reset_schedule must be a nonempty list")
        self._schedule: list[dict[str, Any]] = []
        seen_seeds: set[int] = set()
        for entry in schedule:
            if not isinstance(entry, dict) or set(entry) != {"seed", "instruction"}:
                raise ValueError(
                    "RoboTwin reset schedule entries require exactly seed and instruction"
                )
            seed = int(entry["seed"])
            instruction = str(entry["instruction"]).strip()
            if seed < 0 or not instruction or seed in seen_seeds:
                raise ValueError("Invalid or duplicate RoboTwin reset schedule entry")
            seen_seeds.add(seed)
            self._schedule.append({"seed": seed, "instruction": instruction})
        self._schedule_signature = hashlib.sha256(
            json.dumps(self._schedule, sort_keys=True).encode("utf-8")
        ).hexdigest()
        self._next_schedule_indices = [
            (self._rank * self.num_envs + env_idx) % len(self._schedule)
            for env_idx in range(self.num_envs)
        ]
        self._current_seeds: list[int | None] = [None] * self.num_envs
        self._latest_observations: list[dict[str, Any] | None] = [None] * self.num_envs
        self._actor_factory = actor_factory
        self._actor_runtime_env_vars: dict[str, str] | None = None
        self._actor_args: tuple[Any, ...] | None = None
        self._uses_ray = actor_factory is None
        self._closed = False
        self._ray_actors_killed = False
        if actor_factory is not None:
            self.actors = [self._create_actor(env_idx) for env_idx in range(self.num_envs)]
            return
        if ray is None or _RoboTwinEnvRayActor is None:
            raise RuntimeError("ray is unavailable in the native RoboTwin runtime")
        if not ray.is_initialized():
            os.environ.setdefault("RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO", "0")
            ray_num_cpus = _positive_int(
                os.environ.get(
                    "ROBOTWIN_RAY_NUM_CPUS",
                    _default_ray_num_cpus(self.num_envs, self._world_size),
                ),
                name="ROBOTWIN_RAY_NUM_CPUS",
            )
            if ray_num_cpus < self.num_envs:
                raise ValueError(
                    "ROBOTWIN_RAY_NUM_CPUS must cover every concurrent actor: "
                    f"{ray_num_cpus} < {self.num_envs}"
                )
            object_store_memory = _positive_int(
                os.environ.get(
                    "ROBOTWIN_RAY_OBJECT_STORE_BYTES",
                    str(1 << 30),
                ),
                name="ROBOTWIN_RAY_OBJECT_STORE_BYTES",
            )
            print(
                "[ray][robotwin][init] "
                f"rank={self._rank} num_cpus={ray_num_cpus} num_gpus=0 "
                f"object_store_bytes={object_store_memory}",
                flush=True,
            )
            ray.init(
                ignore_reinit_error=True,
                include_dashboard=False,
                log_to_driver=False,
                num_cpus=ray_num_cpus,
                num_gpus=0,
                object_store_memory=object_store_memory,
            )
        self._actor_runtime_env_vars = self._actor_runtime_env(cfg)
        robotwin_root = str(cfg.robotwin_root)
        planner_mode = str(cfg.get("planner_mode", "full"))
        self._actor_args = (
            self._task_name,
            robotwin_root,
            planner_mode,
            self._task_config,
            self._runtime_eval_mode,
            self._is_test,
            self._expected_horizon,
            self._reset_max_attempts,
        )
        self.actors = [self._create_actor(env_idx) for env_idx in range(self.num_envs)]

    @staticmethod
    def _actor_runtime_env(cfg: Any) -> dict[str, str]:
        local_rank = int(cfg.local_rank)
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        devices = [token.strip() for token in (visible or "").split(",") if token.strip()]
        if local_rank < 0 or (visible is not None and local_rank >= len(devices)):
            raise ValueError(
                "RoboTwin local rank is outside CUDA_VISIBLE_DEVICES: "
                f"rank={local_rank} visible={devices}"
            )
        env = {
            "CUDA_VISIBLE_DEVICES": str(local_rank) if visible is None else devices[local_rank],
            "MUJOCO_GL": os.environ.get("MUJOCO_GL", "egl"),
            "PYOPENGL_PLATFORM": os.environ.get("PYOPENGL_PLATFORM", "egl"),
            "ROBOT_PLATFORM": "RoboTwin",
        }
        for name in ("PYTHONPATH", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
            if os.environ.get(name):
                env[name] = os.environ[name]
        return env

    def _call(self, actor: Any, method: str, *args: Any) -> Any:
        function = getattr(actor, method)
        return function.remote(*args) if self._uses_ray else function(*args)

    def _create_actor(self, env_index: int) -> Any:
        if self._actor_factory is not None:
            return self._actor_factory(int(env_index))
        if _RoboTwinEnvRayActor is None:
            raise RuntimeError("RoboTwin Ray actor class is unavailable")
        if self._actor_runtime_env_vars is None or self._actor_args is None:
            raise RuntimeError("RoboTwin Ray actor configuration is incomplete")
        runtime = {"env_vars": self._actor_runtime_env_vars}
        if python := os.getenv("ROBOTWIN_PYTHON"):
            runtime["py_executable"] = python
        return _RoboTwinEnvRayActor.options(runtime_env=runtime).remote(*self._actor_args)

    def _close_or_kill_actor(self, env_index: int) -> None:
        actor = self.actors[env_index]
        if self._uses_ray:
            try:
                ray.kill(actor, no_restart=True)
            except Exception as exc:
                print(
                    "[ray][robotwin][actor-kill-warning] "
                    f"rank={self._rank} env_index={env_index} "
                    f"error={type(exc).__name__}: {exc}",
                    flush=True,
                )
            return
        try:
            self._call(actor, "close")
        except Exception as exc:
            print(
                "[ray][robotwin][actor-close-warning] "
                f"rank={self._rank} env_index={env_index} "
                f"error={type(exc).__name__}: {exc}",
                flush=True,
            )

    def _replace_actor(self, env_index: int) -> None:
        self._close_or_kill_actor(env_index)
        self.actors[env_index] = self._create_actor(env_index)
        self._latest_observations[env_index] = None

    def _call_chunk_step(
        self,
        *,
        env_index: int,
        actions: np.ndarray,
        autoreset_entry: dict[str, Any],
        autoreset: bool,
    ) -> Any:
        # NumPy 1.x workers cannot unpickle NumPy 2.x arrays sent by Ray.
        payload = actions.tolist() if self._uses_ray else actions
        if autoreset:
            return self._call(
                self.actors[env_index],
                "chunk_step",
                payload,
                int(autoreset_entry["seed"]),
                str(autoreset_entry["instruction"]),
            )
        return self._call(
            self.actors[env_index],
            "chunk_step",
            payload,
            None,
            None,
            False,
        )

    def _kill_ray_actors(self) -> None:
        if not self._uses_ray or self._ray_actors_killed:
            return
        self._ray_actors_killed = True
        for env_index, actor in enumerate(self.actors):
            try:
                ray.kill(actor, no_restart=True)
            except Exception as exc:
                print(
                    "[ray][robotwin][actor-kill-warning] "
                    f"rank={self._rank} env_index={env_index} "
                    f"error={type(exc).__name__}: {exc}",
                    flush=True,
                )

    def _raise_reset_seed_exhausted(
        self,
        *,
        env_index: int,
        entry: dict[str, Any],
        exc: BaseException,
    ) -> None:
        raise RobotwinResetSeedExhaustedError(
            task_name=self._task_name,
            seed=int(entry["seed"]),
            env_index=env_index,
            actor_rebuild_attempts=self._reset_actor_rebuild_attempts,
            detail=str(exc),
        ) from exc

    def _log_actor_rebuild(
        self,
        *,
        env_index: int,
        entry: dict[str, Any],
        rebuild_attempt: int,
        exc: BaseException,
    ) -> None:
        print(
            "[ray][robotwin][reset-actor-rebuild] "
            f"rank={self._rank} task={self._task_name} "
            f"env_index={env_index} seed={int(entry['seed'])} "
            f"rebuild={rebuild_attempt}/{self._reset_actor_rebuild_attempts} "
            f"error={type(exc).__name__}: {exc}",
            flush=True,
        )

    def _reset_actors(self, entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
        rebuild_counts = [0] * len(entries)
        if not self._uses_ray:
            observations: list[dict[str, Any]] = []
            for env_index, entry in enumerate(entries):
                while True:
                    try:
                        observations.append(
                            self._call(
                                self.actors[env_index],
                                "reset",
                                int(entry["seed"]),
                                str(entry["instruction"]),
                            )
                        )
                        break
                    except BaseException as exc:
                        unstable_error = _unstable_reset_error(exc)
                        if unstable_error is None:
                            raise
                        if (
                            rebuild_counts[env_index]
                            >= self._reset_actor_rebuild_attempts
                        ):
                            self._raise_reset_seed_exhausted(
                                env_index=env_index,
                                entry=entry,
                                exc=unstable_error,
                            )
                        rebuild_counts[env_index] += 1
                        self._log_actor_rebuild(
                            env_index=env_index,
                            entry=entry,
                            rebuild_attempt=rebuild_counts[env_index],
                            exc=unstable_error,
                        )
                        self._replace_actor(env_index)
            return observations

        timeout = float(os.environ.get("ROBOTWIN_RAY_TIMEOUT_SEC", "600"))
        log_interval = float(os.environ.get("ROBOTWIN_RAY_WAIT_LOG_SEC", "30"))
        if timeout <= 0 or log_interval <= 0:
            raise ValueError(
                "RoboTwin Ray timeout and wait-log interval must be positive"
            )
        completed: dict[int, dict[str, Any]] = {}
        pending_by_future: dict[Any, int] = {}

        def submit(env_index: int) -> None:
            entry = entries[env_index]
            future = self._call(
                self.actors[env_index],
                "reset",
                int(entry["seed"]),
                str(entry["instruction"]),
            )
            pending_by_future[future] = env_index

        for env_index in range(len(entries)):
            submit(env_index)
        start = time.monotonic()
        while pending_by_future:
            pending = list(pending_by_future)
            ready, _ = ray.wait(pending, num_returns=1, timeout=log_interval)
            elapsed = time.monotonic() - start
            if not ready:
                pending_indices = sorted(pending_by_future.values())
                print(
                    "[ray][robotwin][reset-wait] "
                    f"rank={self._rank} task={self._task_name} "
                    f"pending={pending_indices} "
                    f"elapsed_sec={elapsed:.1f} timeout_sec={timeout:.1f}",
                    flush=True,
                )
                if elapsed >= timeout:
                    _cancel_ray_futures(
                        pending,
                        operation="reset",
                        rank=self._rank,
                    )
                    self._kill_ray_actors()
                    raise TimeoutError(
                        "Timed out waiting for RoboTwin reset: "
                        f"{pending_indices}"
                    )
                continue
            future = ready[0]
            env_index = pending_by_future.pop(future)
            entry = entries[env_index]
            try:
                completed[env_index] = ray.get(future)
            except BaseException as exc:
                unstable_error = _unstable_reset_error(exc)
                actor_lifecycle_error = _ray_actor_lifecycle_error(exc)
                retryable_error = unstable_error or actor_lifecycle_error
                if retryable_error is None:
                    _cancel_ray_futures(
                        list(pending_by_future),
                        operation="reset",
                        rank=self._rank,
                    )
                    self._kill_ray_actors()
                    raise
                if rebuild_counts[env_index] >= self._reset_actor_rebuild_attempts:
                    _cancel_ray_futures(
                        list(pending_by_future),
                        operation="reset",
                        rank=self._rank,
                    )
                    self._kill_ray_actors()
                    self._raise_reset_seed_exhausted(
                        env_index=env_index,
                        entry=entry,
                        exc=retryable_error,
                    )
                rebuild_counts[env_index] += 1
                self._log_actor_rebuild(
                    env_index=env_index,
                    entry=entry,
                    rebuild_attempt=rebuild_counts[env_index],
                    exc=retryable_error,
                )
                self._replace_actor(env_index)
                submit(env_index)
        return [completed[index] for index in range(len(entries))]

    def _resolve(self, values: list[Any], operation: str) -> list[Any]:
        if not self._uses_ray:
            return values
        timeout = float(os.environ.get("ROBOTWIN_RAY_TIMEOUT_SEC", "600"))
        log_interval = float(os.environ.get("ROBOTWIN_RAY_WAIT_LOG_SEC", "30"))
        if timeout <= 0 or log_interval <= 0:
            raise ValueError(
                "RoboTwin Ray timeout and wait-log interval must be positive"
            )
        pending = list(values)
        index_by_future = {future: index for index, future in enumerate(values)}
        completed: dict[int, Any] = {}
        start = time.monotonic()
        while pending:
            ready, pending = ray.wait(pending, num_returns=1, timeout=log_interval)
            elapsed = time.monotonic() - start
            if not ready:
                pending_indices = sorted(index_by_future[future] for future in pending)
                print(
                    f"[ray][robotwin][{operation}-wait] "
                    f"rank={self._rank} task={self._task_name} "
                    f"pending={pending_indices} "
                    f"elapsed_sec={elapsed:.1f} timeout_sec={timeout:.1f}",
                    flush=True,
                )
                if elapsed >= timeout:
                    _cancel_ray_futures(
                        pending,
                        operation=operation,
                        rank=self._rank,
                    )
                    self._kill_ray_actors()
                    raise TimeoutError(
                        f"Timed out waiting for RoboTwin {operation}: {pending_indices}"
                    )
                continue
            for future in ready:
                try:
                    completed[index_by_future[future]] = ray.get(future)
                except BaseException:
                    _cancel_ray_futures(
                        pending,
                        operation=operation,
                        rank=self._rank,
                    )
                    self._kill_ray_actors()
                    raise
        return [completed[index] for index in range(len(values))]

    def _entry_for_seed(self, seed: int) -> tuple[int, dict[str, Any]]:
        for index, entry in enumerate(self._schedule):
            if int(entry["seed"]) == seed:
                return index, entry
        raise ValueError(f"RoboTwin reset seed {seed} is not in reset_schedule")

    def _consume_entry(self, env_idx: int, index: int) -> dict[str, Any]:
        entry = self._schedule[index]
        self._next_schedule_indices[env_idx] = (index + self._schedule_stride) % len(
            self._schedule
        )
        self._current_seeds[env_idx] = int(entry["seed"])
        return entry

    def reset(self, env_idx=None, reset_state_ids=None):
        if env_idx is not None:
            raise NotImplementedError("Partial RoboTwin Ray reset is not supported")
        if reset_state_ids is None:
            indices = list(self._next_schedule_indices)
        else:
            requested = np.asarray(reset_state_ids, dtype=np.int64).reshape(-1)
            if requested.shape != (self.num_envs,):
                raise ValueError(
                    "RoboTwin reset_state_ids must contain one seed per actor"
                )
            indices = [self._entry_for_seed(int(seed))[0] for seed in requested]
        entries = [
            self._consume_entry(env_index, index)
            for env_index, index in enumerate(indices)
        ]
        observations = self._reset_actors(entries)
        used_seeds = [int(entry["seed"]) for entry in entries]
        self._latest_observations = list(observations)
        return _merge_observations(observations), {
            "used_init_state_ids": used_seeds,
            "reset_events": [
                {"env_idx": env_index, "reset_id": seed, "source": "reset"}
                for env_index, seed in enumerate(used_seeds)
            ],
        }

    def chunk_step(
        self,
        chunk_actions,
        observation_mode: str,
        *,
        is_skip=None,
        autoreset: bool = True,
    ):
        if observation_mode != "last":
            raise NotImplementedError(
                "Native RoboTwin currently supports observation_mode='last' only"
            )
        if any(seed is None for seed in self._current_seeds):
            raise RuntimeError("Every RoboTwin actor must be reset before chunk_step")
        actions = (
            chunk_actions.detach().cpu().float().numpy()
            if isinstance(chunk_actions, torch.Tensor)
            else np.asarray(chunk_actions, dtype=np.float32)
        )
        if (
            actions.ndim != 3
            or actions.shape[0] != self.num_envs
            or actions.shape[2] != 14
        ):
            raise ValueError(
                f"Expected RoboTwin actions [{self.num_envs}, N, 14], got {actions.shape}"
            )
        requested_steps = int(actions.shape[1])
        if is_skip is None:
            skip_mask = np.zeros(self.num_envs, dtype=bool)
        else:
            skip_mask = (
                is_skip.detach().cpu().numpy().astype(bool, copy=False)
                if isinstance(is_skip, torch.Tensor)
                else np.asarray(is_skip, dtype=bool)
            ).reshape(-1)
            if skip_mask.shape != (self.num_envs,):
                raise ValueError(
                    f"RoboTwin is_skip must have shape ({self.num_envs},), "
                    f"got {skip_mask.shape}"
                )
        autoreset_entries = [
            self._schedule[index] for index in self._next_schedule_indices
        ]
        active_indices = [
            env_index for env_index in range(self.num_envs) if not skip_mask[env_index]
        ]
        active_results = self._resolve(
            [
                self._call_chunk_step(
                    env_index=env_index,
                    actions=actions[env_index],
                    autoreset_entry=autoreset_entries[env_index],
                    autoreset=autoreset,
                )
                for env_index in active_indices
            ],
            "chunk-step",
        )
        results = dict(zip(active_indices, active_results, strict=True))
        next_observations: list[dict[str, Any] | None] = [None] * self.num_envs
        padded_rewards = np.zeros((self.num_envs, requested_steps), dtype=np.float32)
        padded_terminations = np.zeros((self.num_envs, requested_steps), dtype=bool)
        padded_truncations = np.zeros((self.num_envs, requested_steps), dtype=bool)
        actor_infos = [
            [
                {
                    "trace_by_env": [None],
                    "vector_env_info": {},
                    "used_init_state_ids_after_dones": [None],
                    "reset_events": [],
                }
                for _ in range(requested_steps)
            ]
            for _ in range(self.num_envs)
        ]
        completed_seeds: dict[int, int] = {}
        terminal_observations: dict[int, dict[str, Any]] = {}
        for env_index in range(self.num_envs):
            if skip_mask[env_index]:
                observation = self._latest_observations[env_index]
                if observation is None:
                    raise RuntimeError("Skipped RoboTwin actor has no cached observation")
                next_observations[env_index] = observation
                continue
            result = results[env_index]
            rewards = np.asarray(result["rewards"], dtype=np.float32)
            terminations = np.asarray(result["terminations"], dtype=bool)
            truncations = np.asarray(result["truncations"], dtype=bool)
            executed_steps = int(rewards.shape[0])
            if not 1 <= executed_steps <= requested_steps:
                raise ValueError("Invalid RoboTwin executed-step count")
            if (
                terminations.shape != rewards.shape
                or truncations.shape != rewards.shape
            ):
                raise ValueError("RoboTwin done arrays do not match rewards")
            done = np.logical_or(terminations, truncations)
            if done[:-1].any() or (executed_steps < requested_steps and not done[-1]):
                raise ValueError("Invalid RoboTwin terminal position in action chunk")
            if len(result["infos"]) != executed_steps:
                raise ValueError("RoboTwin info count does not match executed steps")
            padded_rewards[env_index, :executed_steps] = rewards
            padded_terminations[env_index, :executed_steps] = terminations
            padded_truncations[env_index, :executed_steps] = truncations
            for step_index, step_info in enumerate(result["infos"]):
                actor_infos[env_index][step_index]["vector_env_info"] = dict(step_info)
            if bool(done[-1]) and autoreset:
                completed_seeds[env_index] = int(self._current_seeds[env_index])
                reset_entry = autoreset_entries[env_index]
                if result.get("autoreset_seed") != int(reset_entry["seed"]):
                    raise RuntimeError("RoboTwin actor autoreset seed mismatch")
                observation = result.get("autoreset_observation")
                if not isinstance(observation, dict):
                    raise TypeError(
                        "Terminal RoboTwin chunk is missing autoreset observation"
                    )
                terminal_observations[env_index] = observation
            else:
                if result.get("autoreset_observation") is not None:
                    raise RuntimeError(
                        "Nonterminal RoboTwin actor unexpectedly autoreset"
                    )
                if result.get("autoreset_seed") is not None:
                    raise RuntimeError(
                        "Nonterminal RoboTwin actor reported autoreset seed"
                    )
                observation = result.get("observation")
                if not isinstance(observation, dict):
                    raise TypeError("Nonterminal RoboTwin chunk is missing observation")
                next_observations[env_index] = observation
                self._latest_observations[env_index] = observation
        for env_index, observation in terminal_observations.items():
            reset_entry = self._consume_entry(
                env_index, self._next_schedule_indices[env_index]
            )
            next_observations[env_index] = observation
            self._latest_observations[env_index] = observation
            done_step = int(
                np.flatnonzero(
                    padded_terminations[env_index] | padded_truncations[env_index]
                )[0]
            )
            actor_infos[env_index][done_step]["used_init_state_ids_after_dones"] = [
                completed_seeds[env_index]
            ]
            actor_infos[env_index][done_step]["reset_events"] = [
                {
                    "env_idx": 0,
                    "reset_id": int(reset_entry["seed"]),
                    "source": "autoreset",
                }
            ]
        if any(observation is None for observation in next_observations):
            raise RuntimeError("RoboTwin chunk did not produce every next observation")
        infos: list[dict[str, Any]] = []
        for step_index in range(requested_steps):
            per_actor = [
                actor_infos[env_index][step_index] for env_index in range(self.num_envs)
            ]
            reset_events = []
            for env_index, info in enumerate(per_actor):
                reset_events.extend(
                    {
                        "env_idx": env_index,
                        "reset_id": int(event["reset_id"]),
                        "source": str(event["source"]),
                    }
                    for event in info["reset_events"]
                )
            infos.append({"ray_actor_info": per_actor, "reset_events": reset_events})
        return (
            [_merge_observations(next_observations)],
            torch.from_numpy(padded_rewards),
            torch.from_numpy(padded_terminations),
            torch.from_numpy(padded_truncations),
            infos,
        )

    def reset_scheduler_state_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "num_envs": self.num_envs,
            "rank": self._rank,
            "world_size": self._world_size,
            "schedule_stride": self._schedule_stride,
            "task_name": self._task_name,
            "schedule_signature": self._schedule_signature,
            "next_schedule_indices": list(self._next_schedule_indices),
        }

    def load_reset_scheduler_state_dict(self, state: Any) -> None:
        if not isinstance(state, dict):
            raise TypeError("RoboTwin reset scheduler state must be a mapping")
        expected = {
            "version": 1,
            "num_envs": self.num_envs,
            "rank": self._rank,
            "world_size": self._world_size,
            "schedule_stride": self._schedule_stride,
            "task_name": self._task_name,
            "schedule_signature": self._schedule_signature,
        }
        for key, value in expected.items():
            if state.get(key) != value:
                raise ValueError(f"RoboTwin reset scheduler mismatch for {key}")
        indices = state.get("next_schedule_indices")
        if not isinstance(indices, list) or len(indices) != self.num_envs:
            raise ValueError("RoboTwin next-schedule index count mismatch")
        parsed = [int(index) for index in indices]
        if any(not 0 <= index < len(self._schedule) for index in parsed):
            raise ValueError("RoboTwin next schedule index is out of range")
        self._next_schedule_indices = parsed
        self._current_seeds = [None] * self.num_envs
        self._latest_observations = [None] * self.num_envs

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._uses_ray and self._ray_actors_killed:
            return
        try:
            close_results = [self._call(actor, "close") for actor in self.actors]
            self._resolve(close_results, "close")
        finally:
            self._kill_ray_actors()
