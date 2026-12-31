from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class DSRLEnvBackend(Protocol):
    """Backend contract consumed by the benchmark-neutral DSRL wrapper."""

    num_envs: int

    def reset(self, env_idx=None, reset_state_ids=None): ...

    def chunk_step(
        self,
        chunk_actions,
        observation_mode: str,
        *,
        is_skip=None,
        autoreset: bool = True,
    ): ...

    def reset_scheduler_state_dict(self) -> dict[str, Any]: ...

    def load_reset_scheduler_state_dict(self, state: Any) -> None: ...

    def close(self) -> None: ...


class DSRLEnvWrapper:
    """Stable runner-facing environment boundary with zero data transformation."""

    def __init__(self, backend: DSRLEnvBackend):
        if not isinstance(backend, DSRLEnvBackend):
            raise TypeError(
                "DSRL environment backend must implement reset, chunk_step, "
                "reset-scheduler state save/load, num_envs, and close"
            )
        num_envs = int(backend.num_envs)
        if num_envs <= 0:
            raise ValueError(f"DSRL environment num_envs must be > 0, got {num_envs}")
        self._backend = backend
        self._num_envs = num_envs

    @property
    def num_envs(self) -> int:
        return self._num_envs

    @property
    def backend_name(self) -> str:
        return type(self._backend).__name__

    def reset(self, env_idx=None, reset_state_ids=None):
        return self._backend.reset(
            env_idx=env_idx,
            reset_state_ids=reset_state_ids,
        )

    def chunk_step(
        self,
        chunk_actions,
        observation_mode: str,
        *,
        is_skip=None,
        autoreset: bool = True,
    ):
        if is_skip is None and autoreset:
            return self._backend.chunk_step(
                chunk_actions,
                observation_mode=observation_mode,
            )
        return self._backend.chunk_step(
            chunk_actions,
            observation_mode=observation_mode,
            is_skip=is_skip,
            autoreset=autoreset,
        )

    def reset_scheduler_state_dict(self) -> dict[str, Any]:
        return self._backend.reset_scheduler_state_dict()

    def load_reset_scheduler_state_dict(self, state: Any) -> None:
        self._backend.load_reset_scheduler_state_dict(state)

    def close(self) -> None:
        self._backend.close()


def wrap_dsrl_env(backend: DSRLEnvBackend) -> DSRLEnvWrapper:
    if isinstance(backend, DSRLEnvWrapper):
        return backend
    return DSRLEnvWrapper(backend)
