from __future__ import annotations

import numpy as np


def resolve_env_time_penalty_per_step(cfg) -> float:
    penalty = float(cfg.get("env_time_penalty_per_step", 0.0))
    if penalty < 0.0:
        raise ValueError(
            "env_time_penalty_per_step must be >= 0.0, "
            f"got {penalty}"
        )
    return penalty


def apply_env_time_penalty(
    reward,
    terminations,
    is_skip,
    env_time_penalty_per_step: float,
) -> np.ndarray:
    shaped_reward = np.asarray(reward, dtype=np.float32).copy()
    if env_time_penalty_per_step == 0.0:
        return shaped_reward

    success_mask = np.asarray(terminations, dtype=bool)
    skip_mask = np.asarray(is_skip, dtype=bool)
    penalty_mask = np.logical_and(~skip_mask, ~success_mask)
    shaped_reward[penalty_mask] -= float(env_time_penalty_per_step)
    return shaped_reward
