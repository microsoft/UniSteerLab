"""Small inference receipts: verify PPO inputs without changing the controller protocol."""
from __future__ import annotations

import hashlib

import numpy as np

from nsl_robot.contracts import normalize_dsrl_observation


def _digest(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        array = np.ascontiguousarray(array)
        digest.update(str((array.dtype.str, array.shape)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def decision_key(state, noise):
    return _digest(np.asarray(state, dtype=np.float32).reshape(-1),
                   np.asarray(noise, dtype=np.float32).reshape(-1))


def observation_digest(observation):
    obs = normalize_dsrl_observation(observation)
    return _digest(obs["pixels"], obs["state"])


def validate_ppo_receipt(receipt, observation, *, policy_id, update_step):
    if receipt["policy_id"] != policy_id or int(receipt["actor_update_step"]) != update_step:
        raise ValueError("PPO rollout was collected by a different policy; historical replay is not supported")
    if receipt["deterministic"] or float(receipt["sampling_temperature"]) != 1.0:
        raise ValueError("PPO training requires stochastic rollout with temperature=1")
    if receipt["observation_sha256"] != observation_digest(observation):
        raise ValueError("PPO observation mismatch: reconstructed primary/wrist pixels or state differ from inference")
    if not np.isfinite(receipt["old_logprob"]):
        raise ValueError("Non-finite PPO behavior log-probability")
