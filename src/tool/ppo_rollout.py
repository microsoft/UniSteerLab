"""Small inference receipts: verify PPO inputs without changing the controller protocol."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import msgpack
import numpy as np

from src.trainer.DSRLTrainer import normalize_dsrl_observation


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


def record_ppo_receipt(root, *, observation, noise, actor_info, policy_id):
    if not policy_id:
        raise ValueError("PPO inference requires a checkpoint policy_id")
    key = decision_key(observation["state"], noise)
    receipt = {
        "policy_id": policy_id,
        "actor_update_step": int(actor_info["update_step"]),
        "deterministic": bool(actor_info["deterministic"]),
        "sampling_temperature": float(actor_info["sampling_temperature"]),
        # Existing Gaussian inference reports a mean-per-dimension density.
        "old_logprob": float(np.asarray(actor_info["log_prob"]).item()) * np.asarray(noise).size,
        "observation_sha256": observation_digest(observation),
    }
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{key}.json"
    if path.exists() and json.loads(path.read_text()) != receipt:
        raise ValueError(f"Conflicting PPO inference receipt: {key}")
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(receipt))
    temporary.replace(path)


def attach_ppo_receipts(root, trajectory_dirs):
    """Attach before model/human slicing and transport; retain receipts for callback retries."""
    for directory in trajectory_dirs:
        path = Path(directory) / "dsrl_episode.msgpack"
        if not path.exists():  # Human-only trajectories have no model decisions.
            continue
        payload = msgpack.unpackb(path.read_bytes(), raw=False)
        for step in payload["steps"]:
            key = decision_key(step["state"], step["noise_action"])
            receipt_path = Path(root) / f"{key}.json"
            if not receipt_path.is_file():
                raise FileNotFoundError(f"Missing PPO inference receipt for {path}, step={step['step_index']}: {receipt_path}")
            step["ppo"] = json.loads(receipt_path.read_text())
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(msgpack.packb(payload, use_bin_type=True))
        temporary.replace(path)


def validate_ppo_receipt(receipt, observation, *, policy_id, update_step):
    if receipt["policy_id"] != policy_id or int(receipt["actor_update_step"]) != update_step:
        raise ValueError("PPO rollout was collected by a different policy; historical replay is not supported")
    if receipt["deterministic"] or float(receipt["sampling_temperature"]) != 1.0:
        raise ValueError("PPO training requires stochastic rollout with temperature=1")
    if receipt["observation_sha256"] != observation_digest(observation):
        raise ValueError("PPO observation mismatch: reconstructed primary/wrist pixels or state differ from inference")
    if not np.isfinite(receipt["old_logprob"]):
        raise ValueError("Non-finite PPO behavior log-probability")
