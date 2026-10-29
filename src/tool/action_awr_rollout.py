"""Persist exact native-policy inputs/targets using the controller's existing decisions."""
from __future__ import annotations

import hashlib
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import tempfile

import msgpack
import numpy as np
import torch


RECORD_DIR = "action_awr_records"


def _json_value(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if hasattr(value, "value"):
        return value.value
    raise TypeError(type(value).__name__)


def adapter_identity(adapter):
    config = asdict(adapter.policy_config)
    fields = ("type", "input_features", "output_features", "normalization_mapping",
              "image_resolution", "chunk_size", "max_action_dim", "max_state_dim",
              "tokenizer_max_length")
    identity = {key: config.get(key) for key in fields}
    identity.update(stats=adapter.feature_stats, tokenizer=adapter.tokenizer_source)
    return hashlib.sha256(json.dumps(identity, sort_keys=True, default=_json_value).encode()).hexdigest()


def decision_key(state, source_noise):
    digest = hashlib.sha256()
    for value in (state, source_noise):
        digest.update(np.asarray(value, dtype=np.float32).reshape(-1).tobytes())
    return digest.hexdigest()


def atomic_record(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".record-", suffix=".npz")
    try:
        with os.fdopen(fd, "wb") as stream:
            np.savez_compressed(stream, **arrays)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def record_prediction(root, *, inputs, info, io_identity, checkpoint):
    key = decision_key(info["state"], info["source_noise"])
    def array(name):
        value = inputs[name]
        if value is None:
            return np.empty((0,), dtype=np.uint8)
        return value[0].detach().cpu().numpy()
    atomic_record(
        Path(root) / f"{key}.npz",
        image=array("image"), image_wrist=array("image_wrist"),
        proprio=array("proprio").reshape(-1), instruction=np.asarray(inputs["task_description"][0]),
        state=np.asarray(info["state"], dtype=np.float32).reshape(-1),
        source_noise=np.asarray(info["source_noise"], dtype=np.float32),
        action_target_norm=np.asarray(info["action_pred_norm"], dtype=np.float32),
        action_mask=np.ones(len(info["action_pred_norm"]), dtype=bool),
        io_identity=np.asarray(io_identity), checkpoint=np.asarray(str(checkpoint)),
    )
    return key


def record_path(directory, relative):
    directory = Path(directory).resolve()
    path = (directory / relative).resolve()
    if not path.is_relative_to(directory / RECORD_DIR) or path.suffix != ".npz":
        raise ValueError(f"Invalid action AWR record path: {relative}")
    return path


def attach_action_records(root, trajectory_dirs):
    for directory in trajectory_dirs:
        directory = Path(directory)
        episode_path = directory / "dsrl_episode.msgpack"
        if not episode_path.exists():
            continue  # Pure human trajectories have no model decisions.
        episode = msgpack.unpackb(episode_path.read_bytes(), raw=False)
        for step in episode["steps"]:
            key = decision_key(step["state"], step["noise_action"])
            relative = f"{RECORD_DIR}/{key}.npz"
            destination = record_path(directory, relative)
            source = Path(root) / f"{key}.npz"
            if not source.is_file():
                raise FileNotFoundError(f"Missing action AWR prediction: {source}")
            destination.parent.mkdir(exist_ok=True)
            temporary = destination.with_suffix(".tmp")
            shutil.copyfile(source, temporary)
            temporary.replace(destination)
            step["action_awr_record"] = relative
        temporary = episode_path.with_suffix(".tmp")
        temporary.write_bytes(msgpack.packb(episode, use_bin_type=True))
        temporary.replace(episode_path)


def copy_segment_record(step, source_dir, destination_dir):
    relative = step["action_awr_record"]
    destination = record_path(destination_dir, relative)
    destination.parent.mkdir(exist_ok=True)
    shutil.copyfile(record_path(source_dir, relative), destination)
