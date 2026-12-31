"""Physical actions and decision observations for one human segment."""

import numpy as np
import torch

from nsl_robot.dataset.normalization import DatasetNormalizer
from nsl_robot.dataset.trajectory import load_demo
from nsl_robot.dataset.windows import action_window_indices


def decision_windows(cfg, length):
    data = cfg.data.finetune
    stride = int(cfg.control_replan_interval)
    if stride < 1:
        raise ValueError("control_replan_interval must be positive")
    windows, _ = action_window_indices(
        length,
        action_future_size=cfg.horizon_steps,
        min_valid_state=data.get("min_valid_state", 1),
        min_valid_action=min(length, data.get("min_valid_action", 1)),
        decision_stride=stride,
    )
    return windows


def read_demo(cfg, directory, span):
    """Keep every executed action but only the camera and pose samples used for inversion."""
    task, proprio, action, main, wrist = load_demo(cfg, directory, span=span)
    indices = decision_windows(cfg, len(action))[:, 0].copy()
    samples = {
        "indices": indices,
        "action": action,
        "proprio": proprio[indices],
        "primary": main[indices],
    }
    if wrist is not None:
        samples["wrist"] = wrist[indices]
    return {"episode_id": "human:" + directory.name, "task": task, "samples": samples}


def demo_views(cfg, demo):
    samples = demo["samples"]
    action = samples["action"]
    windows = decision_windows(cfg, len(action))
    normalizer = DatasetNormalizer.from_config(cfg.data.finetune)
    wrist = samples.get("wrist")
    for i, indices in enumerate(windows):
        yield {
            "image_t": torch.from_numpy(samples["primary"][i : i + 1]),
            "wrist_t": None if wrist is None else torch.from_numpy(wrist[i : i + 1]),
            "proprio_t": torch.from_numpy(samples["proprio"][i].reshape(1, 1, -1)),
            "task": [demo["task"]],
            "action_norm": normalizer.normalize(action[indices], norm_key="action").astype(
                np.float32
            ),
        }
