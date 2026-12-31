"""Frame ownership and control boundaries in recorded robot trajectories."""

import numpy as np

from nsl_robot.tool.prepare_data import robot_length


def load_ownership(directory, *, required=False):
    path = directory / "is_human.npy"
    if not required and not path.exists():
        return None
    mask = np.load(path, allow_pickle=False)
    if mask.ndim == 2 and mask.shape[1] == 1:
        mask = mask[:, 0]
    if mask.shape != (robot_length(directory),) or mask.dtype.kind not in "biuf":
        raise ValueError(f"Expected one is_human.npy flag per action in {directory}")
    if not np.isin(mask, [0, 1]).all():
        raise ValueError("is_human.npy must contain only boolean or 0/1 values")
    return mask.astype(bool)


def control_spans(mask):
    boundaries = np.flatnonzero(mask[1:] != mask[:-1]) + 1
    edges = [0, *boundaries.tolist(), len(mask)]
    return [(bool(mask[start]), start, end) for start, end in zip(edges, edges[1:])]


def has_demonstration(directory):
    mask = load_ownership(directory)
    return mask is None or bool(mask.any())
