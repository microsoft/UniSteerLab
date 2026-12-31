"""Load consecutive controller decisions without crossing a takeover."""

from functools import partial
import json
from pathlib import Path

import msgpack
import numpy as np

from nsl_robot.dataset.ownership import control_spans, load_ownership
from nsl_robot.dataset.trajectory import load_traj_image_sequence

NSL = "dsrl_episode.msgpack"
UNISTEER = "unisteer_episode.msgpack"


def directories(root):
    root = Path(root)
    if not root.is_dir():
        raise NotADirectoryError(root)
    if any((root / name).is_file() for name in (NSL, UNISTEER, "is_human.npy", "action.npy")):
        yield root
        return
    for child in sorted(root.iterdir()):
        if not child.name.startswith(".") and not child.is_symlink() and child.is_dir():
            yield from directories(child)


def success(meta):
    if type(meta.get("success")) is not bool or type(meta.get("is_reset", False)) is not bool:
        raise ValueError("Expected boolean success and optional is_reset")
    return meta["success"] and not meta.get("is_reset", False)


def _decisions(payload, length, mask):
    steps = payload["steps"]
    indices = [d["step_index"] for d in steps]
    if not indices or payload.get("decision_indices", indices) != indices:
        raise ValueError("Missing or inconsistent decision indices")
    previous = -1
    for index in indices:
        if type(index) is not int or not previous < index < length:
            raise ValueError("Expected increasing in-range decision indices")
        if mask is not None and mask[index]:
            raise ValueError("Model decision on a human-controlled frame")
        previous = index
    return dict(zip(indices, steps, strict=True))


def _read_payload(path, require_id):
    paths = [path / name for name in (NSL, UNISTEER) if (path / name).is_file()]
    if len(paths) != 1:
        raise ValueError(f"Expected one model episode sidecar in {path}")
    payload = msgpack.unpackb(paths[0].read_bytes(), raw=False)
    if require_id and paths[0].name == NSL and not payload.get("request_id"):
        raise ValueError("Each NSL episode needs a unique request_id")
    return payload


def _model_steps(decisions, main, wrist, start, end):
    if start and start not in decisions:
        raise ValueError("Expected a fresh decision when returning control to the model")
    steps = []
    for frame in range(start, end):
        if frame not in decisions:
            continue
        record = decisions[frame]
        pixels = np.concatenate([main[frame], wrist[frame]]).transpose(1, 2, 0)
        steps.append(
            dict(
                observation=dict(pixels=pixels, state=record["state"]),
                noise_action=record["noise_action"],
                ppo=record.get("ppo"),
            )
        )
    if not steps:
        raise ValueError("Missing decisions for model-controlled frames")
    return steps


def _human_only(path, mask, meta):
    if mask is None:
        return meta.get("human_collect") is True and not (path / NSL).is_file()
    if not mask.all():
        return False
    if (path / UNISTEER).is_file() or (path / NSL).is_file():
        payload = _read_payload(path, require_id=False)
        if payload["steps"] or payload.get("decision_indices"):
            raise ValueError("Unexpected model decisions on an all-human trajectory")
    return True


def _segments(path, mask, *, single, image_size):
    main = load_traj_image_sequence(path, "primary", image_size=image_size)
    wrist = load_traj_image_sequence(path, "wrist", image_size=image_size)
    if main.shape != wrist.shape or (mask is not None and len(main) != len(mask)):
        raise ValueError("Camera frames and ownership must align")
    spans = control_spans(mask) if mask is not None else [(False, 0, len(main))]
    if single and len(spans) > 1:
        raise ValueError("Use load_episodes for mixed trajectories")
    return main, wrist, spans


def _segment_id(episode_id, spans, index):
    return episode_id if len(spans) == 1 else f"{episode_id}:seg{index:03d}"


def _split(path, spans, model_steps, outcome, human_loader, episode_id):
    episodes = []
    for i, (human, start, end) in enumerate(spans):
        if human:
            if human_loader is None:
                continue
            episode = human_loader(path, (start, end))
        else:
            episode = dict(steps=model_steps(start, end), success=outcome and i == len(spans) - 1)
        episode["episode_id"] = _segment_id(episode_id, spans, i)
        episodes.append(episode)
    return episodes


def controller_episodes(
    path, human_loader=None, *, single=False, require_id=False, image_size=(224, 224)
):
    meta = json.loads((path / "meta.json").read_text())
    outcome = success(meta)
    mask = load_ownership(path, required=(path / UNISTEER).is_file())
    if _human_only(path, mask, meta):
        return [human_loader(path, None)] if human_loader and outcome else []
    payload = _read_payload(path, require_id)
    main, wrist, spans = _segments(path, mask, single=single, image_size=image_size)
    decisions = _decisions(payload, len(main), mask)
    steps = partial(_model_steps, decisions, main, wrist)
    episode_id = str(payload.get("request_id") or path.name)
    return _split(path, spans, steps, outcome, human_loader, episode_id)
