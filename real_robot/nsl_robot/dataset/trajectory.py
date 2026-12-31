"""Raw NPY trajectory and camera I/O. Values retain collector/controller units."""

from collections import OrderedDict
import json
from pathlib import Path
import threading
from typing import Tuple

import numpy as np
from loguru import logger

from nsl_robot.dataset.ownership import control_spans, load_ownership
from nsl_robot.tool.prepare_data import frame_dir, matching_crop, prepare_camera


def _load_gripper_series(path: Path) -> np.ndarray:
    values = np.load(path)
    if values.ndim == 2 and values.shape[1] > 1:
        return values[:, -1].astype(np.float32)
    return values.reshape(-1).astype(np.float32)


def load_traj_proprio_action(
    traj_dir: Path | str, *, use_gripper_master: bool
) -> Tuple[np.ndarray, np.ndarray]:
    traj = Path(traj_dir)

    proprio, action = _load_robot_arrays(traj)
    action = _apply_action_gripper(traj, action, use_gripper_master=use_gripper_master)
    proprio = _append_proprio_gripper(traj, proprio, action)

    if proprio.shape[0] != action.shape[0]:
        raise ValueError(
            f"Proprio / action length mismatch under {traj}: {proprio.shape[0]} vs {action.shape[0]}"
        )

    return (
        np.ascontiguousarray(proprio.astype(np.float32, copy=False)),
        np.ascontiguousarray(action.astype(np.float32, copy=False)),
    )


def resolve_traj_image_array_name(image_key: str | None) -> str:
    raw_key = str(image_key or "").strip().lower()
    if "primary" in raw_key:
        return "primary.npy"
    if "wrist" in raw_key:
        return "wrist.npy"
    raise ValueError(
        f"Could not map image_key={image_key!r} to a trajectory image array. "
        "Expected a key containing 'primary' or 'wrist'."
    )


def resolve_traj_image_array_path(traj_dir: Path | str, image_key: str | None) -> Path:
    return Path(traj_dir) / resolve_traj_image_array_name(image_key)


def validate_traj_image_array(array: np.ndarray, *, path: Path) -> None:
    if array.ndim != 4:
        raise ValueError(f"Expected image array rank 4 at {path}, got shape={list(array.shape)}")
    if array.shape[1] != 3 and array.shape[-1] != 3:
        raise ValueError(
            f"Expected TCHW or THWC image array with channel dim=3 at {path}, got shape={list(array.shape)}"
        )
    if array.dtype != np.uint8:
        raise ValueError(f"Expected uint8 image array at {path}, got dtype={array.dtype}")


def load_traj_image_sequence(
    traj_dir: Path | str, image_key: str | None, *, mmap_mode: str = "r", image_size=(224, 224)
) -> np.ndarray:
    array_path = resolve_traj_image_array_path(traj_dir, image_key)
    if not array_path.is_file():
        prepare_camera(array_path.parent, array_path.stem)
    array = np.load(array_path, mmap_mode=mmap_mode)
    validate_traj_image_array(array, path=array_path)
    sequence = array if array.shape[1] == 3 else np.moveaxis(array, -1, 1)
    if sequence.shape[2:] != tuple(image_size):
        crop_path = matching_crop(array_path, image_size)
        if crop_path is not None:
            crops = np.load(crop_path, mmap_mode=mmap_mode)
            validate_traj_image_array(crops, path=crop_path)
            if crops.shape != (len(sequence), 3, *image_size):
                raise ValueError(f"Crop cache does not match the recording in {array_path.parent}")
            return crops
    return sequence


def get_traj_num_steps(traj_dir: Path | str, image_key: str | None) -> int:
    return int(load_traj_image_sequence(traj_dir, image_key).shape[0])


class TrajectoryImageArrayCache:
    def __init__(self, *, enabled: bool, max_trajs: int):
        self.enabled = bool(enabled)
        self.max_trajs = int(max_trajs)
        if self.max_trajs < 0:
            raise ValueError("image cache max_trajs must be >= 0")
        self._cache: OrderedDict[str, dict[str, np.ndarray]] = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def _root_key(traj_dir: Path | str) -> str:
        return str(Path(traj_dir))

    def get_sequence(self, traj_dir: Path | str, image_key: str | None) -> np.ndarray:
        root_key = self._root_key(traj_dir)
        cache_key = str(image_key)
        if self.enabled:
            with self._lock:
                traj_cache = self._cache.get(root_key)
                if traj_cache is not None:
                    cached = traj_cache.get(cache_key)
                    if cached is not None:
                        self._cache.move_to_end(root_key)
                        return cached

        array = load_traj_image_sequence(root_key, image_key)
        if not self.enabled:
            return array

        with self._lock:
            traj_cache = self._cache.get(root_key)
            if traj_cache is None:
                traj_cache = {}
                self._cache[root_key] = traj_cache
            else:
                self._cache.move_to_end(root_key)

            cached = traj_cache.get(cache_key)
            if cached is not None:
                return cached

            traj_cache[cache_key] = array
            if self.max_trajs > 0 and len(self._cache) > self.max_trajs:
                self._cache.popitem(last=False)
        return array

    def get_frame(
        self, traj_dir: Path | str, image_key: str | None, step_index: int, *, copy: bool = True
    ) -> np.ndarray:
        array = self.get_sequence(traj_dir, image_key)
        idx = int(step_index)
        if idx < 0 or idx >= int(array.shape[0]):
            raise IndexError(
                f"step_index out of range for {traj_dir}: step_index={idx}, num_steps={int(array.shape[0])}"
            )
        return np.array(array[idx], dtype=np.uint8, copy=copy)


def load_traj_image_frame_chw_uint8(
    traj_dir: Path | str, image_key: str | None, step_index: int
) -> np.ndarray:
    array = load_traj_image_sequence(traj_dir, image_key)
    idx = int(step_index)
    if idx < 0 or idx >= int(array.shape[0]):
        raise IndexError(
            f"step_index out of range for {traj_dir}: step_index={idx}, num_steps={int(array.shape[0])}"
        )
    return np.array(array[idx], dtype=np.uint8, copy=True)


def chw_uint8_to_hwc_uint8(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image, dtype=np.uint8)
    if arr.ndim != 3 or int(arr.shape[0]) != 3:
        raise ValueError(f"Expected CHW uint8 image with shape [3,H,W], got {list(arr.shape)}")
    return np.ascontiguousarray(np.transpose(arr, (1, 2, 0)))


def is_trajectory_dir(path: Path) -> bool:
    return (path / "action.npy").is_file() and (
        (path / "primary.npy").is_file() or frame_dir(path, "primary").is_dir()
    )


def load_camera_frames(traj_dir, *, step_index, image_key, wrist_key, image_cache=None):
    """Read copied CHW uint8 frames; an absent optional wrist stays None."""

    def frame(key):
        if image_cache is None:
            return load_traj_image_frame_chw_uint8(traj_dir, key, step_index)
        return image_cache.get_frame(traj_dir, key, step_index, copy=True)

    primary = frame(image_key)
    wrist = None
    if wrist_key and (
        resolve_traj_image_array_path(traj_dir, wrist_key).is_file()
        or frame_dir(traj_dir, "wrist").is_dir()
    ):
        wrist = frame(wrist_key)
    return primary, wrist


def load_raw_observation(
    *,
    traj_dir,
    step_index,
    proprio_series,
    image_key,
    wrist_key,
    task_description,
    image_cache=None,
):
    """Raw physical state and pixels shared by online services and inverse."""
    if step_index < 0 or step_index >= proprio_series.shape[0]:
        raise IndexError(
            f"step_index out of range for {traj_dir}: step_index={step_index}, num_steps={proprio_series.shape[0]}"
        )
    image, wrist_image = load_camera_frames(
        traj_dir,
        step_index=step_index,
        image_key=image_key,
        wrist_key=wrist_key,
        image_cache=image_cache,
    )
    return {
        "image": image,
        "image_wrist": wrist_image,
        "proprio": proprio_series[step_index].astype(np.float32).copy(),
        "task_description": task_description,
    }


def _load_robot_arrays(traj):
    proprio_file = traj / "left_arm_poseuler_arm.npy"
    if not proprio_file.exists():
        proprio_file = traj / "proprio.npy"
    if not proprio_file.exists():
        raise FileNotFoundError(f"Missing proprio file under {traj}")
    proprio = np.load(proprio_file).astype(np.float32)
    if proprio.ndim != 2:
        raise ValueError(f"Unexpected proprio shape in {proprio_file}: {list(proprio.shape)}")

    action_file = traj / "action.npy"
    if not action_file.exists():
        raise FileNotFoundError(f"Missing action.npy under {traj}")
    action = np.load(action_file).astype(np.float32)
    if action.ndim != 2:
        raise ValueError(f"Unexpected action shape in {action_file}: {list(action.shape)}")

    return proprio, action


def _apply_action_gripper(traj, action, *, use_gripper_master):
    joint_file = traj / "left_arm_joint_status.npy"
    action_gripper_file = traj / (
        "gripper_ctrl_smooth.npy" if use_gripper_master else "left_arm_joint_status.npy"
    )
    if use_gripper_master and (not action_gripper_file.exists()) and joint_file.exists():
        logger.warning(
            f"[use_gripper_master] missing {action_gripper_file.name} in {traj}, fallback to {joint_file.name}"
        )
        action_gripper_file = joint_file

    if action_gripper_file.exists():
        gr_abs = _load_gripper_series(action_gripper_file)
        if gr_abs.shape[0] != action.shape[0]:
            raise ValueError(
                f"Gripper / action length mismatch under {traj}: {gr_abs.shape[0]} vs {action.shape[0]}"
            )
        action = action.copy()
        action[:, -1] = gr_abs

    return action


def _append_proprio_gripper(traj, proprio, action):
    joint_file = traj / "left_arm_joint_status.npy"
    if proprio.shape[1] == 6:
        if joint_file.exists():
            gr_col = _load_gripper_series(joint_file).reshape(-1, 1)
            if gr_col.shape[0] != proprio.shape[0]:
                raise ValueError(
                    f"Gripper / proprio length mismatch under {traj}: {gr_col.shape[0]} vs {proprio.shape[0]}"
                )
            proprio = np.hstack([proprio, gr_col])
        else:
            if action.shape[0] != proprio.shape[0]:
                raise ValueError(
                    f"Action / proprio length mismatch under {traj}: {action.shape[0]} vs {proprio.shape[0]}"
                )
            proprio = np.hstack([proprio, action[:, [-1]]])
            proprio[1:, -1] = proprio[:-1, -1]

    return proprio


def load_task_description(traj_dir: Path, payload) -> str:
    txt = traj_dir / "task_instruction.txt"
    if txt.exists():
        task = txt.read_text(encoding="utf-8").strip()
        if task:
            return task
    task = str(payload.get("task", "")).strip()
    if task:
        return task
    raise FileNotFoundError(f"Could not find task instruction under {traj_dir}")


def _camera(directory, key, steps):
    images = load_traj_image_sequence(directory, key)
    if len(images) != steps:
        raise ValueError(f"Action / {key} length mismatch in {directory}: {steps} vs {len(images)}")
    return images


def _takeover_region(mask, span, *, is_reset):
    if mask is None or mask.all() or (True, *span) not in control_spans(mask):
        raise ValueError("Expected a complete human takeover in a mixed trajectory")
    # Only the last segment inherits a reset from the controller.
    if is_reset and span[1] == len(mask):
        raise ValueError("A reset cannot end a human demonstration")
    return slice(*span)


def load_demo(cfg, directory, *, span=None):
    meta = json.loads((directory / "meta.json").read_text())
    mask = load_ownership(directory)
    region = slice(None)
    if span is not None:
        region = _takeover_region(mask, span, is_reset=meta.get("is_reset", False))
    elif mask is not None:
        if not mask.all():
            raise ValueError("Human demonstrations must contain only human-controlled frames")
    elif meta.get("human_collect") is not True:
        raise ValueError(f"Expected human_collect=true in {directory}")
    instruction = load_task_description(directory, meta)
    data = cfg.data.finetune
    proprio, action = load_traj_proprio_action(
        directory, use_gripper_master=bool(data.get("use_gripper_master", False))
    )
    main = _camera(directory, data.image_key, len(action))
    wrist = _camera(directory, data.wrist_key, len(action)) if data.get("wrist_key") else None
    return (
        instruction,
        proprio[region],
        action[region],
        main[region],
        None if wrist is None else wrist[region],
    )
