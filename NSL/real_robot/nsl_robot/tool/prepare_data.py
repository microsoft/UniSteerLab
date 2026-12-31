"""Prepare numbered UniSteer camera frames for memory-mapped training."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image


def frame_dir(directory, camera):
    return Path(directory) / "images" / f"{camera}_image_crop"


def robot_length(directory):
    actions = np.load(directory / "action.npy", mmap_mode="r")
    if actions.ndim != 2 or not len(actions):
        raise ValueError(f"Expected nonempty action matrix under {directory}")
    return len(actions)


def _read_frame(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB")).transpose(2, 0, 1)


def prepare_camera(directory, camera, *, output=None):
    output = output or directory / f"{camera}.npy"
    if output.is_file():
        return False
    folder = frame_dir(directory, camera)
    frames = sorted(folder.glob("*.jpg"), key=lambda p: int(p.stem))
    if not frames:
        raise FileNotFoundError(f"Missing {output} or numbered JPEG frames in {folder}")
    if len(frames) != robot_length(directory) or len({int(p.stem) for p in frames}) != len(frames):
        raise ValueError(f"Expected one distinct camera frame per action in {folder}")
    with TemporaryDirectory(dir=directory) as tmp:
        path = Path(tmp) / output.name
        first = _read_frame(frames[0])
        data = np.lib.format.open_memmap(path, "w+", np.uint8, (len(frames), *first.shape))
        data[0] = first
        for index, frame in enumerate(frames[1:], 1):
            pixels = _read_frame(frame)
            if pixels.shape != first.shape:
                raise ValueError(f"Camera resolution changed at {frame}")
            data[index] = pixels
        data.flush()
        del data
        path.replace(output)
    return True


def matching_crop(array_path, size):
    """Use saved policy crops when an older recorder also stored full sensor frames."""
    directory, camera = array_path.parent, array_path.stem
    target = directory / f".{camera}_crop_{size[0]}x{size[1]}.npy"
    if target.is_file():
        return target
    sample = next(frame_dir(directory, camera).glob("*.jpg"), None)
    if sample is None:
        return None
    with Image.open(sample) as image:
        if image.size != tuple(reversed(size)):
            return None
    prepare_camera(directory, camera, output=target)
    return target


def prepare_data(data_root):
    root = Path(data_root).expanduser()
    dirs = (
        [root]
        if (root / "action.npy").is_file()
        else sorted(
            p for p in root.iterdir() if not p.is_symlink() and (p / "action.npy").is_file()
        )
    )
    if not dirs:
        raise ValueError(f"No trajectories under {root}")
    converted = sum(prepare_camera(p, camera) for p in dirs for camera in ("primary", "wrist"))
    return dict(
        trajectories=len(dirs), converted_arrays=converted, reused_arrays=2 * len(dirs) - converted
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    print(prepare_data(parser.parse_args().data_root))
