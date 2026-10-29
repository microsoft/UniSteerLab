from __future__ import annotations

import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm


DEFAULT_COPY_FILES = (
    "action.npy",
    "left_arm_poseuler_arm.npy",
    "left_arm_joint_status.npy",
    "gripper_ctrl.npy",
    "gripper_ctrl_smooth.npy",
    "task_instruction.txt",
    "is_human.npy",
    "dsrl_episode.msgpack",
)

DEFAULT_OPTIONAL_MEDIA = (
    "base.mp4",
    "wrist.mp4",
)

REQUIRED_OUTPUT_FILES = (
    "primary.npy",
    "wrist.npy",
    "action.npy",
    "meta.json",
)


def _sorted_frame_paths(image_dir: Path) -> list[Path]:
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Missing image directory: {image_dir}")

    def key_fn(path: Path) -> tuple[int, str]:
        stem = path.stem
        try:
            return (int(stem), stem)
        except ValueError:
            return (10**18, stem)

    frame_paths = sorted(
        [p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}],
        key=key_fn,
    )
    if not frame_paths:
        raise ValueError(f"No image frames found in {image_dir}")
    return frame_paths


def _load_rgb_tchw_uint8(frame_paths: list[Path]) -> np.ndarray:
    sample = np.asarray(Image.open(frame_paths[0]).convert("RGB"), dtype=np.uint8)
    if sample.ndim != 3 or sample.shape[2] != 3:
        raise ValueError(f"Expected HWC RGB frame, got shape={list(sample.shape)} from {frame_paths[0]}")
    height, width, _ = sample.shape
    stacked = np.empty((len(frame_paths), 3, height, width), dtype=np.uint8)
    stacked[0] = np.transpose(sample, (2, 0, 1))
    for idx, frame_path in enumerate(frame_paths[1:], start=1):
        rgb = np.asarray(Image.open(frame_path).convert("RGB"), dtype=np.uint8)
        if rgb.shape != sample.shape:
            raise ValueError(
                f"Frame shape mismatch in {frame_path}: expected {list(sample.shape)}, got {list(rgb.shape)}"
            )
        stacked[idx] = np.transpose(rgb, (2, 0, 1))
    return stacked


def _copy_if_exists(src: Path, dst: Path) -> None:
    if src.exists():
        shutil.copy2(src, dst)


def _load_meta(meta_path: Path) -> dict:
    if not meta_path.is_file():
        return {}
    with meta_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected dict metadata in {meta_path}")
    return data


def _write_json_atomic(path: Path, payload: dict) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    tmp_path.replace(path)


def _write_npy_atomic(path: Path, array: np.ndarray) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("wb") as f:
        np.save(f, array, allow_pickle=False)
    tmp_path.replace(path)


def _build_meta(*, src_meta: dict, num_steps: int, source_traj: Path) -> dict:
    meta = dict(src_meta)
    meta.update(
        {
            "storage_version": 2,
            "image_layout": "TCHW",
            "image_size": 224,
            "image_dtype": "uint8",
            "image_color_order": "RGB",
            "primary_source": "images/primary_image_crop",
            "wrist_source": "images/wrist_image_crop",
            "trainpack_generated_from": str(source_traj),
            "num_images_saved": int(num_steps),
            "num_wrist_images_saved": int(num_steps),
            "num_actions_saved": int(num_steps),
        }
    )
    return meta


def _traj_complete(dst_traj: Path) -> bool:
    return all((dst_traj / name).is_file() for name in REQUIRED_OUTPUT_FILES)


def _convert_one_traj(src_traj: str, dst_root: str, copy_videos: bool, skip_existing: bool) -> tuple[str, str]:
    traj_dir = Path(src_traj)
    dst_traj = Path(dst_root) / traj_dir.name
    dst_traj.mkdir(parents=True, exist_ok=True)

    if skip_existing and _traj_complete(dst_traj):
        return traj_dir.name, "skipped"

    primary_frames = _sorted_frame_paths(traj_dir / "images" / "primary_image_crop")
    wrist_frames = _sorted_frame_paths(traj_dir / "images" / "wrist_image_crop")
    if len(primary_frames) != len(wrist_frames):
        raise ValueError(
            f"Primary/wrist frame count mismatch in {traj_dir}: {len(primary_frames)} vs {len(wrist_frames)}"
        )

    action_path = traj_dir / "action.npy"
    if not action_path.is_file():
        raise FileNotFoundError(f"Missing action.npy in {traj_dir}")
    action = np.load(action_path)
    num_steps = int(action.shape[0])
    if len(primary_frames) != num_steps:
        raise ValueError(
            f"Frame/action count mismatch in {traj_dir}: frames={len(primary_frames)} action_steps={num_steps}"
        )

    _write_npy_atomic(dst_traj / "primary.npy", _load_rgb_tchw_uint8(primary_frames))
    _write_npy_atomic(dst_traj / "wrist.npy", _load_rgb_tchw_uint8(wrist_frames))

    for rel_name in DEFAULT_COPY_FILES:
        _copy_if_exists(traj_dir / rel_name, dst_traj / rel_name)
    if copy_videos:
        for rel_name in DEFAULT_OPTIONAL_MEDIA:
            _copy_if_exists(traj_dir / rel_name, dst_traj / rel_name)

    src_meta = _load_meta(traj_dir / "meta.json")
    _write_json_atomic(dst_traj / "meta.json", _build_meta(src_meta=src_meta, num_steps=num_steps, source_traj=traj_dir))
    return traj_dir.name, "converted"


def convert_rollout(
    *,
    src_root: Path,
    dst_root: Path,
    copy_videos: bool,
    skip_existing: bool,
    workers: int,
) -> tuple[int, int]:
    traj_dirs = sorted([p for p in src_root.iterdir() if p.is_dir() and p.name.startswith("traj_")])
    if not traj_dirs:
        raise ValueError(f"No trajectory directories found under {src_root}")

    dst_root.mkdir(parents=True, exist_ok=True)
    converted = 0
    skipped = 0

    if workers <= 1:
        for traj_dir in tqdm(traj_dirs, desc="pack trajectories"):
            _, status = _convert_one_traj(str(traj_dir), str(dst_root), copy_videos, skip_existing)
            if status == "converted":
                converted += 1
            else:
                skipped += 1
        return converted, skipped

    futures = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for traj_dir in traj_dirs:
            futures.append(
                executor.submit(
                    _convert_one_traj,
                    str(traj_dir),
                    str(dst_root),
                    copy_videos,
                    skip_existing,
                )
            )
        for future in tqdm(as_completed(futures), total=len(futures), desc="pack trajectories"):
            _, status = future.result()
            if status == "converted":
                converted += 1
            else:
                skipped += 1
    return converted, skipped


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pack crop-image rollout into trajectory-local TCHW trainpack arrays.")
    parser.add_argument("--src_root", type=Path, required=True)
    parser.add_argument("--dst_root", type=Path, required=True)
    parser.add_argument("--copy_videos", action="store_true")
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    converted, skipped = convert_rollout(
        src_root=args.src_root.expanduser().resolve(),
        dst_root=args.dst_root.expanduser().resolve(),
        copy_videos=bool(args.copy_videos),
        skip_existing=bool(args.skip_existing),
        workers=max(int(args.workers), 1),
    )
    print(f"converted={converted} skipped={skipped}")


if __name__ == "__main__":
    main()
