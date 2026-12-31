"""Datasets compose trajectory I/O, windows, normalization and augmentation."""

import json
import os
from pathlib import Path
import pickle
import random
import tempfile
from typing import List

from einops import rearrange
from loguru import logger
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from nsl_robot.dataset.normalization import DatasetNormalizer
from nsl_robot.dataset.sampling import optional_mix_weights
from nsl_robot.dataset.trajectory import (
    TrajectoryImageArrayCache,
    get_traj_num_steps,
    is_trajectory_dir,
    load_traj_proprio_action,
)
from nsl_robot.dataset.ownership import has_demonstration, load_ownership
from nsl_robot.dataset.windows import demonstration_windows
from nsl_robot.utils.sft_image_aug import apply_sft_image_aug, build_sft_lighting_aug


class FinetuneDataset(torch.utils.data.IterableDataset):
    """V2 dataset with index-based windowing and masking support."""

    def __init__(self, config, train=True, num_workers=4):

        self._configure_data(config)
        self._configure_roots(config)
        self.metadata = self._load_metadata(train)

        self.normalizer = DatasetNormalizer.for_training(config, self.metadata, train=train)

        self.root_sample_counts = self._compute_root_sample_counts()
        self._validate_data_mix_sample_counts()
        self.weights = self._metadata_sampling_weights()
        self._log_data_summary()

        self._traj_meta_cache = {}
        self._active_traj_dirs = []
        self._rebuild_traj_meta_cache()

        logger.info("Normalization stats ready\n" + self.normalizer.normalization_summary_str())

    def _configure_data(self, config):
        self.debug = getattr(config, "debug", False)
        self.proprio_type = config.proprio_type
        self.action_type = config.action_type

        if self.proprio_type != "poseulerg":
            raise ValueError("Expected poseulerg proprioception")
        self.proprio_key = "proprio"

        self.wrist_key = config.wrist_key
        self.image_key = config.image_key
        self.force_regenerate = config.force_regenerate_meta
        self.plot_hist = config.plot_hist

        self.action_future_size = config.action_future_size
        self.state_hist_size = config.state_hist_size

        self.decision_stride = int(getattr(config, "decision_stride", 1))
        assert self.decision_stride >= 1

        self.min_valid_action = max(1, getattr(config, "min_valid_action", 1))
        self.min_valid_state = max(1, getattr(config, "min_valid_state", 1))

        assert self.action_future_size >= 1
        assert self.state_hist_size >= 1

        self.extension = getattr(config, "extension", "jpg")
        # If True:
        # - action last dim uses gripper_ctrl.npy as the "master" source (overrides action last dim)
        # - proprio gripper dim (when appended) still uses left_arm_joint_status.npy
        self.use_gripper_master = bool(getattr(config, "use_gripper_master", False))

        self.use_img_aug = bool(getattr(config, "use_img_aug", True))
        self.lighting_aug = build_sft_lighting_aug(getattr(config, "lighting_aug", None))
        self.enable_image_cache = bool(getattr(config, "enable_image_cache", False))
        self.image_cache_max_trajs = int(getattr(config, "image_cache_max_trajs", 0))
        if self.image_cache_max_trajs < 0:
            raise ValueError("image_cache_max_trajs must be >= 0")
        self._image_sequence_cache = TrajectoryImageArrayCache(
            enabled=self.enable_image_cache, max_trajs=self.image_cache_max_trajs
        )

    def _configure_roots(self, config):
        # data_path supports a single path or a list/tuple of paths
        data_path_cfg = config.data_path
        if isinstance(data_path_cfg, (str, Path)):
            self.data_paths = [Path(data_path_cfg)]
        else:
            self.data_paths = [Path(p) for p in data_path_cfg]
        if not self.data_paths:
            raise ValueError("data_path must contain at least one path")

        data_mix_weights = optional_mix_weights(
            getattr(config, "data_mix_weights", None), name="data_mix_weights"
        )
        if data_mix_weights is not None and len(data_mix_weights) != len(self.data_paths):
            raise ValueError(
                "data_mix_weights length must match data_path length: "
                f"{len(data_mix_weights)} vs {len(self.data_paths)}"
            )
        if data_mix_weights is None:
            self.data_mix_weights = None
        else:
            total_mix_weight = sum(data_mix_weights)
            self.data_mix_weights = [w / total_mix_weight for w in data_mix_weights]

        # Keep data_path as a reference to the first directory (for caching statistics, etc.)
        self.data_path = self.data_paths[0]

    def _load_metadata(self, train):
        spec = (
            f"s{self.proprio_type}_{self.state_hist_size}"
            f"_a{self.action_type}_{self.action_future_size}"
            f"_d{self.decision_stride}"
        )

        # Load metadata from all data_paths
        metadata = []
        for root_idx, data_dir in enumerate(self.data_paths):
            if train:
                meta_path = data_dir / f"metadata_train_{spec}_v4.pkl"
            else:
                meta_path = data_dir / f"metadata_val_{spec}_v4.pkl"

            if meta_path.is_file() and (not self.force_regenerate):
                logger.info(f"Loading cached metadata from {data_dir}")
                with open(meta_path, "rb") as f:
                    dir_metadata = pickle.load(f)
            else:
                logger.info(f"Generating metadata for {data_dir}...")
                dir_metadata = self._generate_metadata(
                    train, train_ratio=1.0 if train else 0.0, base_path=data_dir
                )
                # Multiple distributed workers may build the same cache on startup.
                with tempfile.NamedTemporaryFile(dir=data_dir, delete=False) as f:
                    pickle.dump(dir_metadata, f)
                os.replace(f.name, meta_path)

            data_root = self._normalize_traj_dir(data_dir)
            for meta in dir_metadata:
                meta["data_root_idx"] = root_idx
                meta["data_root"] = data_root
            metadata.extend(dir_metadata)

        return metadata

    def _log_data_summary(self):
        total_samples = sum(item["num_samples"] for item in self.metadata)

        if self.plot_hist:
            self.plot_hist_prop_action()

        logger.info(
            f"FinetuneDataset: {len(self.data_paths)} dirs, "
            f"{len(self.metadata)} trajs, {total_samples} samples, "
            f"avg {total_samples / len(self.metadata):.1f} samples/traj"
        )
        if self.data_mix_weights is not None:
            logger.info("Data mix sampling enabled\n" + self.data_mix_summary_str())
        if self.enable_image_cache:
            max_trajs = (
                self.image_cache_max_trajs if self.image_cache_max_trajs > 0 else "unbounded"
            )
            logger.info(f"Image memmap cache enabled | max_trajs={max_trajs}")

    @staticmethod
    def _normalize_traj_dir(path: Path | str) -> str:
        return str(Path(path).expanduser().resolve())

    def _rebuild_traj_meta_cache(self) -> None:
        self._traj_meta_cache = {}
        self._active_traj_dirs = []
        normalized_data_paths = []

        for meta in self.metadata:
            traj_dir = self._normalize_traj_dir(meta["traj_dir"])
            meta["traj_dir"] = traj_dir
            self._traj_meta_cache[traj_dir] = meta
            self._active_traj_dirs.append(traj_dir)

        for path in self.data_paths:
            normalized_data_paths.append(Path(self._normalize_traj_dir(path)))
        self.data_paths = normalized_data_paths
        if self.data_paths:
            self.data_path = self.data_paths[0]

    def _set_active_traj_dirs(self, traj_dirs: List[str]) -> None:
        normalized = [self._normalize_traj_dir(path) for path in traj_dirs]
        self._active_traj_dirs = normalized
        self.metadata = [self._traj_meta_cache[path] for path in normalized]
        self.root_sample_counts = self._compute_root_sample_counts()
        self._validate_data_mix_sample_counts()
        self.weights = self._metadata_sampling_weights()
        self.data_paths = [Path(path) for path in normalized]
        if self.data_paths:
            self.data_path = self.data_paths[0]

    def _compute_root_sample_counts(self) -> list[int]:
        counts = [0 for _ in self.data_paths]
        for meta in self.metadata:
            root_idx = int(meta.get("data_root_idx", -1))
            if root_idx < 0 or root_idx >= len(counts):
                if self.data_mix_weights is None:
                    continue
                raise ValueError(
                    f"Invalid data_root_idx={root_idx} in metadata for {meta.get('traj_dir')}"
                )
            counts[root_idx] += int(meta["num_samples"])
        return counts

    def _validate_data_mix_sample_counts(self) -> None:
        if self.data_mix_weights is None:
            return
        for root_idx, (path, mix_weight, sample_count) in enumerate(
            zip(self.data_paths, self.data_mix_weights, self.root_sample_counts)
        ):
            if mix_weight > 0.0 and sample_count <= 0:
                raise ValueError(
                    f"data_mix_weights[{root_idx}]={mix_weight:.6g} but data_path has no samples: {path}"
                )

    def _metadata_sampling_weights(self) -> list[float]:
        if self.data_mix_weights is None:
            return [float(item["num_samples"]) for item in self.metadata]

        weights = []
        for meta in self.metadata:
            root_idx = int(meta["data_root_idx"])
            root_samples = self.root_sample_counts[root_idx]
            if root_samples <= 0:
                weights.append(0.0)
                continue
            weights.append(
                float(self.data_mix_weights[root_idx])
                * float(meta["num_samples"])
                / float(root_samples)
            )
        return weights

    def sample_window_weight(self, meta: dict) -> float:
        if self.data_mix_weights is None:
            return 1.0
        root_idx = int(meta["data_root_idx"])
        root_samples = self.root_sample_counts[root_idx]
        if root_samples <= 0:
            return 0.0
        return float(self.data_mix_weights[root_idx]) / float(root_samples)

    def data_mix_summary_str(self) -> str:
        if self.data_mix_weights is None:
            return "  data_mix_weights=disabled"
        lines = []
        for root_idx, (path, mix_weight, sample_count) in enumerate(
            zip(self.data_paths, self.data_mix_weights, self.root_sample_counts)
        ):
            lines.append(
                f"  root[{root_idx}] weight={mix_weight:.6f} samples={sample_count} path={path}"
            )
        return "\n".join(lines)

    def update_online_replay(self, traj_dirs: List[str]) -> int:
        if not traj_dirs:
            self._set_active_traj_dirs([])
            return 0

        num_new = 0
        normalized = []
        for traj_dir in traj_dirs:
            resolved = self._normalize_traj_dir(traj_dir)
            normalized.append(resolved)
            if resolved in self._traj_meta_cache:
                continue
            meta = self._build_traj_metadata(Path(resolved))
            self._traj_meta_cache[resolved] = meta
            num_new += 1

        self._set_active_traj_dirs(normalized)
        return num_new

    def plot_hist_prop_action(self):
        proprios = [item["proprio"] for item in self.metadata]
        actions = [item["action"] for item in self.metadata]

        proprios = np.concatenate(proprios)
        actions = np.concatenate(actions)
        # proprios and actions shape: [B, 7]
        self._plot_hist_single(proprios, actions, "original_hist.png")

        normed_proprios = self.normalizer.normalize(proprios, norm_key="proprio")
        normed_actions = self.normalizer.normalize(actions, norm_key="action")
        # normed_proprios and normed_proprios shape: [B, 7]
        self._plot_hist_single(normed_proprios, normed_actions, "normalized_hist.png")

    def _plot_hist_single(self, proprios, actions, filename):
        # create a fig with figsize=(15, 6)
        plt.figure(figsize=(15, 6))

        # Plot proprios dimensions (first row)
        for dim in range(7):
            plt.subplot(2, 7, dim + 1)
            plt.hist(proprios[:, dim], bins=50, color="skyblue", alpha=0.7)
            plt.title(f"Proprio Dim {dim}")
            plt.grid(True, linestyle="--", alpha=0.5)

        # Plot actions dimensions (second row)
        for dim in range(7):
            plt.subplot(2, 7, dim + 8)  # 8-14 for second row
            plt.hist(actions[:, dim], bins=50, color="salmon", alpha=0.7)
            plt.title(f"Action Dim {dim}")
            plt.grid(True, linestyle="--", alpha=0.5)

        # Adjust layout and save
        plt.tight_layout()
        output_path = os.path.join(self.data_path, filename)
        logger.info(f"Proprio and action histogram saved to {output_path}")
        plt.savefig(output_path)
        plt.close()

    def _build_traj_metadata(self, traj: Path) -> dict:
        proprio, action = load_traj_proprio_action(traj, use_gripper_master=self.use_gripper_master)

        num_steps = get_traj_num_steps(traj, self.image_key)

        for values in (proprio, action):
            if values.shape != (num_steps, 7) or not np.isfinite(values).all():
                raise ValueError(f"Expected {num_steps} finite 7D vectors in {traj}")
        if self.wrist_key and get_traj_num_steps(traj, self.wrist_key) != num_steps:
            raise ValueError(f"Camera lengths differ in {traj}")

        ownership = load_ownership(traj)
        windows = demonstration_windows(
            num_steps, ownership,
            state_hist_size=self.state_hist_size,
            action_future_size=self.action_future_size,
            min_valid_state=self.min_valid_state,
            min_valid_action=self.min_valid_action,
            decision_stride=self.decision_stride,
        )
        state_indices, action_indices = windows["state_indices"], windows["action_indices"]
        state_mask, action_mask = windows["state_mask"], windows["action_mask"]
        image_indices = state_indices.copy()
        proprio_chunk = proprio[state_indices]
        action_chunk = action[action_indices]

        if ownership is not None:
            proprio, action = proprio[ownership], action[ownership]
            num_steps = len(action)

        instruction_file = traj / "task_instruction.txt"
        if os.path.isfile(instruction_file):
            with open(instruction_file, "r") as f:
                lang = f.read()
        elif (traj / "meta.json").is_file():
            lang = str(json.loads((traj / "meta.json").read_text()).get("task", ""))
        else:
            lang = ""

        assert state_indices.shape[0] == action_indices.shape[0]
        num_samples = state_indices.shape[0]

        return {
            "proprio": proprio,
            "action": action,
            "num_steps": num_steps,
            "num_samples": num_samples,
            "lang_instr": lang,
            "image_path": self._normalize_traj_dir(traj),
            "state_indices": state_indices,
            "state_mask": state_mask,
            "action_indices": action_indices,
            "action_mask": action_mask,
            "image_indices": image_indices,
            "proprio_chunk": proprio_chunk,
            "action_chunk": action_chunk,
            "traj_dir": self._normalize_traj_dir(traj),
        }

    def _generate_metadata(self, train=True, train_ratio=1.0, base_path=None):
        """
        Generate metadata for a given base_path.
        """

        if base_path is None:
            base_path = self.data_path

        if is_trajectory_dir(base_path):
            traj_list = [base_path]
        else:
            traj_list = sorted(
                [
                    child
                    for child in base_path.iterdir()
                    if not child.name.startswith(".") and not child.is_symlink() and is_trajectory_dir(child) and has_demonstration(child)
                ]
            )
        num_trajs = len(traj_list)
        if not num_trajs:
            raise ValueError(f"No trajectories under {base_path}")

        train_ratio_x10 = int(train_ratio * 10)

        if train:
            traj_list = [val for ind, val in enumerate(traj_list) if ind % 10 < train_ratio_x10]
        else:
            traj_list = [val for ind, val in enumerate(traj_list) if ind % 10 >= train_ratio_x10]

        logger.info(f"process {len(traj_list)}/{num_trajs} trajectories")

        metadata = []
        for traj in tqdm(traj_list):
            metadata.append(self._build_traj_metadata(traj))
        return metadata

    def _get_images(self, traj_dir, step_list, image_key):
        step_indices = np.asarray(step_list, dtype=np.int64)
        if self.debug:
            logger.info(
                f"Loading image array: {(str(Path(traj_dir)), image_key)} steps={step_list}"
            )
        raw_images = self._image_sequence_cache.get_sequence(traj_dir, image_key)
        images = torch.from_numpy(np.array(raw_images[step_indices], dtype=np.uint8, copy=True))
        if self.use_img_aug:
            images = apply_sft_image_aug(images, lighting_aug=self.lighting_aug)
        images = rearrange(images, "chunk C H W -> chunk H W C")
        return images

    def _get_data(self, sample, index):

        image_path = sample["image_path"]
        traj_dir = sample["traj_dir"]
        image_steps = sample["image_indices"][index].flatten().tolist()

        image_primary = self._get_images(image_path, image_steps, self.image_key)

        sample_dict = {
            "image_primary": image_primary,
            "proprio": self.normalizer.normalize(
                sample["proprio_chunk"][index], norm_key="proprio"
            ),
            "action": self.normalizer.normalize(sample["action_chunk"][index], norm_key="action"),
            "state_mask": sample["state_mask"][index],
            "state_indices": sample["state_indices"][index],
            "action_mask": sample["action_mask"][index],
            "action_indices": sample["action_indices"][index],
            "instruction": sample["lang_instr"],
            "image_path": image_path,
            "traj_dir": traj_dir,
            "step_index": int(sample["action_indices"][index][0]),
        }
        if self.wrist_key is not None:
            image_wrist = self._get_images(image_path, image_steps, self.wrist_key)
            sample_dict["image_wrist"] = image_wrist

        return sample_dict

    def __iter__(self):
        for _ in range(len(self.metadata)):
            sample = random.choices(self.metadata, weights=self.weights)[0]
            index = random.randint(0, sample["num_samples"] - 1)
            d = self._get_data(sample, index)
            yield d

    def __len__(self):
        return len(self.metadata)
