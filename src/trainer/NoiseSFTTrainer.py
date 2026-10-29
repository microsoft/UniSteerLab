from __future__ import annotations

import bisect
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence

import msgpack
import numpy as np
from loguru import logger
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

from src.trainer.DSRLTrainer import DSRLTrainer


TARGET_ROOT_INDEX_NAME = "target_index.msgpack"


def _load_target_root_shards(target_root: str | Path) -> tuple[Path, List[Dict[str, Any]]]:
    root = Path(target_root).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Target root does not exist: {root}")
    index_path = root / TARGET_ROOT_INDEX_NAME
    if not index_path.exists():
        raise FileNotFoundError(f"Target root index not found: {index_path}")

    payload = msgpack.unpackb(index_path.read_bytes(), raw=False)
    shard_entries = payload.get("shards", [])
    if not isinstance(shard_entries, list):
        raise TypeError(f"Invalid shard index payload in {index_path}")

    shards: List[Dict[str, Any]] = []
    for shard in shard_entries:
        relative_dir = str(shard.get("relative_dir", "")).strip()
        num_entries = int(shard.get("num_entries", 0))
        if not relative_dir or num_entries <= 0:
            continue
        shard_dir = (root / relative_dir).resolve()
        shards.append(
            {
                "dir": shard_dir,
                "num_entries": int(num_entries),
                "worker_id": int(shard.get("worker_id", -1)),
                "part_index": int(shard.get("part_index", -1)),
            }
        )

    if not shards:
        raise RuntimeError(f"No target shards found under {root}")
    return root, shards


def iter_target_root_entries(target_root: str | Path) -> Iterable[Dict[str, Any]]:
    _, shards = _load_target_root_shards(target_root)
    for shard in shards:
        shard_dir = Path(shard["dir"])
        meta_payload = msgpack.unpackb((shard_dir / "meta.msgpack").read_bytes(), raw=False)
        meta_entries = meta_payload.get("entries", [])
        if not isinstance(meta_entries, list):
            raise TypeError(f"Invalid shard meta payload in {shard_dir / 'meta.msgpack'}")

        pixels = np.load(shard_dir / "pixels.npy", mmap_mode="r")
        state = np.load(shard_dir / "state.npy", mmap_mode="r")
        noise_target = np.load(shard_dir / "noise_target.npy", mmap_mode="r")
        if int(pixels.shape[0]) != len(meta_entries):
            raise ValueError(
                f"Target shard length mismatch in {shard_dir}: pixels={pixels.shape[0]} meta={len(meta_entries)}"
            )
        if int(state.shape[0]) != len(meta_entries) or int(noise_target.shape[0]) != len(meta_entries):
            raise ValueError(
                f"Target shard array mismatch in {shard_dir}: "
                f"state={state.shape[0]} noise_target={noise_target.shape[0]} meta={len(meta_entries)}"
            )

        for local_idx, meta in enumerate(meta_entries):
            entry = dict(meta)
            entry["pixels"] = np.asarray(pixels[local_idx], dtype=np.uint8)
            entry["state"] = np.asarray(state[local_idx], dtype=np.float32)
            entry["noise_target"] = np.asarray(noise_target[local_idx], dtype=np.float32)
            yield entry


class ActorTargetRootDataset(Dataset):
    def __init__(self, *, target_root: str | Path):
        self.target_root, self.shards = _load_target_root_shards(target_root)
        self._prefix_sums: List[int] = []
        running = 0
        for shard in self.shards:
            running += int(shard["num_entries"])
            self._prefix_sums.append(running)
        self._array_cache: Dict[int, Dict[str, np.ndarray]] = {}

    def __len__(self) -> int:
        return int(self._prefix_sums[-1])

    def _load_shard_arrays(self, shard_idx: int) -> Dict[str, np.ndarray]:
        cached = self._array_cache.get(shard_idx)
        if cached is not None:
            return cached
        shard_dir = Path(self.shards[shard_idx]["dir"])
        arrays = {
            "pixels": np.load(shard_dir / "pixels.npy", mmap_mode="r"),
            "state": np.load(shard_dir / "state.npy", mmap_mode="r"),
            "noise_target": np.load(shard_dir / "noise_target.npy", mmap_mode="r"),
        }
        self._array_cache[shard_idx] = arrays
        return arrays

    def __getitem__(self, index: int) -> Dict[str, Any]:
        if index < 0 or index >= len(self):
            raise IndexError(f"Target shard index out of range: {index} vs {len(self)}")
        shard_idx = int(bisect.bisect_right(self._prefix_sums, index))
        shard_start = 0 if shard_idx == 0 else int(self._prefix_sums[shard_idx - 1])
        local_idx = int(index - shard_start)
        arrays = self._load_shard_arrays(shard_idx)
        return {
            "observation": {
                "pixels": np.asarray(arrays["pixels"][local_idx], dtype=np.uint8),
                "state": np.asarray(arrays["state"][local_idx], dtype=np.float32),
            },
            "noise_target": np.asarray(arrays["noise_target"][local_idx], dtype=np.float32),
        }


def _collate_actor_targets(batch: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    return {
        "observations": {
            "pixels": np.stack([item["observation"]["pixels"] for item in batch], axis=0),
            "state": np.stack([item["observation"]["state"] for item in batch], axis=0),
        },
        "target_noise_actions": np.stack([item["noise_target"] for item in batch], axis=0),
    }


class NoiseSFTTrainer:
    def __init__(
        self,
        cfg: Any,
        *,
        trainer: DSRLTrainer,
        distributed: bool = False,
        world_size: int = 1,
        rank: int = 0,
    ):
        self.cfg = cfg
        self.trainer = trainer
        self.distributed = bool(distributed)
        self.world_size = int(world_size)
        self.rank = int(rank)

    def _fit_dataset(
        self,
        *,
        dataset: Dataset,
        num_updates: int,
        batch_size: int,
        num_workers: int,
        log_every: int,
        dataset_label: str,
    ) -> Dict[str, float]:
        if self.trainer.actor is not None:
            self.trainer.actor.train()

        sampler = None
        loader_batch_size = int(batch_size)
        if self.distributed:
            if self.world_size <= 0:
                raise ValueError(f"world_size must be positive in distributed mode, got {self.world_size}")
            loader_batch_size = max(1, math.ceil(int(batch_size) / int(self.world_size)))
            sampler = DistributedSampler(
                dataset,
                num_replicas=int(self.world_size),
                rank=int(self.rank),
                shuffle=True,
                drop_last=False,
            )
        loader = DataLoader(
            dataset,
            batch_size=loader_batch_size,
            shuffle=(sampler is None),
            sampler=sampler,
            num_workers=int(num_workers),
            collate_fn=_collate_actor_targets,
            drop_last=False,
            pin_memory=bool(getattr(self.cfg, "pin_memory", False)),
        )

        if self.rank == 0:
            logger.info(
                f"[actor_sft] {dataset_label} num_target_entries={len(dataset)} "
                f"global_batch_size={int(batch_size)} per_rank_batch_size={int(loader_batch_size)} "
                f"distributed={bool(self.distributed)} world_size={int(self.world_size)}"
            )

        loader_iter = iter(loader)
        sampler_epoch = 0
        if sampler is not None:
            sampler.set_epoch(sampler_epoch)
        metrics: Dict[str, float] = {}
        for update_idx in range(int(num_updates)):
            try:
                batch = next(loader_iter)
            except StopIteration:
                sampler_epoch += 1
                if sampler is not None:
                    sampler.set_epoch(sampler_epoch)
                loader_iter = iter(loader)
                batch = next(loader_iter)
            metrics = self.trainer.supervised_actor_step(
                batch["observations"],
                batch["target_noise_actions"],
            )
            if self.rank == 0 and (
                update_idx == 0
                or (update_idx + 1) % max(1, int(log_every)) == 0
                or (update_idx + 1) == int(num_updates)
            ):
                logger.info(
                    f"[actor_sft] step {update_idx + 1}/{num_updates} "
                    f"loss={metrics['actor_supervised_loss']:.6f} "
                    f"grad={metrics['actor_grad_norm']:.6f}"
                )
        return metrics

    def fit_from_target_root(
        self,
        *,
        target_root: str,
        num_updates: int,
        batch_size: int = 256,
        num_workers: int = 0,
        log_every: int = 20,
    ) -> Dict[str, Any]:
        dataset = ActorTargetRootDataset(target_root=target_root)
        metrics = self._fit_dataset(
            dataset=dataset,
            num_updates=num_updates,
            batch_size=batch_size,
            num_workers=num_workers,
            log_every=log_every,
            dataset_label=f"target_root={str(Path(target_root).expanduser().resolve())}",
        )
        return {
            "num_updates": int(num_updates),
            "num_target_entries": int(len(dataset)),
            "target_root": str(Path(target_root).expanduser().resolve()),
            "train_metrics": metrics,
        }
