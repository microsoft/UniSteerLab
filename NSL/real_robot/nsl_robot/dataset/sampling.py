"""Root-mixture validation and DDP replacement sampling."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, List, Tuple

import numpy as np
import torch


def optional_mix_weights(values: Any, *, name: str) -> list[float] | None:
    if values is None:
        return None
    if isinstance(values, str):
        if not values.strip():
            return None
        raise ValueError(f"{name} must be a list of numbers, got string: {values!r}")
    result = [float(v) for v in values]
    if not result:
        raise ValueError(f"{name} must be non-empty when provided")
    if not np.isfinite(np.asarray(result, dtype=np.float64)).all():
        raise ValueError(f"{name} contains non-finite values: {result}")
    if any(v < 0.0 for v in result):
        raise ValueError(f"{name} must be non-negative: {result}")
    if sum(result) <= 0.0:
        raise ValueError(f"{name} must have positive sum: {result}")
    return result


class DistributedWeightedSampler(torch.utils.data.Sampler):
    """DDP-safe weighted sampler over a map-style dataset.

    The sampler draws a full global epoch with replacement according to
    sample-level weights, then shards those indices by rank. This keeps the
    configured root mixture identical across single-GPU and multi-GPU SFT.
    """

    def __init__(
        self, weights: torch.Tensor, *, num_replicas: int, rank: int, seed: int = 0
    ) -> None:
        if weights.ndim != 1:
            raise ValueError(f"weights must be 1-D, got shape {tuple(weights.shape)}")
        if weights.numel() <= 0:
            raise ValueError("weights must be non-empty")
        if num_replicas <= 0:
            raise ValueError(f"num_replicas must be positive, got {num_replicas}")
        if rank < 0 or rank >= num_replicas:
            raise ValueError(f"rank must be in [0, {num_replicas}), got {rank}")

        weights = weights.to(dtype=torch.double, device="cpu")
        if not torch.isfinite(weights).all():
            raise ValueError("weights contain non-finite values")
        if torch.any(weights < 0):
            raise ValueError("weights must be non-negative")
        if float(weights.sum().item()) <= 0.0:
            raise ValueError("weights must have positive sum")

        self.weights = weights
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.seed = int(seed)
        self.epoch = 0
        self.num_samples = int(np.ceil(len(self.weights) / self.num_replicas))
        self.total_size = self.num_samples * self.num_replicas

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        indices = torch.multinomial(
            self.weights, self.total_size, replacement=True, generator=generator
        ).tolist()
        indices = indices[self.rank : self.total_size : self.num_replicas]
        if len(indices) != self.num_samples:
            raise RuntimeError(f"Sampler shard size mismatch: {len(indices)} vs {self.num_samples}")
        return iter(indices)

    def __len__(self) -> int:
        return self.num_samples

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)


if TYPE_CHECKING:
    from nsl_robot.dataset.dataset import FinetuneDataset


class FinetuneSampleDataset(torch.utils.data.Dataset):
    """Map-style view over every sample window in a FinetuneDataset."""

    def __init__(self, base_ds: FinetuneDataset):
        super().__init__()
        self.base_ds = base_ds
        self.items: List[Tuple[int, int]] = []
        self.rebuild_items()

    def rebuild_items(self) -> None:
        self.items = []
        for traj_idx, meta in enumerate(self.base_ds.metadata):
            for sample_idx in range(int(meta["num_samples"])):
                self.items.append((traj_idx, sample_idx))

    def sample_weights(self) -> torch.Tensor | None:
        if self.base_ds.data_mix_weights is None:
            return None
        weights = [
            self.base_ds.sample_window_weight(self.base_ds.metadata[traj_idx])
            for traj_idx, _ in self.items
        ]
        return torch.as_tensor(weights, dtype=torch.double)

    def __getitem__(self, idx: int) -> dict:
        traj_idx, sample_idx = self.items[idx]
        meta = self.base_ds.metadata[traj_idx]
        sample = self.base_ds._get_data(meta, sample_idx)
        sample["traj_idx"] = traj_idx
        sample["sample_idx"] = sample_idx
        return sample

    def __len__(self) -> int:
        return len(self.items)
