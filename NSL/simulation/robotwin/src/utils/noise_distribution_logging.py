# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified for the NSL release.

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

NOISE_QUANTILES = np.asarray(
    [0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99],
    dtype=np.float64,
)
STAGE_NAMES = ("early", "middle", "late")
AWR_DIAGNOSTIC_FIELDS = frozenset(
    {
        "diagnostic_awr_value_pred",
        "diagnostic_awr_advantage_raw",
        "diagnostic_awr_advantage_normalized",
        "diagnostic_awr_weight",
        "diagnostic_awr_active_mask",
    }
)


def _atomic_save_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        with temporary_path.open("wb") as file_obj:
            np.savez(file_obj, **arrays)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        temporary_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _append_manifest(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file_obj:
        file_obj.write(json.dumps(payload, sort_keys=True) + "\n")


def _effective_rank(eigenvalues: np.ndarray) -> float:
    clipped = np.clip(eigenvalues.astype(np.float64), 0.0, None)
    total = float(clipped.sum())
    if total <= 0.0:
        return 0.0
    probabilities = clipped / total
    positive = probabilities > 0.0
    entropy = -float(np.sum(probabilities[positive] * np.log(probabilities[positive])))
    return float(np.exp(entropy))


def _distribution_summary(values: np.ndarray) -> dict[str, np.ndarray]:
    if values.ndim != 2 or values.shape[0] == 0:
        raise ValueError(
            f"distribution values must have shape [N,D] with N > 0, got {values.shape}"
        )
    values64 = values.astype(np.float64, copy=False)
    feature_dim = int(values64.shape[1])
    if values64.shape[0] == 1:
        covariance = np.zeros((feature_dim, feature_dim), dtype=np.float64)
    else:
        covariance = np.cov(values64, rowvar=False, ddof=0)
    eigenvalues = np.linalg.eigvalsh(covariance)
    norms = np.linalg.norm(values64, axis=1)
    return {
        "count": np.asarray(values64.shape[0], dtype=np.int64),
        "mean": values64.mean(axis=0).astype(np.float32),
        "std": values64.std(axis=0).astype(np.float32),
        "abs_mean": np.abs(values64).mean(axis=0).astype(np.float32),
        "min": values64.min(axis=0).astype(np.float32),
        "max": values64.max(axis=0).astype(np.float32),
        "quantiles": np.quantile(values64, NOISE_QUANTILES, axis=0).astype(np.float32),
        "covariance": covariance.astype(np.float32),
        "eigenvalues": eigenvalues.astype(np.float32),
        "effective_rank": np.asarray(_effective_rank(eigenvalues), dtype=np.float32),
        "norm_mean": np.asarray(norms.mean(), dtype=np.float32),
        "norm_std": np.asarray(norms.std(), dtype=np.float32),
        "norm_quantiles": np.quantile(norms, NOISE_QUANTILES).astype(np.float32),
    }


def _flatten_summary(
    output: dict[str, np.ndarray],
    *,
    prefix: str,
    values: np.ndarray,
) -> None:
    for statistic, statistic_values in _distribution_summary(values).items():
        output[f"{prefix}__{statistic}"] = statistic_values


def _global_scalar_metrics(
    noise: np.ndarray,
    actor_mean: np.ndarray,
    actor_logstd: np.ndarray,
    *,
    prefix: str,
) -> dict[str, float]:
    noise64 = noise.astype(np.float64, copy=False)
    actor_mean64 = actor_mean.astype(np.float64, copy=False)
    actor_std64 = np.exp(actor_logstd.astype(np.float64, copy=False))
    noise_norm = np.linalg.norm(noise64, axis=1)
    actor_mean_norm = np.linalg.norm(actor_mean64, axis=1)
    return {
        f"{prefix}/noise_mean": float(noise64.mean()),
        f"{prefix}/noise_std": float(noise64.std()),
        f"{prefix}/noise_abs_mean": float(np.abs(noise64).mean()),
        f"{prefix}/noise_abs_max": float(np.abs(noise64).max()),
        f"{prefix}/noise_norm_mean": float(noise_norm.mean()),
        f"{prefix}/noise_norm_std": float(noise_norm.std()),
        f"{prefix}/noise_norm_p50": float(np.quantile(noise_norm, 0.50)),
        f"{prefix}/noise_norm_p95": float(np.quantile(noise_norm, 0.95)),
        f"{prefix}/noise_norm_p99": float(np.quantile(noise_norm, 0.99)),
        f"{prefix}/noise_abs_gt_2_fraction": float((np.abs(noise64) > 2.0).mean()),
        f"{prefix}/noise_abs_gt_3_fraction": float((np.abs(noise64) > 3.0).mean()),
        f"{prefix}/noise_abs_gt_5_fraction": float((np.abs(noise64) > 5.0).mean()),
        f"{prefix}/actor_mean_norm_mean": float(actor_mean_norm.mean()),
        f"{prefix}/actor_mean_abs_max": float(np.abs(actor_mean64).max()),
        f"{prefix}/actor_std_mean": float(actor_std64.mean()),
        f"{prefix}/actor_std_min": float(actor_std64.min()),
        f"{prefix}/actor_std_max": float(actor_std64.max()),
        f"{prefix}/actor_entropy_mean": float(
            (0.5 * np.log(2.0 * np.pi * np.e) + actor_logstd).sum(axis=1).mean()
        ),
    }


def _awr_diagnostic_scalar_metrics(
    arrays: dict[str, np.ndarray],
    *,
    prefix: str,
) -> dict[str, float]:
    present = AWR_DIAGNOSTIC_FIELDS.intersection(arrays)
    if not present:
        return {}
    missing = AWR_DIAGNOSTIC_FIELDS - present
    if missing:
        raise KeyError(f"AWR diagnostic artifact is missing fields: {sorted(missing)}")

    row_count = int(arrays["diagnostic_awr_value_pred"].shape[0])
    for field in AWR_DIAGNOSTIC_FIELDS:
        if arrays[field].ndim != 1 or int(arrays[field].shape[0]) != row_count:
            raise ValueError(
                f"AWR diagnostic field {field!r} must have shape [{row_count}], "
                f"got {arrays[field].shape}"
            )

    value_pred = arrays["diagnostic_awr_value_pred"].astype(np.float64)
    raw_advantage = arrays["diagnostic_awr_advantage_raw"].astype(np.float64)
    normalized_advantage = arrays["diagnostic_awr_advantage_normalized"].astype(
        np.float64
    )
    awr_weight = arrays["diagnostic_awr_weight"].astype(np.float64)
    active_mask = arrays["diagnostic_awr_active_mask"].astype(np.bool_)
    success = arrays["success"].astype(np.bool_)

    metrics = {
        f"{prefix}/value_pred_mean": float(value_pred.mean()),
        f"{prefix}/value_pred_std": float(value_pred.std()),
        f"{prefix}/advantage_raw_mean": float(raw_advantage.mean()),
        f"{prefix}/advantage_raw_std": float(raw_advantage.std()),
        f"{prefix}/advantage_raw_positive_fraction": float(
            (raw_advantage > 0.0).mean()
        ),
        f"{prefix}/advantage_normalized_mean": float(normalized_advantage.mean()),
        f"{prefix}/advantage_normalized_std": float(normalized_advantage.std()),
        f"{prefix}/weight_mean": float(awr_weight.mean()),
        f"{prefix}/weight_std": float(awr_weight.std()),
        f"{prefix}/weight_max": float(awr_weight.max()),
        f"{prefix}/active_fraction": float(active_mask.mean()),
    }
    if bool(active_mask.any()):
        metrics[f"{prefix}/active_weight_mean"] = float(awr_weight[active_mask].mean())
    for label, mask in (("success", success), ("failure", ~success)):
        if not bool(mask.any()):
            continue
        metrics[f"{prefix}/{label}_value_pred_mean"] = float(value_pred[mask].mean())
        metrics[f"{prefix}/{label}_advantage_raw_mean"] = float(
            raw_advantage[mask].mean()
        )
        metrics[f"{prefix}/{label}_weight_mean"] = float(awr_weight[mask].mean())
        metrics[f"{prefix}/{label}_active_fraction"] = float(active_mask[mask].mean())
    return metrics


class NoiseDistributionArtifactWriter:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.rollout_dir = self.root / "rollout_batches"
        self.epoch_summary_dir = self.root / "epoch_summaries"
        self.fixed_probe_dir = self.root / "fixed_probes"
        self.context_path = self.fixed_probe_dir / "context.npz"
        self.reference_path = self.fixed_probe_dir / "reference_actor.npz"
        self.manifest_path = self.root / "manifest.jsonl"
        self.root.mkdir(parents=True, exist_ok=True)

    def has_fixed_probe_context(self) -> bool:
        return self.context_path.is_file()

    def has_reference_actor(self) -> bool:
        return self.reference_path.is_file()

    def save_fixed_probe_context(
        self,
        *,
        task_id: np.ndarray,
        reset_state_id: np.ndarray,
        state: np.ndarray,
        pixels: np.ndarray | None,
    ) -> None:
        if self.context_path.exists():
            raise FileExistsError(
                f"Fixed probe context is immutable and already exists: {self.context_path}"
            )
        arrays = {
            "task_id": task_id.astype(np.int16, copy=False),
            "reset_state_id": reset_state_id.astype(np.int64, copy=False),
            "state": state.astype(np.float16, copy=False),
        }
        if pixels is not None:
            arrays["pixels"] = pixels.astype(np.uint8, copy=False)
        _atomic_save_npz(self.context_path, arrays)
        _append_manifest(
            self.manifest_path,
            {
                "type": "fixed_probe_context",
                "schema_version": 1,
                "path": str(self.context_path.relative_to(self.root)),
                "num_probes": int(task_id.shape[0]),
                "state_dim": int(state.shape[1]),
                "has_pixels": pixels is not None,
            },
        )

    def load_fixed_probe_context(self) -> dict[str, np.ndarray]:
        if not self.context_path.is_file():
            raise FileNotFoundError(f"Missing fixed probe context: {self.context_path}")
        with np.load(self.context_path, allow_pickle=False) as data:
            return {key: data[key] for key in data.files}

    def save_fixed_probe_snapshot(
        self,
        *,
        epoch: int,
        task_id: np.ndarray,
        reset_state_id: np.ndarray,
        actor_mean: np.ndarray,
        actor_logstd: np.ndarray,
        establish_reference: bool,
        artifact_metadata: dict[str, Any] | None = None,
    ) -> dict[str, float]:
        if establish_reference:
            if self.reference_path.exists():
                raise FileExistsError(
                    "Fixed probe reference actor is immutable and already exists: "
                    f"{self.reference_path}"
                )
            _atomic_save_npz(
                self.reference_path,
                {
                    "task_id": task_id.astype(np.int16, copy=False),
                    "reset_state_id": reset_state_id.astype(np.int64, copy=False),
                    "actor_mean": actor_mean.astype(np.float32, copy=False),
                    "actor_logstd": actor_logstd.astype(np.float32, copy=False),
                },
            )
        if not self.reference_path.is_file():
            raise FileNotFoundError(
                f"Missing fixed probe reference actor: {self.reference_path}"
            )
        with np.load(self.reference_path, allow_pickle=False) as reference_data:
            reference_task_id = reference_data["task_id"]
            reference_reset_state_id = reference_data["reset_state_id"]
            reference_mean = reference_data["actor_mean"]
            reference_logstd = reference_data["actor_logstd"]
        if not np.array_equal(task_id, reference_task_id) or not np.array_equal(
            reset_state_id,
            reference_reset_state_id,
        ):
            raise ValueError("Fixed probe identities do not match the reference actor")

        snapshot_path = self.fixed_probe_dir / f"epoch_{epoch:04d}.npz"
        current_std = np.exp(actor_logstd.astype(np.float64))
        reference_std = np.exp(reference_logstd.astype(np.float64))
        mean_delta = actor_mean.astype(np.float64) - reference_mean.astype(np.float64)
        current_variance = np.square(current_std)
        reference_variance = np.square(reference_std)
        kl_current_reference = np.sum(
            reference_logstd.astype(np.float64)
            - actor_logstd.astype(np.float64)
            + (current_variance + np.square(mean_delta)) / (2.0 * reference_variance)
            - 0.5,
            axis=1,
        )
        kl_reference_current = np.sum(
            actor_logstd.astype(np.float64)
            - reference_logstd.astype(np.float64)
            + (reference_variance + np.square(mean_delta)) / (2.0 * current_variance)
            - 0.5,
            axis=1,
        )
        wasserstein2_squared = np.sum(
            np.square(mean_delta) + np.square(current_std - reference_std),
            axis=1,
        )
        _atomic_save_npz(
            snapshot_path,
            {
                "task_id": task_id.astype(np.int16, copy=False),
                "reset_state_id": reset_state_id.astype(np.int64, copy=False),
                "actor_mean": actor_mean.astype(np.float32, copy=False),
                "actor_logstd": actor_logstd.astype(np.float32, copy=False),
                "reference_actor_mean": reference_mean.astype(np.float32, copy=False),
                "reference_actor_logstd": reference_logstd.astype(
                    np.float32,
                    copy=False,
                ),
                "kl_current_reference": kl_current_reference.astype(np.float32),
                "kl_reference_current": kl_reference_current.astype(np.float32),
                "wasserstein2_squared": wasserstein2_squared.astype(np.float32),
            },
        )
        manifest_entry: dict[str, Any] = {
            "type": "fixed_probe_snapshot",
            "schema_version": 1,
            "epoch": int(epoch),
            "path": str(snapshot_path.relative_to(self.root)),
            "num_probes": int(task_id.shape[0]),
            "distribution_space": "actor_base_diagonal_gaussian",
        }
        if artifact_metadata is not None:
            duplicate_keys = set(manifest_entry).intersection(artifact_metadata)
            if duplicate_keys:
                raise KeyError(
                    "Artifact metadata duplicates reserved manifest fields: "
                    f"{sorted(duplicate_keys)}"
                )
            manifest_entry.update(artifact_metadata)
        _append_manifest(self.manifest_path, manifest_entry)

        metrics = {
            "noise_analysis/fixed_probe/kl_current_reference_mean": float(
                kl_current_reference.mean()
            ),
            "noise_analysis/fixed_probe/kl_reference_current_mean": float(
                kl_reference_current.mean()
            ),
            "noise_analysis/fixed_probe/symmetric_kl_mean": float(
                0.5 * (kl_current_reference + kl_reference_current).mean()
            ),
            "noise_analysis/fixed_probe/wasserstein2_squared_mean": float(
                wasserstein2_squared.mean()
            ),
            "noise_analysis/fixed_probe/actor_mean_shift_l2_mean": float(
                np.linalg.norm(mean_delta, axis=1).mean()
            ),
            "noise_analysis/fixed_probe/actor_std_mean": float(current_std.mean()),
        }
        for raw_task_id in np.unique(task_id):
            mask = task_id == raw_task_id
            task_prefix = f"noise_analysis/fixed_probe/task_{int(raw_task_id):02d}"
            metrics[f"{task_prefix}/symmetric_kl_mean"] = float(
                0.5 * (kl_current_reference[mask] + kl_reference_current[mask]).mean()
            )
            metrics[f"{task_prefix}/wasserstein2_squared_mean"] = float(
                wasserstein2_squared[mask].mean()
            )
        return metrics

    def save_rollout_batch(
        self,
        *,
        epoch: int,
        batch_in_epoch: int,
        global_batch: int,
        arrays: dict[str, np.ndarray],
        artifact_metadata: dict[str, Any] | None = None,
    ) -> dict[str, float]:
        required = {
            "noise",
            "actor_mean",
            "actor_logstd",
            "task_id",
            "success",
            "stage",
        }
        missing = required - set(arrays)
        if missing:
            raise KeyError(
                f"Rollout noise artifact is missing fields: {sorted(missing)}"
            )
        row_count = int(arrays["noise"].shape[0])
        if row_count <= 0 or any(
            int(value.shape[0]) != row_count for value in arrays.values()
        ):
            raise ValueError(
                "All rollout noise artifact fields must have equal nonzero rows"
            )

        diagnostic_metrics = _awr_diagnostic_scalar_metrics(
            arrays,
            prefix="noise_analysis/awr_diagnostic",
        )

        artifact_path = self.rollout_dir / (
            f"epoch_{epoch:04d}_batch_{batch_in_epoch:02d}_global_{global_batch:06d}.npz"
        )
        manifest_entry = {
            "type": "rollout_batch",
            "schema_version": 1,
            "epoch": int(epoch),
            "batch_in_epoch": int(batch_in_epoch),
            "global_batch": int(global_batch),
            "path": str(artifact_path.relative_to(self.root)),
            "num_chunks": row_count,
            "noise_dim": int(arrays["noise"].shape[1]),
            "actor_stats_phase": "rollout_behavior_policy_pre_update",
            "distribution_space": "actor_base_diagonal_gaussian",
        }
        if artifact_metadata is not None:
            duplicate_keys = set(manifest_entry).intersection(artifact_metadata)
            if duplicate_keys:
                raise KeyError(
                    "Artifact metadata duplicates reserved manifest fields: "
                    f"{sorted(duplicate_keys)}"
                )
            manifest_entry.update(artifact_metadata)
        _atomic_save_npz(artifact_path, arrays)
        _append_manifest(self.manifest_path, manifest_entry)

        metrics = _global_scalar_metrics(
            arrays["noise"],
            arrays["actor_mean"],
            arrays["actor_logstd"],
            prefix="noise_analysis/rollout_batch",
        )
        metrics.update(diagnostic_metrics)
        return metrics

    def save_epoch_summary(self, *, epoch: int) -> dict[str, float]:
        batch_paths = sorted(self.rollout_dir.glob(f"epoch_{epoch:04d}_batch_*.npz"))
        if not batch_paths:
            raise FileNotFoundError(
                f"No rollout noise artifacts found for epoch {epoch}"
            )
        loaded: dict[str, list[np.ndarray]] = {
            "noise": [],
            "actor_mean": [],
            "actor_logstd": [],
            "task_id": [],
            "success": [],
            "stage": [],
        }
        for batch_path in batch_paths:
            with np.load(batch_path, allow_pickle=False) as data:
                for key in loaded:
                    loaded[key].append(data[key])
        arrays = {key: np.concatenate(values, axis=0) for key, values in loaded.items()}

        output: dict[str, np.ndarray] = {
            "quantile_levels": NOISE_QUANTILES.astype(np.float32),
            "stage_names": np.asarray(STAGE_NAMES),
        }
        tensor_fields = ("noise", "actor_mean", "actor_logstd")
        for field in tensor_fields:
            _flatten_summary(output, prefix=f"global__{field}", values=arrays[field])

        task_ids = np.unique(arrays["task_id"])
        for task_id in task_ids:
            for success in (False, True):
                for stage_index, stage_name in enumerate(STAGE_NAMES):
                    mask = (
                        (arrays["task_id"] == task_id)
                        & (arrays["success"] == success)
                        & (arrays["stage"] == stage_index)
                    )
                    if not bool(mask.any()):
                        continue
                    group_prefix = (
                        f"task_{int(task_id):02d}__"
                        f"{'success' if success else 'failure'}__{stage_name}"
                    )
                    for field in tensor_fields:
                        _flatten_summary(
                            output,
                            prefix=f"{group_prefix}__{field}",
                            values=arrays[field][mask],
                        )

        summary_path = self.epoch_summary_dir / f"epoch_{epoch:04d}.npz"
        _atomic_save_npz(summary_path, output)
        metadata_path = self.epoch_summary_dir / f"epoch_{epoch:04d}.json"
        _atomic_write_json(
            metadata_path,
            {
                "epoch": int(epoch),
                "num_batches": len(batch_paths),
                "num_chunks": int(arrays["noise"].shape[0]),
                "noise_dim": int(arrays["noise"].shape[1]),
                "tasks": [int(task_id) for task_id in task_ids],
                "stages": list(STAGE_NAMES),
                "quantiles": [float(value) for value in NOISE_QUANTILES],
                "summary_path": str(summary_path.relative_to(self.root)),
            },
        )
        _append_manifest(
            self.manifest_path,
            {
                "type": "epoch_summary",
                "schema_version": 1,
                "epoch": int(epoch),
                "path": str(summary_path.relative_to(self.root)),
                "num_batches": len(batch_paths),
                "num_chunks": int(arrays["noise"].shape[0]),
            },
        )

        metrics = _global_scalar_metrics(
            arrays["noise"],
            arrays["actor_mean"],
            arrays["actor_logstd"],
            prefix="noise_analysis/epoch",
        )
        noise_norms = np.linalg.norm(arrays["noise"], axis=1)
        for task_id in task_ids:
            for success in (False, True):
                mask = (arrays["task_id"] == task_id) & (arrays["success"] == success)
                if not bool(mask.any()):
                    continue
                label = "success" if success else "failure"
                prefix = f"noise_analysis/epoch/task_{int(task_id):02d}/{label}"
                metrics[f"{prefix}/chunk_count"] = float(mask.sum())
                metrics[f"{prefix}/noise_norm_mean"] = float(noise_norms[mask].mean())
                metrics[f"{prefix}/noise_norm_p95"] = float(
                    np.quantile(noise_norms[mask], 0.95)
                )
        return metrics
