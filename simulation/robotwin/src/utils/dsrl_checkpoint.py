from __future__ import annotations

import hashlib
import json
import os
import random
import re
import uuid
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import DictConfig, OmegaConf

DSRL_LEARNER_SEMANTICS_VERSION = 1
DSRL_UPDATE_BUDGET_SEMANTICS = "actual_new_transitions"


class CheckpointValidationError(ValueError):
    """Base error for an invalid DSRL checkpoint."""


class IncompleteCheckpointError(CheckpointValidationError):
    """Raised when a checkpoint was not committed completely."""


class CheckpointIdentityError(CheckpointValidationError):
    """Raised when a checkpoint belongs to a different run identity."""


def resolve_process_attempt_id(rank: int) -> str:
    raw_attempt_id = os.environ.get("DSRL_ATTEMPT_ID", "").strip()
    if raw_attempt_id and not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", raw_attempt_id):
        raise ValueError(
            "DSRL_ATTEMPT_ID must contain only letters, digits, '_', '.', or '-' "
            "and be at most 128 characters"
        )

    attempt_id = raw_attempt_id
    if dist.is_available() and dist.is_initialized():
        shared_attempt = [
            attempt_id or f"attempt-{uuid.uuid4().hex}"
            if int(rank) == 0
            else None
        ]
        dist.broadcast_object_list(shared_attempt, src=0)
        resolved = str(shared_attempt[0])
        if attempt_id and attempt_id != resolved:
            raise CheckpointIdentityError(
                f"DSRL_ATTEMPT_ID differs across ranks: local={attempt_id!r}, "
                f"rank0={resolved!r}"
            )
        attempt_id = resolved
    elif not attempt_id:
        attempt_id = f"attempt-{uuid.uuid4().hex}"
    return attempt_id


def checkpoint_step(checkpoint_dir: Path) -> int:
    name = checkpoint_dir.name
    if not name.startswith("global_step_"):
        return -1
    try:
        return int(name.removeprefix("global_step_"))
    except ValueError:
        return -1


def config_identity_signature(identity: Mapping[str, Any]) -> str:
    canonical = json.dumps(
        dict(identity),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _drop_hashed_manifest_paths(value: Any) -> None:
    if isinstance(value, dict):
        for child in tuple(value.values()):
            _drop_hashed_manifest_paths(child)
        if value.get("manifest_sha256"):
            value.pop("manifest_path", None)
    elif isinstance(value, list):
        for child in value:
            _drop_hashed_manifest_paths(child)


def normalize_dsrl_config_identity(
    identity: Mapping[str, Any],
) -> dict[str, Any]:
    normalized = deepcopy(dict(identity))
    _drop_hashed_manifest_paths(normalized)

    robotwin_multitask_enabled = False
    runner_contract = normalized.get("runner_contract")
    if isinstance(runner_contract, dict):
        multitask = runner_contract.get("robotwin_multitask")
        if isinstance(multitask, dict):
            robotwin_multitask_enabled = bool(multitask.get("enabled", False))
            for key in (
                "eval_interval_epochs",
                "eval_scenarios_per_rank",
                "noise_analysis",
                "save_interval_epochs",
            ):
                multitask.pop(key, None)
            train_environment = normalized.get("train_environment")
            if isinstance(train_environment, dict) and train_environment.get(
                "manifest_sha256"
            ):
                multitask.pop("train_manifest", None)
            eval_contract = normalized.get("eval_contract")
            primary_environment = (
                eval_contract.get("primary_environment")
                if isinstance(eval_contract, dict)
                else None
            )
            if isinstance(primary_environment, dict) and primary_environment.get(
                "manifest_sha256"
            ):
                multitask.pop("eval_manifest", None)
                if robotwin_multitask_enabled:
                    primary_environment.pop("reset_schedule", None)

    eval_contract = normalized.get("eval_contract")
    if isinstance(eval_contract, dict):
        eval_runner = eval_contract.get("runner")
        if isinstance(eval_runner, dict):
            eval_runner.pop("experiment_name", None)
            eval_runner.pop("save_interval", None)
            if robotwin_multitask_enabled:
                eval_runner.pop("eval_envs_per_device", None)

    algorithm_config = normalized.get("algorithm_config")
    if robotwin_multitask_enabled and isinstance(algorithm_config, dict):
        algorithm_config.pop("eval_env_steps_per_iter", None)
    return normalized


def config_identities_semantically_equal(
    recorded: Mapping[str, Any],
    expected: Mapping[str, Any],
) -> bool:
    return normalize_dsrl_config_identity(
        recorded
    ) == normalize_dsrl_config_identity(expected)


def _resolved_mapping(value: Any, *, name: str) -> dict[str, Any]:
    if OmegaConf.is_config(value):
        resolved = OmegaConf.to_container(value, resolve=True)
    elif isinstance(value, Mapping):
        resolved = OmegaConf.to_container(OmegaConf.create(dict(value)), resolve=True)
    else:
        raise TypeError(f"{name} must resolve to a mapping")
    if not isinstance(resolved, dict):
        raise TypeError(f"{name} must resolve to a mapping")
    return resolved


def build_dsrl_config_identity(
    cfg: DictConfig,
    *,
    algorithm: str,
) -> dict[str, Any]:
    train_env = _resolved_mapping(cfg.env.train, name="cfg.env.train")
    train_env.pop("video_cfg", None)

    actor_model = _resolved_mapping(cfg.actor.model, name="cfg.actor.model")
    actor_optim = _resolved_mapping(cfg.actor.optim, name="cfg.actor.optim")
    algorithm_cfg = _resolved_mapping(cfg.algorithm, name="cfg.algorithm")
    if str(algorithm) == "dsrl_awr":
        # These defaults participate only in the checkpoint signature.
        algorithm_cfg.setdefault("awr_success_weight_min", 0.8)
        algorithm_cfg.setdefault("awr_success_weight_max", 1.2)
        algorithm_cfg.setdefault("awr_failure_td_threshold", 0.0)
        algorithm_cfg.setdefault("awr_failure_loss_coef", 0.25)
        algorithm_cfg.setdefault("awr_weight_std_range", 2.0)
        algorithm_cfg.setdefault("failure_tail_fraction", 0.1)
        algorithm_cfg.setdefault("failure_repulsion_weight", 1.0)
        algorithm_cfg.setdefault("failure_logprob_margin", 0.5)
        algorithm_cfg.setdefault("failure_adv_weight_min", 0.5)
        algorithm_cfg.setdefault("failure_adv_weight_max", 2.0)
    if str(algorithm) == "dsrl_ppo":
        algorithm_cfg.setdefault("ppo_logprob_reduction", "joint")

    identity = {
        "algorithm": str(algorithm),
        "learner_contract": {
            "semantics_version": DSRL_LEARNER_SEMANTICS_VERSION,
            "update_budget_semantics": DSRL_UPDATE_BUDGET_SEMANTICS,
        },
        "actor_model": actor_model,
        "actor_optim": actor_optim,
        "algorithm_config": algorithm_cfg,
        "train_environment": train_env,
        "runner_contract": {
            "num_execute_steps": int(cfg.runner.num_execute_steps),
            "train_envs_per_device": int(cfg.runner.train_envs_per_device),
        },
    }
    robotwin_multitask = cfg.runner.get("robotwin_multitask", None)
    if robotwin_multitask is not None and bool(
        robotwin_multitask.get("enabled", False)
    ):
        identity["runner_contract"]["robotwin_multitask"] = _resolved_mapping(
            robotwin_multitask,
            name="cfg.runner.robotwin_multitask",
        )
    if bool(cfg.runner.get("checkpoint_include_eval_contract", False)):
        eval_environment = _resolved_mapping(cfg.env.eval, name="cfg.env.eval")
        extra_eval_groups = _resolved_mapping(
            cfg.env.get("extra_eval_groups", {}),
            name="cfg.env.extra_eval_groups",
        )
        identity["eval_contract"] = {
            "primary_environment": eval_environment,
            "extra_groups": extra_eval_groups,
            "runner": {
                "eval_envs_per_device": int(cfg.runner.eval_envs_per_device),
                "max_iters": int(cfg.runner.max_iters),
                "val_check_interval": int(cfg.runner.val_check_interval),
                "save_interval": int(cfg.runner.save_interval),
                "experiment_name": str(cfg.runner.logger.experiment_name),
            },
        }
    return normalize_dsrl_config_identity(identity)


def _atomic_temp_path(path: Path) -> Path:
    return path.with_name(
        f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
    )


def _fsync_directory(path: Path) -> None:
    directory_fd = os.open(Path(path), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def _ensure_directory(path: Path) -> None:
    path = Path(path)
    missing: list[Path] = []
    current = path
    while not current.exists():
        missing.append(current)
        current = current.parent
    path.mkdir(parents=True, exist_ok=True)
    for created in reversed(missing):
        _fsync_directory(created.parent)
    if path.parent != path:
        _fsync_directory(path.parent)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_torch_save(payload: Any, path: Path) -> None:
    path = Path(path)
    _ensure_directory(path.parent)
    tmp_path = _atomic_temp_path(path)
    try:
        with tmp_path.open("wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        if tmp_path.stat().st_size <= 0:
            raise OSError(f"Temporary checkpoint is empty: {tmp_path}")
        os.replace(tmp_path, path)
        _fsync_directory(path.parent)
    finally:
        try:
            tmp_path.unlink()
        except FileNotFoundError:
            pass


def atomic_write_json(payload: Mapping[str, Any], path: Path) -> None:
    path = Path(path)
    _ensure_directory(path.parent)
    tmp_path = _atomic_temp_path(path)
    try:
        with tmp_path.open("w", encoding="utf-8") as handle:
            json.dump(dict(payload), handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        _fsync_directory(path.parent)
    finally:
        try:
            tmp_path.unlink()
        except FileNotFoundError:
            pass


def write_latest_checkpoint_pointer(
    checkpoint_root: Path,
    checkpoint_dir: Path,
    metadata: Mapping[str, Any],
) -> None:
    checkpoint_root = Path(checkpoint_root)
    checkpoint_dir = Path(checkpoint_dir)
    if checkpoint_dir.parent.resolve() != checkpoint_root.resolve():
        raise CheckpointValidationError(
            f"Checkpoint {checkpoint_dir} is not a direct child of {checkpoint_root}"
        )
    atomic_write_json(
        {
            "latest_checkpoint": checkpoint_dir.name,
            "global_step": int(metadata["global_step"]),
            "committed_at_utc": metadata.get("committed_at_utc"),
        },
        checkpoint_root / "latest.json",
    )


def write_pending_checkpoint_pointer(
    checkpoint_root: Path,
    checkpoint_dir: Path,
    payload_metadata: Mapping[str, Any],
) -> None:
    checkpoint_root = Path(checkpoint_root)
    checkpoint_dir = Path(checkpoint_dir)
    if checkpoint_dir.parent.resolve() != checkpoint_root.resolve():
        raise CheckpointValidationError(
            f"Checkpoint {checkpoint_dir} is not a direct child of {checkpoint_root}"
        )
    atomic_write_json(
        {
            "pending_checkpoint": checkpoint_dir.name,
            "global_step": int(payload_metadata["global_step"]),
            "attempt_id": payload_metadata.get("attempt_id"),
        },
        checkpoint_root / "pending.json",
    )


def clear_pending_checkpoint_pointer(checkpoint_root: Path) -> None:
    pointer_path = Path(checkpoint_root) / "pending.json"
    try:
        pointer_path.unlink()
    except FileNotFoundError:
        return
    _fsync_directory(pointer_path.parent)


def rank_commit_marker_path(checkpoint_dir: Path, rank: int) -> Path:
    return Path(checkpoint_dir) / f"rank_{int(rank)}.json"


def write_rank_commit_marker(
    checkpoint_dir: Path,
    rank: int,
    payload_metadata: Mapping[str, Any],
) -> None:
    checkpoint_path = Path(checkpoint_dir) / f"rank_{int(rank)}.pt"
    try:
        checkpoint_size = int(checkpoint_path.stat().st_size)
    except FileNotFoundError as exc:
        raise IncompleteCheckpointError(
            f"Cannot mark missing rank checkpoint: {checkpoint_path}"
        ) from exc
    if checkpoint_size <= 0:
        raise IncompleteCheckpointError(
            f"Cannot mark empty rank checkpoint: {checkpoint_path}"
        )
    marker = {
        key: payload_metadata.get(key)
        for key in (
            "algorithm",
            "global_step",
            "next_iter_idx",
            "world_size",
            "rank",
            "task_suite_name",
            "task_id",
            "config_signature",
            "attempt_id",
        )
    }
    marker["rank_file"] = checkpoint_path.name
    marker["rank_file_size"] = checkpoint_size
    marker["rank_file_sha256"] = _sha256_file(checkpoint_path)
    atomic_write_json(marker, rank_commit_marker_path(checkpoint_dir, rank))


def capture_rng_state(device: torch.device | str | int | None = None) -> dict[str, Any]:
    numpy_state = np.random.get_state()
    cuda_state = None
    if torch.cuda.is_available():
        cuda_device = torch.cuda.current_device() if device is None else device
        cuda_state = torch.cuda.get_rng_state(device=cuda_device).cpu()
    return {
        "python": random.getstate(),
        "numpy": {
            "bit_generator": str(numpy_state[0]),
            "state": torch.from_numpy(numpy_state[1].copy()),
            "position": int(numpy_state[2]),
            "has_gauss": int(numpy_state[3]),
            "cached_gaussian": float(numpy_state[4]),
        },
        "torch_cpu": torch.get_rng_state().cpu(),
        "torch_cuda": cuda_state,
    }


def restore_rng_state(
    rng_state: Mapping[str, Any] | None,
    *,
    device: torch.device | str | int | None = None,
    required: bool = True,
) -> bool:
    if rng_state is None:
        if required:
            raise KeyError("rng_state missing from checkpoint payload")
        return False

    python_state = rng_state.get("python")
    numpy_state = rng_state.get("numpy")
    torch_cpu_state = rng_state.get("torch_cpu")
    if python_state is None or numpy_state is None or torch_cpu_state is None:
        raise CheckpointValidationError(
            "rng_state must contain python, numpy, and torch_cpu states"
        )

    numpy_keys = numpy_state.get("state")
    if not isinstance(numpy_keys, torch.Tensor):
        raise CheckpointValidationError("rng_state.numpy.state must be a tensor")

    random.setstate(python_state)
    np.random.set_state(
        (
            str(numpy_state["bit_generator"]),
            numpy_keys.detach().cpu().numpy().astype(np.uint32, copy=True),
            int(numpy_state["position"]),
            int(numpy_state["has_gauss"]),
            float(numpy_state["cached_gaussian"]),
        )
    )
    if not isinstance(torch_cpu_state, torch.Tensor):
        raise CheckpointValidationError("rng_state.torch_cpu must be a tensor")
    torch.set_rng_state(torch_cpu_state.detach().cpu())

    torch_cuda_state = rng_state.get("torch_cuda")
    if torch_cuda_state is not None:
        if not torch.cuda.is_available():
            raise CheckpointValidationError(
                "Checkpoint contains CUDA RNG state but CUDA is unavailable"
            )
        if not isinstance(torch_cuda_state, torch.Tensor):
            raise CheckpointValidationError("rng_state.torch_cuda must be a tensor")
        cuda_device = torch.cuda.current_device() if device is None else device
        torch.cuda.set_rng_state(torch_cuda_state.detach().cpu(), device=cuda_device)
    return True


def build_committed_metadata(
    checkpoint_dir: Path,
    payload_metadata: Mapping[str, Any],
) -> dict[str, Any]:
    metadata = dict(payload_metadata)
    world_size = int(metadata.get("world_size", -1))
    if world_size <= 0:
        raise CheckpointValidationError(
            f"Checkpoint world_size must be > 0, got {world_size}"
        )

    rank_files = [f"rank_{rank}.pt" for rank in range(world_size)]
    rank_commit_markers = [f"rank_{rank}.json" for rank in range(world_size)]
    rank_file_sizes: dict[str, int] = {}
    rank_file_sha256: dict[str, str] = {}
    identity_keys = (
        "algorithm",
        "global_step",
        "next_iter_idx",
        "world_size",
        "task_suite_name",
        "task_id",
        "config_signature",
        "attempt_id",
    )
    for rank, rank_file in enumerate(rank_files):
        rank_path = Path(checkpoint_dir) / rank_file
        try:
            size = int(rank_path.stat().st_size)
        except FileNotFoundError as exc:
            raise IncompleteCheckpointError(
                f"Missing rank checkpoint before commit: {rank_path}"
            ) from exc
        if size <= 0:
            raise IncompleteCheckpointError(
                f"Empty rank checkpoint before commit: {rank_path}"
            )
        rank_file_sizes[rank_file] = size
        marker_path = rank_commit_marker_path(checkpoint_dir, rank)
        try:
            with marker_path.open("r", encoding="utf-8") as handle:
                marker = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            raise IncompleteCheckpointError(
                f"Rank commit marker is unreadable: {marker_path}: {exc}"
            ) from exc
        if not isinstance(marker, dict):
            raise IncompleteCheckpointError(
                f"Rank commit marker must be a JSON object: {marker_path}"
            )
        if marker.get("rank_file") != rank_file:
            raise IncompleteCheckpointError(
                f"Rank commit marker points to {marker.get('rank_file')!r}; "
                f"expected {rank_file!r}"
            )
        if int(marker.get("rank_file_size", -1)) != size:
            raise IncompleteCheckpointError(
                f"Rank commit marker size mismatch for {rank_path}"
            )
        actual_sha256 = _sha256_file(rank_path)
        marker_sha256 = marker.get("rank_file_sha256")
        if marker_sha256 != actual_sha256:
            raise IncompleteCheckpointError(
                f"Rank commit marker digest mismatch for {rank_path}"
            )
        rank_file_sha256[rank_file] = actual_sha256
        if int(marker.get("rank", -1)) != rank:
            raise IncompleteCheckpointError(
                f"Rank commit marker rank mismatch in {marker_path}"
            )
        for key in identity_keys:
            if marker.get(key) != metadata.get(key):
                raise CheckpointIdentityError(
                    f"Rank {rank} commit marker {key} mismatch: "
                    f"marker={marker.get(key)!r}, rank0={metadata.get(key)!r}"
                )

    metadata.update(
        {
            "commit_complete": True,
            "committed_at_utc": datetime.now(timezone.utc).isoformat(),
            "checkpoint_dir": str(Path(checkpoint_dir)),
            "rank_files": rank_files,
            "rank_commit_markers": rank_commit_markers,
            "rank_file_sizes": rank_file_sizes,
            "rank_file_sha256": rank_file_sha256,
        }
    )
    return metadata


def prepare_checkpoint_write(
    checkpoint_dir: Path,
    *,
    rank: int,
    checkpoint_root: Path,
    validation_kwargs: Mapping[str, Any],
    current_attempt_id: str,
) -> tuple[bool, dict[str, Any] | None]:
    checkpoint_dir = Path(checkpoint_dir)
    metadata_path = checkpoint_dir / "metadata.json"
    decision: list[dict[str, Any] | None] = [None]
    if int(rank) == 0:
        try:
            if not metadata_path.exists():
                write_pending_checkpoint_pointer(
                    checkpoint_root,
                    checkpoint_dir,
                    {
                        "global_step": checkpoint_step(checkpoint_dir),
                        "attempt_id": current_attempt_id,
                    },
                )
                decision[0] = {"action": "write"}
            else:
                try:
                    committed_metadata = validate_checkpoint_dir(
                        checkpoint_dir,
                        **dict(validation_kwargs),
                    )
                except IncompleteCheckpointError:
                    metadata_path.unlink(missing_ok=True)
                    write_pending_checkpoint_pointer(
                        checkpoint_root,
                        checkpoint_dir,
                        {
                            "global_step": checkpoint_step(checkpoint_dir),
                            "attempt_id": current_attempt_id,
                        },
                    )
                    decision[0] = {"action": "write"}
                else:
                    committed_attempt_id = committed_metadata.get("attempt_id")
                    if committed_attempt_id != current_attempt_id:
                        raise CheckpointIdentityError(
                            "Refusing to overwrite or silently reuse a checkpoint "
                            f"committed by another attempt: checkpoint_attempt="
                            f"{committed_attempt_id!r}, current_attempt="
                            f"{current_attempt_id!r}"
                        )
                    write_latest_checkpoint_pointer(
                        checkpoint_root,
                        checkpoint_dir,
                        committed_metadata,
                    )
                    clear_pending_checkpoint_pointer(checkpoint_root)
                    decision[0] = {
                        "action": "skip",
                        "metadata": committed_metadata,
                    }
        except Exception as exc:
            decision[0] = {
                "action": "error",
                "error_type": type(exc).__name__,
                "error": str(exc),
            }

    if dist.is_available() and dist.is_initialized():
        dist.broadcast_object_list(decision, src=0)
    result = decision[0]
    if not isinstance(result, dict):
        raise RuntimeError("Rank 0 did not broadcast a checkpoint write decision")
    action = result.get("action")
    if action == "error":
        error_message = (
            f"Checkpoint write preparation failed with {result.get('error_type')}: "
            f"{result.get('error')}"
        )
        if result.get("error_type") == "CheckpointIdentityError":
            raise CheckpointIdentityError(error_message)
        raise CheckpointValidationError(error_message)
    if action == "skip":
        metadata = result.get("metadata")
        if not isinstance(metadata, dict):
            raise CheckpointValidationError(
                "Checkpoint skip decision is missing committed metadata"
            )
        return False, metadata
    if action != "write":
        raise CheckpointValidationError(
            f"Unsupported checkpoint write action: {action!r}"
        )
    return True, None


def commit_checkpoint_metadata(
    checkpoint_dir: Path,
    *,
    rank: int,
    checkpoint_root: Path,
    payload_metadata: Mapping[str, Any],
) -> dict[str, Any]:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()

    result: list[dict[str, Any] | None] = [None]
    if int(rank) == 0:
        try:
            metadata_to_write = build_committed_metadata(
                checkpoint_dir,
                payload_metadata,
            )
            atomic_write_json(
                metadata_to_write,
                Path(checkpoint_dir) / "metadata.json",
            )
            write_latest_checkpoint_pointer(
                checkpoint_root,
                checkpoint_dir,
                metadata_to_write,
            )
            clear_pending_checkpoint_pointer(checkpoint_root)
            result[0] = {
                "status": "committed",
                "metadata": metadata_to_write,
            }
        except Exception as exc:
            result[0] = {
                "status": "error",
                "error_type": type(exc).__name__,
                "error": str(exc),
            }

    if dist.is_available() and dist.is_initialized():
        dist.broadcast_object_list(result, src=0)
    commit_result = result[0]
    if not isinstance(commit_result, dict):
        raise RuntimeError("Rank 0 did not broadcast a checkpoint commit result")
    if commit_result.get("status") == "error":
        error_message = (
            f"Checkpoint metadata commit failed with "
            f"{commit_result.get('error_type')}: {commit_result.get('error')}"
        )
        if commit_result.get("error_type") == "CheckpointIdentityError":
            raise CheckpointIdentityError(error_message)
        raise CheckpointValidationError(error_message)
    metadata = commit_result.get("metadata")
    if commit_result.get("status") != "committed" or not isinstance(metadata, dict):
        raise CheckpointValidationError(
            f"Invalid checkpoint commit result: {commit_result!r}"
        )
    return metadata


def _read_metadata(checkpoint_dir: Path) -> dict[str, Any]:
    metadata_path = Path(checkpoint_dir) / "metadata.json"
    if not metadata_path.is_file():
        raise IncompleteCheckpointError(
            f"Checkpoint commit marker is missing: {metadata_path}"
        )
    try:
        with metadata_path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise IncompleteCheckpointError(
            f"Checkpoint metadata is unreadable: {metadata_path}: {exc}"
        ) from exc
    if not isinstance(metadata, dict):
        raise IncompleteCheckpointError(
            f"Checkpoint metadata must be a JSON object: {metadata_path}"
        )
    return metadata


def _validate_expected_field(
    metadata: Mapping[str, Any],
    *,
    key: str,
    expected: Any,
) -> None:
    if expected is None:
        return
    if key not in metadata or metadata.get(key) is None:
        raise CheckpointIdentityError(
            f"Checkpoint metadata is missing required identity field {key!r}"
        )

    actual = metadata[key]
    if key in {"task_id", "world_size"}:
        actual = int(actual)
        expected = int(expected)
    else:
        actual = str(actual)
        expected = str(expected)
    if actual != expected:
        raise CheckpointIdentityError(
            f"Checkpoint {key} mismatch: checkpoint={actual!r}, current={expected!r}"
        )


def validate_checkpoint_dir(
    checkpoint_dir: Path,
    *,
    expected_algorithm: str | None = None,
    expected_task_suite: str | None = None,
    expected_task_id: int | None = None,
    expected_world_size: int | None = None,
    expected_config_signature: str | None = None,
    expected_config_identity: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    checkpoint_dir = Path(checkpoint_dir)
    if not checkpoint_dir.is_dir():
        raise IncompleteCheckpointError(
            f"Checkpoint directory does not exist: {checkpoint_dir}"
        )

    metadata = _read_metadata(checkpoint_dir)
    try:
        global_step = int(metadata["global_step"])
        next_iter_idx = int(metadata["next_iter_idx"])
        world_size = int(metadata["world_size"])
    except (KeyError, TypeError, ValueError) as exc:
        raise IncompleteCheckpointError(
            f"Checkpoint metadata has invalid step/world-size fields: {checkpoint_dir}"
        ) from exc

    if metadata.get("commit_complete") is not True:
        raise IncompleteCheckpointError(
            f"Checkpoint is missing commit_complete=true: {checkpoint_dir}"
        )
    if global_step <= 0 or next_iter_idx <= 0:
        raise IncompleteCheckpointError(
            f"Checkpoint steps must be > 0, got global_step={global_step}, "
            f"next_iter_idx={next_iter_idx}"
        )
    if next_iter_idx != global_step:
        raise IncompleteCheckpointError(
            f"Checkpoint next_iter_idx={next_iter_idx} must equal global_step={global_step}"
        )
    path_step = checkpoint_step(checkpoint_dir)
    if path_step > 0 and path_step != global_step:
        raise IncompleteCheckpointError(
            f"Checkpoint directory step={path_step} does not match metadata "
            f"global_step={global_step}"
        )
    if world_size <= 0:
        raise IncompleteCheckpointError(
            f"Checkpoint world_size must be > 0, got {world_size}"
        )

    expected_rank_files = [f"rank_{rank}.pt" for rank in range(world_size)]
    expected_rank_markers = [f"rank_{rank}.json" for rank in range(world_size)]
    rank_files = metadata.get("rank_files")
    if rank_files != expected_rank_files:
        raise IncompleteCheckpointError(
            "Checkpoint rank_files does not match world_size: "
            f"rank_files={rank_files!r}, world_size={world_size}"
        )
    rank_markers = metadata.get("rank_commit_markers")
    if rank_markers != expected_rank_markers:
        raise IncompleteCheckpointError(
            "Checkpoint rank_commit_markers does not match world_size: "
            f"rank_commit_markers={rank_markers!r}, world_size={world_size}"
        )
    recorded_sizes = metadata.get("rank_file_sizes", {})
    if not isinstance(recorded_sizes, dict):
        raise IncompleteCheckpointError("rank_file_sizes must be a JSON object")
    recorded_sha256 = metadata.get("rank_file_sha256", {})
    if not isinstance(recorded_sha256, dict):
        raise IncompleteCheckpointError("rank_file_sha256 must be a JSON object")

    marker_identity_keys = (
        "algorithm",
        "global_step",
        "next_iter_idx",
        "world_size",
        "task_suite_name",
        "task_id",
        "config_signature",
        "attempt_id",
    )
    for rank, rank_file in enumerate(expected_rank_files):
        rank_path = checkpoint_dir / rank_file
        try:
            actual_size = int(rank_path.stat().st_size)
        except FileNotFoundError as exc:
            raise IncompleteCheckpointError(
                f"Missing rank checkpoint: {rank_path}"
            ) from exc
        if actual_size <= 0:
            raise IncompleteCheckpointError(f"Empty rank checkpoint: {rank_path}")
        try:
            recorded_size = int(recorded_sizes[rank_file])
        except (KeyError, TypeError, ValueError) as exc:
            raise IncompleteCheckpointError(
                f"Missing recorded size for {rank_file}"
            ) from exc
        if recorded_size != actual_size:
            raise IncompleteCheckpointError(
                f"Rank checkpoint size mismatch for {rank_path}: "
                f"metadata={recorded_size}, actual={actual_size}"
            )
        actual_sha256 = _sha256_file(rank_path)
        metadata_sha256 = recorded_sha256.get(rank_file)
        if metadata_sha256 != actual_sha256:
            raise IncompleteCheckpointError(
                f"Rank checkpoint digest mismatch for {rank_path}"
            )
        marker_path = rank_commit_marker_path(checkpoint_dir, rank)
        try:
            with marker_path.open("r", encoding="utf-8") as handle:
                marker = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            raise IncompleteCheckpointError(
                f"Rank commit marker is unreadable: {marker_path}: {exc}"
            ) from exc
        if not isinstance(marker, dict):
            raise IncompleteCheckpointError(
                f"Rank commit marker must be a JSON object: {marker_path}"
            )
        if marker.get("rank_file") != rank_file:
            raise IncompleteCheckpointError(
                f"Rank marker {marker_path} does not point to {rank_file}"
            )
        if int(marker.get("rank_file_size", -1)) != actual_size:
            raise IncompleteCheckpointError(
                f"Rank marker size mismatch for {rank_path}"
            )
        if marker.get("rank_file_sha256") != actual_sha256:
            raise IncompleteCheckpointError(
                f"Rank marker digest mismatch for {rank_path}"
            )
        if int(marker.get("rank", -1)) != rank:
            raise IncompleteCheckpointError(
                f"Rank marker rank mismatch in {marker_path}"
            )
        for key in marker_identity_keys:
            if marker.get(key) != metadata.get(key):
                raise CheckpointIdentityError(
                    f"Rank marker {key} mismatch for rank {rank}: "
                    f"marker={marker.get(key)!r}, metadata={metadata.get(key)!r}"
                )

    _validate_expected_field(
        metadata,
        key="algorithm",
        expected=expected_algorithm,
    )
    _validate_expected_field(
        metadata,
        key="task_suite_name",
        expected=expected_task_suite,
    )
    _validate_expected_field(
        metadata,
        key="task_id",
        expected=expected_task_id,
    )
    _validate_expected_field(
        metadata,
        key="world_size",
        expected=expected_world_size,
    )
    if expected_config_signature is not None:
        recorded_signature = metadata.get("config_signature")
        if recorded_signature != expected_config_signature:
            recorded_identity = metadata.get("config_identity")
            if not (
                isinstance(recorded_identity, Mapping)
                and expected_config_identity is not None
                and config_identities_semantically_equal(
                    recorded_identity,
                    expected_config_identity,
                )
            ):
                raise CheckpointIdentityError(
                    "Checkpoint config_signature mismatch: "
                    f"checkpoint={recorded_signature!r}, "
                    f"current={expected_config_signature!r}"
                )
    return metadata


def validate_rank_payload_metadata(
    payload_metadata: Mapping[str, Any],
    committed_metadata: Mapping[str, Any],
    *,
    rank: int,
) -> None:
    for key in (
        "global_step",
        "next_iter_idx",
        "world_size",
        "algorithm",
        "task_suite_name",
        "task_id",
        "config_signature",
        "attempt_id",
    ):
        committed_value = committed_metadata.get(key)
        payload_value = payload_metadata.get(key)
        if committed_value is None or payload_value is None:
            raise CheckpointValidationError(
                f"Rank payload or committed metadata is missing {key!r}"
            )
        if payload_value != committed_value:
            raise CheckpointValidationError(
                f"Rank payload metadata mismatch for {key}: "
                f"payload={payload_value!r}, committed={committed_value!r}"
            )
    payload_rank = payload_metadata.get("rank")
    if payload_rank is None or int(payload_rank) != int(rank):
        raise CheckpointValidationError(
            f"Rank payload has rank={payload_rank!r}; expected rank={rank}"
        )


def _checkpoint_from_pointer(
    checkpoint_root: Path,
    *,
    pointer_name: str,
    checkpoint_key: str,
) -> Path | None:
    pointer_path = checkpoint_root / pointer_name
    if not pointer_path.is_file():
        return None
    try:
        with pointer_path.open("r", encoding="utf-8") as handle:
            pointer = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise IncompleteCheckpointError(
            f"Checkpoint pointer is unreadable: {pointer_path}: {exc}"
        ) from exc
    if not isinstance(pointer, dict):
        raise IncompleteCheckpointError(
            f"Checkpoint pointer must be a JSON object: {pointer_path}"
        )
    checkpoint_name = pointer.get(checkpoint_key)
    if not isinstance(checkpoint_name, str) or not checkpoint_name:
        raise IncompleteCheckpointError(
            f"{checkpoint_key} is missing from {pointer_path}"
        )
    if Path(checkpoint_name).name != checkpoint_name or checkpoint_step(
        Path(checkpoint_name)
    ) <= 0:
        raise IncompleteCheckpointError(
            f"Unsafe or invalid {checkpoint_key}={checkpoint_name!r} in {pointer_path}"
        )
    pointer_step = pointer.get("global_step")
    if pointer_step is not None and int(pointer_step) != checkpoint_step(
        Path(checkpoint_name)
    ):
        raise IncompleteCheckpointError(
            f"Checkpoint pointer step mismatch in {pointer_path}: "
            f"pointer={pointer_step!r}, checkpoint={checkpoint_name!r}"
        )
    return checkpoint_root / checkpoint_name


def _checkpoint_from_latest_pointer(checkpoint_root: Path) -> Path | None:
    return _checkpoint_from_pointer(
        checkpoint_root,
        pointer_name="latest.json",
        checkpoint_key="latest_checkpoint",
    )


def _checkpoint_from_pending_pointer(checkpoint_root: Path) -> Path | None:
    return _checkpoint_from_pointer(
        checkpoint_root,
        pointer_name="pending.json",
        checkpoint_key="pending_checkpoint",
    )


def _candidate_checkpoint_dirs(
    candidate: Path,
    *,
    allow_scan: bool,
) -> list[Path]:
    candidate = Path(candidate).expanduser()
    if candidate.is_file():
        candidate = candidate.parent
    if (candidate / "metadata.json").exists() or checkpoint_step(candidate) > 0:
        return [candidate]

    roots: list[Path] = []
    nested_root = candidate / "checkpoints"
    if nested_root.is_dir():
        roots.append(nested_root)
    if candidate.is_dir():
        roots.append(candidate)

    candidates: dict[str, Path] = {}
    for root in roots:
        pending_checkpoint = _checkpoint_from_pending_pointer(root)
        if pending_checkpoint is not None:
            if (pending_checkpoint / "metadata.json").is_file():
                candidates[str(pending_checkpoint.resolve())] = pending_checkpoint
            elif not pending_checkpoint.is_dir():
                raise IncompleteCheckpointError(
                    "Pending checkpoint pointer is stale: "
                    f"{root / 'pending.json'} -> {pending_checkpoint}"
                )
        pointer_checkpoint = _checkpoint_from_latest_pointer(root)
        if pointer_checkpoint is not None:
            candidates[str(pointer_checkpoint.resolve())] = pointer_checkpoint
        if allow_scan:
            for child in root.iterdir():
                if child.is_dir() and checkpoint_step(child) > 0:
                    candidates[str(child.resolve())] = child
    return sorted(candidates.values(), key=checkpoint_step, reverse=True)


def resolve_checkpoint_dir(
    candidate: Path,
    *,
    expected_algorithm: str | None = None,
    expected_task_suite: str | None = None,
    expected_task_id: int | None = None,
    expected_world_size: int | None = None,
    expected_config_signature: str | None = None,
    expected_config_identity: Mapping[str, Any] | None = None,
    required: bool = True,
    allow_scan: bool = True,
) -> tuple[Path | None, dict[str, Any] | None]:
    candidate = Path(candidate).expanduser()
    checkpoint_dirs = _candidate_checkpoint_dirs(candidate, allow_scan=allow_scan)
    if not checkpoint_dirs:
        if required:
            raise FileNotFoundError(
                "No checkpoint directories found in explicit resume candidate: "
                f"{candidate}"
            )
        return None, None

    incomplete_errors: list[str] = []
    identity_errors: list[str] = []
    for checkpoint_dir in checkpoint_dirs:
        try:
            metadata = validate_checkpoint_dir(
                checkpoint_dir,
                expected_algorithm=expected_algorithm,
                expected_task_suite=expected_task_suite,
                expected_task_id=expected_task_id,
                expected_world_size=expected_world_size,
                expected_config_signature=expected_config_signature,
                expected_config_identity=expected_config_identity,
            )
        except CheckpointIdentityError as exc:
            identity_errors.append(f"{checkpoint_dir}: {exc}")
            continue
        except (IncompleteCheckpointError, OSError) as exc:
            incomplete_errors.append(f"{checkpoint_dir}: {exc}")
            continue
        return checkpoint_dir.resolve(), metadata

    if identity_errors:
        details = "; ".join(identity_errors[:4])
        raise CheckpointIdentityError(
            f"Checkpoint identity validation failed under {candidate}: {details}"
        )
    if required:
        details = "; ".join(incomplete_errors[:4])
        raise IncompleteCheckpointError(
            f"No complete checkpoint found under {candidate}: {details}"
        )
    return None, None


def latest_complete_checkpoint_dir(checkpoint_root: Path) -> Path | None:
    checkpoint_dir, _ = resolve_checkpoint_dir(
        checkpoint_root,
        required=False,
        allow_scan=True,
    )
    return checkpoint_dir
