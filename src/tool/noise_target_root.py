from __future__ import annotations

import json
import multiprocessing as mp
import random
import shutil
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import msgpack
import numpy as np
import torch
from loguru import logger
from omegaconf import OmegaConf

from src.agent.inference_agent import InferenceAgent
from src.dataset.dataset import TrajectoryImageArrayCache, load_traj_proprio_action
from src.tool.dsrl_actor_supervision import (
    _collect_human_target_manifest,
    _freeze_agent_for_inversion,
    _infer_actor_target_entries_from_tensor_views,
    _load_raw_observation,
    _build_tensor_observation_view,
    _move_actor_runtime_to_device,
    _prepare_runtime_cfg,
    _resolve_target_build_settings,
)
from src.trainer.DSRLTrainer import DSRLTrainer
from src.trainer.NoiseSFTTrainer import TARGET_ROOT_INDEX_NAME


DEFAULT_TARGET_SHARD_FLUSH_ENTRIES = 1024


def _write_target_shard(
    *,
    target_root: Path,
    worker_id: int,
    part_index: int,
    entries: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    ordered = sorted(entries, key=lambda item: (int(item["global_sample_id"]), int(item["augment_index"])))
    shard_rel = Path("shards") / f"worker_{int(worker_id):02d}_part_{int(part_index):06d}"
    shard_dir = target_root / shard_rel
    shard_dir.mkdir(parents=True, exist_ok=True)

    pixels = np.stack([np.asarray(item["pixels"], dtype=np.uint8) for item in ordered], axis=0)
    state = np.stack([np.asarray(item["state"], dtype=np.float32) for item in ordered], axis=0)
    noise_target = np.stack([np.asarray(item["noise_target"], dtype=np.float32) for item in ordered], axis=0)
    np.save(shard_dir / "pixels.npy", pixels, allow_pickle=False)
    np.save(shard_dir / "state.npy", state, allow_pickle=False)
    np.save(shard_dir / "noise_target.npy", noise_target, allow_pickle=False)

    meta_entries: List[Dict[str, Any]] = []
    for item in ordered:
        meta_entry = {
            "global_sample_id": int(item["global_sample_id"]),
            "traj_dir": str(item["traj_dir"]),
            "step_index": int(item["step_index"]),
            "augment_index": int(item["augment_index"]),
            "is_augmented": bool(item["is_augmented"]),
            "image_aug_seed": item.get("image_aug_seed", None),
            "action_loss": float(item["action_loss"]),
        }
        for key in (
            "loss",
            "actor_prior_loss",
            "latent_norm_loss",
            "inverse_step_residual_rmse_mean",
            "inverse_step_residual_rmse_max",
            "latent_refine_reg_loss",
        ):
            if key in item:
                meta_entry[key] = float(item[key])
        meta_entries.append(meta_entry)

    meta_payload = {
        "version": 1,
        "worker_id": int(worker_id),
        "part_index": int(part_index),
        "num_entries": int(len(ordered)),
        "entries": meta_entries,
    }
    (shard_dir / "meta.msgpack").write_bytes(msgpack.packb(meta_payload, use_bin_type=True))
    return {
        "relative_dir": str(shard_rel),
        "num_entries": int(len(ordered)),
        "worker_id": int(worker_id),
        "part_index": int(part_index),
    }


def _noise_target_worker_main(
    *,
    worker_id: int,
    device: str,
    cfg_payload: Mapping[str, Any],
    dsrl_checkpoint: str,
    base_checkpoint: str,
    target_root: str,
    settings: Mapping[str, Any],
    task_queue: mp.Queue,
    result_queue: mp.Queue,
    shard_flush_entries: int,
) -> None:
    try:
        if str(device).startswith("cuda:"):
            torch.cuda.set_device(int(str(device).split(":")[1]))

        cfg = OmegaConf.create(cfg_payload)
        runtime_cfg = _prepare_runtime_cfg(cfg, str(device), base_checkpoint=base_checkpoint)
        trainer = DSRLTrainer(runtime_cfg)
        trainer.load_checkpoint(dsrl_checkpoint)
        _move_actor_runtime_to_device(trainer, str(device))

        agent = InferenceAgent(runtime_cfg)
        _freeze_agent_for_inversion(agent)

        proprio_cache: Dict[str, np.ndarray] = {}
        pending_views: List[Dict[str, Any]] = []
        pending_futures: Dict[Future, Dict[str, Any]] = {}
        shard_entries: List[Dict[str, Any]] = []
        shard_manifests: List[Dict[str, Any]] = []
        num_base_samples = 0
        num_target_views = 0
        noise_abs_max = 0.0
        part_index = 0
        image_aug_executor = (
            ThreadPoolExecutor(max_workers=int(settings["image_aug_num_workers"]))
            if int(settings["image_aug_num_workers"]) > 1
            else None
        )
        image_cache = TrajectoryImageArrayCache(
            enabled=bool(settings["enable_image_cache"]),
            max_trajs=int(settings["image_cache_max_trajs"]),
        )

        def flush_shard_entries() -> None:
            nonlocal shard_entries, part_index
            if not shard_entries:
                return
            shard_manifest = _write_target_shard(
                target_root=Path(target_root),
                worker_id=int(worker_id),
                part_index=int(part_index),
                entries=shard_entries,
            )
            shard_manifests.append(shard_manifest)
            shard_entries = []
            part_index += 1

        def flush_pending(*, final: bool = False) -> None:
            nonlocal num_target_views, shard_entries, noise_abs_max
            batch_size = int(settings["sample_batch_size"])
            while pending_views and (final or len(pending_views) >= batch_size):
                current_batch = pending_views[:batch_size]
                del pending_views[:batch_size]
                current_entries = _infer_actor_target_entries_from_tensor_views(
                    agent=agent,
                    trainer=trainer,
                    tensor_views=current_batch,
                    settings=settings,
                )
                if current_entries:
                    batch_noise_abs_max = max(
                        float(np.max(np.abs(entry["noise_target"]))) for entry in current_entries
                    )
                    noise_abs_max = max(float(noise_abs_max), float(batch_noise_abs_max))
                shard_entries.extend(current_entries)
                num_target_views += len(current_entries)
                if len(shard_entries) >= int(shard_flush_entries):
                    flush_shard_entries()

        def collect_augmented_views(*, executor_final: bool = False) -> None:
            if not pending_futures:
                return
            if executor_final:
                done_futures = list(pending_futures.keys())
            else:
                done_futures, _ = wait(list(pending_futures.keys()), return_when=FIRST_COMPLETED)
            for future in done_futures:
                metadata = pending_futures.pop(future)
                pending_views.append({**future.result(), **metadata})
            flush_pending(final=False)

        while True:
            sample_batch = task_queue.get()
            if sample_batch is None:
                break
            for sample in sample_batch:
                traj_key = str(sample["traj_dir"])
                traj_path = Path(traj_key)
                if traj_key not in proprio_cache:
                    proprio_cache[traj_key], _ = load_traj_proprio_action(
                        traj_path,
                        use_gripper_master=bool(settings["use_gripper_master"]),
                    )
                raw_observation = _load_raw_observation(
                    traj_dir=traj_path,
                    step_index=int(sample["step_index"]),
                    proprio_series=proprio_cache[traj_key],
                    image_key=str(settings["image_key"]),
                    wrist_key=settings["wrist_key"],
                    extension=str(settings["extension"]),
                    task_description=str(sample["task_description"]),
                    image_cache=image_cache,
                )
                for view_spec in sample["view_specs"]:
                    metadata = {
                        "sample": sample,
                    }
                    if image_aug_executor is None:
                        pending_views.append(
                            {
                                **_build_tensor_observation_view(
                                    raw_observation=raw_observation,
                                    augment_index=int(view_spec["augment_index"]),
                                    is_augmented=bool(view_spec["is_augmented"]),
                                    image_aug_seed=view_spec["image_aug_seed"],
                                ),
                                **metadata,
                            }
                        )
                    else:
                        future = image_aug_executor.submit(
                            _build_tensor_observation_view,
                            raw_observation=raw_observation,
                            augment_index=int(view_spec["augment_index"]),
                            is_augmented=bool(view_spec["is_augmented"]),
                            image_aug_seed=view_spec["image_aug_seed"],
                        )
                        pending_futures[future] = metadata
                        while len(pending_futures) >= int(settings["max_pending_aug_views"]):
                            collect_augmented_views(executor_final=False)
                num_base_samples += 1
                flush_pending(final=False)

        collect_augmented_views(executor_final=True)
        if image_aug_executor is not None:
            image_aug_executor.shutdown(wait=True)
        flush_pending(final=True)
        flush_shard_entries()

        result_queue.put(
            {
                "status": "ok",
                "worker_id": int(worker_id),
                "num_base_samples": int(num_base_samples),
                "num_target_views": int(num_target_views),
                "noise_abs_max": float(noise_abs_max),
                "shards": shard_manifests,
            }
        )
    except Exception:
        result_queue.put(
            {
                "status": "error",
                "worker_id": int(worker_id),
                "traceback": traceback.format_exc(),
            }
        )


def build_noise_target_root(
    *,
    cfg: Any,
    data_roots: Sequence[str],
    dsrl_checkpoint: str,
    base_checkpoint: str,
    target_root: str,
    worker_devices: Sequence[str],
    inversion_sample_batch_size: Optional[int] = None,
    fixed_point_refine_lr: float = 1e-2,
    lambda_actor_prior: float = 1e-2,
    lambda_norm: float = 1e-4,
    decision_stride_override: Optional[int] = None,
    force_original_only: bool = False,
    sample_limit: Optional[int] = None,
    sample_seed: Optional[int] = None,
    image_aug_seed_offset: int = 0,
    shard_flush_entries: int = DEFAULT_TARGET_SHARD_FLUSH_ENTRIES,
) -> Dict[str, Any]:
    settings = _resolve_target_build_settings(
        cfg,
        data_roots=data_roots,
        inversion_sample_batch_size=inversion_sample_batch_size,
        fixed_point_refine_lr=fixed_point_refine_lr,
        lambda_actor_prior=lambda_actor_prior,
        lambda_norm=lambda_norm,
        decision_stride_override=decision_stride_override,
        force_original_only=force_original_only,
        image_aug_seed_offset=image_aug_seed_offset,
    )
    manifest_info = _collect_human_target_manifest(
        data_roots=data_roots,
        settings=settings,
        sample_limit=sample_limit,
        sample_seed=sample_seed,
    )
    manifest = manifest_info["manifest"]
    if not manifest:
        raise RuntimeError("No target samples found for noise target root build")

    target_root_path = Path(target_root).expanduser().resolve()
    if target_root_path.exists():
        shutil.rmtree(target_root_path)
    (target_root_path / "shards").mkdir(parents=True, exist_ok=True)

    devices = [str(device) for device in worker_devices]
    if not devices:
        raise ValueError("worker_devices must not be empty")
    logger.info(
        f"[target_root] building dynamic target root at {target_root_path} "
        f"| num_base_samples={manifest_info['num_human_samples']} "
        f"| num_target_views={manifest_info['num_target_views']} "
        f"| devices={devices}"
    )

    ctx = mp.get_context("spawn")
    task_queue: mp.Queue = ctx.Queue(maxsize=max(2, len(devices) * 2))
    result_queue: mp.Queue = ctx.Queue()

    task_chunk_size = max(1, int(settings["sample_batch_size"]))
    worker_settings = {key: value for key, value in dict(settings).items() if key != "finetune_cfg"}
    cfg_payload = OmegaConf.to_container(cfg, resolve=False)
    workers = []
    for worker_id, device in enumerate(devices):
        process = ctx.Process(
            target=_noise_target_worker_main,
            kwargs={
                "worker_id": int(worker_id),
                "device": str(device),
                "cfg_payload": cfg_payload,
                "dsrl_checkpoint": str(Path(dsrl_checkpoint).expanduser().resolve()),
                "base_checkpoint": str(Path(base_checkpoint).expanduser().resolve()),
                "target_root": str(target_root_path),
                "settings": worker_settings,
                "task_queue": task_queue,
                "result_queue": result_queue,
                "shard_flush_entries": int(shard_flush_entries),
            },
        )
        process.start()
        workers.append(process)

    for start in range(0, len(manifest), task_chunk_size):
        task_queue.put(manifest[start : start + task_chunk_size])
    for _ in workers:
        task_queue.put(None)

    shard_manifests: List[Dict[str, Any]] = []
    total_base_samples = 0
    total_target_views = 0
    global_noise_abs_max = 0.0
    finished_workers = 0
    try:
        while finished_workers < len(workers):
            message = result_queue.get()
            if message.get("status") != "ok":
                raise RuntimeError(
                    f"Target-root worker {message.get('worker_id')} failed:\n{message.get('traceback', '')}"
                )
            finished_workers += 1
            total_base_samples += int(message["num_base_samples"])
            total_target_views += int(message["num_target_views"])
            global_noise_abs_max = max(float(global_noise_abs_max), float(message.get("noise_abs_max", 0.0)))
            shard_manifests.extend(list(message.get("shards", [])))
    finally:
        for process in workers:
            process.join(timeout=5)
        for process in workers:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
        for process in workers:
            if process.exitcode not in {0, None}:
                raise RuntimeError(f"Target-root worker exited with code {process.exitcode}")

    index_payload = {
        "version": 1,
        "built_at": float(time.time()),
        "target_root": str(target_root_path),
        "data_roots": [str(Path(path).expanduser().resolve()) for path in data_roots],
        "dsrl_checkpoint": str(Path(dsrl_checkpoint).expanduser().resolve()),
        "base_checkpoint": str(Path(base_checkpoint).expanduser().resolve()),
        "decision_stride": int(settings["decision_stride"]),
        "num_human_samples": int(total_base_samples),
        "num_available_human_samples": int(manifest_info["num_available_human_samples"]),
        "num_target_views": int(total_target_views),
        "noise_abs_max": float(global_noise_abs_max),
        "shards": sorted(
            shard_manifests,
            key=lambda item: (int(item["worker_id"]), int(item["part_index"])),
        ),
    }
    (target_root_path / TARGET_ROOT_INDEX_NAME).write_bytes(msgpack.packb(index_payload, use_bin_type=True))
    logger.info(
        f"[target_root] complete | target_root={target_root_path} "
        f"| num_target_views={total_target_views} | noise_abs_max={float(global_noise_abs_max):.6f} "
        f"| num_shards={len(index_payload['shards'])}"
    )
    return {
        "target_root": str(target_root_path),
        "num_human_samples": int(total_base_samples),
        "num_available_human_samples": int(manifest_info["num_available_human_samples"]),
        "num_target_views": int(total_target_views),
        "noise_abs_max": float(global_noise_abs_max),
        "num_shards": int(len(index_payload["shards"])),
    }
