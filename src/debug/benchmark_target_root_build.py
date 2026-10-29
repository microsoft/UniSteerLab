from __future__ import annotations

import argparse
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np
import torch
from loguru import logger
from omegaconf import OmegaConf

from src.agent.inference_agent import InferenceAgent
from src.dataset.dataset import TrajectoryImageArrayCache, load_traj_proprio_action
from src.tool.dsrl_actor_supervision import (
    _build_dsrl_observations_and_inputs_batch,
    _build_tensor_observation_view,
    _collect_human_target_manifest,
    _freeze_agent_for_inversion,
    _infer_actor_target_entries_from_tensor_views,
    _infer_noise_target_batch_fixed_point,
    _infer_noise_target_batch_fixed_point_refined,
    _load_raw_observation,
    _move_actor_runtime_to_device,
    _prepare_runtime_cfg,
    _resolve_target_build_settings,
)
from src.trainer.DSRLTrainer import DSRLTrainer


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark old vs optimized target-build inner loops without model init time."
    )
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--data_root", action="append", required=True)
    parser.add_argument("--base_checkpoint", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--sample_limit", type=int, default=16)
    parser.add_argument("--sample_seed", type=int, default=42)
    parser.add_argument("--sample_mode", type=str, default="head", choices=("head", "random"))
    parser.add_argument("--sample_batch_size", type=int, default=16)
    parser.add_argument("--num_aug_views", type=int, default=1)
    parser.add_argument("--include_original", action="store_true")
    parser.add_argument("--image_aug_workers", type=int, default=4)
    parser.add_argument("--image_cache_max_trajs", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=2)
    return parser.parse_args()


def _cuda_sync_if_needed(device: str | torch.device) -> None:
    device_obj = torch.device(device)
    if device_obj.type == "cuda":
        torch.cuda.synchronize(device_obj)


def _make_runtime(args: argparse.Namespace) -> tuple[Any, DSRLTrainer, InferenceAgent, Dict[str, Any], List[Dict[str, Any]]]:
    cfg = OmegaConf.load(args.config)
    runtime_cfg = _prepare_runtime_cfg(cfg, args.device, base_checkpoint=args.base_checkpoint)
    trainer = DSRLTrainer(runtime_cfg)
    _move_actor_runtime_to_device(trainer, args.device)
    agent = InferenceAgent(runtime_cfg)
    _freeze_agent_for_inversion(agent)

    settings = _resolve_target_build_settings(
        cfg,
        data_roots=list(args.data_root),
        inversion_sample_batch_size=int(args.sample_batch_size),
    )
    settings["sample_batch_size"] = int(args.sample_batch_size)
    settings["include_original_view"] = bool(args.include_original)
    settings["num_aug_views"] = int(args.num_aug_views)
    settings["image_aug_enabled"] = bool(args.num_aug_views > 0)
    settings["image_aug_num_workers"] = max(0, int(args.image_aug_workers))
    settings["enable_image_cache"] = True
    settings["image_cache_max_trajs"] = int(args.image_cache_max_trajs)
    settings["max_pending_aug_views"] = max(
        int(settings["sample_batch_size"]),
        int(args.sample_batch_size) * 2,
        max(0, int(args.image_aug_workers)) * 2,
    )

    manifest_sample_limit = int(args.sample_limit) if str(args.sample_mode) == "random" else None
    manifest_info = _collect_human_target_manifest(
        data_roots=list(args.data_root),
        settings=settings,
        sample_limit=manifest_sample_limit,
        sample_seed=int(args.sample_seed),
    )
    manifest = list(manifest_info["manifest"])
    if str(args.sample_mode) == "head":
        manifest = manifest[: int(args.sample_limit)]
    if not manifest:
        raise RuntimeError("Benchmark manifest is empty")
    return runtime_cfg, trainer, agent, settings, manifest


def _summarize_runs(runs: Sequence[Mapping[str, float]]) -> Dict[str, float]:
    keys = sorted(runs[0].keys())
    return {key: float(mean(float(run[key]) for run in runs)) for key in keys}


def _benchmark_old_style(
    *,
    agent: InferenceAgent,
    trainer: DSRLTrainer,
    settings: Mapping[str, Any],
    manifest: Sequence[Mapping[str, Any]],
) -> Dict[str, float]:
    proprio_cache: Dict[str, np.ndarray] = {}
    pending_views: List[Dict[str, Any]] = []
    pending_futures: Dict[Future, Dict[str, Any]] = {}
    num_target_views = 0
    inverse_t = 0.0

    image_aug_executor = (
        ThreadPoolExecutor(max_workers=int(settings["image_aug_num_workers"]))
        if int(settings["image_aug_num_workers"]) > 1
        else None
    )
    total_t0 = time.perf_counter()

    def flush_pending(*, final: bool = False) -> None:
        nonlocal num_target_views, inverse_t
        batch_size = int(settings["sample_batch_size"])
        while pending_views and (final or len(pending_views) >= batch_size):
            current_batch = pending_views[:batch_size]
            del pending_views[:batch_size]
            observations, decode_inputs_list = _build_dsrl_observations_and_inputs_batch(agent, current_batch)
            demo_action_norms = [np.asarray(item["sample"]["action_norm"], dtype=np.float32) for item in current_batch]

            _cuda_sync_if_needed(agent.device)
            infer_t0 = time.perf_counter()
            if bool(settings["refine_enabled"]):
                batch_results = _infer_noise_target_batch_fixed_point_refined(
                    agent=agent,
                    decode_inputs_list=decode_inputs_list,
                    trainer=trainer,
                    observations=observations,
                    demo_action_norms=demo_action_norms,
                    fixed_point_iters=int(settings["fixed_point_iters"]),
                    lambda_actor_prior=float(settings["lambda_actor_prior"]),
                    lambda_norm=float(settings["lambda_norm"]),
                    refine_optimizer=str(settings["refine_optimizer"]),
                    refine_steps=int(settings["refine_steps"]),
                    refine_lr=float(settings["refine_lr"]),
                    lbfgs_inner_iter=int(settings["refine_lbfgs_inner_iter"]),
                    lbfgs_history=int(settings["refine_lbfgs_history"]),
                    reg_type=str(settings["refine_reg_type"]),
                    reg_lambda=float(settings["refine_reg_lambda"]),
                )
            else:
                batch_results = _infer_noise_target_batch_fixed_point(
                    agent=agent,
                    decode_inputs_list=decode_inputs_list,
                    trainer=trainer,
                    observations=observations,
                    demo_action_norms=demo_action_norms,
                    fixed_point_iters=int(settings["fixed_point_iters"]),
                    lambda_actor_prior=float(settings["lambda_actor_prior"]),
                    lambda_norm=float(settings["lambda_norm"]),
                )
            _cuda_sync_if_needed(agent.device)
            inverse_t += time.perf_counter() - infer_t0

            current_entries: List[Dict[str, Any]] = []
            for item, observation, (noise_target, stats) in zip(current_batch, observations, batch_results):
                sample = item["sample"]
                entry: Dict[str, Any] = {
                    "global_sample_id": int(sample["global_sample_id"]),
                    "traj_dir": str(sample["traj_dir"]),
                    "step_index": int(sample["step_index"]),
                    "augment_index": int(item["augment_index"]),
                    "is_augmented": bool(item["is_augmented"]),
                    "image_aug_seed": item["image_aug_seed"],
                    "pixels": np.asarray(observation["pixels"], dtype=np.uint8),
                    "state": np.asarray(observation["state"], dtype=np.float32),
                    "noise_target": np.asarray(noise_target, dtype=np.float32).reshape(-1),
                    "action_loss": float(stats["action_loss"]),
                }
                current_entries.append(entry)
            num_target_views += len(current_entries)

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

    try:
        for sample in manifest:
            traj_key = str(sample["traj_dir"])
            traj_dir = Path(traj_key)
            if traj_key not in proprio_cache:
                proprio_cache[traj_key], _ = load_traj_proprio_action(
                    traj_dir,
                    use_gripper_master=bool(settings["use_gripper_master"]),
                )
            raw_observation = _load_raw_observation(
                traj_dir=traj_dir,
                step_index=int(sample["step_index"]),
                proprio_series=proprio_cache[traj_key],
                image_key=str(settings["image_key"]),
                wrist_key=settings["wrist_key"],
                extension=str(settings["extension"]),
                task_description=str(sample["task_description"]),
                image_cache=None,
            )
            for view_spec in sample["view_specs"]:
                metadata = {"sample": sample}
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
            flush_pending(final=False)

        collect_augmented_views(executor_final=True)
        flush_pending(final=True)
    finally:
        if image_aug_executor is not None:
            image_aug_executor.shutdown(wait=True)

    total_t = time.perf_counter() - total_t0
    return {
        "num_target_views": float(num_target_views),
        "total_t": float(total_t),
        "inverse_t": float(inverse_t),
        "overhead_t": float(total_t - inverse_t),
        "views_per_sec": float(num_target_views / max(total_t, 1e-6)),
    }


def _benchmark_new_style(
    *,
    agent: InferenceAgent,
    trainer: DSRLTrainer,
    settings: Mapping[str, Any],
    manifest: Sequence[Mapping[str, Any]],
) -> Dict[str, float]:
    proprio_cache: Dict[str, np.ndarray] = {}
    pending_views: List[Dict[str, Any]] = []
    pending_futures: Dict[Future, Dict[str, Any]] = {}
    num_target_views = 0
    inverse_t = 0.0
    image_cache = TrajectoryImageArrayCache(
        enabled=bool(settings["enable_image_cache"]),
        max_trajs=int(settings["image_cache_max_trajs"]),
    )
    image_aug_executor = (
        ThreadPoolExecutor(max_workers=int(settings["image_aug_num_workers"]))
        if int(settings["image_aug_num_workers"]) > 1
        else None
    )
    total_t0 = time.perf_counter()

    def flush_pending(*, final: bool = False) -> None:
        nonlocal num_target_views, inverse_t
        batch_size = int(settings["sample_batch_size"])
        while pending_views and (final or len(pending_views) >= batch_size):
            current_batch = pending_views[:batch_size]
            del pending_views[:batch_size]
            _cuda_sync_if_needed(agent.device)
            infer_t0 = time.perf_counter()
            current_entries = _infer_actor_target_entries_from_tensor_views(
                agent=agent,
                trainer=trainer,
                tensor_views=current_batch,
                settings=settings,
            )
            _cuda_sync_if_needed(agent.device)
            inverse_t += time.perf_counter() - infer_t0
            num_target_views += len(current_entries)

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

    try:
        for sample in manifest:
            traj_key = str(sample["traj_dir"])
            traj_dir = Path(traj_key)
            if traj_key not in proprio_cache:
                proprio_cache[traj_key], _ = load_traj_proprio_action(
                    traj_dir,
                    use_gripper_master=bool(settings["use_gripper_master"]),
                )
            raw_observation = _load_raw_observation(
                traj_dir=traj_dir,
                step_index=int(sample["step_index"]),
                proprio_series=proprio_cache[traj_key],
                image_key=str(settings["image_key"]),
                wrist_key=settings["wrist_key"],
                extension=str(settings["extension"]),
                task_description=str(sample["task_description"]),
                image_cache=image_cache,
            )
            for view_spec in sample["view_specs"]:
                metadata = {"sample": sample}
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
            flush_pending(final=False)

        collect_augmented_views(executor_final=True)
        flush_pending(final=True)
    finally:
        if image_aug_executor is not None:
            image_aug_executor.shutdown(wait=True)

    total_t = time.perf_counter() - total_t0
    return {
        "num_target_views": float(num_target_views),
        "total_t": float(total_t),
        "inverse_t": float(inverse_t),
        "overhead_t": float(total_t - inverse_t),
        "views_per_sec": float(num_target_views / max(total_t, 1e-6)),
    }


def main() -> None:
    args = _parse_args()
    _, trainer, agent, settings, manifest = _make_runtime(args)

    logger.info(
        f"[benchmark_target_root_build] manifest_base_samples={len(manifest)} "
        f"target_views={sum(len(sample['view_specs']) for sample in manifest)} "
        f"sample_batch_size={int(settings['sample_batch_size'])} "
        f"num_aug_views={int(settings['num_aug_views'])} "
        f"include_original={bool(settings['include_original_view'])} "
        f"image_aug_workers={int(settings['image_aug_num_workers'])}"
    )

    old_runs: List[Dict[str, float]] = []
    new_runs: List[Dict[str, float]] = []
    for repeat_idx in range(int(args.repeats)):
        if repeat_idx % 2 == 0:
            old_runs.append(_benchmark_old_style(agent=agent, trainer=trainer, settings=settings, manifest=manifest))
            new_runs.append(_benchmark_new_style(agent=agent, trainer=trainer, settings=settings, manifest=manifest))
        else:
            new_runs.append(_benchmark_new_style(agent=agent, trainer=trainer, settings=settings, manifest=manifest))
            old_runs.append(_benchmark_old_style(agent=agent, trainer=trainer, settings=settings, manifest=manifest))

    old_metrics = _summarize_runs(old_runs)
    new_metrics = _summarize_runs(new_runs)
    logger.info(
        f"old_style: total_t={old_metrics['total_t']:.3f}s "
        f"inverse_t={old_metrics['inverse_t']:.3f}s "
        f"overhead_t={old_metrics['overhead_t']:.3f}s "
        f"views_per_sec={old_metrics['views_per_sec']:.3f}"
    )
    logger.info(
        f"new_style: total_t={new_metrics['total_t']:.3f}s "
        f"inverse_t={new_metrics['inverse_t']:.3f}s "
        f"overhead_t={new_metrics['overhead_t']:.3f}s "
        f"views_per_sec={new_metrics['views_per_sec']:.3f}"
    )
    logger.info(
        f"speedup: total={old_metrics['total_t'] / max(new_metrics['total_t'], 1e-6):.3f}x "
        f"inverse={old_metrics['inverse_t'] / max(new_metrics['inverse_t'], 1e-6):.3f}x "
        f"views_per_sec={new_metrics['views_per_sec'] / max(old_metrics['views_per_sec'], 1e-6):.3f}x"
    )


if __name__ == "__main__":
    main()
