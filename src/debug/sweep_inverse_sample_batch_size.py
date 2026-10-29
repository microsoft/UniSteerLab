from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np
import torch
from loguru import logger
from omegaconf import OmegaConf

from src.agent.inference_agent import InferenceAgent
from src.dataset.dataset import TrajectoryImageArrayCache, load_traj_proprio_action
from src.tool.dsrl_actor_supervision import (
    _build_live_tensor_view_for_sample,
    _collect_human_base_sample_manifest,
    _freeze_agent_for_inversion,
    _infer_actor_target_entries_from_tensor_views,
    _move_actor_runtime_to_device,
    _prepare_runtime_cfg,
    _resolve_target_build_settings,
)
from src.trainer.DSRLTrainer import DSRLTrainer


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sweep inverse sample_batch_size on one fixed set of tensor views."
    )
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--data_root", action="append", required=True)
    parser.add_argument("--base_checkpoint", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--sample_limit", type=int, default=20)
    parser.add_argument("--sample_seed", type=int, default=42)
    parser.add_argument("--batch_sizes", type=str, default="1,4,8,12,16,20")
    parser.add_argument("--update_idx", type=int, default=0)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--warmup", action="store_true")
    parser.add_argument("--force_original_only", action="store_true")
    return parser.parse_args()


def _cuda_sync_if_needed(device: str | torch.device) -> None:
    device_obj = torch.device(device)
    if device_obj.type == "cuda":
        torch.cuda.synchronize(device_obj)


def _parse_batch_sizes(spec: str) -> List[int]:
    values = []
    for token in str(spec).split(","):
        token = token.strip()
        if not token:
            continue
        value = int(token)
        if value <= 0:
            raise ValueError(f"batch size must be positive, got {value}")
        values.append(value)
    if not values:
        raise ValueError("batch_sizes must not be empty")
    return values


def _build_tensor_views(
    *,
    base_samples: Sequence[Mapping[str, Any]],
    settings: Mapping[str, Any],
    update_idx: int,
    rank: int,
) -> List[Dict[str, Any]]:
    proprio_cache: Dict[str, np.ndarray] = {}
    image_cache = TrajectoryImageArrayCache(
        enabled=bool(settings["enable_image_cache"]),
        max_trajs=int(settings["image_cache_max_trajs"]),
    )
    tensor_views: List[Dict[str, Any]] = []
    for local_idx, sample in enumerate(base_samples):
        traj_key = str(sample["traj_dir"])
        if traj_key not in proprio_cache:
            proprio_cache[traj_key], _ = load_traj_proprio_action(
                Path(traj_key),
                use_gripper_master=bool(settings["use_gripper_master"]),
            )
        tensor_views.append(
            _build_live_tensor_view_for_sample(
                sample=sample,
                local_idx=local_idx,
                update_idx=update_idx,
                rank=rank,
                settings=settings,
                proprio_series=proprio_cache[traj_key],
                image_cache=image_cache,
            )
        )
    return tensor_views


def _summarize_losses(entries: Sequence[Mapping[str, Any]]) -> Dict[str, float]:
    action_loss = np.asarray([float(entry["action_loss"]) for entry in entries], dtype=np.float64)
    total_loss = np.asarray([float(entry.get("loss", entry["action_loss"])) for entry in entries], dtype=np.float64)
    summary: Dict[str, float] = {
        "num_entries": float(action_loss.size),
        "action_loss_mean": float(action_loss.mean()),
        "action_loss_p50": float(np.percentile(action_loss, 50)),
        "action_loss_p95": float(np.percentile(action_loss, 95)),
        "action_loss_max": float(action_loss.max()),
        "total_loss_mean": float(total_loss.mean()),
    }
    return summary


def _run_inverse_for_batch_size(
    *,
    agent: InferenceAgent,
    trainer: DSRLTrainer,
    tensor_views: Sequence[Mapping[str, Any]],
    settings: Mapping[str, Any],
    batch_size: int,
) -> Dict[str, float]:
    chunked_entries: List[Dict[str, Any]] = []
    _cuda_sync_if_needed(agent.device)
    t0 = time.perf_counter()
    for start in range(0, len(tensor_views), int(batch_size)):
        current_batch = list(tensor_views[start : start + int(batch_size)])
        current_entries = _infer_actor_target_entries_from_tensor_views(
            agent=agent,
            trainer=trainer,
            tensor_views=current_batch,
            settings=settings,
        )
        chunked_entries.extend(current_entries)
    _cuda_sync_if_needed(agent.device)
    elapsed = time.perf_counter() - t0
    summary = _summarize_losses(chunked_entries)
    summary.update(
        {
            "sample_batch_size": float(batch_size),
            "elapsed_sec": float(elapsed),
            "samples_per_sec": float(len(chunked_entries) / max(elapsed, 1e-9)),
        }
    )
    return summary


def main() -> None:
    args = _parse_args()
    batch_sizes = _parse_batch_sizes(args.batch_sizes)

    cfg = OmegaConf.load(str(Path(args.config).expanduser().resolve()))
    runtime_cfg = _prepare_runtime_cfg(cfg, args.device, base_checkpoint=args.base_checkpoint)
    trainer = DSRLTrainer(runtime_cfg)
    _move_actor_runtime_to_device(trainer, args.device)
    agent = InferenceAgent(runtime_cfg)
    _freeze_agent_for_inversion(agent)

    settings = _resolve_target_build_settings(
        cfg,
        data_roots=list(args.data_root),
        inversion_sample_batch_size=1,
        force_original_only=bool(args.force_original_only),
    )

    sample_info = _collect_human_base_sample_manifest(
        data_roots=list(args.data_root),
        settings=settings,
        sample_limit=int(args.sample_limit),
        sample_seed=int(args.sample_seed),
    )
    base_samples = list(sample_info["base_samples"])
    if len(base_samples) != int(args.sample_limit):
        raise RuntimeError(
            f"Expected exactly sample_limit={int(args.sample_limit)} samples, got {len(base_samples)}"
        )

    logger.info(
        f"[sweep_inverse_sample_batch_size] selected {len(base_samples)} fixed samples "
        f"from {sample_info['num_available_human_samples']} available human chunks"
    )
    for idx, sample in enumerate(base_samples[: min(5, len(base_samples))], start=1):
        logger.info(
            f"[sweep_inverse_sample_batch_size] sample{idx}: traj={sample['traj_dir']} "
            f"step={sample['step_index']} global_sample_id={sample['global_sample_id']}"
        )

    tensor_views = _build_tensor_views(
        base_samples=base_samples,
        settings=settings,
        update_idx=int(args.update_idx),
        rank=int(args.rank),
    )
    logger.info(
        f"[sweep_inverse_sample_batch_size] prebuilt {len(tensor_views)} tensor views "
        f"| force_original_only={bool(args.force_original_only)}"
    )

    if bool(args.warmup):
        warmup_bs = max(batch_sizes)
        logger.info(f"[sweep_inverse_sample_batch_size] warmup start | batch_size={warmup_bs}")
        warmup_settings = dict(settings)
        warmup_settings["sample_batch_size"] = int(warmup_bs)
        _run_inverse_for_batch_size(
            agent=agent,
            trainer=trainer,
            tensor_views=tensor_views,
            settings=warmup_settings,
            batch_size=int(warmup_bs),
        )
        logger.info("[sweep_inverse_sample_batch_size] warmup complete")

    results: List[Dict[str, float]] = []
    for batch_size in batch_sizes:
        logger.info(f"[sweep_inverse_sample_batch_size] measuring batch_size={int(batch_size)}")
        run_settings = dict(settings)
        run_settings["sample_batch_size"] = int(batch_size)
        result = _run_inverse_for_batch_size(
            agent=agent,
            trainer=trainer,
            tensor_views=tensor_views,
            settings=run_settings,
            batch_size=int(batch_size),
        )
        results.append(result)
        logger.info(
            f"[sweep_inverse_sample_batch_size] bs={int(batch_size)} "
            f"time={result['elapsed_sec']:.3f}s "
            f"action_loss_mean={result['action_loss_mean']:.6f} "
            f"p50={result['action_loss_p50']:.6f} "
            f"p95={result['action_loss_p95']:.6f} "
            f"max={result['action_loss_max']:.6f}"
        )

    payload = {
        "config": str(Path(args.config).expanduser().resolve()),
        "data_root": [str(Path(root).expanduser().resolve()) for root in args.data_root],
        "device": str(args.device),
        "sample_limit": int(args.sample_limit),
        "sample_seed": int(args.sample_seed),
        "force_original_only": bool(args.force_original_only),
        "batch_sizes": [int(v) for v in batch_sizes],
        "results": results,
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    print(f"BENCHMARK_JSON:{json.dumps(payload, sort_keys=True)}")


if __name__ == "__main__":
    main()
