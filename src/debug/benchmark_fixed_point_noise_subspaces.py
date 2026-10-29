from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger
from numpy.lib.stride_tricks import sliding_window_view
from omegaconf import OmegaConf

from src.agent.inference_agent import InferenceAgent
from src.dataset.dataset import load_traj_proprio_action
from src.tool.dsrl_actor_supervision import (
    _build_dsrl_batch_tensors_and_inputs,
    _build_live_tensor_view_for_sample,
    _concat_decode_inputs,
    _decode_openpi_differentiable,
    _discover_traj_dirs,
    _freeze_agent_for_inversion,
    _infer_noise_target_batch_fixed_point_core,
    _load_finetune_statistics,
    _load_meta,
    _load_task_description,
    _move_actor_runtime_to_device,
    _normalize_action_chunk,
    _prepare_runtime_cfg,
    _resolve_target_build_settings,
)
from src.trainer.DSRLTrainer import DSRLTrainer


class _StatsOnlyDataset:
    def __init__(self, dataset_statistics: Mapping[str, Any]):
        self.dataset_statistics = dict(dataset_statistics)

    def normalization_summary_str(self) -> str:
        return "[debug] stats-only dataset; metadata scan intentionally skipped"


class _TrajectoryImageDebugCache:
    def __init__(self, *, enabled: bool, max_trajs: int):
        self.enabled = bool(enabled)
        self.max_trajs = int(max_trajs)
        self._cache: Dict[str, Dict[str, np.ndarray]] = {}
        self._order: List[str] = []

    @staticmethod
    def _array_name(image_key: str | None) -> str:
        raw_key = str(image_key or "").lower()
        if "wrist" in raw_key:
            return "wrist.npy"
        if "primary" in raw_key:
            return "primary.npy"
        raise ValueError(f"Could not map image_key={image_key!r} to a trajectory npy array")

    def _get_sequence(self, traj_dir: Path | str, image_key: str | None) -> np.ndarray:
        traj_key = str(Path(traj_dir))
        array_name = self._array_name(image_key)
        if self.enabled:
            cached = self._cache.get(traj_key, {}).get(array_name)
            if cached is not None:
                if traj_key in self._order:
                    self._order.remove(traj_key)
                self._order.append(traj_key)
                return cached

        array = np.load(Path(traj_dir) / array_name, mmap_mode="r")
        if array.ndim != 4 or array.dtype != np.uint8:
            raise ValueError(f"Expected uint8 rank-4 image array at {Path(traj_dir) / array_name}, got {array.shape} {array.dtype}")
        if self.enabled:
            self._cache.setdefault(traj_key, {})[array_name] = array
            if traj_key not in self._order:
                self._order.append(traj_key)
            while self.max_trajs > 0 and len(self._order) > self.max_trajs:
                old_key = self._order.pop(0)
                self._cache.pop(old_key, None)
        return array

    def get_frame(
        self,
        traj_dir: Path | str,
        image_key: str | None,
        step_index: int,
        *,
        copy: bool = True,
    ) -> np.ndarray:
        array = self._get_sequence(traj_dir, image_key)
        idx = int(step_index)
        if idx < 0 or idx >= int(array.shape[0]):
            raise IndexError(f"step_index={idx} out of range for {traj_dir}, num_steps={array.shape[0]}")
        frame = array[idx]
        if frame.ndim != 3:
            raise ValueError(f"Expected image frame rank 3 under {traj_dir}, got {frame.shape}")
        if int(frame.shape[0]) == 3:
            chw = frame
        elif int(frame.shape[-1]) == 3:
            chw = np.transpose(frame, (2, 0, 1))
        else:
            raise ValueError(f"Expected CHW or HWC RGB frame under {traj_dir}, got {frame.shape}")
        return np.array(chw, dtype=np.uint8, copy=copy)


def _debug_num_steps(traj_dir: Path | str, image_key: str | None) -> int:
    array_path = Path(traj_dir) / _TrajectoryImageDebugCache._array_name(image_key)
    array = np.load(array_path, mmap_mode="r")
    if array.ndim != 4:
        raise ValueError(f"Expected rank-4 image array at {array_path}, got {array.shape}")
    return int(array.shape[0])


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark pure fixed-point OpenPI inverse targets under low-dimensional noise subspaces."
    )
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--base_checkpoint", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--num_trajs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--chunk_policy",
        choices=("middle", "random", "all"),
        default="middle",
        help="Which valid action chunks to select from each chosen trajectory.",
    )
    parser.add_argument(
        "--inversion_batch_size",
        type=int,
        default=8,
        help="Batch size for fixed-point inverse/decode evaluation.",
    )
    parser.add_argument(
        "--decision_stride",
        type=int,
        default=None,
        help="Override config data.finetune.decision_stride. Use 1 for all valid chunks.",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=0,
        help="Optional cap after trajectory/chunk selection. Use 128 to benchmark exactly one 128-sample batch.",
    )
    parser.add_argument(
        "--max_samples_per_traj",
        type=int,
        default=0,
        help="Optional per-trajectory cap. With chunk_policy=all, samples are spread evenly across each trajectory.",
    )
    parser.add_argument("--output_json", type=str, default=None)
    return parser.parse_args()


def _cuda_sync_if_needed(device: str | torch.device) -> None:
    device_obj = torch.device(device)
    if device_obj.type == "cuda":
        torch.cuda.synchronize(device_obj)


def _summarize_vector(values: torch.Tensor) -> Dict[str, float]:
    arr = values.detach().float().cpu().numpy().astype(np.float64)
    return {
        "mean": float(arr.mean()),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(arr.max()),
    }


def _summarize_float_list(values: Sequence[float]) -> Dict[str, float]:
    if not values:
        raise ValueError("Cannot summarize an empty value list")
    return _summarize_vector(torch.tensor(list(values), dtype=torch.float32))


def _summarize_stats(stats_list: Sequence[Mapping[str, float]]) -> Dict[str, float]:
    action_loss = torch.tensor([float(item["action_loss"]) for item in stats_list], dtype=torch.float32)
    norm_loss = torch.tensor([float(item["latent_norm_loss"]) for item in stats_list], dtype=torch.float32)
    residual_mean = torch.tensor(
        [float(item["inverse_step_residual_rmse_mean"]) for item in stats_list],
        dtype=torch.float32,
    )
    residual_max = torch.tensor(
        [float(item["inverse_step_residual_rmse_max"]) for item in stats_list],
        dtype=torch.float32,
    )
    return {
        "action_loss": _summarize_vector(action_loss),
        "latent_norm_loss": _summarize_vector(norm_loss),
        "step_residual_mean": _summarize_vector(residual_mean),
        "step_residual_max": _summarize_vector(residual_max),
    }


def _select_chunks_from_trajs(
    *,
    cfg: Any,
    data_root: str,
    settings: Mapping[str, Any],
    num_trajs: int,
    seed: int,
    chunk_policy: str,
    max_samples_per_traj: int,
) -> List[Dict[str, Any]]:
    finetune_cfg = settings["finetune_cfg"]
    action_stats = _load_finetune_statistics(finetune_cfg)
    traj_dirs = []
    for traj_dir in _discover_traj_dirs([data_root]):
        meta_payload = _load_meta(traj_dir)
        if bool(meta_payload.get("human_collect", False)):
            traj_dirs.append(traj_dir)
    if len(traj_dirs) < int(num_trajs):
        raise RuntimeError(f"Requested {num_trajs} human trajectories, found {len(traj_dirs)} under {data_root}")

    rng = random.Random(int(seed))
    selected_trajs = rng.sample(traj_dirs, int(num_trajs))
    selected_samples: List[Dict[str, Any]] = []
    next_sample_id = 1
    for traj_dir in selected_trajs:
        _, action = load_traj_proprio_action(
            traj_dir,
            use_gripper_master=bool(settings["use_gripper_master"]),
        )
        num_steps = _debug_num_steps(traj_dir, str(settings["image_key"]))
        if int(action.shape[0]) != int(num_steps):
            raise ValueError(f"Action/image length mismatch under {traj_dir}: action={action.shape[0]} num_steps={num_steps}")

        action_indices = np.arange(
            int(settings["min_valid_state"]) - 1,
            num_steps + int(settings["action_future_size"]) - int(settings["min_valid_action"]),
        )
        action_indices = sliding_window_view(action_indices, int(settings["action_future_size"]), 0)
        action_indices = np.clip(action_indices, 0, num_steps - 1)
        if int(settings["decision_stride"]) > 1:
            action_indices = action_indices[:: int(settings["decision_stride"])]
        if int(action_indices.shape[0]) <= 0:
            raise RuntimeError(f"No valid action chunks in {traj_dir}")

        if chunk_policy == "all":
            chunk_indices = list(range(int(action_indices.shape[0])))
        elif chunk_policy == "random":
            chunk_indices = [rng.randrange(int(action_indices.shape[0]))]
        else:
            chunk_indices = [int(action_indices.shape[0]) // 2]
        if int(max_samples_per_traj) > 0 and len(chunk_indices) > int(max_samples_per_traj):
            if chunk_policy == "all":
                spread = np.linspace(0, len(chunk_indices) - 1, int(max_samples_per_traj), dtype=np.int64)
                chunk_indices = [chunk_indices[int(idx)] for idx in spread.tolist()]
            else:
                chunk_indices = chunk_indices[: int(max_samples_per_traj)]
        task_description = _load_task_description(traj_dir)
        for chunk_idx in chunk_indices:
            indices = action_indices[int(chunk_idx)]
            action_norm = _normalize_action_chunk(action[indices], action_stats)
            selected_samples.append(
                {
                    "global_sample_id": next_sample_id,
                    "traj_dir": str(traj_dir),
                    "step_index": int(indices[0]),
                    "task_description": task_description,
                    "action_norm": np.asarray(action_norm, dtype=np.float32),
                }
            )
            next_sample_id += 1
    return selected_samples


def _build_tensor_views(
    *,
    base_samples: Sequence[Mapping[str, Any]],
    settings: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    proprio_cache: Dict[str, np.ndarray] = {}
    image_cache = _TrajectoryImageDebugCache(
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
                update_idx=0,
                rank=0,
                settings=settings,
                proprio_series=proprio_cache[traj_key],
                image_cache=image_cache,
            )
        )
    return tensor_views


def _evaluate_noise(
    *,
    agent: InferenceAgent,
    decode_inputs_list: Sequence[Mapping[str, Any]],
    noise: torch.Tensor,
    target: torch.Tensor,
) -> Dict[str, Any]:
    context = agent.build_decode_context_from_prebuilt_inputs(
        inputs=_concat_decode_inputs(list(decode_inputs_list)),
        is_pretrain=False,
    )
    with torch.no_grad():
        pred = _decode_openpi_differentiable(
            agent=agent,
            context=context,
            noise_action=noise.to(agent.device, dtype=torch.float32),
            num_steps=int(agent.get_num_inference_steps()),
        )
    loss_vec = F.mse_loss(pred.float(), target.float(), reduction="none").reshape(int(target.shape[0]), -1).mean(dim=1)
    mae_vec = torch.mean(torch.abs(pred.float() - target.float()).reshape(int(target.shape[0]), -1), dim=1)
    noise_flat = noise.detach().float().reshape(int(noise.shape[0]), -1)
    return {
        "mse": _summarize_vector(loss_vec),
        "mae": _summarize_vector(mae_vec),
        "noise_abs_max": float(noise_flat.abs().max().item()),
        "noise_abs_mean": float(noise_flat.abs().mean().item()),
    }


def _dct_temporal_basis(horizon: int, coeffs: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if coeffs <= 0 or coeffs > horizon:
        raise ValueError(f"coeffs must be in [1, {horizon}], got {coeffs}")
    n = torch.arange(horizon, device=device, dtype=dtype).reshape(horizon, 1)
    k = torch.arange(coeffs, device=device, dtype=dtype).reshape(1, coeffs)
    basis = torch.cos(torch.pi / float(horizon) * (n + 0.5) * k)
    basis[:, 0] *= 1.0 / float(horizon) ** 0.5
    if coeffs > 1:
        basis[:, 1:] *= (2.0 / float(horizon)) ** 0.5
    return basis


def _project_dct(z: torch.Tensor, coeffs: int) -> torch.Tensor:
    basis = _dct_temporal_basis(
        int(z.shape[1]),
        int(coeffs),
        device=z.device,
        dtype=z.dtype,
    )
    compact = torch.einsum("hk,bhd->bkd", basis, z)
    return torch.einsum("hk,bkd->bhd", basis, compact)


def _project_random_flat(z: torch.Tensor, rank: int, seed: int) -> torch.Tensor:
    flat = z.reshape(int(z.shape[0]), -1)
    generator = torch.Generator(device=z.device)
    generator.manual_seed(int(seed))
    random_matrix = torch.randn(
        int(flat.shape[1]),
        int(rank),
        generator=generator,
        device=z.device,
        dtype=torch.float32,
    )
    q, _ = torch.linalg.qr(random_matrix, mode="reduced")
    projected = (flat.float() @ q) @ q.T
    return projected.reshape_as(z).to(dtype=z.dtype)


def _merge_method_batches(batch_results: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    if not batch_results:
        raise ValueError("batch_results must not be empty")
    mse_values: List[float] = []
    mae_values: List[float] = []
    decode_elapsed_sec = 0.0
    noise_abs_max = 0.0
    weighted_noise_abs_sum = 0.0
    total_noise_values = 0
    for result in batch_results:
        mse_values.extend(float(v) for v in result["mse_values"])
        mae_values.extend(float(v) for v in result["mae_values"])
        decode_elapsed_sec += float(result["decode_elapsed_sec"])
        noise_abs_max = max(noise_abs_max, float(result["noise_abs_max"]))
        weighted_noise_abs_sum += float(result["noise_abs_mean"]) * int(result["num_noise_values"])
        total_noise_values += int(result["num_noise_values"])
    return {
        "mse": _summarize_float_list(mse_values),
        "mae": _summarize_float_list(mae_values),
        "decode_elapsed_sec": float(decode_elapsed_sec),
        "noise_abs_max": float(noise_abs_max),
        "noise_abs_mean": float(weighted_noise_abs_sum / max(1, total_noise_values)),
    }


def _evaluate_noise_batch(
    *,
    agent: InferenceAgent,
    decode_inputs_list: Sequence[Mapping[str, Any]],
    noise: torch.Tensor,
    target: torch.Tensor,
) -> Dict[str, Any]:
    context = agent.build_decode_context_from_prebuilt_inputs(
        inputs=_concat_decode_inputs(list(decode_inputs_list)),
        is_pretrain=False,
    )
    with torch.no_grad():
        pred = _decode_openpi_differentiable(
            agent=agent,
            context=context,
            noise_action=noise.to(agent.device, dtype=torch.float32),
            num_steps=int(agent.get_num_inference_steps()),
        )
    loss_vec = F.mse_loss(pred.float(), target.float(), reduction="none").reshape(int(target.shape[0]), -1).mean(dim=1)
    mae_vec = torch.mean(torch.abs(pred.float() - target.float()).reshape(int(target.shape[0]), -1), dim=1)
    noise_flat = noise.detach().float().reshape(int(noise.shape[0]), -1)
    return {
        "mse_values": [float(v) for v in loss_vec.detach().cpu().tolist()],
        "mae_values": [float(v) for v in mae_vec.detach().cpu().tolist()],
        "noise_abs_max": float(noise_flat.abs().max().item()),
        "noise_abs_mean": float(noise_flat.abs().mean().item()),
        "num_noise_values": int(noise_flat.numel()),
    }


def main() -> None:
    args = _parse_args()
    cfg = OmegaConf.load(str(Path(args.config).expanduser().resolve()))
    settings = _resolve_target_build_settings(
        cfg,
        data_roots=[args.data_root],
        inversion_sample_batch_size=int(args.inversion_batch_size),
        decision_stride_override=args.decision_stride,
        force_original_only=True,
    )
    stats_dataset = _StatsOnlyDataset(_load_finetune_statistics(settings["finetune_cfg"]))
    runtime_cfg = _prepare_runtime_cfg(cfg, args.device, base_checkpoint=args.base_checkpoint)
    trainer = DSRLTrainer(runtime_cfg)
    _move_actor_runtime_to_device(trainer, args.device)
    agent = InferenceAgent(runtime_cfg, dataset=stats_dataset)
    _freeze_agent_for_inversion(agent)
    base_samples = _select_chunks_from_trajs(
        cfg=cfg,
        data_root=args.data_root,
        settings=settings,
        num_trajs=int(args.num_trajs),
        seed=int(args.seed),
        chunk_policy=str(args.chunk_policy),
        max_samples_per_traj=int(args.max_samples_per_traj),
    )
    if int(args.max_samples) > 0:
        base_samples = base_samples[: int(args.max_samples)]
    logger.info(
        f"[fixed_point_subspace] selected {len(base_samples)} samples from {args.num_trajs} trajectories "
        f"under {Path(args.data_root).resolve()} | chunk_policy={args.chunk_policy} "
        f"| decision_stride={int(settings['decision_stride'])} "
        f"| max_samples_per_traj={int(args.max_samples_per_traj)} "
        f"| batch_size={int(args.inversion_batch_size)}"
    )
    for idx, sample in enumerate(base_samples[: min(8, len(base_samples))], start=1):
        logger.info(
            f"[fixed_point_subspace] sample{idx}: traj={sample['traj_dir']} step={sample['step_index']}"
        )
    horizon = int(agent.cfg.horizon_steps)
    per_step_dim = int(agent.dsrl_noise_layout.per_step_noise_dim)

    fixed_point_elapsed = 0.0
    fp_stats_list: List[Dict[str, float]] = []
    method_batches: Dict[str, List[Dict[str, Any]]] = {
        "full1600_fixed_point": [],
        "repeat32_first_step": [],
        "repeat32_mean_time": [],
        "dct32_1coef_per_channel": [],
        "dct64_2coef_per_channel": [],
        "dct128_4coef_per_channel": [],
        "random32_flat_orthogonal": [],
    }
    batch_size = max(1, int(args.inversion_batch_size))
    num_batches = (len(base_samples) + batch_size - 1) // batch_size

    for batch_idx, start in enumerate(range(0, len(base_samples), batch_size), start=1):
        current_samples = base_samples[start : start + batch_size]
        logger.info(
            f"[fixed_point_subspace] processing batch {batch_idx}/{num_batches} "
            f"samples={len(current_samples)}"
        )
        tensor_views = _build_tensor_views(base_samples=current_samples, settings=settings)
        _, decode_inputs_list = _build_dsrl_batch_tensors_and_inputs(agent, tensor_views, device=trainer.device)
        demo_action_t = torch.stack(
            [
                torch.as_tensor(item["sample"]["action_norm"], device=agent.device, dtype=torch.float32)
                for item in tensor_views
            ],
            dim=0,
        )

        _cuda_sync_if_needed(agent.device)
        t0 = time.perf_counter()
        z_fp_flat, current_fp_stats = _infer_noise_target_batch_fixed_point_core(
            agent=agent,
            decode_inputs_list=decode_inputs_list,
            demo_action_t=demo_action_t,
            fixed_point_iters=int(settings["fixed_point_iters"]),
            lambda_actor_prior=float(settings["lambda_actor_prior"]),
            lambda_norm=float(settings["lambda_norm"]),
            emit_logs=False,
        )
        _cuda_sync_if_needed(agent.device)
        fixed_point_elapsed += time.perf_counter() - t0
        fp_stats_list.extend(dict(item) for item in current_fp_stats)

        current_batch_size = int(z_fp_flat.shape[0])
        z_fp = z_fp_flat.reshape(current_batch_size, horizon, per_step_dim)
        target = demo_action_t.to(agent.device, dtype=torch.float32)
        methods: Dict[str, torch.Tensor] = {
            "full1600_fixed_point": z_fp,
            "repeat32_first_step": z_fp[:, :1, :].expand(current_batch_size, horizon, per_step_dim),
            "repeat32_mean_time": z_fp.mean(dim=1, keepdim=True).expand(current_batch_size, horizon, per_step_dim),
            "dct32_1coef_per_channel": _project_dct(z_fp, coeffs=1),
            "dct64_2coef_per_channel": _project_dct(z_fp, coeffs=2),
            "dct128_4coef_per_channel": _project_dct(z_fp, coeffs=4),
            "random32_flat_orthogonal": _project_random_flat(z_fp, rank=32, seed=int(args.seed)),
        }

        for method_name, method_noise in methods.items():
            _cuda_sync_if_needed(agent.device)
            method_t0 = time.perf_counter()
            batch_result = _evaluate_noise_batch(
                agent=agent,
                decode_inputs_list=decode_inputs_list,
                noise=method_noise,
                target=target,
            )
            _cuda_sync_if_needed(agent.device)
            batch_result["decode_elapsed_sec"] = float(time.perf_counter() - method_t0)
            method_batches[method_name].append(batch_result)

    results: Dict[str, Any] = {
        method_name: _merge_method_batches(batches)
        for method_name, batches in method_batches.items()
    }
    for method_name, method_result in results.items():
        logger.info(
            f"[fixed_point_subspace] {method_name}: "
            f"mse_mean={method_result['mse']['mean']:.6f} "
            f"mae_mean={method_result['mae']['mean']:.6f} "
            f"mse_p95={method_result['mse']['p95']:.6f} "
            f"noise_abs_max={method_result['noise_abs_max']:.6f}"
        )

    payload = {
        "config": str(Path(args.config).expanduser().resolve()),
        "data_root": str(Path(args.data_root).expanduser().resolve()),
        "base_checkpoint": str(Path(args.base_checkpoint).expanduser().resolve()),
        "device": str(args.device),
        "num_trajs": int(args.num_trajs),
        "seed": int(args.seed),
        "chunk_policy": str(args.chunk_policy),
        "decision_stride": int(settings["decision_stride"]),
        "num_samples": int(len(base_samples)),
        "max_samples": int(args.max_samples),
        "max_samples_per_traj": int(args.max_samples_per_traj),
        "inversion_batch_size": int(args.inversion_batch_size),
        "horizon": int(horizon),
        "per_step_noise_dim": int(per_step_dim),
        "fixed_point": {
            "elapsed_sec": float(fixed_point_elapsed),
            "fixed_point_iters": int(settings["fixed_point_iters"]),
            **_summarize_stats(fp_stats_list),
        },
        "samples": [
            {
                "traj_dir": str(sample["traj_dir"]),
                "step_index": int(sample["step_index"]),
            }
            for sample in base_samples
        ],
        "methods": results,
    }
    if args.output_json:
        output_path = Path(args.output_json).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        logger.info(f"[fixed_point_subspace] wrote {output_path}")
    print(json.dumps(payload, indent=2, sort_keys=True))
    print(f"BENCHMARK_JSON:{json.dumps(payload, sort_keys=True)}")


if __name__ == "__main__":
    main()
