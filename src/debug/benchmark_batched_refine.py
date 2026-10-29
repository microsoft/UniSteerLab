from __future__ import annotations

import argparse
import time
from pathlib import Path
from statistics import mean, median
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger
from omegaconf import OmegaConf

from src.agent.inference_agent import InferenceAgent
from src.dataset.dataset import TrajectoryImageArrayCache, load_traj_proprio_action
from src.tool.dsrl_actor_supervision import (
    _build_dsrl_batch_tensors_and_inputs,
    _build_live_tensor_view_for_sample,
    _collect_human_base_sample_manifest,
    _concat_decode_inputs,
    _decode_openpi_differentiable,
    _evaluate_refine_terms,
    _freeze_agent_for_inversion,
    _infer_noise_target_batch_fixed_point_core,
    _prepare_runtime_cfg,
    _refine_batched_fixed_point_latent,
    _refine_single_fixed_point_latent,
    _resolve_target_build_settings,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark serial vs batched latent refine on one sampled OpenPI noise-SFT batch."
    )
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--data_root", action="append", required=True)
    parser.add_argument("--base_checkpoint", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--sample_seed", type=int, default=42)
    parser.add_argument("--update_idx", type=int, default=0)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--batched_optimizer", type=str, default="lbfgs", choices=["lbfgs", "adam"])
    parser.add_argument("--repeats", type=int, default=1)
    return parser.parse_args()


def _cuda_sync_if_needed(device: str | torch.device) -> None:
    device_obj = torch.device(device)
    if device_obj.type == "cuda":
        torch.cuda.synchronize(device_obj)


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


def _per_sample_refine_losses(
    *,
    agent: InferenceAgent,
    context: Mapping[str, Any],
    z: torch.Tensor,
    target: torch.Tensor,
    reg_type: str,
    reg_lambda: float,
    z_anchor: Optional[torch.Tensor],
    num_steps: int,
) -> Dict[str, torch.Tensor]:
    pred = _decode_openpi_differentiable(
        agent=agent,
        context=context,
        noise_action=z,
        num_steps=num_steps,
    )
    action_loss_vec = F.mse_loss(pred.float(), target.float(), reduction="none").reshape(int(z.shape[0]), -1).mean(dim=1)
    z_f32 = z.float().reshape(int(z.shape[0]), -1)
    if reg_type == "none":
        reg_loss_vec = torch.zeros_like(action_loss_vec)
    elif reg_type == "prior":
        reg_loss_vec = torch.square(z_f32).mean(dim=1)
    elif reg_type == "anchor":
        if z_anchor is None:
            raise ValueError("anchor regularization requires z_anchor")
        reg_loss_vec = torch.square(z_f32 - z_anchor.float().reshape(int(z.shape[0]), -1)).mean(dim=1)
    else:
        raise ValueError(f"Unsupported reg_type={reg_type!r}")
    total_loss_vec = action_loss_vec + float(reg_lambda) * reg_loss_vec
    return {
        "action_loss_vec": action_loss_vec.detach(),
        "reg_loss_vec": reg_loss_vec.detach(),
        "total_loss_vec": total_loss_vec.detach(),
    }


def _batched_refine_latent(
    *,
    agent: InferenceAgent,
    decode_inputs_list: Sequence[Mapping[str, Any]],
    z_init: torch.Tensor,
    target: torch.Tensor,
    optimizer_name: str,
    refine_steps: int,
    lr: float,
    lbfgs_inner_iter: int,
    lbfgs_history: int,
    reg_type: str,
    reg_lambda: float,
) -> Tuple[torch.Tensor, Dict[str, float], Dict[str, torch.Tensor]]:
    batched_context = agent.build_decode_context_from_prebuilt_inputs(
        inputs=_concat_decode_inputs(list(decode_inputs_list)),
        is_pretrain=False,
    )
    z_anchor = z_init.detach().clone() if reg_type == "anchor" else None
    z = torch.nn.Parameter(z_init.detach().to(agent.device, dtype=torch.float32).clone())
    best_loss: Optional[float] = None
    best_z: Optional[torch.Tensor] = None
    num_steps = int(agent.get_num_inference_steps())

    if optimizer_name == "adam":
        optimizer = torch.optim.Adam([z], lr=float(lr))
        for _ in range(int(refine_steps)):
            optimizer.zero_grad(set_to_none=True)
            _, _, _, total_loss = _evaluate_refine_terms(
                agent=agent,
                context=batched_context,
                z=z,
                target=target,
                num_steps=num_steps,
                reg_type=reg_type,
                reg_lambda=reg_lambda,
                z_anchor=z_anchor,
            )
            total_loss.backward()
            optimizer.step()
            loss_value = float(total_loss.item())
            if best_loss is None or loss_value < best_loss:
                best_loss = loss_value
                best_z = z.detach().clone()
    elif optimizer_name == "lbfgs":
        optimizer = torch.optim.LBFGS(
            [z],
            lr=float(lr),
            max_iter=max(1, int(lbfgs_inner_iter)),
            history_size=max(1, int(lbfgs_history)),
            line_search_fn="strong_wolfe",
            tolerance_grad=0.0,
            tolerance_change=0.0,
        )

        def closure() -> torch.Tensor:
            optimizer.zero_grad(set_to_none=True)
            _, _, _, total_loss = _evaluate_refine_terms(
                agent=agent,
                context=batched_context,
                z=z,
                target=target,
                num_steps=num_steps,
                reg_type=reg_type,
                reg_lambda=reg_lambda,
                z_anchor=z_anchor,
            )
            total_loss.backward()
            return total_loss

        for _ in range(int(refine_steps)):
            optimizer.step(closure)
            with torch.no_grad():
                _, _, _, total_loss = _evaluate_refine_terms(
                    agent=agent,
                    context=batched_context,
                    z=z,
                    target=target,
                    num_steps=num_steps,
                    reg_type=reg_type,
                    reg_lambda=reg_lambda,
                    z_anchor=z_anchor,
                )
                loss_value = float(total_loss.item())
            if best_loss is None or loss_value < best_loss:
                best_loss = loss_value
                best_z = z.detach().clone()
    else:
        raise ValueError(f"Unsupported optimizer_name={optimizer_name!r}")

    if best_z is None or best_loss is None:
        raise RuntimeError("Batched refine failed to produce a best solution")

    per_sample = _per_sample_refine_losses(
        agent=agent,
        context=batched_context,
        z=best_z,
        target=target,
        reg_type=reg_type,
        reg_lambda=reg_lambda,
        z_anchor=z_anchor,
        num_steps=num_steps,
    )
    metrics = {
        "loss_mean": float(per_sample["total_loss_vec"].mean().item()),
        "action_loss_mean": float(per_sample["action_loss_vec"].mean().item()),
        "reg_loss_mean": float(per_sample["reg_loss_vec"].mean().item()),
    }
    return best_z.detach().to(dtype=torch.float32), metrics, per_sample


def _summarize_vector(name: str, values: Sequence[float]) -> str:
    values_list = [float(v) for v in values]
    return (
        f"{name}: mean={mean(values_list):.6f} median={median(values_list):.6f} "
        f"min={min(values_list):.6f} max={max(values_list):.6f}"
    )


def main() -> None:
    args = _parse_args()

    cfg = OmegaConf.load(args.config)
    runtime_cfg = _prepare_runtime_cfg(cfg, args.device, base_checkpoint=args.base_checkpoint)
    settings = _resolve_target_build_settings(cfg, data_roots=args.data_root)

    sample_info = _collect_human_base_sample_manifest(
        data_roots=args.data_root,
        settings=settings,
        sample_limit=int(args.batch_size),
        sample_seed=int(args.sample_seed),
    )
    base_samples = list(sample_info["base_samples"])
    if len(base_samples) != int(args.batch_size):
        raise RuntimeError(
            f"Expected exactly batch_size={int(args.batch_size)} selected samples, got {len(base_samples)}"
        )

    logger.info(
        f"[debug_batched_refine] selected {len(base_samples)} samples "
        f"from {sample_info['num_available_human_samples']} available human chunks"
    )
    for idx, sample in enumerate(base_samples[: min(5, len(base_samples))], start=1):
        logger.info(
            f"[debug_batched_refine] sample{idx}: traj={sample['traj_dir']} step={sample['step_index']} "
            f"global_sample_id={sample['global_sample_id']}"
        )

    agent = InferenceAgent(runtime_cfg)
    _freeze_agent_for_inversion(agent)

    tensor_views = _build_tensor_views(
        base_samples=base_samples,
        settings=settings,
        update_idx=int(args.update_idx),
        rank=int(args.rank),
    )
    _, decode_inputs_list = _build_dsrl_batch_tensors_and_inputs(
        agent,
        tensor_views,
        device=agent.device,
    )
    demo_action_t = torch.stack(
        [
            torch.as_tensor(item["sample"]["action_norm"], device=agent.device, dtype=torch.float32)
            for item in tensor_views
        ],
        dim=0,
    )

    internal_noise_dim = int(agent.dsrl_noise_layout.per_step_noise_dim)
    horizon_steps = int(agent.cfg.horizon_steps)

    repeat_summaries: List[Dict[str, float]] = []

    for repeat_idx in range(int(args.repeats)):
        logger.info(f"[debug_batched_refine] repeat {repeat_idx + 1}/{int(args.repeats)}")

        _cuda_sync_if_needed(agent.device)
        t0 = time.perf_counter()
        z_fp_flat, fp_stats_list = _infer_noise_target_batch_fixed_point_core(
            agent=agent,
            decode_inputs_list=decode_inputs_list,
            demo_action_t=demo_action_t,
            fixed_point_iters=int(settings["fixed_point_iters"]),
            lambda_actor_prior=float(settings["lambda_actor_prior"]),
            lambda_norm=float(settings["lambda_norm"]),
        )
        _cuda_sync_if_needed(agent.device)
        fixed_point_time = time.perf_counter() - t0

        z_fp = z_fp_flat.reshape(int(args.batch_size), horizon_steps, internal_noise_dim)

        serial_noise: List[torch.Tensor] = []
        serial_stats: List[Dict[str, float]] = []
        serial_times: List[float] = []
        t1 = time.perf_counter()
        for sample_idx, (decode_inputs, fp_stats) in enumerate(zip(decode_inputs_list, fp_stats_list)):
            context = agent.build_decode_context_from_prebuilt_inputs(inputs=decode_inputs, is_pretrain=False)
            target = demo_action_t[sample_idx : sample_idx + 1]
            z_init = z_fp[sample_idx : sample_idx + 1]
            z_anchor = z_init if str(settings["refine_reg_type"]) == "anchor" else None
            _cuda_sync_if_needed(agent.device)
            sample_t0 = time.perf_counter()
            best_z, refine_stats = _refine_single_fixed_point_latent(
                agent=agent,
                context=context,
                z_init=z_init,
                target=target,
                num_steps=int(agent.get_num_inference_steps()),
                optimizer_name=str(settings["refine_optimizer"]),
                refine_steps=int(settings["refine_steps"]),
                lr=float(settings["refine_lr"]),
                lbfgs_inner_iter=int(settings["refine_lbfgs_inner_iter"]),
                lbfgs_history=int(settings["refine_lbfgs_history"]),
                reg_type=str(settings["refine_reg_type"]),
                reg_lambda=float(settings["refine_reg_lambda"]),
                z_anchor=z_anchor,
            )
            _cuda_sync_if_needed(agent.device)
            serial_times.append(time.perf_counter() - sample_t0)
            merged = dict(fp_stats)
            merged.update(refine_stats)
            serial_noise.append(best_z)
            serial_stats.append(merged)
        _cuda_sync_if_needed(agent.device)
        serial_refine_time = time.perf_counter() - t1
        serial_noise_t = torch.cat(serial_noise, dim=0)

        _cuda_sync_if_needed(agent.device)
        t2 = time.perf_counter()
        if str(args.batched_optimizer) == "lbfgs":
            batched_noise_t, batched_stats = _refine_batched_fixed_point_latent(
                agent=agent,
                decode_inputs_list=decode_inputs_list,
                z_init=z_fp,
                target=demo_action_t,
                num_steps=int(agent.get_num_inference_steps()),
                refine_steps=int(settings["refine_steps"]),
                lr=float(settings["refine_lr"]),
                lbfgs_inner_iter=int(settings["refine_lbfgs_inner_iter"]),
                lbfgs_history=int(settings["refine_lbfgs_history"]),
                reg_type=str(settings["refine_reg_type"]),
                reg_lambda=float(settings["refine_reg_lambda"]),
            )
            batched_action_losses = [float(item["action_loss"]) for item in batched_stats]
            batched_total_losses = [float(item["loss"]) for item in batched_stats]
            batched_metrics = {
                "loss_mean": float(mean(batched_total_losses)),
                "action_loss_mean": float(mean(batched_action_losses)),
                "reg_loss_mean": float(mean(float(item["latent_refine_reg_loss"]) for item in batched_stats)),
            }
        else:
            batched_noise_t, batched_metrics, batched_per_sample = _batched_refine_latent(
                agent=agent,
                decode_inputs_list=decode_inputs_list,
                z_init=z_fp,
                target=demo_action_t,
                optimizer_name=str(args.batched_optimizer),
                refine_steps=int(settings["refine_steps"]),
                lr=float(settings["refine_lr"]),
                lbfgs_inner_iter=int(settings["refine_lbfgs_inner_iter"]),
                lbfgs_history=int(settings["refine_lbfgs_history"]),
                reg_type=str(settings["refine_reg_type"]),
                reg_lambda=float(settings["refine_reg_lambda"]),
            )
            batched_action_losses = batched_per_sample["action_loss_vec"].detach().cpu().tolist()
            batched_total_losses = batched_per_sample["total_loss_vec"].detach().cpu().tolist()
        _cuda_sync_if_needed(agent.device)
        batched_refine_time = time.perf_counter() - t2

        serial_action_losses = [float(item["action_loss"]) for item in serial_stats]
        serial_total_losses = [float(item["loss"]) for item in serial_stats]
        noise_l2_diff = torch.sqrt(torch.square(serial_noise_t - batched_noise_t).reshape(int(args.batch_size), -1).mean(dim=1))
        noise_l2_diff_list = noise_l2_diff.detach().cpu().tolist()

        logger.info("")
        logger.info("===== Fixed Point =====")
        logger.info(
            f"time={fixed_point_time:.3f}s "
            f"action_loss_mean={mean([float(item['action_loss']) for item in fp_stats_list]):.6f}"
        )
        logger.info("")
        logger.info("===== Serial Refine =====")
        logger.info(f"time_total={serial_refine_time:.3f}s time_per_sample_mean={mean(serial_times):.3f}s")
        logger.info(_summarize_vector("serial_action_loss", serial_action_losses))
        logger.info(_summarize_vector("serial_total_loss", serial_total_losses))
        logger.info("")
        logger.info(f"===== Batched Refine ({str(args.batched_optimizer).lower()}) =====")
        logger.info(f"time_total={batched_refine_time:.3f}s")
        logger.info(_summarize_vector("batched_action_loss", batched_action_losses))
        logger.info(_summarize_vector("batched_total_loss", batched_total_losses))
        logger.info("")
        logger.info("===== Comparison =====")
        logger.info(
            f"serial_inverse_total={fixed_point_time + serial_refine_time:.3f}s "
            f"batched_inverse_total={fixed_point_time + batched_refine_time:.3f}s "
            f"refine_speedup={serial_refine_time / max(batched_refine_time, 1e-12):.3f}x"
        )
        logger.info(
            f"batched_minus_serial_action_loss_mean="
            f"{mean(batched_action_losses) - mean(serial_action_losses):.6f}"
        )
        logger.info(
            f"batched_minus_serial_total_loss_mean="
            f"{mean(batched_total_losses) - mean(serial_total_losses):.6f}"
        )
        logger.info(_summarize_vector("noise_l2_diff_rmse", noise_l2_diff_list))

        repeat_summaries.append(
            {
                "fixed_point_time": float(fixed_point_time),
                "serial_refine_time": float(serial_refine_time),
                "batched_refine_time": float(batched_refine_time),
                "serial_action_loss_mean": float(mean(serial_action_losses)),
                "batched_action_loss_mean": float(mean(batched_action_losses)),
                "serial_total_loss_mean": float(mean(serial_total_losses)),
                "batched_total_loss_mean": float(mean(batched_total_losses)),
                "noise_l2_diff_mean": float(mean(noise_l2_diff_list)),
                "batched_loss_mean_scalar": float(batched_metrics["loss_mean"]),
            }
        )

    if len(repeat_summaries) > 1:
        logger.info("")
        logger.info("===== Repeat Summary =====")
        for key in repeat_summaries[0].keys():
            values = [item[key] for item in repeat_summaries]
            logger.info(_summarize_vector(key, values))


if __name__ == "__main__":
    main()
