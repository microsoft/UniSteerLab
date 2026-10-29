from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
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
    _freeze_agent_for_inversion,
    _infer_noise_target_batch_fixed_point_core,
    _move_actor_runtime_to_device,
    _prepare_runtime_cfg,
    _refine_batched_fixed_point_latent,
    _resolve_target_build_settings,
)
from src.trainer.DSRLTrainer import DSRLTrainer


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare full OpenPI inverse refine against repeat-32 projected refine."
    )
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--data_root", action="append", required=True)
    parser.add_argument("--base_checkpoint", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--sample_limit", type=int, default=16)
    parser.add_argument("--sample_seed", type=int, default=42)
    parser.add_argument(
        "--repeat_refine_steps",
        type=str,
        default=None,
        help="Comma-separated refine_steps for repeat-32 branches. Defaults to config refine_steps.",
    )
    parser.add_argument(
        "--skip_full_refine",
        action="store_true",
        help="Skip full-1600 refine and only measure repeat-32 branches.",
    )
    parser.add_argument("--output_json", type=str, default=None)
    parser.add_argument(
        "--use_config_image_aug",
        action="store_true",
        help="Use image augmentation from config. Default benchmark uses original images only.",
    )
    return parser.parse_args()


def _cuda_sync_if_needed(device: str | torch.device) -> None:
    device_obj = torch.device(device)
    if device_obj.type == "cuda":
        torch.cuda.synchronize(device_obj)


def _summarize_stats(stats_list: Sequence[Mapping[str, float]]) -> Dict[str, float]:
    action_loss = np.asarray([float(item["action_loss"]) for item in stats_list], dtype=np.float64)
    total_loss = np.asarray([float(item.get("loss", item["action_loss"])) for item in stats_list], dtype=np.float64)
    reg_loss = np.asarray([float(item.get("latent_refine_reg_loss", 0.0)) for item in stats_list], dtype=np.float64)
    return {
        "num_samples": float(action_loss.size),
        "action_loss_mean": float(action_loss.mean()),
        "action_loss_p50": float(np.percentile(action_loss, 50)),
        "action_loss_p95": float(np.percentile(action_loss, 95)),
        "action_loss_max": float(action_loss.max()),
        "total_loss_mean": float(total_loss.mean()),
        "reg_loss_mean": float(reg_loss.mean()),
    }


def _parse_positive_int_list(spec: str) -> List[int]:
    values: List[int] = []
    for token in str(spec).split(","):
        token = token.strip()
        if not token:
            continue
        value = int(token)
        if value <= 0:
            raise ValueError(f"Expected positive integer, got {value}")
        values.append(value)
    if not values:
        raise ValueError("Expected at least one positive integer")
    return values


def _build_tensor_views(
    *,
    base_samples: Sequence[Mapping[str, Any]],
    settings: Mapping[str, Any],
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
                update_idx=0,
                rank=0,
                settings=settings,
                proprio_series=proprio_cache[traj_key],
                image_cache=image_cache,
            )
        )
    return tensor_views


def _evaluate_repeat32_terms_per_sample(
    *,
    agent: InferenceAgent,
    context: Mapping[str, Any],
    compact_z: torch.Tensor,
    target: torch.Tensor,
    horizon_steps: int,
    num_steps: int,
    reg_type: str,
    reg_lambda: float,
    compact_anchor: Optional[torch.Tensor],
    detach: bool = True,
) -> Dict[str, torch.Tensor]:
    full_z = compact_z.expand(int(compact_z.shape[0]), int(horizon_steps), int(compact_z.shape[-1]))
    pred = _decode_openpi_differentiable(
        agent=agent,
        context=context,
        noise_action=full_z,
        num_steps=num_steps,
    )
    action_loss_vec = F.mse_loss(pred.float(), target.float(), reduction="none").reshape(int(compact_z.shape[0]), -1).mean(dim=1)
    compact_f32 = compact_z.float().reshape(int(compact_z.shape[0]), -1)
    if reg_type == "none":
        reg_loss_vec = torch.zeros_like(action_loss_vec)
    elif reg_type == "prior":
        reg_loss_vec = torch.square(compact_f32).mean(dim=1)
    elif reg_type == "anchor":
        if compact_anchor is None:
            raise ValueError("anchor regularization requires compact_anchor")
        reg_loss_vec = torch.square(
            compact_f32 - compact_anchor.float().reshape(int(compact_z.shape[0]), -1)
        ).mean(dim=1)
    else:
        raise ValueError(f"Unsupported reg_type={reg_type!r}")
    total_loss_vec = action_loss_vec + float(reg_lambda) * reg_loss_vec
    if detach:
        action_loss_vec = action_loss_vec.detach()
        reg_loss_vec = reg_loss_vec.detach()
        total_loss_vec = total_loss_vec.detach()
    return {
        "action_loss_vec": action_loss_vec,
        "reg_loss_vec": reg_loss_vec,
        "total_loss_vec": total_loss_vec,
    }


def _refine_repeat32_batched(
    *,
    agent: InferenceAgent,
    decode_inputs_list: Sequence[Mapping[str, Any]],
    compact_init: torch.Tensor,
    target: torch.Tensor,
    horizon_steps: int,
    num_steps: int,
    refine_steps: int,
    lr: float,
    lbfgs_inner_iter: int,
    lbfgs_history: int,
    reg_type: str,
    reg_lambda: float,
) -> Tuple[torch.Tensor, List[Dict[str, float]]]:
    context = agent.build_decode_context_from_prebuilt_inputs(
        inputs=_concat_decode_inputs(list(decode_inputs_list)),
        is_pretrain=False,
    )
    compact_anchor = compact_init.detach().clone() if reg_type == "anchor" else None
    compact_z = torch.nn.Parameter(compact_init.detach().to(agent.device, dtype=torch.float32).clone())
    optimizer = torch.optim.LBFGS(
        [compact_z],
        lr=float(lr),
        max_iter=max(1, int(lbfgs_inner_iter)),
        history_size=max(1, int(lbfgs_history)),
        line_search_fn="strong_wolfe",
        tolerance_grad=0.0,
        tolerance_change=0.0,
    )
    best_loss: Optional[float] = None
    best_z: Optional[torch.Tensor] = None

    def closure() -> torch.Tensor:
        optimizer.zero_grad(set_to_none=True)
        losses = _evaluate_repeat32_terms_per_sample(
            agent=agent,
            context=context,
            compact_z=compact_z,
            target=target,
            horizon_steps=int(horizon_steps),
            num_steps=int(num_steps),
            reg_type=str(reg_type),
            reg_lambda=float(reg_lambda),
            compact_anchor=compact_anchor,
            detach=False,
        )
        total_loss = losses["total_loss_vec"].mean()
        total_loss.backward()
        return total_loss

    for _ in range(int(refine_steps)):
        optimizer.step(closure)
        with torch.no_grad():
            losses = _evaluate_repeat32_terms_per_sample(
                agent=agent,
                context=context,
                compact_z=compact_z,
                target=target,
                horizon_steps=int(horizon_steps),
                num_steps=int(num_steps),
                reg_type=str(reg_type),
                reg_lambda=float(reg_lambda),
                compact_anchor=compact_anchor,
            )
            loss_value = float(losses["total_loss_vec"].mean().item())
        if best_loss is None or loss_value < best_loss:
            best_loss = loss_value
            best_z = compact_z.detach().clone()

    if best_z is None:
        raise RuntimeError("repeat-32 refinement failed to produce a best solution")

    losses = _evaluate_repeat32_terms_per_sample(
        agent=agent,
        context=context,
        compact_z=best_z,
        target=target,
        horizon_steps=int(horizon_steps),
        num_steps=int(num_steps),
        reg_type=str(reg_type),
        reg_lambda=float(reg_lambda),
        compact_anchor=compact_anchor,
    )
    stats_list: List[Dict[str, float]] = []
    for sample_idx in range(int(best_z.shape[0])):
        stats_list.append(
            {
                "loss": float(losses["total_loss_vec"][sample_idx].item()),
                "action_loss": float(losses["action_loss_vec"][sample_idx].item()),
                "latent_refine_reg_loss": float(losses["reg_loss_vec"][sample_idx].item()),
            }
        )
    return best_z.detach().to(dtype=torch.float32), stats_list


def _measure_refine(
    *,
    label: str,
    fn,
    device: torch.device,
    fixed_point_elapsed: float,
) -> Dict[str, Any]:
    _cuda_sync_if_needed(device)
    t0 = time.perf_counter()
    _, stats_list = fn()
    _cuda_sync_if_needed(device)
    elapsed = time.perf_counter() - t0
    summary = _summarize_stats(stats_list)
    result = {
        "label": str(label),
        "refine_elapsed_sec": float(elapsed),
        "total_with_fixed_point_sec": float(fixed_point_elapsed + elapsed),
        **summary,
    }
    logger.info(
        f"[repeat32_benchmark] {label} "
        f"refine_time={elapsed:.3f}s total_time={fixed_point_elapsed + elapsed:.3f}s "
        f"action_loss_mean={result['action_loss_mean']:.6f} "
        f"p95={result['action_loss_p95']:.6f} max={result['action_loss_max']:.6f}"
    )
    return result


def main() -> None:
    args = _parse_args()
    cfg = OmegaConf.load(str(Path(args.config).expanduser().resolve()))
    runtime_cfg = _prepare_runtime_cfg(cfg, args.device, base_checkpoint=args.base_checkpoint)
    trainer = DSRLTrainer(runtime_cfg)
    _move_actor_runtime_to_device(trainer, args.device)
    agent = InferenceAgent(runtime_cfg)
    _freeze_agent_for_inversion(agent)

    settings = _resolve_target_build_settings(
        cfg,
        data_roots=list(args.data_root),
        inversion_sample_batch_size=int(args.sample_limit),
        force_original_only=not bool(args.use_config_image_aug),
    )
    if str(settings["refine_optimizer"]) != "lbfgs":
        raise ValueError("This benchmark currently expects dsrl_inverse_sft.refine.optimizer=lbfgs")

    sample_info = _collect_human_base_sample_manifest(
        data_roots=list(args.data_root),
        settings=settings,
        sample_limit=int(args.sample_limit),
        sample_seed=int(args.sample_seed),
    )
    base_samples = list(sample_info["base_samples"])
    if len(base_samples) != int(args.sample_limit):
        raise RuntimeError(f"Expected {int(args.sample_limit)} samples, got {len(base_samples)}")

    logger.info(
        f"[repeat32_benchmark] selected {len(base_samples)} samples "
        f"from {sample_info['num_available_human_samples']} available chunks "
        f"| force_original_only={not bool(args.use_config_image_aug)}"
    )
    for idx, sample in enumerate(base_samples[: min(5, len(base_samples))], start=1):
        logger.info(
            f"[repeat32_benchmark] sample{idx}: traj={sample['traj_dir']} "
            f"step={sample['step_index']} global_sample_id={sample['global_sample_id']}"
        )

    tensor_views = _build_tensor_views(base_samples=base_samples, settings=settings)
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
    z_fp_flat, fp_stats_list = _infer_noise_target_batch_fixed_point_core(
        agent=agent,
        decode_inputs_list=decode_inputs_list,
        demo_action_t=demo_action_t,
        fixed_point_iters=int(settings["fixed_point_iters"]),
        lambda_actor_prior=float(settings["lambda_actor_prior"]),
        lambda_norm=float(settings["lambda_norm"]),
        emit_logs=False,
    )
    _cuda_sync_if_needed(agent.device)
    fixed_point_elapsed = time.perf_counter() - t0

    batch_size = int(z_fp_flat.shape[0])
    horizon_steps = int(agent.cfg.horizon_steps)
    internal_noise_dim = int(agent.dsrl_noise_layout.per_step_noise_dim)
    z_fp = z_fp_flat.reshape(batch_size, horizon_steps, internal_noise_dim)
    fp_summary = _summarize_stats(fp_stats_list)
    logger.info(
        f"[repeat32_benchmark] fixed_point time={fixed_point_elapsed:.3f}s "
        f"action_loss_mean={fp_summary['action_loss_mean']:.6f} "
        f"p95={fp_summary['action_loss_p95']:.6f} max={fp_summary['action_loss_max']:.6f}"
    )

    refine_kwargs = {
        "target": demo_action_t.to(agent.device, dtype=torch.float32),
        "num_steps": int(agent.get_num_inference_steps()),
        "refine_steps": int(settings["refine_steps"]),
        "lr": float(settings["refine_lr"]),
        "lbfgs_inner_iter": int(settings["refine_lbfgs_inner_iter"]),
        "lbfgs_history": int(settings["refine_lbfgs_history"]),
        "reg_type": str(settings["refine_reg_type"]),
        "reg_lambda": float(settings["refine_reg_lambda"]),
    }

    repeat_refine_steps = (
        [int(settings["refine_steps"])]
        if args.repeat_refine_steps is None
        else _parse_positive_int_list(args.repeat_refine_steps)
    )

    results = []
    if not bool(args.skip_full_refine):
        results.append(
            _measure_refine(
                label="full_1600",
                device=agent.device,
                fixed_point_elapsed=fixed_point_elapsed,
                fn=lambda: _refine_batched_fixed_point_latent(
                    agent=agent,
                    decode_inputs_list=decode_inputs_list,
                    z_init=z_fp,
                    **refine_kwargs,
                ),
            )
        )
    for repeat_steps in repeat_refine_steps:
        repeat_kwargs = dict(refine_kwargs)
        repeat_kwargs["refine_steps"] = int(repeat_steps)
        results.append(
            _measure_refine(
                label=f"repeat32_first_step_s{int(repeat_steps)}",
                device=agent.device,
                fixed_point_elapsed=fixed_point_elapsed,
                fn=lambda repeat_kwargs=repeat_kwargs: _refine_repeat32_batched(
                    agent=agent,
                    decode_inputs_list=decode_inputs_list,
                    compact_init=z_fp[:, :1, :],
                    horizon_steps=horizon_steps,
                    **repeat_kwargs,
                ),
            )
        )
        results.append(
            _measure_refine(
                label=f"repeat32_mean_time_s{int(repeat_steps)}",
                device=agent.device,
                fixed_point_elapsed=fixed_point_elapsed,
                fn=lambda repeat_kwargs=repeat_kwargs: _refine_repeat32_batched(
                    agent=agent,
                    decode_inputs_list=decode_inputs_list,
                    compact_init=z_fp.mean(dim=1, keepdim=True),
                    horizon_steps=horizon_steps,
                    **repeat_kwargs,
                ),
            )
        )

    payload = {
        "config": str(Path(args.config).expanduser().resolve()),
        "data_root": [str(Path(root).expanduser().resolve()) for root in args.data_root],
        "base_checkpoint": None if args.base_checkpoint is None else str(Path(args.base_checkpoint).expanduser().resolve()),
        "device": str(args.device),
        "sample_limit": int(args.sample_limit),
        "sample_seed": int(args.sample_seed),
        "force_original_only": not bool(args.use_config_image_aug),
        "fixed_point": {
            "elapsed_sec": float(fixed_point_elapsed),
            **fp_summary,
        },
        "refine": {
            "optimizer": str(settings["refine_optimizer"]),
            "refine_steps": int(settings["refine_steps"]),
            "lr": float(settings["refine_lr"]),
            "lbfgs_inner_iter": int(settings["refine_lbfgs_inner_iter"]),
            "lbfgs_history": int(settings["refine_lbfgs_history"]),
            "reg_type": str(settings["refine_reg_type"]),
            "reg_lambda": float(settings["refine_reg_lambda"]),
        },
        "repeat_refine_steps": [int(value) for value in repeat_refine_steps],
        "skip_full_refine": bool(args.skip_full_refine),
        "results": results,
    }
    if args.output_json:
        output_path = Path(args.output_json).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        logger.info(f"[repeat32_benchmark] wrote {output_path}")
    print(json.dumps(payload, indent=2, sort_keys=True))
    print(f"BENCHMARK_JSON:{json.dumps(payload, sort_keys=True)}")


if __name__ == "__main__":
    main()
