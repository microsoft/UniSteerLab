from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import torch
from loguru import logger
from omegaconf import OmegaConf

from src.agent.inference_agent import InferenceAgent
from src.debug.benchmark_repeat32_inverse import (
    _build_tensor_views,
    _cuda_sync_if_needed,
    _measure_refine,
    _parse_positive_int_list,
    _refine_repeat32_batched,
    _summarize_stats,
)
from src.tool.dsrl_actor_supervision import (
    _build_dsrl_batch_tensors_and_inputs,
    _collect_human_base_sample_manifest,
    _freeze_agent_for_inversion,
    _infer_noise_target_batch_fixed_point_core,
    _move_actor_runtime_to_device,
    _prepare_runtime_cfg,
    _resolve_target_build_settings,
)
from src.trainer.DSRLTrainer import DSRLTrainer


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure the action-only upper bound for a 32-d repeated OpenPI noise latent."
    )
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--data_root", action="append", required=True)
    parser.add_argument("--base_checkpoint", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--sample_limit", type=int, default=16)
    parser.add_argument("--sample_seed", type=int, default=42)
    parser.add_argument(
        "--refine_steps",
        type=str,
        default="20,50,100",
        help="Comma-separated L-BFGS outer steps for action-only repeat32 refinement.",
    )
    parser.add_argument(
        "--inits",
        type=str,
        default="zero,first,mean",
        help="Comma-separated compact initializers: zero, first, mean.",
    )
    parser.add_argument("--output_json", type=str, default=None)
    parser.add_argument(
        "--use_config_image_aug",
        action="store_true",
        help="Use image augmentation from config. Default benchmark uses original images only.",
    )
    return parser.parse_args()


def _parse_inits(spec: str) -> List[str]:
    allowed = {"zero", "first", "mean"}
    values: List[str] = []
    for token in str(spec).split(","):
        value = token.strip().lower()
        if not value:
            continue
        if value not in allowed:
            raise ValueError(f"Unsupported init {value!r}; expected one of {sorted(allowed)}")
        values.append(value)
    if not values:
        raise ValueError("Expected at least one initializer")
    return values


def _make_compact_init(init_name: str, z_fp: torch.Tensor) -> torch.Tensor:
    if init_name == "zero":
        return torch.zeros_like(z_fp[:, :1, :])
    if init_name == "first":
        return z_fp[:, :1, :]
    if init_name == "mean":
        return z_fp.mean(dim=1, keepdim=True)
    raise ValueError(f"Unsupported init {init_name!r}")


def _noise_summary(compact_z: torch.Tensor) -> Dict[str, float]:
    z = compact_z.detach().float().cpu().reshape(-1)
    return {
        "noise_mean": float(z.mean().item()),
        "noise_std": float(z.std(unbiased=False).item()),
        "noise_min": float(z.min().item()),
        "noise_max": float(z.max().item()),
        "noise_abs_max": float(z.abs().max().item()),
    }


def _measure_action_only(
    *,
    label: str,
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
    fixed_point_elapsed: float,
) -> Dict[str, Any]:
    refined_z_holder: Dict[str, torch.Tensor] = {}

    def _run():
        refined_z, stats_list = _refine_repeat32_batched(
            agent=agent,
            decode_inputs_list=decode_inputs_list,
            compact_init=compact_init,
            target=target,
            horizon_steps=int(horizon_steps),
            num_steps=int(num_steps),
            refine_steps=int(refine_steps),
            lr=float(lr),
            lbfgs_inner_iter=int(lbfgs_inner_iter),
            lbfgs_history=int(lbfgs_history),
            reg_type="none",
            reg_lambda=0.0,
        )
        refined_z_holder["z"] = refined_z
        return refined_z, stats_list

    result = _measure_refine(
        label=label,
        fn=_run,
        device=agent.device,
        fixed_point_elapsed=fixed_point_elapsed,
    )
    result.update(_noise_summary(refined_z_holder["z"]))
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
        f"[repeat32_action_only] selected {len(base_samples)} samples "
        f"from {sample_info['num_available_human_samples']} available chunks "
        f"| force_original_only={not bool(args.use_config_image_aug)}"
    )
    for idx, sample in enumerate(base_samples[: min(5, len(base_samples))], start=1):
        logger.info(
            f"[repeat32_action_only] sample{idx}: traj={sample['traj_dir']} "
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
        f"[repeat32_action_only] fixed_point time={fixed_point_elapsed:.3f}s "
        f"action_loss_mean={fp_summary['action_loss_mean']:.6f} "
        f"p95={fp_summary['action_loss_p95']:.6f} max={fp_summary['action_loss_max']:.6f}"
    )

    refine_steps_list = _parse_positive_int_list(args.refine_steps)
    init_names = _parse_inits(args.inits)
    results: List[Dict[str, Any]] = []
    for refine_steps in refine_steps_list:
        for init_name in init_names:
            compact_init = _make_compact_init(init_name, z_fp)
            results.append(
                _measure_action_only(
                    label=f"action_only_repeat32_{init_name}_s{int(refine_steps)}",
                    agent=agent,
                    decode_inputs_list=decode_inputs_list,
                    compact_init=compact_init,
                    target=demo_action_t.to(agent.device, dtype=torch.float32),
                    horizon_steps=horizon_steps,
                    num_steps=int(agent.get_num_inference_steps()),
                    refine_steps=int(refine_steps),
                    lr=float(settings["refine_lr"]),
                    lbfgs_inner_iter=int(settings["refine_lbfgs_inner_iter"]),
                    lbfgs_history=int(settings["refine_lbfgs_history"]),
                    fixed_point_elapsed=fixed_point_elapsed,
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
            "optimizer": "lbfgs",
            "lr": float(settings["refine_lr"]),
            "lbfgs_inner_iter": int(settings["refine_lbfgs_inner_iter"]),
            "lbfgs_history": int(settings["refine_lbfgs_history"]),
            "reg_type": "none",
            "reg_lambda": 0.0,
            "refine_steps": [int(value) for value in refine_steps_list],
            "inits": init_names,
        },
        "results": results,
    }
    if args.output_json:
        output_path = Path(args.output_json).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        logger.info(f"[repeat32_action_only] wrote {output_path}")
    print(json.dumps(payload, indent=2, sort_keys=True))
    print(f"BENCHMARK_JSON:{json.dumps(payload, sort_keys=True)}")


if __name__ == "__main__":
    main()
