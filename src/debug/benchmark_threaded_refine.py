from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from statistics import mean
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
from loguru import logger
from omegaconf import OmegaConf

from src.agent.inference_agent import InferenceAgent
from src.debug.benchmark_batched_refine import (
    _build_tensor_views,
    _cuda_sync_if_needed,
    _summarize_vector,
)
from src.tool.dsrl_actor_supervision import (
    _build_dsrl_batch_tensors_and_inputs,
    _collect_human_base_sample_manifest,
    _freeze_agent_for_inversion,
    _infer_noise_target_batch_fixed_point_core,
    _prepare_runtime_cfg,
    _refine_single_fixed_point_latent,
    _resolve_target_build_settings,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark serial vs Python-threaded per-sample latent refine on one sampled OpenPI noise-SFT batch."
    )
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--data_root", action="append", required=True)
    parser.add_argument("--base_checkpoint", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--sample_seed", type=int, default=42)
    parser.add_argument("--update_idx", type=int, default=0)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--thread_workers", type=int, default=16)
    parser.add_argument("--threaded_optimizer", type=str, default=None, choices=["adam", "lbfgs"])
    parser.add_argument("--use_cuda_streams", action="store_true")
    parser.add_argument("--repeats", type=int, default=1)
    return parser.parse_args()


def _thread_refine_one_sample(
    *,
    sample_idx: int,
    agent: InferenceAgent,
    decode_inputs: Mapping[str, Any],
    fp_stats: Mapping[str, float],
    z_fp: torch.Tensor,
    demo_action_t: torch.Tensor,
    settings: Mapping[str, Any],
    optimizer_name: str,
    use_cuda_streams: bool,
) -> Tuple[int, torch.Tensor, Dict[str, float], float]:
    context = agent.build_decode_context_from_prebuilt_inputs(inputs=decode_inputs, is_pretrain=False)
    target = demo_action_t[sample_idx : sample_idx + 1].clone()
    z_init = z_fp[sample_idx : sample_idx + 1].clone()
    z_anchor = z_init if str(settings["refine_reg_type"]) == "anchor" else None

    stream: Optional[torch.cuda.Stream] = None
    if use_cuda_streams and torch.device(agent.device).type == "cuda":
        stream = torch.cuda.Stream(device=agent.device)

    start = time.perf_counter()
    if stream is None:
        best_z, refine_stats = _refine_single_fixed_point_latent(
            agent=agent,
            context=context,
            z_init=z_init,
            target=target,
            num_steps=int(agent.get_num_inference_steps()),
            optimizer_name=optimizer_name,
            refine_steps=int(settings["refine_steps"]),
            lr=float(settings["refine_lr"]),
            lbfgs_inner_iter=int(settings["refine_lbfgs_inner_iter"]),
            lbfgs_history=int(settings["refine_lbfgs_history"]),
            reg_type=str(settings["refine_reg_type"]),
            reg_lambda=float(settings["refine_reg_lambda"]),
            z_anchor=z_anchor,
        )
    else:
        with torch.cuda.stream(stream):
            best_z, refine_stats = _refine_single_fixed_point_latent(
                agent=agent,
                context=context,
                z_init=z_init,
                target=target,
                num_steps=int(agent.get_num_inference_steps()),
                optimizer_name=optimizer_name,
                refine_steps=int(settings["refine_steps"]),
                lr=float(settings["refine_lr"]),
                lbfgs_inner_iter=int(settings["refine_lbfgs_inner_iter"]),
                lbfgs_history=int(settings["refine_lbfgs_history"]),
                reg_type=str(settings["refine_reg_type"]),
                reg_lambda=float(settings["refine_reg_lambda"]),
                z_anchor=z_anchor,
            )
        stream.synchronize()

    elapsed = time.perf_counter() - start
    merged = dict(fp_stats)
    merged.update(refine_stats)
    return sample_idx, best_z, merged, float(elapsed)


def main() -> None:
    args = _parse_args()

    cfg = OmegaConf.load(args.config)
    runtime_cfg = _prepare_runtime_cfg(cfg, args.device, base_checkpoint=args.base_checkpoint)
    settings = _resolve_target_build_settings(cfg, data_roots=args.data_root)
    optimizer_name = str(args.threaded_optimizer or settings["refine_optimizer"])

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
        f"[debug_threaded_refine] selected {len(base_samples)} samples "
        f"from {sample_info['num_available_human_samples']} available human chunks"
    )
    for idx, sample in enumerate(base_samples[: min(5, len(base_samples))], start=1):
        logger.info(
            f"[debug_threaded_refine] sample{idx}: traj={sample['traj_dir']} step={sample['step_index']} "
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

    for repeat_idx in range(int(args.repeats)):
        logger.info(f"[debug_threaded_refine] repeat {repeat_idx + 1}/{int(args.repeats)}")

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
            idx, best_z, merged, elapsed = _thread_refine_one_sample(
                sample_idx=sample_idx,
                agent=agent,
                decode_inputs=decode_inputs,
                fp_stats=fp_stats,
                z_fp=z_fp,
                demo_action_t=demo_action_t,
                settings=settings,
                optimizer_name=str(settings["refine_optimizer"]),
                use_cuda_streams=False,
            )
            serial_noise.append(best_z)
            serial_stats.append(merged)
            serial_times.append(elapsed)
            if idx != sample_idx:
                raise RuntimeError(f"Serial refine index mismatch: expected {sample_idx}, got {idx}")
        _cuda_sync_if_needed(agent.device)
        serial_refine_time = time.perf_counter() - t1
        serial_noise_t = torch.cat(serial_noise, dim=0)

        _cuda_sync_if_needed(agent.device)
        t2 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=max(1, int(args.thread_workers))) as executor:
            futures = [
                executor.submit(
                    _thread_refine_one_sample,
                    sample_idx=sample_idx,
                    agent=agent,
                    decode_inputs=decode_inputs,
                    fp_stats=fp_stats,
                    z_fp=z_fp,
                    demo_action_t=demo_action_t,
                    settings=settings,
                    optimizer_name=optimizer_name,
                    use_cuda_streams=bool(args.use_cuda_streams),
                )
                for sample_idx, (decode_inputs, fp_stats) in enumerate(zip(decode_inputs_list, fp_stats_list))
            ]
            threaded_results = [future.result() for future in futures]
        _cuda_sync_if_needed(agent.device)
        threaded_refine_time = time.perf_counter() - t2

        threaded_results.sort(key=lambda item: int(item[0]))
        threaded_noise_t = torch.cat([item[1] for item in threaded_results], dim=0)
        threaded_stats = [item[2] for item in threaded_results]
        threaded_times = [float(item[3]) for item in threaded_results]

        serial_action_losses = [float(item["action_loss"]) for item in serial_stats]
        serial_total_losses = [float(item["loss"]) for item in serial_stats]
        threaded_action_losses = [float(item["action_loss"]) for item in threaded_stats]
        threaded_total_losses = [float(item["loss"]) for item in threaded_stats]
        noise_l2_diff = torch.sqrt(
            torch.square(serial_noise_t - threaded_noise_t).reshape(int(args.batch_size), -1).mean(dim=1)
        )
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
        logger.info(
            f"===== Threaded Refine ({optimizer_name}, workers={int(args.thread_workers)}, "
            f"cuda_streams={bool(args.use_cuda_streams)}) ====="
        )
        logger.info(
            f"time_total={threaded_refine_time:.3f}s time_per_thread_task_mean={mean(threaded_times):.3f}s"
        )
        logger.info(_summarize_vector("threaded_action_loss", threaded_action_losses))
        logger.info(_summarize_vector("threaded_total_loss", threaded_total_losses))
        logger.info("")
        logger.info("===== Comparison =====")
        logger.info(
            f"serial_inverse_total={fixed_point_time + serial_refine_time:.3f}s "
            f"threaded_inverse_total={fixed_point_time + threaded_refine_time:.3f}s "
            f"refine_speedup={serial_refine_time / max(threaded_refine_time, 1e-12):.3f}x"
        )
        logger.info(
            f"threaded_minus_serial_action_loss_mean="
            f"{mean(threaded_action_losses) - mean(serial_action_losses):.6f}"
        )
        logger.info(
            f"threaded_minus_serial_total_loss_mean="
            f"{mean(threaded_total_losses) - mean(serial_total_losses):.6f}"
        )
        logger.info(_summarize_vector("noise_l2_diff_rmse", noise_l2_diff_list))


if __name__ == "__main__":
    main()
