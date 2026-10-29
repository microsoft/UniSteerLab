from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

import msgpack
import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger
from omegaconf import OmegaConf, open_dict

from src.agent.dsrl_actor_agent import DSRLActorAgent
from src.agent.inference_agent import InferenceAgent
from src.dataset.dataset import TrajectoryImageArrayCache, load_traj_proprio_action
from src.tool.dsrl_actor_supervision import (
    _build_dsrl_batch_tensors_and_inputs,
    _build_live_tensor_view_for_sample,
    _concat_decode_inputs,
    _decode_openpi_differentiable,
    _freeze_agent_for_inversion,
    _load_finetune_statistics,
    _load_task_description,
    _normalize_action_chunk,
    _prepare_runtime_cfg,
    _resolve_target_build_settings,
)


class _StatsOnlyDataset:
    def __init__(self, dataset_statistics: Mapping[str, Any]):
        self.dataset_statistics = dict(dataset_statistics)

    def normalization_summary_str(self) -> str:
        return "[debug] stats-only dataset"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare AWR noise actors by decoded action loss on successful trajectories."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--base_checkpoint", required=True)
    parser.add_argument(
        "--actor",
        action="append",
        required=True,
        help="Actor specification NAME=CHECKPOINT. Repeat for each actor.",
    )
    parser.add_argument("--num_trajs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--executed_steps", type=int, default=None)
    parser.add_argument(
        "--sampling_mode",
        choices=("deterministic", "stochastic"),
        default="deterministic",
    )
    parser.add_argument("--sampling_seed", type=int, default=12345)
    parser.add_argument("--output_json", required=True)
    return parser.parse_args()


def _parse_actor_specs(values: Sequence[str]) -> Dict[str, str]:
    result: Dict[str, str] = {}
    for value in values:
        name, separator, path = str(value).partition("=")
        name = name.strip()
        path = path.strip()
        if not separator or not name or not path:
            raise ValueError(f"Invalid --actor value {value!r}; expected NAME=CHECKPOINT")
        if name in result:
            raise ValueError(f"Duplicate actor name: {name}")
        checkpoint = Path(path).expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Actor checkpoint not found: {checkpoint}")
        result[name] = str(checkpoint)
    return result


def _load_meta(path: Path) -> Dict[str, Any]:
    payload = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"Invalid trajectory metadata: {path / 'meta.json'}")
    return payload


def _select_success_trajectories(root: Path, *, num_trajs: int, seed: int) -> list[Path]:
    candidates = []
    for path in sorted(root.glob("traj_*")):
        if not (path / "meta.json").is_file() or not (path / "dsrl_episode.msgpack").is_file():
            continue
        meta = _load_meta(path)
        success = bool(meta.get("success", False)) and not bool(meta.get("is_reset", False))
        if success and not bool(meta.get("human_collect", False)):
            candidates.append(path.resolve())
    if len(candidates) < int(num_trajs):
        raise RuntimeError(
            f"Requested {num_trajs} successful model trajectories, found {len(candidates)}"
        )
    return random.Random(int(seed)).sample(candidates, int(num_trajs))


def _build_samples(
    traj_dirs: Sequence[Path],
    *,
    settings: Mapping[str, Any],
    horizon: int,
) -> tuple[list[Dict[str, Any]], Dict[str, np.ndarray]]:
    action_stats = _load_finetune_statistics(settings["finetune_cfg"])
    samples: list[Dict[str, Any]] = []
    proprio_cache: Dict[str, np.ndarray] = {}
    next_sample_id = 1
    for traj_dir in traj_dirs:
        proprio, action = load_traj_proprio_action(
            traj_dir,
            use_gripper_master=bool(settings["use_gripper_master"]),
        )
        proprio_cache[str(traj_dir)] = proprio
        episode = msgpack.unpackb((traj_dir / "dsrl_episode.msgpack").read_bytes(), raw=False)
        steps = episode.get("steps") if isinstance(episode, dict) else None
        if not isinstance(steps, list) or not steps:
            raise ValueError(f"Invalid DSRL episode: {traj_dir / 'dsrl_episode.msgpack'}")
        task = str(episode.get("task_description") or _load_task_description(traj_dir))
        for step in steps:
            step_index = int(step["step_index"])
            if step_index < 0 or step_index >= int(action.shape[0]):
                raise IndexError(
                    f"step_index={step_index} outside action length={action.shape[0]} for {traj_dir}"
                )
            action_indices = np.clip(
                np.arange(step_index, step_index + int(horizon), dtype=np.int64),
                0,
                int(action.shape[0]) - 1,
            )
            state = np.asarray(step["state"], dtype=np.float32).reshape(-1)
            samples.append(
                {
                    "global_sample_id": next_sample_id,
                    "traj_dir": str(traj_dir),
                    "traj_name": traj_dir.name,
                    "step_index": step_index,
                    "task_description": task,
                    "action_norm": _normalize_action_chunk(action[action_indices], action_stats),
                    "actor_state": state,
                }
            )
            next_sample_id += 1
    return samples, proprio_cache


def _summarize(values: Sequence[float]) -> Dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        raise ValueError("Cannot summarize an empty metric")
    return {
        "mean": float(array.mean()),
        "p50": float(np.percentile(array, 50)),
        "p95": float(np.percentile(array, 95)),
        "max": float(array.max()),
    }


def _aggregate(rows: Sequence[Mapping[str, Any]], traj_names: Sequence[str]) -> Dict[str, Any]:
    metric_names = ("full50_mse", "full50_mae", "executed_mse", "executed_mae")
    per_trajectory: Dict[str, Dict[str, float]] = {}
    for traj_name in traj_names:
        traj_rows = [row for row in rows if row["traj_name"] == traj_name]
        per_trajectory[traj_name] = {
            "num_chunks": len(traj_rows),
            **{
                metric_name: float(np.mean([row[metric_name] for row in traj_rows]))
                for metric_name in metric_names
            },
        }
    return {
        "chunk_weighted": {
            metric_name: _summarize([float(row[metric_name]) for row in rows])
            for metric_name in metric_names
        },
        "trajectory_unweighted_mean": {
            metric_name: float(
                np.mean([per_trajectory[name][metric_name] for name in traj_names])
            )
            for metric_name in metric_names
        },
        "noise_abs_mean": float(np.mean([row["noise_abs_mean"] for row in rows])),
        "noise_abs_max": float(np.max([row["noise_abs_max"] for row in rows])),
        "per_trajectory": per_trajectory,
    }


def main() -> None:
    args = _parse_args()
    if args.num_trajs <= 0 or args.batch_size <= 0:
        raise ValueError("num_trajs and batch_size must be positive")

    actor_specs = _parse_actor_specs(args.actor)
    config_path = Path(args.config).expanduser().resolve()
    data_root = Path(args.data_root).expanduser().resolve()
    cfg = OmegaConf.load(config_path)
    with open_dict(cfg.data.finetune):
        cfg.data.finetune.action_future_size = int(cfg.horizon_steps)
    settings = _resolve_target_build_settings(
        cfg,
        data_roots=[str(data_root)],
        force_original_only=True,
    )
    runtime_cfg = _prepare_runtime_cfg(
        cfg,
        args.device,
        base_checkpoint=args.base_checkpoint,
    )
    stats_dataset = _StatsOnlyDataset(_load_finetune_statistics(settings["finetune_cfg"]))
    agent = InferenceAgent(runtime_cfg, dataset=stats_dataset)
    _freeze_agent_for_inversion(agent)

    horizon = int(agent.inference_chunk_size)
    executed_steps = int(
        args.executed_steps
        if args.executed_steps is not None
        else getattr(cfg, "control_replan_interval", horizon)
    )
    if executed_steps <= 0 or executed_steps > horizon:
        raise ValueError(f"executed_steps must be in [1,{horizon}], got {executed_steps}")

    selected_trajs = _select_success_trajectories(
        data_root,
        num_trajs=args.num_trajs,
        seed=args.seed,
    )
    samples, proprio_cache = _build_samples(
        selected_trajs,
        settings=settings,
        horizon=horizon,
    )
    logger.info(
        f"[awr_action_eval] selected trajectories={[path.name for path in selected_trajs]} "
        f"chunks={len(samples)} horizon={horizon} executed_steps={executed_steps}"
    )

    actor_agents: Dict[str, DSRLActorAgent] = {}
    for name, checkpoint in actor_specs.items():
        actor_agent = DSRLActorAgent(device=args.device)
        actor_agent.load_checkpoint(checkpoint, expected_distribution="gaussian")
        actor_agents[name] = actor_agent

    image_cache = TrajectoryImageArrayCache(
        enabled=bool(settings["enable_image_cache"]),
        max_trajs=int(settings["image_cache_max_trajs"]),
    )
    rows: Dict[str, list[Dict[str, Any]]] = {name: [] for name in actor_specs}
    state_abs_errors: list[float] = []
    started_at = time.perf_counter()
    num_batches = (len(samples) + int(args.batch_size) - 1) // int(args.batch_size)
    for batch_index, start in enumerate(range(0, len(samples), int(args.batch_size)), start=1):
        batch_samples = samples[start : start + int(args.batch_size)]
        tensor_views = [
            _build_live_tensor_view_for_sample(
                sample=sample,
                local_idx=local_idx,
                update_idx=0,
                rank=0,
                settings=settings,
                proprio_series=proprio_cache[str(sample["traj_dir"])],
                image_cache=image_cache,
            )
            for local_idx, sample in enumerate(batch_samples)
        ]
        generated_observation, decode_inputs_list = _build_dsrl_batch_tensors_and_inputs(
            agent,
            tensor_views,
            device=args.device,
        )
        stored_state = torch.as_tensor(
            np.stack([sample["actor_state"] for sample in batch_samples], axis=0),
            device=agent.device,
            dtype=torch.float32,
        )
        generated_state = generated_observation["state"].reshape(stored_state.shape)
        state_abs_errors.extend(
            torch.mean(torch.abs(generated_state.float() - stored_state), dim=1)
            .detach()
            .cpu()
            .tolist()
        )
        actor_observation = {
            "pixels": generated_observation["pixels"],
            "state": stored_state,
        }
        target = torch.stack(
            [
                torch.as_tensor(sample["action_norm"], device=agent.device, dtype=torch.float32)
                for sample in batch_samples
            ],
            dim=0,
        )
        context = agent.build_decode_context_from_prebuilt_inputs(
            inputs=_concat_decode_inputs(decode_inputs_list),
            is_pretrain=False,
        )

        for name, actor_agent in actor_agents.items():
            assert actor_agent.actor is not None
            if args.sampling_mode == "stochastic":
                torch.manual_seed(int(args.sampling_seed) + int(batch_index))
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(int(args.sampling_seed) + int(batch_index))
            with torch.inference_mode():
                compact_noise, _, _ = actor_agent.actor.sample(
                    actor_observation,
                    deterministic=args.sampling_mode == "deterministic",
                )
                full_noise = agent._expand_actor_noise(
                    compact_noise,
                    batch_size=len(batch_samples),
                )
                prediction = _decode_openpi_differentiable(
                    agent=agent,
                    context=context,
                    noise_action=full_noise,
                    num_steps=int(agent.get_num_inference_steps()),
                )
            full_mse = F.mse_loss(
                prediction.float(), target.float(), reduction="none"
            ).reshape(len(batch_samples), -1).mean(dim=1)
            full_mae = torch.mean(
                torch.abs(prediction.float() - target.float()).reshape(len(batch_samples), -1),
                dim=1,
            )
            executed_prediction = prediction[:, :executed_steps]
            executed_target = target[:, :executed_steps]
            executed_mse = F.mse_loss(
                executed_prediction.float(), executed_target.float(), reduction="none"
            ).reshape(len(batch_samples), -1).mean(dim=1)
            executed_mae = torch.mean(
                torch.abs(executed_prediction.float() - executed_target.float()).reshape(
                    len(batch_samples), -1
                ),
                dim=1,
            )
            noise_abs_mean = compact_noise.abs().mean(dim=1)
            noise_abs_max = compact_noise.abs().amax(dim=1)
            for local_idx, sample in enumerate(batch_samples):
                rows[name].append(
                    {
                        "traj_name": sample["traj_name"],
                        "step_index": int(sample["step_index"]),
                        "full50_mse": float(full_mse[local_idx].item()),
                        "full50_mae": float(full_mae[local_idx].item()),
                        "executed_mse": float(executed_mse[local_idx].item()),
                        "executed_mae": float(executed_mae[local_idx].item()),
                        "noise_abs_mean": float(noise_abs_mean[local_idx].item()),
                        "noise_abs_max": float(noise_abs_max[local_idx].item()),
                    }
                )
        logger.info(f"[awr_action_eval] batch {batch_index}/{num_batches} complete")

    traj_names = [path.name for path in selected_trajs]
    actor_results = {
        name: {
            "checkpoint": actor_specs[name],
            **_aggregate(rows[name], traj_names),
            "rows": rows[name],
        }
        for name in actor_specs
    }
    payload = {
        "config": str(config_path),
        "base_checkpoint": str(Path(args.base_checkpoint).expanduser().resolve()),
        "data_root": str(data_root),
        "seed": int(args.seed),
        "selected_trajectories": traj_names,
        "num_chunks": len(samples),
        "horizon": horizon,
        "executed_steps": executed_steps,
        "sampling_mode": str(args.sampling_mode),
        "sampling_seed": int(args.sampling_seed),
        "stored_vs_regenerated_state_mae": _summarize(state_abs_errors),
        "actors": actor_results,
        "elapsed_sec": time.perf_counter() - started_at,
    }
    output_path = Path(args.output_json).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    for name, result in actor_results.items():
        chunk = result["chunk_weighted"]
        logger.info(
            f"[awr_action_eval] {name}: "
            f"full50_mse={chunk['full50_mse']['mean']:.6f} "
            f"full50_mae={chunk['full50_mae']['mean']:.6f} "
            f"executed{executed_steps}_mse={chunk['executed_mse']['mean']:.6f} "
            f"executed{executed_steps}_mae={chunk['executed_mae']['mean']:.6f}"
        )
    logger.info(f"[awr_action_eval] wrote {output_path}")


if __name__ == "__main__":
    main()
