from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import msgpack
import numpy as np
import torch
from loguru import logger
from omegaconf import OmegaConf, open_dict

from src.agent.dsrl_actor_agent import DSRLActorAgent
from src.tool.dsrl_train_server import DSRLServerConfig, DSRLTrainService
from src.tool.recap_reward import build_recap_reward_sequence
from src.trainer.DSRLTrainer import DSRLTrainer, batch_dsrl_observations_to_torch


DEFAULT_CONFIG = "/path/to/ebai/unisteer_plus_latest/config/online_unisteer_openpi_pi05_sparse_template.yaml"
DEFAULT_BASE_CHECKPOINT = (
    "/path/to/exp_pi/ms_pic8_exports_dagger0622_pi05_libero_base_offline_sft_mix302050_resume160000_"
    "step250000_stride1/checkpoint/step180000.pt"
)
DEFAULT_INIT_DSRL_CHECKPOINT = (
    "/path/to/ebai/unisteer_plus_latest/checkpoints/dsrl_init_pi05_sparse_template.pt"
)
DEFAULT_ROLLOUT_ROOT = "/path/to/exp_pi/bead_unisteer_0709/rollout_20260709_round_000"

SCHEME_ORDER = (
    "current",
    "tail25_zero",
    "dense_pm1",
    "dense_pm0p1",
    "discount_norm_pm1",
    "recap_lambda0p1",
    "recap_lambda0p2",
    "recap_lambda0p3",
    "recap_lambda0p4",
    "recap_lambda0p5",
    "recap_lambda0p6",
    "recap_lambda0p7",
    "recap_lambda0p8",
    "recap_lambda0p9",
    "recap_lambda1",
)

RECAP_PROGRESS_SCALES = {
    "recap_lambda0p1": 0.1,
    "recap_lambda0p2": 0.2,
    "recap_lambda0p3": 0.3,
    "recap_lambda0p4": 0.4,
    "recap_lambda0p5": 0.5,
    "recap_lambda0p6": 0.6,
    "recap_lambda0p7": 0.7,
    "recap_lambda0p8": 0.8,
    "recap_lambda0p9": 0.9,
    "recap_lambda1": 1.0,
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Offline sweep of DSRL reward relabeling schemes on a fixed rollout replay. "
            "The script rebuilds real DSRL observations, relabels rewards in memory, "
            "trains temporary DSRL actors from the same init checkpoint, and compares "
            "actor/Q distributions without touching online training state."
        )
    )
    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG)
    parser.add_argument("--base_checkpoint", type=str, default=DEFAULT_BASE_CHECKPOINT)
    parser.add_argument("--init_dsrl_checkpoint", type=str, default=DEFAULT_INIT_DSRL_CHECKPOINT)
    parser.add_argument("--rollout_root", type=str, default=DEFAULT_ROLLOUT_ROOT)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument(
        "--schemes",
        type=str,
        default="all",
        help=f"Comma-separated schemes or 'all'. Available: {','.join(SCHEME_ORDER)}",
    )
    parser.add_argument("--num_updates", type=int, default=500)
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--max_episodes", type=int, default=0)
    parser.add_argument("--max_transitions", type=int, default=0)
    parser.add_argument("--max_eval_transitions", type=int, default=128)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--tail_fraction", type=float, default=0.25)
    parser.add_argument("--step_reward", type=float, default=-1.0)
    parser.add_argument("--tail_success_reward", type=float, default=0.0)
    parser.add_argument("--dense_reward", type=float, default=1.0)
    parser.add_argument("--small_dense_reward", type=float, default=0.1)
    parser.add_argument("--save_checkpoints", action="store_true")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/path/to/exp_pi/debug_dsrl_reward_sweeps",
    )
    return parser.parse_args()


def _set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _resolve_schemes(raw: str) -> List[str]:
    if str(raw).strip().lower() == "all":
        return list(SCHEME_ORDER)
    schemes = [item.strip() for item in str(raw).split(",") if item.strip()]
    unknown = [name for name in schemes if name not in SCHEME_ORDER]
    if unknown:
        raise ValueError(f"Unknown reward scheme(s): {unknown}; available={list(SCHEME_ORDER)}")
    if not schemes:
        raise ValueError("At least one reward scheme is required")
    return schemes


def _discover_model_trajs(rollout_root: Path) -> List[Path]:
    traj_dirs = sorted(path for path in rollout_root.glob("traj_*") if (path / "dsrl_episode.msgpack").exists())
    model_dirs: List[Path] = []
    for traj_dir in traj_dirs:
        meta_path = traj_dir / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing meta.json under {traj_dir}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if bool(meta.get("human_collect", False)):
            continue
        model_dirs.append(traj_dir)
    if not model_dirs:
        raise RuntimeError(f"No model DSRL trajectories found under {rollout_root}")
    return model_dirs


def _build_service(args: argparse.Namespace) -> DSRLTrainService:
    cfg = OmegaConf.load(str(Path(args.config).expanduser().resolve()))
    with open_dict(cfg):
        cfg.device = str(args.device)
        cfg.multi_gpu = False
        cfg.gpu_id = int(str(args.device).split(":")[-1]) if str(args.device).startswith("cuda:") else 0
        cfg.inference_checkpoint_path = str(Path(args.base_checkpoint).expanduser().resolve())

    server_cfg = DSRLServerConfig.from_cfg(
        cfg,
        checkpoint_dir=str(Path(args.output_dir).expanduser().resolve() / "_unused_service_checkpoints"),
        auto_train=False,
    )
    return DSRLTrainService(cfg, server_cfg=server_cfg)


def _build_episode_payloads(
    service: DSRLTrainService,
    traj_dirs: Sequence[Path],
) -> List[Dict[str, Any]]:
    payloads: List[Dict[str, Any]] = []
    for idx, traj_dir in enumerate(traj_dirs, start=1):
        started_at = time.time()
        payload = service._build_episode_payload_from_rollout_dir(
            str(traj_dir),
            request_id=traj_dir.name,
            relabel_current_reward=True,
        )
        payloads.append(payload)
        logger.info(
            "[reward_sweep] built episode "
            f"{idx}/{len(traj_dirs)} traj={traj_dir.name} "
            f"success={payload['trajectory_success']} "
            f"transitions={len(payload['transitions'])} "
            f"elapsed={time.time() - started_at:.2f}s"
        )
    return payloads


def _episode_discount(payload: Mapping[str, Any]) -> float:
    transitions = payload["transitions"]
    if not transitions:
        raise ValueError("Episode payload has no transitions")
    return float(transitions[0]["discount"])


def _scheme_rewards(
    *,
    scheme: str,
    success: bool,
    original_rewards: Sequence[float],
    discount: float,
    tail_fraction: float,
    step_reward: float,
    tail_success_reward: float,
    dense_reward: float,
    small_dense_reward: float,
    recap_max_chunks: int,
) -> List[float]:
    n = len(original_rewards)
    if n <= 0:
        raise ValueError("Cannot relabel an empty episode")

    if scheme == "current":
        return [float(v) for v in original_rewards]

    if scheme == "tail25_zero":
        rewards = [float(step_reward)] * n
        if success:
            tail_len = max(1, int(math.ceil(float(tail_fraction) * n)))
            tail_start = max(0, n - tail_len)
            rewards[tail_start:] = [float(tail_success_reward)] * (n - tail_start)
        return rewards

    if scheme == "dense_pm1":
        value = float(dense_reward if success else -dense_reward)
        return [value] * n

    if scheme == "dense_pm0p1":
        value = float(small_dense_reward if success else -small_dense_reward)
        return [value] * n

    if scheme == "discount_norm_pm1":
        magnitude = float(1.0 - discount)
        value = magnitude if success else -magnitude
        return [float(value)] * n

    if scheme in RECAP_PROGRESS_SCALES:
        _, rewards = build_recap_reward_sequence(
            num_chunks=n,
            success=success,
            progress_scale=float(RECAP_PROGRESS_SCALES[scheme]),
            max_chunks=recap_max_chunks,
            discount=discount,
        )
        return rewards

    raise ValueError(f"Unsupported scheme={scheme!r}")


def _discounted_returns(transitions: Sequence[Mapping[str, Any]]) -> np.ndarray:
    returns = np.zeros((len(transitions),), dtype=np.float64)
    running = 0.0
    for idx in range(len(transitions) - 1, -1, -1):
        transition = transitions[idx]
        running = float(transition["reward"]) + float(transition["mask"]) * float(transition["discount"]) * running
        returns[idx] = running
    return returns


def _relabel_payloads(
    payloads: Sequence[Mapping[str, Any]],
    *,
    scheme: str,
    tail_fraction: float,
    step_reward: float,
    tail_success_reward: float,
    dense_reward: float,
    small_dense_reward: float,
    recap_max_chunks: int,
) -> List[Dict[str, Any]]:
    relabeled: List[Dict[str, Any]] = []
    for payload in payloads:
        episode = {
            "episode_id": str(payload["episode_id"]),
            "trajectory_success": bool(payload["trajectory_success"]),
            "transitions": [],
        }
        transitions = payload["transitions"]
        original_rewards = [float(t["reward"]) for t in transitions]
        rewards = _scheme_rewards(
            scheme=scheme,
            success=bool(payload["trajectory_success"]),
            original_rewards=original_rewards,
            discount=_episode_discount(payload),
            tail_fraction=tail_fraction,
            step_reward=step_reward,
            tail_success_reward=tail_success_reward,
            dense_reward=dense_reward,
            small_dense_reward=small_dense_reward,
            recap_max_chunks=recap_max_chunks,
        )
        for transition_idx, (transition, reward) in enumerate(zip(transitions, rewards)):
            new_transition = dict(transition)
            new_transition["reward"] = float(reward)
            if (scheme == "discount_norm_pm1" or scheme in RECAP_PROGRESS_SCALES) and transition_idx == len(transitions) - 1:
                new_transition["mask"] = 0.0
            episode["transitions"].append(new_transition)
        relabeled.append(episode)
    return relabeled


def _flatten_transitions(payloads: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    transitions: List[Dict[str, Any]] = []
    for payload in payloads:
        success = bool(payload["trajectory_success"])
        for transition in payload["transitions"]:
            item = dict(transition)
            item["trajectory_success"] = success
            item["episode_id"] = str(payload["episode_id"])
            transitions.append(item)
    return transitions


def _float_stats(values: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"mean": float("nan"), "min": float("nan"), "max": float("nan"), "std": float("nan")}
    return {
        "mean": float(arr.mean()),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "std": float(arr.std()),
    }


def _reward_return_summary(payloads: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    rows = []
    for payload in payloads:
        transitions = payload["transitions"]
        returns = _discounted_returns(transitions)
        rewards = np.asarray([float(t["reward"]) for t in transitions], dtype=np.float64)
        rows.append(
            {
                "success": bool(payload["trajectory_success"]),
                "num_chunks": int(len(transitions)),
                "reward_mean": float(rewards.mean()),
                "reward_min": float(rewards.min()),
                "reward_max": float(rewards.max()),
                "return_first": float(returns[0]),
                "return_mean": float(returns.mean()),
                "return_last": float(returns[-1]),
            }
        )

    success_rows = [row for row in rows if row["success"]]
    failure_rows = [row for row in rows if not row["success"]]
    return {
        "num_episodes": int(len(rows)),
        "num_success": int(len(success_rows)),
        "num_failure": int(len(failure_rows)),
        "num_chunks": int(sum(row["num_chunks"] for row in rows)),
        "success_return_first": _float_stats([row["return_first"] for row in success_rows]),
        "failure_return_first": _float_stats([row["return_first"] for row in failure_rows]),
        "all_reward": _float_stats([row["reward_mean"] for row in rows]),
        "episode_rows": rows,
    }


def _make_trainer(cfg: Any, init_checkpoint: str, device: str) -> DSRLTrainer:
    trainer = DSRLTrainer(cfg)
    trainer.load_checkpoint(init_checkpoint)
    trainer.device = torch.device(device)
    if trainer.actor is not None:
        trainer.actor.to(trainer.device)
    if trainer.critic is not None:
        trainer.critic.to(trainer.device)
    if trainer.target_critic is not None:
        trainer.target_critic.to(trainer.device)
    return trainer


def _add_transitions_to_trainer(trainer: DSRLTrainer, transitions: Sequence[Mapping[str, Any]]) -> None:
    for transition in transitions:
        trainer.add_transition(
            observation=transition["observation"],
            next_observation=transition["next_observation"],
            noise_action=transition["noise_action"],
            reward=float(transition["reward"]),
            mask=float(transition["mask"]),
            discount=float(transition["discount"]),
        )


def _select_eval_transitions(
    transitions: Sequence[Mapping[str, Any]],
    *,
    max_eval_transitions: int,
    seed: int,
) -> List[Mapping[str, Any]]:
    if int(max_eval_transitions) <= 0 or len(transitions) <= int(max_eval_transitions):
        return list(transitions)
    rng = random.Random(int(seed))
    selected = rng.sample(list(transitions), int(max_eval_transitions))
    return selected


def _batch_eval_observations(
    transitions: Sequence[Mapping[str, Any]],
    *,
    device: str,
) -> tuple[Dict[str, torch.Tensor], torch.Tensor]:
    obs_np = {
        "pixels": np.stack([t["observation"]["pixels"] for t in transitions], axis=0),
        "state": np.stack([t["observation"]["state"] for t in transitions], axis=0),
    }
    replay_np = np.stack([np.asarray(t["noise_action"], dtype=np.float32).reshape(-1) for t in transitions], axis=0)
    obs_t = batch_dsrl_observations_to_torch(obs_np, torch.device(device))
    replay_t = torch.from_numpy(np.ascontiguousarray(replay_np)).to(device, dtype=torch.float32)
    return obs_t, replay_t


@torch.no_grad()
def _actor_outputs(actor: torch.nn.Module, obs_t: Mapping[str, torch.Tensor], *, seed: int) -> Dict[str, torch.Tensor]:
    torch.manual_seed(int(seed))
    mean_raw, log_std = actor.forward(obs_t)
    sample, logp, mean_action = actor.sample(obs_t, deterministic=False)
    return {
        "mean_raw": mean_raw.detach(),
        "log_std": log_std.detach(),
        "std": log_std.exp().detach(),
        "sample": sample.detach(),
        "mean_action": mean_action.detach(),
        "logp": logp.detach(),
    }


def _tensor_stats(x: torch.Tensor) -> Dict[str, float]:
    flat = x.detach().float().cpu().reshape(int(x.shape[0]), -1)
    l2 = torch.linalg.norm(flat, dim=1)
    return {
        "mean": float(flat.mean().item()),
        "std": float(flat.std(unbiased=False).item()),
        "min": float(flat.min().item()),
        "max": float(flat.max().item()),
        "abs_mean": float(flat.abs().mean().item()),
        "abs_max": float(flat.abs().max().item()),
        "l2_mean": float(l2.mean().item()),
        "l2_p95": float(torch.quantile(l2, 0.95).item()),
        "frac_abs_gt_2p45": float((flat.abs() > 2.45).float().mean().item()),
        "frac_abs_gt_2p5": float((flat.abs() > 2.5).float().mean().item()),
        "frac_abs_gt_3": float((flat.abs() > 3.0).float().mean().item()),
    }


def _distance_stats(a: torch.Tensor, b: torch.Tensor) -> Dict[str, float]:
    diff = (a.detach().float().cpu() - b.detach().float().cpu()).reshape(int(a.shape[0]), -1)
    return {
        "mae": float(diff.abs().mean().item()),
        "mse": float(diff.pow(2).mean().item()),
        "l2_mean": float(torch.linalg.norm(diff, dim=1).mean().item()),
        "max_abs": float(diff.abs().max().item()),
    }


@torch.no_grad()
def _q_values(trainer: DSRLTrainer, obs_t: Mapping[str, torch.Tensor], action: torch.Tensor) -> torch.Tensor:
    assert trainer.critic is not None
    q1, q2 = trainer.critic(obs_t, action.to(trainer.device, dtype=torch.float32))
    return torch.minimum(q1, q2).reshape(-1).float()


def _q_stats_from_values(q: torch.Tensor) -> Dict[str, float]:
    return {
        "q_mean": float(q.mean().item()),
        "q_min": float(q.min().item()),
        "q_max": float(q.max().item()),
        "q_std": float(q.std(unbiased=False).item()),
    }


@torch.no_grad()
def _q_stats(trainer: DSRLTrainer, obs_t: Mapping[str, torch.Tensor], action: torch.Tensor) -> Dict[str, float]:
    return _q_stats_from_values(_q_values(trainer, obs_t, action))


@torch.no_grad()
def _q_outcome_stats(
    trainer: DSRLTrainer,
    obs_t: Mapping[str, torch.Tensor],
    action: torch.Tensor,
    success_mask: torch.Tensor,
) -> Dict[str, float]:
    q = _q_values(trainer, obs_t, action)
    success_q = q[success_mask]
    failure_q = q[~success_mask]
    if success_q.numel() == 0 or failure_q.numel() == 0:
        raise ValueError("Evaluation transitions must include both successful and failed episodes")
    success_mean = float(success_q.mean().item())
    failure_mean = float(failure_q.mean().item())
    return {
        "num_success": int(success_q.numel()),
        "num_failure": int(failure_q.numel()),
        "success_mean": success_mean,
        "failure_mean": failure_mean,
        "success_minus_failure": float(success_mean - failure_mean),
    }


def _evaluate_scheme(
    *,
    trainer: DSRLTrainer,
    init_actor: DSRLActorAgent,
    eval_transitions: Sequence[Mapping[str, Any]],
    device: str,
    seed: int,
) -> Dict[str, Any]:
    assert trainer.actor is not None
    assert init_actor.actor is not None
    obs_t, replay_t = _batch_eval_observations(eval_transitions, device=device)
    init_out = _actor_outputs(init_actor.actor, obs_t, seed=seed)
    trained_out = _actor_outputs(trainer.actor, obs_t, seed=seed)
    torch.manual_seed(int(seed))
    gaussian_t = torch.randn_like(replay_t)

    actions = {
        "replay_noise_recorded": replay_t,
        "standard_gaussian": gaussian_t,
        "init_actor_mean_action": init_out["mean_action"],
        "init_actor_sample": init_out["sample"],
        "trained_actor_mean_action": trained_out["mean_action"],
        "trained_actor_sample": trained_out["sample"],
    }
    action_summary = {
        name: {**_tensor_stats(tensor), **_q_stats(trainer, obs_t, tensor)}
        for name, tensor in actions.items()
    }
    success_mask = torch.as_tensor(
        [bool(t["trajectory_success"]) for t in eval_transitions],
        device=trainer.device,
        dtype=torch.bool,
    )
    q_outcome_summary = {
        name: _q_outcome_stats(trainer, obs_t, tensor, success_mask)
        for name, tensor in {
            "replay_noise_recorded": replay_t,
            "trained_actor_mean_action": trained_out["mean_action"],
            "trained_actor_sample": trained_out["sample"],
        }.items()
    }
    distances = {
        "trained_mean_vs_init_mean": _distance_stats(trained_out["mean_action"], init_out["mean_action"]),
        "trained_sample_vs_init_sample_same_seed": _distance_stats(trained_out["sample"], init_out["sample"]),
        "trained_mean_vs_replay_noise": _distance_stats(trained_out["mean_action"], replay_t),
        "trained_sample_vs_replay_noise": _distance_stats(trained_out["sample"], replay_t),
        "gaussian_vs_replay_noise": _distance_stats(gaussian_t, replay_t),
    }
    actor_extra = {
        "init_actor_raw_mean": _tensor_stats(init_out["mean_raw"]),
        "init_actor_std": _tensor_stats(init_out["std"]),
        "trained_actor_raw_mean": _tensor_stats(trained_out["mean_raw"]),
        "trained_actor_std": _tensor_stats(trained_out["std"]),
    }
    return {
        "action_summary": action_summary,
        "q_outcome_summary": q_outcome_summary,
        "distances": distances,
        "actor_extra": actor_extra,
    }


def _train_scheme(
    *,
    cfg: Any,
    init_checkpoint: str,
    init_actor: DSRLActorAgent,
    transitions: Sequence[Mapping[str, Any]],
    eval_transitions: Sequence[Mapping[str, Any]],
    scheme_seed: int,
    num_updates: int,
    log_every: int,
    device: str,
) -> tuple[Dict[str, Any], DSRLTrainer]:
    _set_seed(scheme_seed)
    trainer = _make_trainer(cfg, init_checkpoint, device)
    _add_transitions_to_trainer(trainer, transitions)
    metrics_history: List[Dict[str, float]] = []
    started_at = time.time()
    final_metrics: Dict[str, float] = {}
    for update_idx in range(1, int(num_updates) + 1):
        final_metrics = trainer.update(num_updates=1)
        if update_idx == 1 or update_idx % max(1, int(log_every)) == 0 or update_idx == int(num_updates):
            row = {"round_update": float(update_idx), **final_metrics}
            metrics_history.append(row)
            logger.info(
                "[reward_sweep] "
                f"update={update_idx}/{num_updates} "
                f"critic_loss={final_metrics.get('critic_loss', float('nan')):.6g} "
                f"actor_loss={final_metrics.get('actor_loss', float('nan')):.6g} "
                f"alpha={final_metrics.get('alpha', float('nan')):.6g} "
                f"q_pi_mean={final_metrics.get('q_pi_mean', float('nan')):.6g} "
                f"mean_action_abs_mean={final_metrics.get('mean_action_abs_mean', float('nan')):.6g}"
            )
    eval_summary = _evaluate_scheme(
        trainer=trainer,
        init_actor=init_actor,
        eval_transitions=eval_transitions,
        device=device,
        seed=scheme_seed + 12345,
    )
    return (
        {
            "elapsed_sec": float(time.time() - started_at),
            "final_metrics": final_metrics,
            "metrics_history": metrics_history,
            **eval_summary,
        },
        trainer,
    )


def _write_summary_csv(results: Mapping[str, Any], output_path: Path) -> None:
    rows = []
    for scheme, result in results["schemes"].items():
        summary = result["action_summary"]
        distances = result["distances"]
        final_metrics = result["final_metrics"]
        trained_sample = summary["trained_actor_sample"]
        trained_mean = summary["trained_actor_mean_action"]
        replay = summary["replay_noise_recorded"]
        gaussian = summary["standard_gaussian"]
        q_outcomes = result["q_outcome_summary"]
        replay_q_outcome = q_outcomes["replay_noise_recorded"]
        sample_q_outcome = q_outcomes["trained_actor_sample"]
        rows.append(
            {
                "scheme": scheme,
                "recap_progress_scale": result.get("recap_progress_scale"),
                "num_updates": results["num_updates"],
                "replay_size": results["num_transitions"],
                "reward_success_return_first_mean": result["reward_return_summary"]["success_return_first"]["mean"],
                "reward_failure_return_first_mean": result["reward_return_summary"]["failure_return_first"]["mean"],
                "final_critic_loss": final_metrics.get("critic_loss"),
                "final_actor_loss": final_metrics.get("actor_loss"),
                "final_alpha": final_metrics.get("alpha"),
                "trained_sample_abs_mean": trained_sample["abs_mean"],
                "trained_sample_l2_mean": trained_sample["l2_mean"],
                "trained_sample_q_mean": trained_sample["q_mean"],
                "trained_mean_abs_mean": trained_mean["abs_mean"],
                "trained_mean_l2_mean": trained_mean["l2_mean"],
                "trained_mean_q_mean": trained_mean["q_mean"],
                "replay_abs_mean": replay["abs_mean"],
                "replay_l2_mean": replay["l2_mean"],
                "replay_q_mean": replay["q_mean"],
                "gaussian_abs_mean": gaussian["abs_mean"],
                "gaussian_l2_mean": gaussian["l2_mean"],
                "gaussian_q_mean": gaussian["q_mean"],
                "replay_q_success_mean": replay_q_outcome["success_mean"],
                "replay_q_failure_mean": replay_q_outcome["failure_mean"],
                "replay_q_success_minus_failure": replay_q_outcome["success_minus_failure"],
                "trained_sample_q_success_minus_failure": sample_q_outcome["success_minus_failure"],
                "trained_sample_vs_replay_mae": distances["trained_sample_vs_replay_noise"]["mae"],
                "trained_mean_vs_replay_mae": distances["trained_mean_vs_replay_noise"]["mae"],
            }
        )
    fieldnames = list(rows[0].keys()) if rows else []
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = _parse_args()
    schemes = _resolve_schemes(args.schemes)
    output_root = Path(args.output_dir).expanduser().resolve() / time.strftime("%Y%m%d_%H%M%S")
    output_root.mkdir(parents=True, exist_ok=True)

    _set_seed(int(args.seed))
    rollout_root = Path(args.rollout_root).expanduser().resolve()
    traj_dirs = _discover_model_trajs(rollout_root)
    if int(args.max_episodes) > 0:
        traj_dirs = traj_dirs[: int(args.max_episodes)]

    logger.info(
        "[reward_sweep] start "
        f"rollout_root={rollout_root} model_episodes={len(traj_dirs)} "
        f"schemes={schemes} num_updates={args.num_updates}"
    )
    service = _build_service(args)
    cfg = service.cfg
    recap_max_chunks = int(cfg.dsrl_server.recap_max_chunks)
    payloads = _build_episode_payloads(service, traj_dirs)

    if int(args.max_transitions) > 0:
        kept_payloads: List[Dict[str, Any]] = []
        remaining = int(args.max_transitions)
        for payload in payloads:
            if remaining <= 0:
                break
            cloned = {
                "episode_id": payload["episode_id"],
                "trajectory_success": payload["trajectory_success"],
                "transitions": payload["transitions"][:remaining],
            }
            if cloned["transitions"]:
                kept_payloads.append(cloned)
                remaining -= len(cloned["transitions"])
        payloads = kept_payloads

    base_transitions = _flatten_transitions(payloads)
    if not base_transitions:
        raise RuntimeError("No transitions available for reward sweep")

    eval_transitions = _select_eval_transitions(
        base_transitions,
        max_eval_transitions=int(args.max_eval_transitions),
        seed=int(args.seed) + 17,
    )

    init_actor = DSRLActorAgent(
        cfg,
        checkpoint_path=str(Path(args.init_dsrl_checkpoint).expanduser().resolve()),
        device=str(args.device),
        deterministic_by_default=False,
    )

    results: Dict[str, Any] = {
        "config": str(Path(args.config).expanduser().resolve()),
        "base_checkpoint": str(Path(args.base_checkpoint).expanduser().resolve()),
        "init_dsrl_checkpoint": str(Path(args.init_dsrl_checkpoint).expanduser().resolve()),
        "rollout_root": str(rollout_root),
        "schemes_requested": schemes,
        "num_updates": int(args.num_updates),
        "num_episodes": int(len(payloads)),
        "num_transitions": int(len(base_transitions)),
        "num_eval_transitions": int(len(eval_transitions)),
        "seed": int(args.seed),
        "tail_fraction": float(args.tail_fraction),
        "step_reward": float(args.step_reward),
        "tail_success_reward": float(args.tail_success_reward),
        "dense_reward": float(args.dense_reward),
        "small_dense_reward": float(args.small_dense_reward),
        "recap_max_chunks": int(recap_max_chunks),
        "scheme_seed": int(args.seed) + 1000,
        "save_checkpoints": bool(args.save_checkpoints),
        "schemes": {},
    }

    for scheme in schemes:
        logger.info(f"[reward_sweep] running scheme={scheme}")
        relabeled_payloads = _relabel_payloads(
            payloads,
            scheme=scheme,
            tail_fraction=float(args.tail_fraction),
            step_reward=float(args.step_reward),
            tail_success_reward=float(args.tail_success_reward),
            dense_reward=float(args.dense_reward),
            small_dense_reward=float(args.small_dense_reward),
            recap_max_chunks=int(recap_max_chunks),
        )
        relabeled_transitions = _flatten_transitions(relabeled_payloads)
        reward_summary = _reward_return_summary(relabeled_payloads)
        scheme_result, trainer = _train_scheme(
            cfg=cfg,
            init_checkpoint=str(Path(args.init_dsrl_checkpoint).expanduser().resolve()),
            init_actor=init_actor,
            transitions=relabeled_transitions,
            eval_transitions=eval_transitions,
            scheme_seed=int(args.seed) + 1000,
            num_updates=int(args.num_updates),
            log_every=int(args.log_every),
            device=str(args.device),
        )
        scheme_result["reward_return_summary"] = reward_summary
        scheme_result["recap_progress_scale"] = RECAP_PROGRESS_SCALES.get(scheme)
        if args.save_checkpoints:
            checkpoint_path = output_root / f"{scheme}_step{int(args.num_updates)}.pt"
            scheme_result["checkpoint_path"] = trainer.save_checkpoint(checkpoint_path)
        results["schemes"][scheme] = scheme_result

        scheme_path = output_root / f"{scheme}.json"
        scheme_path.write_text(json.dumps(scheme_result, indent=2, sort_keys=True), encoding="utf-8")
        logger.info(f"[reward_sweep] wrote scheme result {scheme_path}")
        del trainer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    result_json = output_root / "reward_sweep_results.json"
    result_json.write_text(json.dumps(results, indent=2, sort_keys=True), encoding="utf-8")
    summary_csv = output_root / "summary.csv"
    _write_summary_csv(results, summary_csv)

    logger.info(f"[reward_sweep] wrote {result_json}")
    logger.info(f"[reward_sweep] wrote {summary_csv}")
    print(f"REWARD_SWEEP_JSON:{result_json}")
    print(f"REWARD_SWEEP_CSV:{summary_csv}")


if __name__ == "__main__":
    main()
