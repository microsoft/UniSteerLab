"""Offline comparison of standard, advantage-filtered, and label-filtered AWR."""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger
from omegaconf import OmegaConf, open_dict

from src.trainer.AWRTrainer import AWRTrainer, compute_awr_weights
from src.trainer.DSRLTrainer import batch_dsrl_observations_to_torch
from src.utils.checkpoint import load_checkpoint_state


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Replay cumulative AWR checkpoints from the same initialization and compare "
            "standard weights against advantage- and episode-label-based actor filtering."
        )
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--actor_init", required=True)
    parser.add_argument("--stage_checkpoint", action="append", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--eval_batch_size", type=int, default=128)
    parser.add_argument(
        "--actor_grad_clip_norm",
        type=float,
        default=None,
        help="Actor-only gradient clip; defaults to awr.grad_clip_norm.",
    )
    parser.add_argument("--failure_tail_fraction", type=float, default=0.1)
    parser.add_argument("--failure_repulsion_weight", type=float, default=0.1)
    parser.add_argument("--failure_logprob_margin", type=float, default=0.5)
    parser.add_argument("--failure_adv_weight_min", type=float, default=0.5)
    parser.add_argument("--failure_adv_weight_max", type=float, default=2.0)
    parser.add_argument(
        "--branch",
        action="append",
        choices=(
            "baseline_awr",
            "positive_advantage_only",
            "success_label_only",
            "success_label_active_mean",
            "success_label_tail_repulsion",
            "success_label_tail_adv_repulsion",
        ),
        help="Branch to run. Repeat for multiple branches; defaults to all branches.",
    )
    return parser.parse_args()


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _mean_metrics(sums: Mapping[str, float], count: int) -> dict[str, float]:
    return {key: float(value) / float(count) for key, value in sums.items()}


def _sample_labeled_batch(
    trainer: AWRTrainer,
    *,
    failure_tail_transition_ids: set[int],
) -> tuple[
    dict[str, torch.Tensor],
    torch.Tensor,
    torch.Tensor,
    list[str],
    torch.Tensor,
    torch.Tensor,
]:
    replay = trainer.replay_buffer
    success_count = int(trainer.cfg.batch_size * replay.success_sample_ratio)
    failure_count = trainer.cfg.batch_size - success_count
    with replay.lock:
        batch = [
            (transition, True)
            for transition in replay.success_buffer.sample(success_count, replay.rng)
        ]
        batch.extend(
            (transition, False)
            for transition in replay.failure_buffer.sample(failure_count, replay.rng)
        )
        order = replay.rng.permutation(len(batch))
        batch = [batch[int(index)] for index in order]

    observations = {
        "pixels": np.stack(
            [transition.observation["pixels"] for transition, _ in batch], axis=0
        ),
        "state": np.stack(
            [transition.observation["state"] for transition, _ in batch], axis=0
        ),
    }
    observations_t = batch_dsrl_observations_to_torch(observations, trainer.device)
    actions_t = torch.as_tensor(
        np.stack([transition.noise_action for transition, _ in batch]),
        device=trainer.device,
        dtype=torch.float32,
    )
    returns_t = torch.as_tensor(
        [transition.returns for transition, _ in batch],
        device=trainer.device,
        dtype=torch.float32,
    )
    success_mask = torch.as_tensor(
        [success for _, success in batch], device=trainer.device, dtype=torch.bool
    )
    failure_tail_mask = torch.as_tensor(
        [
            not success and id(transition) in failure_tail_transition_ids
            for transition, success in batch
        ],
        device=trainer.device,
        dtype=torch.bool,
    )
    sources = [transition.source for transition, _ in batch]
    return (
        observations_t,
        actions_t,
        returns_t,
        sources,
        success_mask,
        failure_tail_mask,
    )


def _failure_tail_transition_ids(
    trainer: AWRTrainer,
    *,
    tail_fraction: float,
) -> set[int]:
    if not 0.0 < tail_fraction <= 1.0:
        raise ValueError(f"failure_tail_fraction must be in (0, 1], got {tail_fraction}")
    transition_ids: set[int] = set()
    for episode in trainer.replay_buffer.failure_buffer.episodes:
        tail_count = max(1, int(math.ceil(len(episode) * tail_fraction)))
        transition_ids.update(id(transition) for transition in episode[-tail_count:])
    return transition_ids


def _filter_actor_weights(
    weights: torch.Tensor,
    *,
    raw_advantage: torch.Tensor,
    success_mask: torch.Tensor,
    filter_mode: str,
) -> torch.Tensor:
    if filter_mode == "none":
        return weights
    if filter_mode == "positive_advantage":
        return torch.where(raw_advantage > 0.0, weights, torch.zeros_like(weights))
    if filter_mode in {
        "success_label",
        "success_label_active_mean",
        "success_label_tail_repulsion",
        "success_label_tail_adv_repulsion",
    }:
        return torch.where(success_mask, weights, torch.zeros_like(weights))
    raise ValueError(f"Unknown actor filter mode: {filter_mode}")


def _run_updates(
    trainer: AWRTrainer,
    *,
    actor_updates: int,
    additional_value_updates: int,
    filter_mode: str,
    actor_grad_clip_norm: float,
    reference_actor: torch.nn.Module,
    failure_tail_fraction: float,
    failure_repulsion_weight: float,
    failure_logprob_margin: float,
    failure_adv_weight_min: float,
    failure_adv_weight_max: float,
) -> dict[str, float]:
    if trainer.cfg.entropy_coef != 0.0:
        raise ValueError("Offline positive-advantage filtering requires awr.entropy_coef=0")

    additional_value_loss = 0.0
    additional_value_grad_norm = 0.0
    for _ in range(additional_value_updates):
        metrics = trainer._value_update()
        additional_value_loss += metrics["value_loss"]
        additional_value_grad_norm += metrics["value_grad_norm"]

    failure_tail_ids = _failure_tail_transition_ids(
        trainer,
        tail_fraction=failure_tail_fraction,
    )
    sums: dict[str, float] = {}
    for _ in range(actor_updates):
        (
            observations,
            replay_actions,
            returns,
            sources,
            success_mask,
            failure_tail_mask,
        ) = _sample_labeled_batch(
            trainer,
            failure_tail_transition_ids=failure_tail_ids,
        )
        new_logprob, entropy = trainer.actor.evaluate_actions(
            observations,
            replay_actions,
            average_entropy=True,
        )
        value_logits = trainer.value_net(observations["state"])
        value_pred = trainer.value_net.predict_from_logits(value_logits)
        raw_advantage = returns.float() - value_pred.detach().float()
        weights = compute_awr_weights(
            raw_advantage,
            beta=trainer.cfg.beta,
            weight_clip_min=trainer.cfg.weight_clip_min,
            weight_clip_max=trainer.cfg.weight_clip_max,
            max_weight=trainer.cfg.max_weight,
        )
        weights = _filter_actor_weights(
            weights,
            raw_advantage=raw_advantage,
            success_mask=success_mask,
            filter_mode=filter_mode,
        )

        actor_positive_loss = torch.zeros((), device=trainer.device)
        actor_repulsion_loss = torch.zeros((), device=trainer.device)
        failure_tail_logprob = torch.zeros((), device=trainer.device)
        failure_tail_reference_logprob = torch.zeros((), device=trainer.device)
        failure_tail_delta_logprob = torch.zeros((), device=trainer.device)
        failure_tail_repulsion_weights = torch.zeros(1, device=trainer.device)
        if filter_mode in {
            "success_label_active_mean",
            "success_label_tail_repulsion",
            "success_label_tail_adv_repulsion",
        }:
            if not bool(success_mask.any()):
                raise RuntimeError("Label-filtered actor batch contains no success samples")
            actor_positive_loss = -(
                weights[success_mask].detach() * new_logprob.float()[success_mask]
            ).mean()
            actor_loss = actor_positive_loss
            if filter_mode in {
                "success_label_tail_repulsion",
                "success_label_tail_adv_repulsion",
            } and bool(failure_tail_mask.any()):
                tail_observations = {
                    key: value[failure_tail_mask] for key, value in observations.items()
                }
                tail_actions = replay_actions[failure_tail_mask]
                tail_mean, tail_log_std = trainer.actor(tail_observations)
                tail_distribution = torch.distributions.Normal(
                    tail_mean,
                    tail_log_std.detach().exp(),
                )
                tail_logprob = tail_distribution.log_prob(tail_actions).sum(dim=-1) / float(
                    tail_actions.shape[-1]
                )
                with torch.no_grad():
                    tail_reference_logprob, _ = reference_actor.evaluate_actions(
                        tail_observations,
                        tail_actions,
                        average_entropy=True,
                    )
                tail_delta_logprob = tail_logprob.float() - tail_reference_logprob.float()
                failure_tail_repulsion_weights = torch.ones_like(tail_delta_logprob)
                if filter_mode == "success_label_tail_adv_repulsion":
                    tail_severity = torch.clamp(
                        -raw_advantage[failure_tail_mask].detach().float(),
                        min=0.0,
                    )
                    severity_mean = tail_severity.mean()
                    if not bool(severity_mean > 0.0):
                        raise RuntimeError(
                            "Failure-tail advantage weighting requires positive -A"
                        )
                    failure_tail_repulsion_weights = torch.clamp(
                        tail_severity / severity_mean,
                        min=float(failure_adv_weight_min),
                        max=float(failure_adv_weight_max),
                    )
                    failure_tail_repulsion_weights = (
                        failure_tail_repulsion_weights
                        / failure_tail_repulsion_weights.mean()
                    )
                actor_repulsion_loss = (
                    failure_tail_repulsion_weights
                    * F.softplus(tail_delta_logprob + float(failure_logprob_margin))
                ).mean()
                actor_loss = (
                    actor_positive_loss
                    + float(failure_repulsion_weight) * actor_repulsion_loss
                )
                failure_tail_logprob = tail_logprob.detach().mean()
                failure_tail_reference_logprob = tail_reference_logprob.detach().mean()
                failure_tail_delta_logprob = tail_delta_logprob.detach().mean()
        else:
            actor_loss = -(weights.detach() * new_logprob.float()).mean()
            actor_positive_loss = actor_loss
        value_loss = trainer.value_net.compute_loss_from_logits(value_logits, returns)
        value_mse = F.mse_loss(value_pred.float(), returns.float())

        trainer.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        actor_grad_norm = float(
            torch.nn.utils.clip_grad_norm_(
                trainer.actor.parameters(), actor_grad_clip_norm
            ).item()
        )
        trainer.actor_opt.step()

        trainer.value_opt.zero_grad(set_to_none=True)
        value_loss.backward()
        value_grad_norm = float(
            torch.nn.utils.clip_grad_norm_(
                trainer.value_net.parameters(), trainer.cfg.grad_clip_norm
            ).item()
        )
        trainer.value_opt.step()
        trainer.update_step += 1

        batch_metrics = {
            "actor_loss": float(actor_loss.detach().item()),
            "actor_positive_loss": float(actor_positive_loss.detach().item()),
            "actor_repulsion_loss": float(actor_repulsion_loss.detach().item()),
            "value_loss": float(value_loss.detach().item()),
            "value_mse": float(value_mse.detach().item()),
            "entropy": float(entropy.detach().mean().item()),
            "new_logprob_mean": float(new_logprob.detach().mean().item()),
            "advantage_raw_mean": float(raw_advantage.detach().mean().item()),
            "advantage_raw_std": float(raw_advantage.detach().std(unbiased=False).item()),
            "advantage_raw_min": float(raw_advantage.detach().min().item()),
            "advantage_raw_max": float(raw_advantage.detach().max().item()),
            "advantage_pos_frac": float(
                (raw_advantage.detach() > 0.0).float().mean().item()
            ),
            "awr_weight_mean": float(weights.detach().mean().item()),
            "awr_weight_std": float(weights.detach().std(unbiased=False).item()),
            "awr_weight_min": float(weights.detach().min().item()),
            "awr_weight_max": float(weights.detach().max().item()),
            "actor_active_fraction": float(
                (weights.detach() > 0.0).float().mean().item()
            ),
            "failure_tail_sample_fraction": float(
                failure_tail_mask.float().mean().item()
            ),
            "failure_tail_logprob": float(failure_tail_logprob.item()),
            "failure_tail_reference_logprob": float(
                failure_tail_reference_logprob.item()
            ),
            "failure_tail_delta_logprob": float(failure_tail_delta_logprob.item()),
            "failure_tail_repulsion_weight_mean": float(
                failure_tail_repulsion_weights.detach().mean().item()
            ),
            "failure_tail_repulsion_weight_std": float(
                failure_tail_repulsion_weights.detach().std(unbiased=False).item()
            ),
            "failure_tail_repulsion_weight_min": float(
                failure_tail_repulsion_weights.detach().min().item()
            ),
            "failure_tail_repulsion_weight_max": float(
                failure_tail_repulsion_weights.detach().max().item()
            ),
            "value_pred_mean": float(value_pred.detach().mean().item()),
            "value_pred_min": float(value_pred.detach().min().item()),
            "value_pred_max": float(value_pred.detach().max().item()),
            "value_target_mean": float(returns.detach().mean().item()),
            "actor_grad_norm": actor_grad_norm,
            "value_grad_norm": value_grad_norm,
            "model_sample_fraction": float(
                sum(source == "model" for source in sources) / len(sources)
            ),
            "human_sample_fraction": float(
                sum(source == "human" for source in sources) / len(sources)
            ),
        }
        for key, value in batch_metrics.items():
            sums[key] = sums.get(key, 0.0) + value

    result = _mean_metrics(sums, actor_updates)
    result.update(
        {
            "step": float(trainer.update_step),
            "actor_updates": float(actor_updates),
            "additional_value_updates": float(additional_value_updates),
            "additional_value_loss": (
                additional_value_loss / float(additional_value_updates)
                if additional_value_updates > 0
                else 0.0
            ),
            "additional_value_grad_norm": (
                additional_value_grad_norm / float(additional_value_updates)
                if additional_value_updates > 0
                else 0.0
            ),
            "success_replay_size": float(len(trainer.replay_buffer.success_buffer)),
            "failure_replay_size": float(len(trainer.replay_buffer.failure_buffer)),
            "replay_size": float(trainer.replay_buffer.size),
        }
    )
    return result


def _load_replay_snapshot(trainer: AWRTrainer, checkpoint_path: Path) -> int:
    payload = load_checkpoint_state(checkpoint_path)
    if payload.get("algorithm") != "awr" or "replay_buffer" not in payload:
        raise ValueError(f"Checkpoint has no AWR replay state: {checkpoint_path}")
    checkpoint_step = int(payload["update_step"])
    trainer.replay_buffer.load_state_dict(payload["replay_buffer"])
    del payload
    gc.collect()
    return checkpoint_step


def _collect_replay_rows(
    trainer: AWRTrainer,
    *,
    failure_tail_fraction: float,
) -> list[tuple[str, bool, Any]]:
    rows: list[tuple[str, bool, Any]] = []
    for outcome, buffer in (
        ("success", trainer.replay_buffer.success_buffer),
        ("failure", trainer.replay_buffer.failure_buffer),
    ):
        for episode in buffer.episodes:
            tail_count = (
                max(1, int(math.ceil(len(episode) * failure_tail_fraction)))
                if outcome == "failure"
                else 0
            )
            tail_start = len(episode) - tail_count
            rows.extend(
                (outcome, outcome == "failure" and index >= tail_start, transition)
                for index, transition in enumerate(episode)
            )
    return rows


def _summary(values: Sequence[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "std": float(array.std()),
        "p10": float(np.quantile(array, 0.1)),
        "p50": float(np.quantile(array, 0.5)),
        "p90": float(np.quantile(array, 0.9)),
    }


def _evaluate_replay(
    trainer: AWRTrainer,
    *,
    filter_mode: str,
    reference_actor: torch.nn.Module,
    failure_tail_fraction: float,
    failure_adv_weight_min: float,
    failure_adv_weight_max: float,
    batch_size: int,
) -> dict[str, Any]:
    rows = _collect_replay_rows(
        trainer,
        failure_tail_fraction=failure_tail_fraction,
    )
    evaluated: list[dict[str, Any]] = []
    trainer.actor.eval()
    trainer.value_net.eval()

    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        observations = {
            "pixels": np.stack(
                [transition.observation["pixels"] for _, _, transition in batch], axis=0
            ),
            "state": np.stack(
                [transition.observation["state"] for _, _, transition in batch], axis=0
            ),
        }
        observations_t = batch_dsrl_observations_to_torch(observations, trainer.device)
        actions = torch.as_tensor(
            np.stack([transition.noise_action for _, _, transition in batch]),
            device=trainer.device,
            dtype=torch.float32,
        )
        returns = torch.as_tensor(
            [transition.returns for _, _, transition in batch],
            device=trainer.device,
            dtype=torch.float32,
        )
        with torch.no_grad():
            mean, log_std = trainer.actor(observations_t)
            logprob, entropy = trainer.actor.evaluate_actions(
                observations_t, actions, average_entropy=True
            )
            reference_logprob, _ = reference_actor.evaluate_actions(
                observations_t, actions, average_entropy=True
            )
            value_logits = trainer.value_net(observations_t["state"])
            value = trainer.value_net.predict_from_logits(value_logits)
            advantage = returns - value
            weights = compute_awr_weights(
                advantage,
                beta=trainer.cfg.beta,
                weight_clip_min=trainer.cfg.weight_clip_min,
                weight_clip_max=trainer.cfg.weight_clip_max,
                max_weight=trainer.cfg.max_weight,
            )
            success_mask = torch.as_tensor(
                [outcome == "success" for outcome, _, _ in batch],
                device=trainer.device,
                dtype=torch.bool,
            )
            weights = _filter_actor_weights(
                weights,
                raw_advantage=advantage,
                success_mask=success_mask,
                filter_mode=filter_mode,
            )

        tensors = {
            "return": returns,
            "value": value,
            "advantage": advantage,
            "actor_weight": weights,
            "logprob": logprob,
            "reference_logprob": reference_logprob,
            "logprob_delta": logprob - reference_logprob,
            "entropy": entropy,
            "actor_std": log_std.exp().mean(dim=-1),
            "actor_mean_abs": mean.abs().mean(dim=-1),
            "replay_noise_abs": actions.abs().mean(dim=-1),
            "mean_noise_mse": ((mean - actions) ** 2).mean(dim=-1),
        }
        arrays = {
            key: tensor.detach().cpu().numpy() for key, tensor in tensors.items()
        }
        for offset, (outcome, failure_tail, transition) in enumerate(batch):
            item = {
                "outcome": outcome,
                "source": transition.source,
                "failure_tail": failure_tail,
            }
            item.update({key: float(value[offset]) for key, value in arrays.items()})
            evaluated.append(item)

    groups: dict[str, Any] = {}
    for name, outcome, source, failure_tail in (
        ("success_all", "success", None, None),
        ("success_model", "success", "model", None),
        ("success_human", "success", "human", None),
        ("failure_all", "failure", None, None),
        ("failure_model", "failure", "model", None),
        ("failure_tail", "failure", None, True),
        ("failure_non_tail", "failure", None, False),
    ):
        selected = [
            item
            for item in evaluated
            if item["outcome"] == outcome
            and (source is None or item["source"] == source)
            and (failure_tail is None or item["failure_tail"] == failure_tail)
        ]
        if not selected:
            continue
        groups[name] = {
            "count": len(selected),
            **{
                key: _summary([item[key] for item in selected])
                for key in (
                    "return",
                    "value",
                    "advantage",
                    "actor_weight",
                    "logprob",
                    "reference_logprob",
                    "logprob_delta",
                    "entropy",
                    "actor_std",
                    "actor_mean_abs",
                    "replay_noise_abs",
                    "mean_noise_mse",
                )
            },
        }

    success_values = np.asarray(
        [item["value"] for item in evaluated if item["outcome"] == "success"]
    )
    failure_values = np.asarray(
        [item["value"] for item in evaluated if item["outcome"] == "failure"]
    )
    value_auc = float(
        (success_values[:, None] > failure_values[None, :]).mean()
        + 0.5 * (success_values[:, None] == failure_values[None, :]).mean()
    )
    failure_tail_items = [
        item
        for item in evaluated
        if item["outcome"] == "failure" and item["failure_tail"]
    ]
    tail_severity = np.asarray(
        [max(-item["advantage"], 0.0) for item in failure_tail_items],
        dtype=np.float64,
    )
    if float(tail_severity.mean()) <= 0.0:
        raise RuntimeError("Failure-tail advantage weighting requires positive -A")
    tail_adv_weight = np.clip(
        tail_severity / tail_severity.mean(),
        failure_adv_weight_min,
        failure_adv_weight_max,
    )
    tail_adv_weight = tail_adv_weight / tail_adv_weight.mean()
    return {
        "num_transitions": len(evaluated),
        "value_auc": value_auc,
        "failure_tail_adv_weight": _summary(tail_adv_weight),
        "groups": groups,
    }


def _train_branch(
    *,
    name: str,
    cfg: Any,
    actor_init: Path,
    stage_checkpoints: Sequence[Path],
    output_dir: Path,
    seed: int,
    filter_mode: str,
    actor_grad_clip_norm: float,
    failure_tail_fraction: float,
    failure_repulsion_weight: float,
    failure_logprob_margin: float,
    failure_adv_weight_min: float,
    failure_adv_weight_max: float,
    eval_batch_size: int,
) -> dict[str, Any]:
    _set_seed(seed)
    trainer = AWRTrainer(cfg, actor_checkpoint_path=actor_init, seed=seed)
    reference_actor = copy.deepcopy(trainer.actor).eval()
    reference_actor.requires_grad_(False)
    previous_replay_size = 0
    previous_checkpoint_step = 0
    stage_results = []
    branch_started = time.time()

    for checkpoint_path in stage_checkpoints:
        checkpoint_step = _load_replay_snapshot(trainer, checkpoint_path)
        num_new_transitions = trainer.replay_buffer.size - previous_replay_size
        actor_updates = checkpoint_step - previous_checkpoint_step
        expected_actor_updates, additional_value_updates = trainer.update_counts(
            num_new_transitions
        )
        if actor_updates != expected_actor_updates:
            raise AssertionError(
                f"Stage update mismatch for {checkpoint_path}: checkpoint delta={actor_updates} "
                f"configured={expected_actor_updates}"
            )

        started = time.time()
        metrics = _run_updates(
            trainer,
            actor_updates=actor_updates,
            additional_value_updates=additional_value_updates,
            filter_mode=filter_mode,
            actor_grad_clip_norm=actor_grad_clip_norm,
            reference_actor=reference_actor,
            failure_tail_fraction=failure_tail_fraction,
            failure_repulsion_weight=failure_repulsion_weight,
            failure_logprob_margin=failure_logprob_margin,
            failure_adv_weight_min=failure_adv_weight_min,
            failure_adv_weight_max=failure_adv_weight_max,
        )
        metrics["wall_elapsed_sec"] = time.time() - started
        stage_results.append(
            {
                "checkpoint": str(checkpoint_path),
                "num_new_transitions": num_new_transitions,
                "metrics": metrics,
            }
        )
        logger.info(
            f"[{name}] stage={checkpoint_path.stem} replay={trainer.replay_buffer.size} "
            f"actor_updates={actor_updates} actor_loss={metrics['actor_loss']:.6f} "
            f"active_fraction={metrics['actor_active_fraction']:.6f}"
        )
        previous_replay_size = trainer.replay_buffer.size
        previous_checkpoint_step = checkpoint_step

    actor_path = output_dir / f"{name}_actor_step{trainer.update_step}.pt"
    trainer.save_actor_checkpoint(actor_path)
    evaluation = _evaluate_replay(
        trainer,
        filter_mode=filter_mode,
        reference_actor=reference_actor,
        failure_tail_fraction=failure_tail_fraction,
        failure_adv_weight_min=failure_adv_weight_min,
        failure_adv_weight_max=failure_adv_weight_max,
        batch_size=eval_batch_size,
    )
    result = {
        "name": name,
        "actor_filter_mode": filter_mode,
        "actor_grad_clip_norm": actor_grad_clip_norm,
        "failure_tail_fraction": failure_tail_fraction,
        "failure_repulsion_weight": failure_repulsion_weight,
        "failure_logprob_margin": failure_logprob_margin,
        "failure_adv_weight_min": failure_adv_weight_min,
        "failure_adv_weight_max": failure_adv_weight_max,
        "actor_checkpoint": str(actor_path),
        "update_step": trainer.update_step,
        "wall_elapsed_sec": time.time() - branch_started,
        "stages": stage_results,
        "evaluation": evaluation,
    }
    del trainer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def main() -> None:
    args = _parse_args()
    if args.failure_repulsion_weight < 0.0:
        raise ValueError("failure_repulsion_weight must be non-negative")
    if not 0.0 < args.failure_adv_weight_min <= args.failure_adv_weight_max:
        raise ValueError(
            "failure advantage weight bounds must satisfy 0 < min <= max"
        )
    actor_init = Path(args.actor_init).expanduser().resolve()
    stage_checkpoints = [
        Path(path).expanduser().resolve() for path in args.stage_checkpoint
    ]
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    for path in [actor_init, *stage_checkpoints]:
        if not path.is_file():
            raise FileNotFoundError(path)

    cfg = OmegaConf.load(Path(args.config).expanduser().resolve())
    with open_dict(cfg):
        cfg.device = args.device
        cfg.awr.device = args.device

    results = {
        "config": str(Path(args.config).expanduser().resolve()),
        "actor_init": str(actor_init),
        "stage_checkpoints": [str(path) for path in stage_checkpoints],
        "seed": int(args.seed),
        "actor_grad_clip_norm": float(
            args.actor_grad_clip_norm
            if args.actor_grad_clip_norm is not None
            else cfg.awr.grad_clip_norm
        ),
        "failure_tail_fraction": float(args.failure_tail_fraction),
        "failure_repulsion_weight": float(args.failure_repulsion_weight),
        "failure_logprob_margin": float(args.failure_logprob_margin),
        "failure_adv_weight_min": float(args.failure_adv_weight_min),
        "failure_adv_weight_max": float(args.failure_adv_weight_max),
        "branches": [],
    }
    branches = (
        ("baseline_awr", "none"),
        ("positive_advantage_only", "positive_advantage"),
        ("success_label_only", "success_label"),
        ("success_label_active_mean", "success_label_active_mean"),
        ("success_label_tail_repulsion", "success_label_tail_repulsion"),
        (
            "success_label_tail_adv_repulsion",
            "success_label_tail_adv_repulsion",
        ),
    )
    selected_branches = set(args.branch or [name for name, _ in branches])
    for name, filter_mode in branches:
        if name not in selected_branches:
            continue
        results["branches"].append(
            _train_branch(
                name=name,
                cfg=cfg,
                actor_init=actor_init,
                stage_checkpoints=stage_checkpoints,
                output_dir=output_dir,
                seed=int(args.seed),
                filter_mode=filter_mode,
                actor_grad_clip_norm=results["actor_grad_clip_norm"],
                failure_tail_fraction=results["failure_tail_fraction"],
                failure_repulsion_weight=results["failure_repulsion_weight"],
                failure_logprob_margin=results["failure_logprob_margin"],
                failure_adv_weight_min=results["failure_adv_weight_min"],
                failure_adv_weight_max=results["failure_adv_weight_max"],
                eval_batch_size=int(args.eval_batch_size),
            )
        )

    output_path = output_dir / "results.json"
    output_path.write_text(
        json.dumps(results, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    print(json.dumps(results, indent=2, sort_keys=True, allow_nan=False))
    print(f"RESULT_JSON:{output_path}")


if __name__ == "__main__":
    main()
