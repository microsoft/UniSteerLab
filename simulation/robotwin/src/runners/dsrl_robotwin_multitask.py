from __future__ import annotations

import math
import time
from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import DictConfig, OmegaConf, open_dict

from src.envs.dsrl_env_wrapper import wrap_dsrl_env
from src.envs.robotwin.eval_schedule import (
    RobotwinTaskBlock,
    build_robotwin_eval_plan,
)
from src.envs.robotwin.manifest import (
    RobotwinEpisodeSpec,
    RobotwinManifest,
    validate_manifest_pair,
)
from src.envs.robotwin.robotwin_env_ray import RobotwinResetSeedExhaustedError
from src.runners.dsrl_awr import DSRLAWRTrainer
from src.runners.dsrl_awr_loss import (
    compute_awr_active_mask,
)
from src.runners.dsrl_base import _round_nonnegative_count
from src.runners.dsrl_ppo import DSRLPPOTrainer
from src.runners.dsrl_replay import (
    GLOBAL_ADVANTAGE_NORMALIZATION,
    RAW_ADVANTAGE_NORMALIZATION,
    SuccessFailureReplayBuffer,
    SuccessFailureSACReplayBuffer,
    TaskAwareSuccessFailureReplayBuffer,
    TaskAwareSuccessFailureSACReplayBuffer,
    Transition,
    resolve_advantage_normalization_mode,
    resolve_replay_capacity,
    transition_sequence_from_state,
    transition_sequence_to_state,
)
from src.runners.dsrl_sac import DSRLSACTrainer
from src.runners.dsrl_value import predict_values
from src.utils.noise_distribution_logging import NoiseDistributionArtifactWriter

TASK_BLOCKED_SCHEDULE = "task_blocked"
MIXED_TASK_SCHEDULE = "mixed_task"
HORIZON_BALANCED_SCHEDULE = "horizon_balanced"
ROBOTWIN_MULTITASK_SCHEDULES = {
    TASK_BLOCKED_SCHEDULE,
    MIXED_TASK_SCHEDULE,
    HORIZON_BALANCED_SCHEDULE,
}

GLOBAL_REPLAY_MODE = "global"
TASK_AWARE_REPLAY_MODE = "task_aware"
ROBOTWIN_MULTITASK_REPLAY_MODES = {
    GLOBAL_REPLAY_MODE,
    TASK_AWARE_REPLAY_MODE,
}

_ROLLOUT_METRIC_STATE_KEYS = (
    "return_sum",
    "env_step_count",
    "completed_length_sum",
    "total_trajectories",
    "success_trajectories",
    "noise_sum",
    "noise_square_sum",
    "noise_count",
    "actor_mean_sum",
    "actor_mean_square_sum",
    "actor_logstd_sum",
    "actor_logstd_square_sum",
    "actor_stat_count",
)


def _empty_rollout_metric_state() -> dict[str, float]:
    return dict.fromkeys(_ROLLOUT_METRIC_STATE_KEYS, 0.0)


def _merge_rollout_metric_state(
    target: dict[str, float],
    source: dict[str, float],
) -> None:
    for key in _ROLLOUT_METRIC_STATE_KEYS:
        target[key] = float(target.get(key, 0.0)) + float(source.get(key, 0.0))


def _accumulate_rollout_metric_state(
    state: dict[str, float],
    *,
    transitions: list[Transition],
    rollout_metrics: dict[str, float],
) -> None:
    trajectory_count = float(rollout_metrics.get("total_trajectories", 0.0))
    if trajectory_count <= 0.0:
        return

    noise_count = float(sum(int(transition.action.numel()) for transition in transitions))
    actor_stat_count = noise_count
    noise_mean = float(rollout_metrics.get("noise_latent_mean", 0.0))
    noise_std = float(rollout_metrics.get("noise_latent_std", 0.0))
    actor_mean_mean = float(rollout_metrics.get("actor_mean_mean", 0.0))
    actor_mean_std = float(rollout_metrics.get("actor_mean_std", 0.0))
    actor_logstd_mean = float(rollout_metrics.get("actor_logstd_mean", 0.0))
    actor_logstd_std = float(rollout_metrics.get("actor_logstd_std", 0.0))

    state["return_sum"] += float(
        rollout_metrics.get("return_per_traj_running", 0.0)
    ) * trajectory_count
    state["env_step_count"] += float(
        rollout_metrics.get("average_length_running", 0.0)
    ) * trajectory_count
    state["completed_length_sum"] += float(
        rollout_metrics.get("average_length", 0.0)
    ) * trajectory_count
    state["total_trajectories"] += trajectory_count
    state["success_trajectories"] += float(
        rollout_metrics.get("success_trajectories", 0.0)
    )
    state["noise_sum"] += noise_mean * noise_count
    state["noise_square_sum"] += (
        noise_std * noise_std + noise_mean * noise_mean
    ) * noise_count
    state["noise_count"] += noise_count
    state["actor_mean_sum"] += actor_mean_mean * actor_stat_count
    state["actor_mean_square_sum"] += (
        actor_mean_std * actor_mean_std + actor_mean_mean * actor_mean_mean
    ) * actor_stat_count
    state["actor_logstd_sum"] += actor_logstd_mean * actor_stat_count
    state["actor_logstd_square_sum"] += (
        actor_logstd_std * actor_logstd_std
        + actor_logstd_mean * actor_logstd_mean
    ) * actor_stat_count
    state["actor_stat_count"] += actor_stat_count


def _rollout_metrics_from_state(
    state: dict[str, float],
    *,
    total_trajectories: float | None = None,
    success_trajectories: float | None = None,
) -> dict[str, float]:
    observed_trajectories = float(state.get("total_trajectories", 0.0))
    trajectory_count = (
        observed_trajectories
        if total_trajectories is None
        else float(total_trajectories)
    )
    success_count = (
        float(state.get("success_trajectories", 0.0))
        if success_trajectories is None
        else float(success_trajectories)
    )
    trajectory_denom = max(trajectory_count, 1.0)
    step_count = float(state.get("env_step_count", 0.0))
    step_denom = max(step_count, 1.0)
    noise_count = float(state.get("noise_count", 0.0))
    actor_stat_count = float(state.get("actor_stat_count", 0.0))
    noise_denom = max(noise_count, 1.0)
    actor_stat_denom = max(actor_stat_count, 1.0)

    noise_mean = float(state.get("noise_sum", 0.0)) / noise_denom
    noise_variance = max(
        float(state.get("noise_square_sum", 0.0)) / noise_denom
        - noise_mean * noise_mean,
        0.0,
    )
    actor_mean_mean = float(state.get("actor_mean_sum", 0.0)) / actor_stat_denom
    actor_mean_variance = max(
        float(state.get("actor_mean_square_sum", 0.0)) / actor_stat_denom
        - actor_mean_mean * actor_mean_mean,
        0.0,
    )
    actor_logstd_mean = (
        float(state.get("actor_logstd_sum", 0.0)) / actor_stat_denom
    )
    actor_logstd_variance = max(
        float(state.get("actor_logstd_square_sum", 0.0)) / actor_stat_denom
        - actor_logstd_mean * actor_logstd_mean,
        0.0,
    )

    return {
        "return_per_step": float(state.get("return_sum", 0.0)) / step_denom,
        "return_per_traj_running": float(state.get("return_sum", 0.0))
        / trajectory_denom,
        "average_length_running": step_count / trajectory_denom,
        "average_length": float(state.get("completed_length_sum", 0.0))
        / trajectory_denom,
        "success_rate": success_count / trajectory_denom,
        "total_trajectories": trajectory_count,
        "success_trajectories": success_count,
        "noise_latent_mean": noise_mean,
        "noise_latent_std": float(math.sqrt(noise_variance)),
        "actor_mean_mean": actor_mean_mean,
        "actor_mean_std": float(math.sqrt(actor_mean_variance)),
        "actor_logstd_mean": actor_logstd_mean,
        "actor_logstd_std": float(math.sqrt(actor_logstd_variance)),
    }


def _default_advantage_normalization_mode(algorithm: str) -> str:
    resolved_algorithm = str(algorithm).lower()
    if resolved_algorithm in {"awr"}:
        return RAW_ADVANTAGE_NORMALIZATION
    if resolved_algorithm == "ppo":
        return GLOBAL_ADVANTAGE_NORMALIZATION
    if resolved_algorithm == "sac":
        return RAW_ADVANTAGE_NORMALIZATION
    raise ValueError(f"Unsupported multitask algorithm: {algorithm!r}")

_ROBOTWIN_V2_CHECKPOINT_CONTRACTS = {
    "task_blocked_global_split": (TASK_BLOCKED_SCHEDULE, GLOBAL_REPLAY_MODE),
    "mixed_task_task_aware_split": (MIXED_TASK_SCHEDULE, TASK_AWARE_REPLAY_MODE),
    "horizon_balanced_task_aware_split": (
        HORIZON_BALANCED_SCHEDULE,
        TASK_AWARE_REPLAY_MODE,
    ),
}


def _resolve_multitask_schedule_and_replay(
    multitask_cfg: Any,
) -> tuple[str, str]:
    schedule_raw = multitask_cfg.get("schedule", None)
    replay_mode_raw = multitask_cfg.get("replay_mode", None)
    schedule = (
        HORIZON_BALANCED_SCHEDULE
        if schedule_raw is None
        else str(schedule_raw)
    )
    replay_mode = (
        GLOBAL_REPLAY_MODE
        if replay_mode_raw is None
        else str(replay_mode_raw)
    )
    if schedule not in ROBOTWIN_MULTITASK_SCHEDULES:
        raise ValueError(
            "runner.robotwin_multitask.schedule must be one of "
            f"{sorted(ROBOTWIN_MULTITASK_SCHEDULES)}"
        )
    if replay_mode not in ROBOTWIN_MULTITASK_REPLAY_MODES:
        raise ValueError(
            "runner.robotwin_multitask.replay_mode must be one of "
            f"{sorted(ROBOTWIN_MULTITASK_REPLAY_MODES)}"
        )
    return schedule, replay_mode


def _balanced_partition(total: int, parts: int) -> tuple[int, ...]:
    if total <= 0 or parts <= 0 or parts > total:
        raise ValueError("Balanced partition requires 0 < parts <= total")
    base_size, larger_part_count = divmod(int(total), int(parts))
    return (base_size + 1,) * larger_part_count + (base_size,) * (
        parts - larger_part_count
    )


def _rollout_wave_count(
    scenario_count: int,
    *,
    rollouts_per_scenario: int,
    max_concurrent_scenarios: int,
    max_concurrent_rollouts_per_scenario: int,
) -> int:
    if scenario_count <= 0:
        return 0
    minimum_chunks_per_scenario = math.ceil(
        rollouts_per_scenario / max_concurrent_rollouts_per_scenario
    )
    concurrent_scenario_limit = min(max_concurrent_scenarios, scenario_count)
    return max(
        minimum_chunks_per_scenario,
        math.ceil(
            scenario_count
            * minimum_chunks_per_scenario
            / concurrent_scenario_limit
        ),
    )


def _build_balanced_rollout_waves(
    episodes: tuple[RobotwinEpisodeSpec, ...],
    *,
    rollouts_per_scenario: int,
    max_concurrent_scenarios: int,
    max_concurrent_rollouts_per_scenario: int,
) -> tuple[tuple[tuple[RobotwinEpisodeSpec, int], ...], ...]:
    if not episodes:
        return ()
    if rollouts_per_scenario <= 0:
        raise ValueError("rollouts_per_scenario must be positive")
    if max_concurrent_scenarios <= 0:
        raise ValueError("max_concurrent_scenarios must be positive")
    if max_concurrent_rollouts_per_scenario <= 0:
        raise ValueError("max_concurrent_rollouts_per_scenario must be positive")

    scenario_count = len(episodes)
    minimum_chunks_per_scenario = math.ceil(
        rollouts_per_scenario / max_concurrent_rollouts_per_scenario
    )
    concurrent_scenario_limit = min(max_concurrent_scenarios, scenario_count)
    wave_count = _rollout_wave_count(
        scenario_count,
        rollouts_per_scenario=rollouts_per_scenario,
        max_concurrent_scenarios=max_concurrent_scenarios,
        max_concurrent_rollouts_per_scenario=(
            max_concurrent_rollouts_per_scenario
        ),
    )
    chunk_slot_count = min(
        wave_count * concurrent_scenario_limit,
        scenario_count * min(rollouts_per_scenario, wave_count),
    )
    chunk_counts = _balanced_partition(chunk_slot_count, scenario_count)

    waves: list[list[tuple[int, RobotwinEpisodeSpec, int]]] = [
        [] for _ in range(wave_count)
    ]
    wave_loads = [0] * wave_count
    wave_scenario_counts = [0] * wave_count
    slot_offset = 0
    for scenario_index, (episode, chunk_count) in enumerate(
        zip(episodes, chunk_counts, strict=True)
    ):
        if chunk_count < minimum_chunks_per_scenario or chunk_count > wave_count:
            raise RuntimeError("Invalid balanced RoboTwin rollout chunk count")
        selected_waves = [
            (slot_offset + chunk_index) % wave_count
            for chunk_index in range(chunk_count)
        ]
        slot_offset += chunk_count
        selected_waves.sort(
            key=lambda wave_index: (
                wave_loads[wave_index],
                wave_scenario_counts[wave_index],
                wave_index,
            )
        )
        chunk_sizes = _balanced_partition(rollouts_per_scenario, chunk_count)
        rollout_begin = 0
        for wave_index, chunk_size in zip(
            selected_waves,
            chunk_sizes,
            strict=True,
        ):
            rollout_end = rollout_begin + chunk_size
            waves[wave_index].extend(
                (scenario_index, episode, rollout_index)
                for rollout_index in range(rollout_begin, rollout_end)
            )
            wave_loads[wave_index] += chunk_size
            wave_scenario_counts[wave_index] += 1
            rollout_begin = rollout_end

    expected_pairs = {
        (scenario_index, rollout_index)
        for scenario_index in range(scenario_count)
        for rollout_index in range(rollouts_per_scenario)
    }
    actual_pairs = {
        (scenario_index, rollout_index)
        for wave in waves
        for scenario_index, _, rollout_index in wave
    }
    if actual_pairs != expected_pairs or sum(map(len, waves)) != len(expected_pairs):
        raise RuntimeError("Balanced RoboTwin rollout waves lost or duplicated work")
    for wave in waves:
        scenario_rollout_counts: dict[int, int] = {}
        for scenario_index, _, _ in wave:
            scenario_rollout_counts[scenario_index] = (
                scenario_rollout_counts.get(scenario_index, 0) + 1
            )
        if len(scenario_rollout_counts) > concurrent_scenario_limit or max(
            scenario_rollout_counts.values(), default=0
        ) > max_concurrent_rollouts_per_scenario:
            raise RuntimeError("Balanced RoboTwin rollout wave exceeds concurrency limits")

    ordered_wave_indices = sorted(
        range(wave_count),
        key=lambda wave_index: (-len(waves[wave_index]), wave_index),
    )
    return tuple(
        tuple(
            (episode, rollout_index)
            for _, episode, rollout_index in sorted(
                waves[wave_index],
                key=lambda item: (item[0], item[2]),
            )
        )
        for wave_index in ordered_wave_indices
    )


@dataclass(frozen=True)
class RobotwinScenarioAssignment:
    epoch: int
    rollout_batch_in_epoch: int
    blocks: tuple[RobotwinTaskBlock, ...]

    @property
    def num_scenarios(self) -> int:
        return sum(len(block.episodes) for block in self.blocks)


class RobotwinManifestScheduler:
    def __init__(
        self,
        manifest: RobotwinManifest,
        *,
        scenarios_per_rank: int,
        world_size: int,
        epochs: int,
        seed: int,
        shuffle: bool,
        schedule: str = TASK_BLOCKED_SCHEDULE,
        rollouts_per_scenario: int = 1,
        concurrent_scenarios_per_rank: int = 1,
        concurrent_rollouts_per_scenario: int = 1,
        num_execute_steps: int = 1,
    ) -> None:
        if (
            scenarios_per_rank <= 0
            or world_size <= 0
            or epochs <= 0
            or rollouts_per_scenario <= 0
            or concurrent_scenarios_per_rank <= 0
            or concurrent_rollouts_per_scenario <= 0
            or num_execute_steps <= 0
        ):
            raise ValueError("Scheduler topology and epoch count must be positive")
        if concurrent_scenarios_per_rank > scenarios_per_rank:
            raise ValueError(
                "concurrent_scenarios_per_rank must not exceed scenarios_per_rank"
            )
        if concurrent_rollouts_per_scenario > rollouts_per_scenario:
            raise ValueError(
                "concurrent_rollouts_per_scenario must not exceed "
                "rollouts_per_scenario"
            )
        schedule = str(schedule)
        if schedule not in ROBOTWIN_MULTITASK_SCHEDULES:
            raise ValueError(
                "Unsupported RoboTwin multitask schedule: " f"{schedule!r}"
            )
        self.manifest = manifest
        self.scenarios_per_rank = int(scenarios_per_rank)
        self.world_size = int(world_size)
        self.epochs = int(epochs)
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.schedule = schedule
        self.rollouts_per_scenario = int(rollouts_per_scenario)
        self.concurrent_scenarios_per_rank = int(concurrent_scenarios_per_rank)
        self.concurrent_rollouts_per_scenario = int(
            concurrent_rollouts_per_scenario
        )
        self.num_execute_steps = int(num_execute_steps)
        self.total_scenarios = len(manifest.episodes)
        self.max_scenarios_per_rollout_batch = (
            self.world_size * self.scenarios_per_rank
        )
        self.rollout_batches_per_epoch = math.ceil(
            self.total_scenarios / self.max_scenarios_per_rollout_batch
        )
        self.scenarios_per_rollout_batch = _balanced_partition(
            self.total_scenarios,
            self.rollout_batches_per_epoch,
        )
        self.batches_per_epoch = self.rollout_batches_per_epoch
        self.max_iters = self.epochs * self.rollout_batches_per_epoch
        self._assignment_cache: dict[
            int, tuple[tuple[RobotwinScenarioAssignment, ...], ...]
        ] = {}
        self._task_block_chunk_round_cache: dict[
            tuple[int, tuple[int, ...]], int
        ] = {}

    @staticmethod
    def _group_task_blocks(
        episodes: list[RobotwinEpisodeSpec],
    ) -> tuple[RobotwinTaskBlock, ...]:
        blocks: list[RobotwinTaskBlock] = []
        for episode in episodes:
            if blocks and blocks[-1].task_id == episode.task_id:
                previous = blocks[-1]
                blocks[-1] = RobotwinTaskBlock(
                    task_id=previous.task_id,
                    task_name=previous.task_name,
                    episodes=previous.episodes + (episode,),
                )
            else:
                blocks.append(
                    RobotwinTaskBlock(
                        task_id=episode.task_id,
                        task_name=episode.task_name,
                        episodes=(episode,),
                    )
                )
        return tuple(blocks)

    def _estimated_task_block_chunk_rounds(
        self,
        episodes: tuple[RobotwinEpisodeSpec, ...] | list[RobotwinEpisodeSpec],
    ) -> int:
        if not episodes:
            return 0
        episode_tuple = tuple(episodes)
        task_ids = {episode.task_id for episode in episode_tuple}
        if len(task_ids) != 1:
            raise ValueError("RoboTwin task-block cost requires one task")
        cache_key = (
            int(episode_tuple[0].task_id),
            tuple(int(episode.horizon) for episode in episode_tuple),
        )
        cached = self._task_block_chunk_round_cache.get(cache_key)
        if cached is not None:
            return cached
        rollout_waves = _build_balanced_rollout_waves(
            episode_tuple,
            rollouts_per_scenario=self.rollouts_per_scenario,
            max_concurrent_scenarios=self.concurrent_scenarios_per_rank,
            max_concurrent_rollouts_per_scenario=(
                self.concurrent_rollouts_per_scenario
            ),
        )
        estimated_chunk_rounds = sum(
            max(
                math.ceil(episode.horizon / self.num_execute_steps)
                for episode, _ in wave
            )
            for wave in rollout_waves
        )
        self._task_block_chunk_round_cache[cache_key] = estimated_chunk_rounds
        return estimated_chunk_rounds

    def estimated_assignment_chunk_rounds(
        self,
        assignment: RobotwinScenarioAssignment,
    ) -> int:
        return sum(
            self._estimated_task_block_chunk_rounds(block.episodes)
            for block in assignment.blocks
        )

    def estimated_batch_chunk_rounds(self, iter_idx: int) -> tuple[int, ...]:
        if not 0 <= iter_idx < self.max_iters:
            raise IndexError(f"iter_idx is outside scheduler: {iter_idx}")
        return tuple(
            self.estimated_assignment_chunk_rounds(self.assignment(iter_idx, rank))
            for rank in range(self.world_size)
        )

    def _ordered_epoch_scenarios(
        self,
        epoch: int,
    ) -> tuple[list[RobotwinEpisodeSpec], tuple[int, ...], np.random.Generator | None]:
        if not 0 <= epoch < self.epochs:
            raise IndexError(f"epoch is outside scheduler: {epoch}")
        epoch_rng = (
            np.random.default_rng(self.seed + epoch * 1_000_003 + 17)
            if self.shuffle
            else None
        )
        task_ids = tuple(int(task_id) for task_id in self.manifest.task_ids)
        task_order = (
            tuple(int(task_id) for task_id in epoch_rng.permutation(task_ids))
            if epoch_rng is not None
            else task_ids
        )
        episodes_by_task: dict[int, list[RobotwinEpisodeSpec]] = {}
        for task_id in task_order:
            episodes = list(self.manifest.episodes_for_task(task_id))
            if self.shuffle:
                task_rng = np.random.default_rng(
                    self.seed + epoch * 1009 + task_id * 100_003
                )
                indices = task_rng.permutation(len(episodes))
                episodes = [episodes[int(index)] for index in indices]
            episodes_by_task[task_id] = episodes

        if self.schedule == TASK_BLOCKED_SCHEDULE:
            ordered = [
                episode
                for task_id in task_order
                for episode in episodes_by_task[task_id]
            ]
            return ordered, task_order, epoch_rng

        ordered = []
        max_task_scenarios = max(len(items) for items in episodes_by_task.values())
        for scenario_index in range(max_task_scenarios):
            for task_id in task_order:
                task_episodes = episodes_by_task[task_id]
                if scenario_index < len(task_episodes):
                    ordered.append(task_episodes[scenario_index])
        return ordered, task_order, epoch_rng

    def _epoch_assignments(
        self,
        epoch: int,
    ) -> tuple[tuple[RobotwinScenarioAssignment, ...], ...]:
        cached = self._assignment_cache.get(epoch)
        if cached is not None:
            return cached
        epoch_scenarios, task_order, epoch_rng = self._ordered_epoch_scenarios(epoch)
        batches: list[tuple[RobotwinScenarioAssignment, ...]] = []
        scenario_cursor = 0
        for rollout_batch, batch_size in enumerate(self.scenarios_per_rollout_batch):
            begin = scenario_cursor
            end = begin + batch_size
            scenario_cursor = end
            batch_scenarios = epoch_scenarios[begin:end]
            base_count, extra_count = divmod(len(batch_scenarios), self.world_size)
            rank_order = (
                tuple(int(rank) for rank in epoch_rng.permutation(self.world_size))
                if epoch_rng is not None
                else tuple(range(self.world_size))
            )
            scenario_counts = [
                base_count + int(logical_rank < extra_count)
                for logical_rank in range(self.world_size)
            ]
            if self.schedule == MIXED_TASK_SCHEDULE:
                logical_rank_scenarios = self._best_mixed_rank_pack(
                    batch_scenarios,
                    task_order=task_order,
                    base_count=base_count,
                    extra_count=extra_count,
                    world_size=self.world_size,
                )
            elif self.schedule == HORIZON_BALANCED_SCHEDULE:
                logical_rank_scenarios = self._best_horizon_balanced_rank_pack(
                    batch_scenarios,
                    task_order=task_order,
                    base_count=base_count,
                    extra_count=extra_count,
                    world_size=self.world_size,
                )
            else:
                logical_rank_scenarios = []
                cursor = 0
                for scenario_count in scenario_counts:
                    logical_rank_scenarios.append(
                        batch_scenarios[cursor : cursor + scenario_count]
                    )
                    cursor += scenario_count
                if cursor != len(batch_scenarios):
                    raise RuntimeError(
                        "RoboTwin task-blocked scheduler lost scenarios"
                    )
            assignments: list[RobotwinScenarioAssignment | None] = [
                None
            ] * self.world_size
            for logical_rank, rank in enumerate(rank_order):
                rank_scenarios = logical_rank_scenarios[logical_rank]
                assignments[rank] = RobotwinScenarioAssignment(
                    epoch=epoch,
                    rollout_batch_in_epoch=rollout_batch,
                    blocks=self._group_task_blocks(rank_scenarios),
                )
            if any(assignment is None for assignment in assignments):
                raise RuntimeError("RoboTwin scheduler failed to assign a rollout batch")
            batches.append(tuple(assignment for assignment in assignments if assignment))
        if scenario_cursor != self.total_scenarios:
            raise RuntimeError("RoboTwin scheduler did not consume the full epoch")
        result = tuple(batches)
        self._assignment_cache[epoch] = result
        return result

    @staticmethod
    def _pack_mixed_rank_scenarios(
        batch_scenarios: list[RobotwinEpisodeSpec],
        *,
        task_order: tuple[int, ...],
        scenario_counts: list[int],
    ) -> list[list[RobotwinEpisodeSpec]]:
        queues = {task_id: [] for task_id in task_order}
        for episode in batch_scenarios:
            queues[episode.task_id].append(episode)
        order_index = {task_id: index for index, task_id in enumerate(task_order)}
        packed: list[list[RobotwinEpisodeSpec]] = []
        for scenario_count in scenario_counts:
            rank_scenarios: list[RobotwinEpisodeSpec] = []
            remaining_capacity = scenario_count
            while remaining_capacity > 0:
                candidates = [
                    task_id for task_id in task_order if queues[task_id]
                ]
                if not candidates:
                    raise RuntimeError("Mixed scheduler exhausted scenarios early")
                candidates.sort(
                    key=lambda task_id: (
                        -len(queues[task_id]),
                        order_index[task_id],
                    )
                )
                task_id = candidates[0]
                take = min(remaining_capacity, len(queues[task_id]))
                rank_scenarios.extend(queues[task_id][:take])
                del queues[task_id][:take]
                remaining_capacity -= take
            packed.append(rank_scenarios)
        if any(queues[task_id] for task_id in task_order):
            raise RuntimeError("Mixed scheduler left scenarios unassigned")
        return packed

    @staticmethod
    def _candidate_extra_rank_indices(
        *,
        world_size: int,
        extra_count: int,
    ) -> tuple[tuple[int, ...], ...]:
        candidate_extra_indices: set[tuple[int, ...]] = set()
        if extra_count == 0:
            candidate_extra_indices.add(())
        elif math.comb(world_size, extra_count) <= 512:
            candidate_extra_indices.update(
                combinations(range(world_size), extra_count)
            )
        else:
            candidate_extra_indices.add(tuple(range(extra_count)))
            candidate_extra_indices.add(
                tuple(range(world_size - extra_count, world_size))
            )
            for offset in range(min(world_size, 16)):
                indices = tuple(
                    sorted(
                        {
                            (offset + extra_index * world_size // extra_count)
                            % world_size
                            for extra_index in range(extra_count)
                        }
                    )
                )
                if len(indices) == extra_count:
                    candidate_extra_indices.add(indices)
        return tuple(sorted(candidate_extra_indices))

    @classmethod
    def _best_mixed_rank_pack(
        cls,
        batch_scenarios: list[RobotwinEpisodeSpec],
        *,
        task_order: tuple[int, ...],
        base_count: int,
        extra_count: int,
        world_size: int,
    ) -> list[list[RobotwinEpisodeSpec]]:
        best_score: tuple[Any, ...] | None = None
        best_packed: list[list[RobotwinEpisodeSpec]] | None = None
        for extra_indices in cls._candidate_extra_rank_indices(
            world_size=world_size,
            extra_count=extra_count,
        ):
            extra_index_set = set(extra_indices)
            scenario_counts = [
                base_count + int(rank in extra_index_set)
                for rank in range(world_size)
            ]
            packed = cls._pack_mixed_rank_scenarios(
                batch_scenarios,
                task_order=task_order,
                scenario_counts=scenario_counts,
            )
            block_counts = tuple(
                len(cls._group_task_blocks(rank_scenarios))
                for rank_scenarios in packed
            )
            score = (
                max(block_counts, default=0),
                sum(block_counts),
                block_counts,
                tuple(scenario_counts),
            )
            if best_score is None or score < best_score:
                best_score = score
                best_packed = packed
        if best_packed is None:
            raise RuntimeError("Mixed scheduler did not produce a rank packing")
        return best_packed

    def _pack_horizon_balanced_rank_scenarios(
        self,
        batch_scenarios: list[RobotwinEpisodeSpec],
        *,
        task_order: tuple[int, ...],
        scenario_counts: list[int],
    ) -> list[list[RobotwinEpisodeSpec]]:
        if sum(scenario_counts) != len(batch_scenarios):
            raise ValueError("Horizon-balanced rank capacities do not match batch")
        task_order_index = {
            task_id: task_index for task_index, task_id in enumerate(task_order)
        }
        original_index = {
            id(episode): episode_index
            for episode_index, episode in enumerate(batch_scenarios)
        }
        standalone_costs = {
            id(episode): self._estimated_task_block_chunk_rounds((episode,))
            for episode in batch_scenarios
        }
        ordered_episodes = sorted(
            batch_scenarios,
            key=lambda episode: (
                -standalone_costs[id(episode)],
                -int(episode.horizon),
                task_order_index[episode.task_id],
                original_index[id(episode)],
            ),
        )
        rank_task_episodes: list[dict[int, list[RobotwinEpisodeSpec]]] = [
            {} for _ in scenario_counts
        ]
        rank_scenario_counts = [0] * len(scenario_counts)
        rank_loads = [0] * len(scenario_counts)
        for episode in ordered_episodes:
            candidates: list[tuple[tuple[Any, ...], int, int]] = []
            for rank, capacity in enumerate(scenario_counts):
                if rank_scenario_counts[rank] >= capacity:
                    continue
                existing = rank_task_episodes[rank].get(episode.task_id, [])
                old_task_cost = self._estimated_task_block_chunk_rounds(existing)
                new_task_cost = self._estimated_task_block_chunk_rounds(
                    [*existing, episode]
                )
                new_rank_load = rank_loads[rank] - old_task_cost + new_task_cost
                projected_loads = list(rank_loads)
                projected_loads[rank] = new_rank_load
                introduces_block = int(not existing)
                remaining_capacity = capacity - rank_scenario_counts[rank] - 1
                score = (
                    max(projected_loads, default=0),
                    sum(projected_loads),
                    max(projected_loads, default=0)
                    - min(projected_loads, default=0),
                    new_rank_load,
                    introduces_block,
                    len(rank_task_episodes[rank]) + introduces_block,
                    rank_scenario_counts[rank],
                    -remaining_capacity,
                    rank,
                )
                candidates.append((score, rank, new_rank_load))
            if not candidates:
                raise RuntimeError("Horizon-balanced scheduler exhausted rank capacity")
            _, selected_rank, selected_load = min(candidates, key=lambda item: item[0])
            rank_task_episodes[selected_rank].setdefault(episode.task_id, []).append(
                episode
            )
            rank_scenario_counts[selected_rank] += 1
            rank_loads[selected_rank] = selected_load

        packed: list[list[RobotwinEpisodeSpec]] = []
        for rank, task_episodes in enumerate(rank_task_episodes):
            if rank_scenario_counts[rank] != scenario_counts[rank]:
                raise RuntimeError(
                    "Horizon-balanced scheduler did not fill every rank capacity"
                )
            rank_scenarios = [
                episode
                for task_id in task_order
                for episode in sorted(
                    task_episodes.get(task_id, []),
                    key=lambda item: original_index[id(item)],
                )
            ]
            packed.append(rank_scenarios)
        return packed

    def _best_horizon_balanced_rank_pack(
        self,
        batch_scenarios: list[RobotwinEpisodeSpec],
        *,
        task_order: tuple[int, ...],
        base_count: int,
        extra_count: int,
        world_size: int,
    ) -> list[list[RobotwinEpisodeSpec]]:
        best_score: tuple[Any, ...] | None = None
        best_packed: list[list[RobotwinEpisodeSpec]] | None = None
        for extra_indices in self._candidate_extra_rank_indices(
            world_size=world_size,
            extra_count=extra_count,
        ):
            extra_index_set = set(extra_indices)
            scenario_counts = [
                base_count + int(rank in extra_index_set)
                for rank in range(world_size)
            ]
            packed = self._pack_horizon_balanced_rank_scenarios(
                batch_scenarios,
                task_order=task_order,
                scenario_counts=scenario_counts,
            )
            assignments = tuple(
                RobotwinScenarioAssignment(
                    epoch=0,
                    rollout_batch_in_epoch=0,
                    blocks=self._group_task_blocks(rank_scenarios),
                )
                for rank_scenarios in packed
            )
            loads = tuple(
                self.estimated_assignment_chunk_rounds(assignment)
                for assignment in assignments
            )
            block_counts = tuple(len(assignment.blocks) for assignment in assignments)
            score = (
                max(loads, default=0),
                sum(loads),
                max(loads, default=0) - min(loads, default=0),
                max(block_counts, default=0),
                sum(block_counts),
                loads,
                block_counts,
                tuple(scenario_counts),
            )
            if best_score is None or score < best_score:
                best_score = score
                best_packed = packed
        if best_packed is None:
            raise RuntimeError("Horizon-balanced scheduler did not produce a packing")
        return best_packed

    def assignment(self, iter_idx: int, rank: int) -> RobotwinScenarioAssignment:
        if not 0 <= iter_idx < self.max_iters:
            raise IndexError(f"iter_idx is outside scheduler: {iter_idx}")
        if not 0 <= rank < self.world_size:
            raise IndexError(f"rank is outside scheduler: {rank}")
        epoch, batch_in_epoch = divmod(iter_idx, self.rollout_batches_per_epoch)
        return self._epoch_assignments(epoch)[batch_in_epoch][rank]

    def epoch_for_iter(self, iter_idx: int) -> int:
        return int(iter_idx) // self.rollout_batches_per_epoch


@dataclass(frozen=True)
class CollectedRobotwinEpisode:
    task_id: int
    task_name: str
    seed: int
    rollout_index: int
    transitions: tuple[Transition, ...]


@dataclass(frozen=True)
class RobotwinEvalEpisodeSummary:
    task_id: int
    seed: int
    success: bool
    transition_count: int
    return_sum: float
    reset_failed: bool = False


def _pack_episodes(episodes: list[CollectedRobotwinEpisode]) -> dict[str, Any]:
    return {
        "episodes": [
            {
                "task_id": episode.task_id,
                "task_name": episode.task_name,
                "seed": episode.seed,
                "rollout_index": episode.rollout_index,
                "transitions": transition_sequence_to_state(
                    list(episode.transitions)
                ),
            }
            for episode in episodes
        ]
    }


def _unpack_episodes(payload: Any) -> list[CollectedRobotwinEpisode]:
    if not isinstance(payload, dict) or not isinstance(payload.get("episodes"), list):
        raise TypeError("Packed RoboTwin episodes must contain an episodes list")
    return [
        CollectedRobotwinEpisode(
            task_id=int(item["task_id"]),
            task_name=str(item["task_name"]),
            seed=int(item["seed"]),
            rollout_index=int(item.get("rollout_index", 0)),
            transitions=tuple(transition_sequence_from_state(item["transitions"])),
        )
        for item in payload["episodes"]
    ]


class RobotwinMultitaskActorLearnerMixin:
    centralized_actor_learner = True

    def __init__(self, cfg: DictConfig):
        multitask_cfg = cfg.runner.get("robotwin_multitask")
        if multitask_cfg is None or not bool(multitask_cfg.get("enabled", False)):
            raise ValueError("runner.robotwin_multitask.enabled must be true")
        self.train_manifest = RobotwinManifest.load(multitask_cfg.train_manifest)
        self.eval_manifest = RobotwinManifest.load(multitask_cfg.eval_manifest)
        validate_manifest_pair(self.train_manifest, self.eval_manifest)
        self.multitask_task_ids = self.train_manifest.task_ids
        self.multitask_cfg = multitask_cfg
        (
            self.multitask_schedule,
            self.multitask_replay_mode,
        ) = _resolve_multitask_schedule_and_replay(multitask_cfg)
        advantage_normalization_mode = multitask_cfg.get(
            "advantage_normalization_mode",
            None,
        )
        if advantage_normalization_mode is None:
            advantage_normalization_mode = _default_advantage_normalization_mode(
                self.multitask_algorithm
            )
        self.multitask_advantage_normalization_mode = (
            resolve_advantage_normalization_mode(advantage_normalization_mode)
        )
        self.scenarios_per_rank = int(multitask_cfg.scenarios_per_rank)
        self.concurrent_scenarios_per_rank = int(
            multitask_cfg.get(
                "concurrent_scenarios_per_rank",
                self.scenarios_per_rank,
            )
        )
        self.rollouts_per_scenario = int(
            multitask_cfg.get("rollouts_per_scenario", 1)
        )
        concurrent_rollouts = multitask_cfg.get(
            "concurrent_rollouts_per_scenario",
            None,
        )
        self.concurrent_rollouts_per_scenario = (
            self.rollouts_per_scenario
            if concurrent_rollouts is None
            else int(concurrent_rollouts)
        )
        if self.scenarios_per_rank <= 0:
            raise ValueError("scenarios_per_rank must be positive")
        if not 0 < self.concurrent_scenarios_per_rank <= self.scenarios_per_rank:
            raise ValueError(
                "concurrent_scenarios_per_rank must be in "
                "[1, scenarios_per_rank]"
            )
        if self.rollouts_per_scenario <= 0:
            raise ValueError("rollouts_per_scenario must be positive")
        if not (
            0
            < self.concurrent_rollouts_per_scenario
            <= self.rollouts_per_scenario
        ):
            raise ValueError(
                "concurrent_rollouts_per_scenario must be in "
                "[1, rollouts_per_scenario]"
            )
        self.eval_scenarios_per_rank = int(
            multitask_cfg.get("eval_scenarios_per_rank", self.scenarios_per_rank)
        )
        if self.eval_scenarios_per_rank <= 0:
            raise ValueError("eval_scenarios_per_rank must be positive")
        self.eval_interval_epochs = int(
            multitask_cfg.get("eval_interval_epochs", 5)
        )
        if self.eval_interval_epochs < 0:
            raise ValueError("eval_interval_epochs must be non-negative")
        self.save_interval_epochs = int(
            multitask_cfg.get("save_interval_epochs", 5)
        )
        if self.save_interval_epochs <= 0:
            raise ValueError("save_interval_epochs must be positive")
        epochs = int(multitask_cfg.epochs)
        scheduler_seed = int(multitask_cfg.get("seed", 42))
        self._train_seed_blacklist: dict[int, set[int]] = {}
        self._train_seed_replacement_cursors: dict[int, int] = {}

        world_size = int(__import__("os").environ["WORLD_SIZE"])
        self.scenario_scheduler = RobotwinManifestScheduler(
            self.train_manifest,
            scenarios_per_rank=self.scenarios_per_rank,
            world_size=world_size,
            epochs=epochs,
            seed=scheduler_seed,
            shuffle=True,
            schedule=self.multitask_schedule,
            rollouts_per_scenario=self.rollouts_per_scenario,
            concurrent_scenarios_per_rank=self.concurrent_scenarios_per_rank,
            concurrent_rollouts_per_scenario=(
                self.concurrent_rollouts_per_scenario
            ),
            num_execute_steps=int(cfg.runner.num_execute_steps),
        )
        self.eval_plan = build_robotwin_eval_plan(
            self.eval_manifest,
            max_episodes_per_block=self.eval_scenarios_per_rank,
            world_size=world_size,
        )
        self._configure_multitask_cfg(cfg)
        super().__init__(cfg)
        noise_analysis_cfg = multitask_cfg.get("noise_analysis", None)
        if noise_analysis_cfg is None:
            raise ValueError("runner.robotwin_multitask.noise_analysis is required")
        self.noise_analysis_enabled = bool(noise_analysis_cfg.enabled)
        self.noise_analysis_actor_batch_size = int(
            noise_analysis_cfg.actor_batch_size
        )
        if self.noise_analysis_actor_batch_size <= 0:
            raise ValueError(
                "noise_analysis.actor_batch_size must be > 0, got "
                f"{self.noise_analysis_actor_batch_size}"
            )
        self.noise_analysis_root = self.log_path / "noise_analysis"
        self.noise_artifact_writer = (
            NoiseDistributionArtifactWriter(self.noise_analysis_root)
            if self.rank == 0 and self.noise_analysis_enabled
            else None
        )
        self._cpu_collective_group = dist.new_group(backend="gloo")
        self._broadcast_trainable_state()
        self._close_dynamic_envs()
        if self.rank == 0:
            print(
                "[robotwin][multitask][init] "
                f"algorithm={self.multitask_algorithm} "
                f"schedule={self.multitask_schedule} "
                f"replay_mode={self.multitask_replay_mode} "
                "advantage_normalization="
                f"{self.multitask_advantage_normalization_mode} "
                f"tasks={list(self.multitask_task_ids)} "
                f"scenarios={self.scenario_scheduler.total_scenarios} "
                f"scenarios_per_rank={self.scenarios_per_rank} "
                "concurrent_scenarios_per_rank="
                f"{self.concurrent_scenarios_per_rank} "
                f"rollouts_per_scenario={self.rollouts_per_scenario} "
                "concurrent_rollouts_per_scenario="
                f"{self.concurrent_rollouts_per_scenario} "
                "min_rollout_waves_per_scenario="
                f"{math.ceil(self.rollouts_per_scenario / self.concurrent_rollouts_per_scenario)} "
                f"max_envs_per_rank={self.train_envs_per_device} "
                "rollout_batches_per_epoch="
                f"{self.scenario_scheduler.rollout_batches_per_epoch} "
                "scenarios_per_rollout_batch="
                f"{min(self.scenario_scheduler.scenarios_per_rollout_batch)}-"
                f"{max(self.scenario_scheduler.scenarios_per_rollout_batch)} "
                f"episodes_per_epoch="
                f"{self.scenario_scheduler.total_scenarios * self.rollouts_per_scenario} "
                f"eval_interval_epochs={self.eval_interval_epochs} "
                f"save_interval_epochs={self.save_interval_epochs} "
                f"noise_analysis={self.noise_analysis_enabled} "
                "noise_analysis_actor_batch_size="
                f"{self.noise_analysis_actor_batch_size} "
                "transition_upper_bound_per_batch="
                f"{self._multitask_transitions_per_update_upper_bound()} "
                f"success_replay_capacity="
                f"{getattr(self, 'success_replay_capacity', 0)} "
                f"failure_replay_capacity="
                f"{getattr(self, 'failure_replay_capacity', 0)} "
                f"epochs={self.scenario_scheduler.epochs} "
                f"max_iters={self.scenario_scheduler.max_iters}",
                flush=True,
            )

    def _configure_multitask_cfg(self, cfg: DictConfig) -> None:
        first_train = self.train_manifest.episodes[0]
        first_eval = self.eval_manifest.episodes[0]

        def configure_env(
            env_cfg: DictConfig,
            episode: RobotwinEpisodeSpec,
            manifest: RobotwinManifest,
            scenario_count: int,
        ) -> None:
            env_cfg.env_type = "robotwin"
            env_cfg.backend_kind = "ray"
            env_cfg.task_suite_name = manifest.name
            env_cfg.specific_task_id = -1
            env_cfg.task_name = episode.task_name
            env_cfg.task_config = episode.task_config
            env_cfg.runtime_eval_mode = episode.runtime_eval_mode
            env_cfg.is_test = True
            env_cfg.expected_horizon = episode.horizon
            env_cfg.max_steps_per_traj = max(item.horizon for item in manifest.episodes)
            env_cfg.manifest_path = str(manifest.path)
            env_cfg.manifest_sha256 = manifest.sha256
            env_cfg.reset_schedule = [
                {
                    "seed": item.seed,
                    "instruction": item.instruction,
                }
                for item in manifest.episodes_for_task(episode.task_id)[
                    :scenario_count
                ]
            ]

        with open_dict(cfg):
            cfg.runner.max_iters = self.scenario_scheduler.max_iters
            cfg.runner.save_interval = (
                self.save_interval_epochs
                * self.scenario_scheduler.rollout_batches_per_epoch
            )
            cfg.runner.train_envs_per_device = int(
                self.concurrent_scenarios_per_rank
                * self.concurrent_rollouts_per_scenario
            )
            cfg.runner.eval_envs_per_device = self.eval_plan.max_block_episodes
            max_train_chunks = max(
                math.ceil(episode.horizon / int(cfg.runner.num_execute_steps))
                for episode in self.train_manifest.episodes
            )
            max_eval_chunks = max(
                math.ceil(episode.horizon / int(cfg.runner.num_execute_steps))
                for episode in self.eval_manifest.episodes
            )
            train_transition_upper_bound = (
                self.scenario_scheduler.world_size
                * self.scenarios_per_rank
                * self.rollouts_per_scenario
                * max_train_chunks
            )
            eval_transition_upper_bound = (
                self.eval_plan.world_size
                * self.eval_plan.max_block_episodes
                * max_eval_chunks
            )
            cfg.algorithm.train_env_steps_per_iter = (
                train_transition_upper_bound * int(cfg.runner.num_execute_steps)
            )
            cfg.algorithm.eval_env_steps_per_iter = (
                eval_transition_upper_bound * int(cfg.runner.num_execute_steps)
            )
            cfg.runner.checkpoint_include_eval_contract = True
            advantage_normalization_mode = getattr(
                self,
                "multitask_advantage_normalization_mode",
                None,
            )
            if advantage_normalization_mode is None:
                advantage_normalization_mode = (
                    _default_advantage_normalization_mode(
                        getattr(self, "multitask_algorithm", "awr")
                    )
                )
            cfg.algorithm.advantage_normalization_mode = (
                advantage_normalization_mode
            )
            configure_env(
                cfg.env.train,
                first_train,
                self.train_manifest,
                self.concurrent_scenarios_per_rank,
            )
            configure_env(
                cfg.env.eval,
                first_eval,
                self.eval_manifest,
                self.eval_plan.max_block_episodes,
            )

    def _minimum_multitask_replay_capacity(self) -> int:
        max_chunks = max(
            math.ceil(episode.horizon / self.num_execute_steps)
            for episode in self.train_manifest.episodes
        )
        if self.multitask_replay_mode == TASK_AWARE_REPLAY_MODE:
            return len(self.multitask_task_ids) * max_chunks
        return max_chunks

    def _multitask_transitions_per_update_upper_bound(self) -> int:
        max_chunks = max(
            math.ceil(episode.horizon / self.num_execute_steps)
            for episode in self.train_manifest.episodes
        )
        return (
            self.scenario_scheduler.world_size
            * self.scenarios_per_rank
            * self.rollouts_per_scenario
            * max_chunks
        )

    def _resolve_split_replay_capacity(self, capacity_in_iters: float) -> int:
        return resolve_replay_capacity(
            local_transitions_per_iter=(
                self._multitask_transitions_per_update_upper_bound()
            ),
            num_envs=self.train_envs_per_device,
            capacity_in_iters=capacity_in_iters,
        )

    def _resolve_sac_split_replay_capacity(self, capacity_in_iters: float) -> int:
        return self._resolve_split_replay_capacity(capacity_in_iters)

    def _create_multitask_replay_buffer(
        self,
        *,
        success_capacity: int,
        failure_capacity: int,
        success_sample_ratio: float,
        sac: bool,
        recent_success_window: int = 1000,
    ) -> (
        SuccessFailureReplayBuffer
        | SuccessFailureSACReplayBuffer
        | TaskAwareSuccessFailureReplayBuffer
        | TaskAwareSuccessFailureSACReplayBuffer
    ):
        if self.multitask_replay_mode == TASK_AWARE_REPLAY_MODE:
            replay_cls = (
                TaskAwareSuccessFailureSACReplayBuffer
                if sac
                else TaskAwareSuccessFailureReplayBuffer
            )
            return replay_cls(
                task_ids=tuple(self.multitask_task_ids),
                success_capacity=success_capacity,
                failure_capacity=failure_capacity,
                num_envs=1,
                success_sample_ratio=success_sample_ratio,
                verbose=self.rank == 0,
                recent_success_window=recent_success_window,
            )
        replay_cls = SuccessFailureSACReplayBuffer if sac else SuccessFailureReplayBuffer
        return replay_cls(
            success_capacity=success_capacity,
            failure_capacity=failure_capacity,
            num_envs=1,
            success_sample_ratio=success_sample_ratio,
            verbose=self.rank == 0,
            recent_success_window=recent_success_window,
        )

    def _close_dynamic_envs(self) -> None:
        if getattr(self, "env", None) is not None:
            self.env.close()
            self.env = None
        if getattr(self, "eval_env", None) is not None:
            self.eval_env.close()
            self.eval_env = None
        for env in getattr(self, "extra_eval_envs", {}).values():
            env.close()
        self.extra_eval_envs = {}

    def _build_block_env(
        self,
        block: RobotwinTaskBlock,
        *,
        num_envs: int,
        eval_mode: bool,
    ):
        if num_envs <= 0:
            raise ValueError("RoboTwin block num_envs must be positive")
        template = self.cfg.env.eval if eval_mode else self.cfg.env.train
        env_cfg = OmegaConf.create(OmegaConf.to_container(template, resolve=True))
        first = block.episodes[0]
        env_cfg.task_name = block.task_name
        env_cfg.task_config = first.task_config
        env_cfg.runtime_eval_mode = first.runtime_eval_mode
        env_cfg.expected_horizon = first.horizon
        schedule_episodes = (
            block.episodes
            if eval_mode
            else self.train_manifest.episodes_for_task(block.task_id)
        )
        env_cfg.reset_schedule = [
            {"seed": episode.seed, "instruction": episode.instruction}
            for episode in schedule_episodes
        ]
        env_cfg.total_num_envs = int(num_envs)
        backend = self._build_environment_backend(
            env_cfg,
            num_envs=int(num_envs),
            mode="multitask_eval" if eval_mode else "multitask_train",
        )
        return wrap_dsrl_env(backend)

    def _train_blacklist_for_task(self, task_id: int) -> set[int]:
        blacklist = getattr(self, "_train_seed_blacklist", None)
        if blacklist is None:
            blacklist = {}
            self._train_seed_blacklist = blacklist
        return blacklist.setdefault(int(task_id), set())

    def _select_train_replacement_episode(
        self,
        *,
        task_id: int,
        excluded_seeds: set[int],
    ) -> RobotwinEpisodeSpec:
        task_id = int(task_id)
        pool = self.train_manifest.episodes_for_task(task_id)
        blacklist = self._train_blacklist_for_task(task_id)
        cursors = getattr(self, "_train_seed_replacement_cursors", None)
        if cursors is None:
            cursors = {}
            self._train_seed_replacement_cursors = cursors
        start = int(cursors.get(task_id, 0)) % len(pool)
        for offset in range(len(pool)):
            index = (start + offset) % len(pool)
            episode = pool[index]
            if episode.seed in blacklist or episode.seed in excluded_seeds:
                continue
            cursors[task_id] = (index + 1) % len(pool)
            return episode
        raise RuntimeError(
            "RoboTwin training seed replacement pool is exhausted: "
            f"task={task_id}:{pool[0].task_name} "
            f"pool_size={len(pool)} blacklisted={sorted(blacklist)} "
            f"excluded={sorted(excluded_seeds)}"
        )

    def _replace_train_episode(
        self,
        *,
        failed_episode: RobotwinEpisodeSpec,
        active_episodes: list[RobotwinEpisodeSpec],
        scenario_index: int,
        reason: str,
    ) -> RobotwinEpisodeSpec:
        blacklist = self._train_blacklist_for_task(failed_episode.task_id)
        blacklist.add(int(failed_episode.seed))
        excluded_seeds = {
            int(episode.seed)
            for index, episode in enumerate(active_episodes)
            if index != scenario_index
        }
        replacement = self._select_train_replacement_episode(
            task_id=failed_episode.task_id,
            excluded_seeds=excluded_seeds,
        )
        print(
            "[robotwin][multitask][seed-blacklist] "
            f"rank={getattr(self, 'rank', 0)} "
            f"task={failed_episode.task_id}:{failed_episode.task_name} "
            f"seed={failed_episode.seed} replacement_seed={replacement.seed} "
            f"reason={reason} blacklist_size={len(blacklist)}",
            flush=True,
        )
        return replacement

    def _resolve_train_block_episodes(
        self,
        block: RobotwinTaskBlock,
    ) -> list[RobotwinEpisodeSpec]:
        active_episodes = list(block.episodes)
        blacklist = self._train_blacklist_for_task(block.task_id)
        for scenario_index, episode in enumerate(tuple(active_episodes)):
            if episode.seed not in blacklist:
                continue
            active_episodes[scenario_index] = self._replace_train_episode(
                failed_episode=episode,
                active_episodes=active_episodes,
                scenario_index=scenario_index,
                reason="previously_blacklisted",
            )
        return active_episodes

    def _collect_task_block(
        self,
        block: RobotwinTaskBlock,
        *,
        assignment: RobotwinScenarioAssignment,
        scenario_offset: int,
        deterministic: bool,
        eval_mode: bool,
        concurrent_scenarios: int,
        rollouts_per_scenario: int,
        concurrent_rollouts_per_scenario: int,
        rollout_metric_state: dict[str, float] | None = None,
    ) -> list[CollectedRobotwinEpisode]:
        active_episodes = (
            list(block.episodes)
            if eval_mode
            else self._resolve_train_block_episodes(block)
        )
        completed_episodes: dict[tuple[int, int], CollectedRobotwinEpisode] = {}
        env = None
        active_env_count = 0
        target_episode_count = len(active_episodes) * rollouts_per_scenario
        try:
            while len(completed_episodes) < target_episode_count:
                rollout_waves = _build_balanced_rollout_waves(
                    tuple(active_episodes),
                    rollouts_per_scenario=rollouts_per_scenario,
                    max_concurrent_scenarios=concurrent_scenarios,
                    max_concurrent_rollouts_per_scenario=(
                        concurrent_rollouts_per_scenario
                    ),
                )
                scenario_indices = {
                    id(episode): index
                    for index, episode in enumerate(active_episodes)
                }
                selected_wave: tuple[
                    tuple[RobotwinEpisodeSpec, int], ...
                ] | None = None
                selected_wave_index = -1
                for wave_index, wave in enumerate(rollout_waves):
                    pending_wave = tuple(
                        (episode, rollout_index)
                        for episode, rollout_index in wave
                        if (
                            scenario_indices[id(episode)],
                            rollout_index,
                        )
                        not in completed_episodes
                    )
                    if pending_wave:
                        selected_wave = pending_wave
                        selected_wave_index = wave_index
                        break
                if selected_wave is None:
                    raise RuntimeError(
                        "RoboTwin training rollout accounting lost pending work"
                    )
                expanded_episodes = selected_wave
                env_count = len(expanded_episodes)
                if env is None or active_env_count != env_count:
                    if env is not None:
                        env.close()
                    env = self._build_block_env(
                        block,
                        num_envs=env_count,
                        eval_mode=eval_mode,
                    )
                    active_env_count = env_count
                max_horizon = max(
                    episode.horizon for episode, _ in expanded_episodes
                )
                max_chunks = math.ceil(max_horizon / self.num_execute_steps)
                started_at = time.monotonic()
                try:
                    transitions, wave_rollout_metrics = self._collect_rollouts(
                        env=env,
                        total_chunks=max_chunks,
                        deterministic=deterministic,
                        save_video=False,
                        mode="multitask_eval" if eval_mode else "multitask_train",
                        reset_id_logger=None,
                        trajectory_outcome_logger=None,
                        reset_state_ids=[
                            episode.seed for episode, _ in expanded_episodes
                        ],
                        stop_when_all_envs_done=True,
                        preserve_train_state=False,
                        notify_rollout_hooks=False,
                        reduce_metrics=False,
                        show_progress=False,
                        event_task_id=block.task_id,
                        enable_event_logging=False,
                    )
                    if rollout_metric_state is not None:
                        _accumulate_rollout_metric_state(
                            rollout_metric_state,
                            transitions=transitions,
                            rollout_metrics=wave_rollout_metrics,
                        )
                except RobotwinResetSeedExhaustedError as exc:
                    if eval_mode:
                        raise
                    matching_scenarios = [
                        index
                        for index, episode in enumerate(active_episodes)
                        if episode.seed == exc.seed
                    ]
                    if len(matching_scenarios) != 1:
                        raise RuntimeError(
                            "RoboTwin reset failure did not identify exactly one "
                            f"active training scenario: seed={exc.seed} "
                            f"matches={matching_scenarios}"
                        ) from exc
                    scenario_index = matching_scenarios[0]
                    failed_episode = active_episodes[scenario_index]
                    replacement = self._replace_train_episode(
                        failed_episode=failed_episode,
                        active_episodes=active_episodes,
                        scenario_index=scenario_index,
                        reason="reset_actor_rebuilds_exhausted",
                    )
                    active_episodes[scenario_index] = replacement
                    completed_episodes = {
                        key: episode
                        for key, episode in completed_episodes.items()
                        if key[0] != scenario_index
                    }
                    if env is not None:
                        env.close()
                        env = None
                        active_env_count = 0
                    continue
                by_env: dict[int, list[Transition]] = {
                    env_id: [] for env_id in range(env_count)
                }
                for transition in transitions:
                    by_env[int(transition.env_id)].append(transition)
                for env_id, (episode_spec, rollout_index) in enumerate(
                    expanded_episodes
                ):
                    trajectory = by_env[env_id]
                    if not trajectory or not bool(trajectory[-1].done):
                        raise RuntimeError(
                            "Incomplete RoboTwin trajectory: "
                            f"{block.task_name}/{episode_spec.seed}/"
                            f"rollout_{rollout_index}"
                        )
                    scenario_index = scenario_indices[id(episode_spec)]
                    completed_episodes[(scenario_index, rollout_index)] = (
                        CollectedRobotwinEpisode(
                            task_id=episode_spec.task_id,
                            task_name=episode_spec.task_name,
                            seed=episode_spec.seed,
                            rollout_index=rollout_index,
                            transitions=tuple(trajectory),
                        )
                    )
                wave_episodes = [
                    completed_episodes[
                        (scenario_indices[id(episode_spec)], rollout_index)
                    ]
                    for episode_spec, rollout_index in expanded_episodes
                ]
                if not eval_mode and bool(
                    self.multitask_cfg.get("log_rollout_groups", True)
                ):
                    wave_successes = sum(
                        int(bool(episode.transitions[-1].success))
                        for episode in wave_episodes
                    )
                    wave_rollouts: dict[int, list[int]] = {}
                    for episode_spec, rollout_index in expanded_episodes:
                        wave_rollouts.setdefault(episode_spec.seed, []).append(
                            rollout_index
                        )
                    wave_scenario_positions = sorted({
                        scenario_offset + scenario_indices[id(episode_spec)] + 1
                        for episode_spec, _ in expanded_episodes
                    })
                    print(
                        "[robotwin][multitask][rollout-group] "
                        f"rank={self.rank} "
                        f"epoch={assignment.epoch + 1}/"
                        f"{self.scenario_scheduler.epochs} "
                        f"batch={assignment.rollout_batch_in_epoch + 1}/"
                        f"{self.scenario_scheduler.rollout_batches_per_epoch} "
                        f"task={block.task_id}:{block.task_name} "
                        f"scenario_positions={wave_scenario_positions}/"
                        f"{assignment.num_scenarios} "
                        f"seed_rollouts={wave_rollouts} "
                        f"rollout_wave={selected_wave_index + 1}/"
                        f"{len(rollout_waves)} "
                        f"envs={env_count} chunks={len(transitions)} "
                        f"success={wave_successes}/{len(wave_episodes)} "
                        f"elapsed_sec={time.monotonic() - started_at:.1f}",
                        flush=True,
                    )
        finally:
            if env is not None:
                env.close()
        return [
            completed_episodes[(scenario_index, rollout_index)]
            for scenario_index in range(len(active_episodes))
            for rollout_index in range(rollouts_per_scenario)
        ]

    def _collect_assignment(
        self,
        assignment: RobotwinScenarioAssignment,
        *,
        deterministic: bool,
        eval_mode: bool,
    ) -> tuple[list[CollectedRobotwinEpisode], dict[str, float]]:
        concurrent_scenarios = (
            self.eval_scenarios_per_rank
            if eval_mode
            else self.concurrent_scenarios_per_rank
        )
        rollouts_per_scenario = 1 if eval_mode else self.rollouts_per_scenario
        concurrent_rollouts_per_scenario = (
            1 if eval_mode else self.concurrent_rollouts_per_scenario
        )
        episodes: list[CollectedRobotwinEpisode] = []
        rollout_metric_state = _empty_rollout_metric_state()
        scenario_offset = 0
        for block in assignment.blocks:
            episodes.extend(
                self._collect_task_block(
                    block,
                    assignment=assignment,
                    scenario_offset=scenario_offset,
                    deterministic=deterministic,
                    eval_mode=eval_mode,
                    concurrent_scenarios=concurrent_scenarios,
                    rollouts_per_scenario=rollouts_per_scenario,
                    concurrent_rollouts_per_scenario=(
                        concurrent_rollouts_per_scenario
                    ),
                    rollout_metric_state=rollout_metric_state,
                )
            )
            scenario_offset += len(block.episodes)
        return episodes, rollout_metric_state

    def _gather_episodes(
        self, local_episodes: list[CollectedRobotwinEpisode]
    ) -> list[CollectedRobotwinEpisode]:
        packed = _pack_episodes(local_episodes)
        gathered: list[dict[str, Any] | None] | None = (
            [None] * self.world_size if self.rank == 0 else None
        )
        dist.gather_object(
            packed,
            object_gather_list=gathered,
            dst=0,
            group=self._cpu_collective_group,
        )
        if self.rank != 0:
            return []
        assert gathered is not None
        episodes: list[CollectedRobotwinEpisode] = []
        for rank, payload in enumerate(gathered):
            if payload is None:
                raise RuntimeError(f"Rank {rank} did not submit RoboTwin episodes")
            episodes.extend(_unpack_episodes(payload))
        return episodes

    def _gather_rollout_metric_state(
        self,
        local_state: dict[str, float],
    ) -> dict[str, float]:
        if not dist.is_available() or not dist.is_initialized():
            return dict(local_state) if self.rank == 0 else _empty_rollout_metric_state()
        gathered: list[dict[str, float] | None] | None = (
            [None] * self.world_size if self.rank == 0 else None
        )
        dist.gather_object(
            local_state,
            object_gather_list=gathered,
            dst=0,
            group=self._cpu_collective_group,
        )
        if self.rank != 0:
            return _empty_rollout_metric_state()
        assert gathered is not None
        merged = _empty_rollout_metric_state()
        for rank, state in enumerate(gathered):
            if state is None:
                raise RuntimeError(
                    f"Rank {rank} did not submit RoboTwin rollout metric state"
                )
            _merge_rollout_metric_state(merged, state)
        return merged

    def _gather_eval_summaries(
        self,
        local_summaries: list[RobotwinEvalEpisodeSummary],
    ) -> list[RobotwinEvalEpisodeSummary]:
        gathered: list[list[RobotwinEvalEpisodeSummary] | None] | None = (
            [None] * self.world_size if self.rank == 0 else None
        )
        dist.gather_object(
            local_summaries,
            object_gather_list=gathered,
            dst=0,
            group=self._cpu_collective_group,
        )
        if self.rank != 0:
            return []
        assert gathered is not None
        summaries: list[RobotwinEvalEpisodeSummary] = []
        for rank, rank_summaries in enumerate(gathered):
            if rank_summaries is None:
                raise RuntimeError(f"Rank {rank} did not submit RoboTwin eval summaries")
            summaries.extend(rank_summaries)
        return summaries

    def _ingest_episodes(self, episodes: list[CollectedRobotwinEpisode]) -> int:
        if self.rank != 0:
            return 0
        count = 0
        for episode in episodes:
            transitions = list(episode.transitions)
            if self.multitask_replay_mode == TASK_AWARE_REPLAY_MODE:
                self.replay_buffer.add_completed_trajectory(
                    transitions,
                    task_id=episode.task_id,
                    gamma=self.chunk_gamma,
                )
            else:
                self.replay_buffer.add_completed_trajectory(
                    transitions,
                    gamma=self.chunk_gamma,
                )
            count += len(transitions)
        return count

    def _actor_stats_for_transitions(
        self,
        episodes: list[CollectedRobotwinEpisode],
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.rank != 0:
            raise RuntimeError("Only rank 0 may evaluate gathered rollout actor stats")
        transitions = [
            transition for episode in episodes for transition in episode.transitions
        ]
        if not transitions:
            raise ValueError("Rollout noise analysis requires at least one transition")
        actor_means: list[np.ndarray] = []
        actor_logstds: list[np.ndarray] = []
        actor_was_training = self.actor.training
        self.actor.eval()
        try:
            with torch.no_grad():
                for begin in range(
                    0,
                    len(transitions),
                    self.noise_analysis_actor_batch_size,
                ):
                    batch = transitions[
                        begin : begin + self.noise_analysis_actor_batch_size
                    ]
                    observation = self._actor_observation_from_transitions(batch)
                    distribution = self.actor(observation)
                    actor_means.append(
                        self._actor_mean_for_metrics(distribution.mean)
                        .detach()
                        .cpu()
                        .float()
                        .numpy()
                    )
                    actor_logstds.append(
                        torch.log(distribution.stddev).detach().cpu().float().numpy()
                    )
        finally:
            self.actor.train(actor_was_training)
        return np.concatenate(actor_means, axis=0), np.concatenate(
            actor_logstds,
            axis=0,
        )

    def _compute_awr_rollout_diagnostics(
        self,
        episodes: list[CollectedRobotwinEpisode],
    ) -> dict[str, np.ndarray]:
        if self.rank != 0:
            raise RuntimeError("Only rank 0 may compute AWR rollout diagnostics")
        if self.multitask_algorithm not in {"awr"}:
            raise RuntimeError("AWR rollout diagnostics require algorithm=awr")

        transitions = [
            transition for episode in episodes for transition in episode.transitions
        ]
        if not transitions:
            raise ValueError("AWR rollout diagnostics require at least one transition")

        value_predictions: list[torch.Tensor] = []
        value_was_training = self.value_net.training
        self.value_net.eval()
        try:
            with torch.no_grad():
                for begin in range(
                    0,
                    len(transitions),
                    self.noise_analysis_actor_batch_size,
                ):
                    batch = transitions[
                        begin : begin + self.noise_analysis_actor_batch_size
                    ]
                    states = torch.stack(
                        [transition.state for transition in batch], dim=0
                    ).to(self.device)
                    value_predictions.append(
                        predict_values(self.value_net, states).detach().cpu().float()
                    )
        finally:
            self.value_net.train(value_was_training)

        value_pred = torch.cat(value_predictions, dim=0)
        returns = torch.tensor(
            [transition.returns for transition in transitions],
            dtype=torch.float32,
        )
        success_mask = torch.tensor(
            [
                episode.transitions[-1].success
                for episode in episodes
                for _ in episode.transitions
            ],
            dtype=torch.bool,
        )
        task_ids = torch.tensor(
            [
                episode.task_id
                for episode in episodes
                for _ in episode.transitions
            ],
            dtype=torch.int64,
        )
        raw_advantages = returns - value_pred
        normalized_advantages = self._normalize_and_clip_advantages(
            raw_advantages,
            do_adv_norm=self.do_adv_norm,
            adv_norm_eps=self.adv_norm_eps,
            advantage_clip=self.advantage_clip,
            task_ids=task_ids,
            normalization_mode=self.advantage_normalization_mode,
        )
        awr_weights = self._compute_awr_weights(
            normalized_advantages,
            beta=self.awr_beta,
            weight_clip_min=self.awr_weight_clip_min,
            weight_clip_max=self.awr_weight_clip_max,
            max_weight=self.awr_max_weight,
        )
        active_mask = compute_awr_active_mask(
            raw_advantages,
            success_mask,
            loss_mode=self.awr_loss_mode,
        )

        return {
            "diagnostic_awr_value_pred": value_pred.numpy(),
            "diagnostic_awr_advantage_raw": raw_advantages.numpy(),
            "diagnostic_awr_advantage_normalized": normalized_advantages.numpy(),
            "diagnostic_awr_weight": awr_weights.numpy(),
            "diagnostic_awr_active_mask": active_mask.numpy(),
        }

    def _actor_stats_for_probe_context(
        self,
        context: dict[str, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.rank != 0:
            raise RuntimeError("Only rank 0 may evaluate fixed noise probes")
        state = context["state"]
        pixels = context.get("pixels")
        actor_means: list[np.ndarray] = []
        actor_logstds: list[np.ndarray] = []
        actor_was_training = self.actor.training
        self.actor.eval()
        try:
            with torch.no_grad():
                for begin in range(
                    0,
                    int(state.shape[0]),
                    self.noise_analysis_actor_batch_size,
                ):
                    end = min(
                        begin + self.noise_analysis_actor_batch_size,
                        int(state.shape[0]),
                    )
                    state_batch = torch.from_numpy(state[begin:end]).float()
                    pixel_batch = (
                        torch.from_numpy(pixels[begin:end])
                        if pixels is not None
                        else None
                    )
                    observation = self._actor_observation(state_batch, pixel_batch)
                    distribution = self.actor(observation)
                    actor_means.append(
                        self._actor_mean_for_metrics(distribution.mean)
                        .detach()
                        .cpu()
                        .float()
                        .numpy()
                    )
                    actor_logstds.append(
                        torch.log(distribution.stddev).detach().cpu().float().numpy()
                    )
        finally:
            self.actor.train(actor_was_training)
        return np.concatenate(actor_means, axis=0), np.concatenate(
            actor_logstds,
            axis=0,
        )

    def _fixed_probe_expected_identity(self) -> tuple[np.ndarray, np.ndarray]:
        task_id = np.asarray(
            [episode.task_id for episode in self.train_manifest.episodes],
            dtype=np.int16,
        )
        reset_state_id = np.asarray(
            [episode.seed for episode in self.train_manifest.episodes],
            dtype=np.int64,
        )
        order = np.lexsort((reset_state_id, task_id))
        return task_id[order], reset_state_id[order]

    def _collect_local_fixed_probe_context(self) -> dict[str, np.ndarray]:
        local_episodes = self.train_manifest.episodes[self.rank :: self.world_size]
        task_ids: list[int] = []
        reset_state_ids: list[int] = []
        states: list[np.ndarray] = []
        max_probe_envs = max(1, int(self.train_envs_per_device))
        for task_id in self.multitask_task_ids:
            task_episodes = tuple(
                episode
                for episode in local_episodes
                if episode.task_id == task_id
            )
            if not task_episodes:
                continue
            for begin in range(0, len(task_episodes), max_probe_envs):
                probe_episodes = task_episodes[begin : begin + max_probe_envs]
                block = RobotwinTaskBlock(
                    task_id=int(task_id),
                    task_name=probe_episodes[0].task_name,
                    episodes=probe_episodes,
                )
                env = self._build_block_env(
                    block,
                    num_envs=len(probe_episodes),
                    eval_mode=False,
                )
                try:
                    with torch.no_grad():
                        observation, _ = env.reset(
                            reset_state_ids=[
                                episode.seed for episode in probe_episodes
                            ]
                        )
                        prefix = self.generator.obs_to_prefix(observation)
                        state = self.generator.prefix_to_dsrl_state(prefix).float()
                    if int(state.shape[0]) != len(probe_episodes):
                        raise ValueError(
                            "Fixed probe state batch does not match RoboTwin seeds: "
                            f"got {state.shape[0]}, expected {len(probe_episodes)}"
                        )
                    for local_index, episode in enumerate(probe_episodes):
                        task_ids.append(episode.task_id)
                        reset_state_ids.append(episode.seed)
                        states.append(
                            state[local_index].detach().cpu().float().numpy()
                        )
                finally:
                    env.close()

        state_array = (
            np.stack(states).astype(np.float32, copy=False)
            if states
            else np.empty((0, self.state_dim), dtype=np.float32)
        )
        return {
            "task_id": np.asarray(task_ids, dtype=np.int16),
            "reset_state_id": np.asarray(reset_state_ids, dtype=np.int64),
            "state": state_array,
        }

    def _initialize_fixed_noise_probes(self) -> None:
        if not self.noise_analysis_enabled:
            return
        probe_status_value = 0
        if self.rank == 0:
            assert self.noise_artifact_writer is not None
            has_context = self.noise_artifact_writer.has_fixed_probe_context()
            has_reference = self.noise_artifact_writer.has_reference_actor()
            if has_context and has_reference:
                probe_status_value = 2
            elif has_context:
                probe_status_value = 1
            elif has_reference:
                probe_status_value = -1
        probe_status_payload: list[int | None] = [
            probe_status_value if self.rank == 0 else None
        ]
        dist.broadcast_object_list(
            probe_status_payload,
            src=0,
            group=self._cpu_collective_group,
        )
        probe_status = int(probe_status_payload[0])
        if probe_status < 0:
            raise RuntimeError(
                "Fixed probe reference exists without its immutable context"
            )
        if probe_status == 2:
            if self.rank == 0:
                assert self.noise_artifact_writer is not None
                context = self.noise_artifact_writer.load_fixed_probe_context()
                expected_task_id, expected_reset_state_id = (
                    self._fixed_probe_expected_identity()
                )
                if not np.array_equal(
                    context["task_id"], expected_task_id
                ) or not np.array_equal(
                    context["reset_state_id"], expected_reset_state_id
                ):
                    raise ValueError(
                        "Fixed probe identities do not match the train manifest"
                    )
            dist.barrier()
            return

        rollout_batches_per_epoch = int(
            self.scenario_scheduler.rollout_batches_per_epoch
        )
        reference_epoch, reference_batch_in_epoch = divmod(
            self.start_iter_idx,
            rollout_batches_per_epoch,
        )
        reference_metadata = {
            "reference_origin": (
                "initial_actor"
                if self.start_iter_idx == 0
                else "resume_checkpoint"
            ),
            "reference_global_batch": int(self.start_iter_idx),
            "reference_completed_epochs": int(reference_epoch),
            "reference_batch_in_epoch": int(reference_batch_in_epoch),
            "reference_is_epoch_boundary": reference_batch_in_epoch == 0,
        }

        if probe_status == 1:
            if self.rank == 0:
                assert self.noise_artifact_writer is not None
                saved_context = self.noise_artifact_writer.load_fixed_probe_context()
                actor_mean, actor_logstd = self._actor_stats_for_probe_context(
                    saved_context
                )
                self.noise_artifact_writer.save_fixed_probe_snapshot(
                    epoch=reference_epoch,
                    task_id=saved_context["task_id"],
                    reset_state_id=saved_context["reset_state_id"],
                    actor_mean=actor_mean,
                    actor_logstd=actor_logstd,
                    establish_reference=True,
                    artifact_metadata=reference_metadata,
                )
                print(
                    "[robotwin][noise-analysis] established fixed probe "
                    f"reference origin={reference_metadata['reference_origin']} "
                    f"global_batch={self.start_iter_idx} "
                    f"completed_epochs={reference_epoch} "
                    f"batch_in_epoch={reference_batch_in_epoch} "
                    f"root={self.noise_analysis_root}",
                    flush=True,
                )
            dist.barrier()
            return

        local_context = self._collect_local_fixed_probe_context()
        gathered: list[dict[str, np.ndarray] | None] | None = (
            [None] * self.world_size if self.rank == 0 else None
        )
        dist.gather_object(
            local_context,
            object_gather_list=gathered,
            dst=0,
            group=self._cpu_collective_group,
        )
        if self.rank == 0:
            assert gathered is not None
            assert self.noise_artifact_writer is not None
            rank_payloads = [payload for payload in gathered if payload is not None]
            if len(rank_payloads) != self.world_size:
                raise RuntimeError(
                    f"Collected {len(rank_payloads)} fixed-probe payloads, "
                    f"expected {self.world_size}"
                )
            task_id = np.concatenate([payload["task_id"] for payload in rank_payloads])
            reset_state_id = np.concatenate(
                [payload["reset_state_id"] for payload in rank_payloads]
            )
            state = np.concatenate([payload["state"] for payload in rank_payloads])
            order = np.lexsort((reset_state_id, task_id))
            task_id = task_id[order]
            reset_state_id = reset_state_id[order]
            state = state[order]
            expected_task_id, expected_reset_state_id = (
                self._fixed_probe_expected_identity()
            )
            if not np.array_equal(task_id, expected_task_id) or not np.array_equal(
                reset_state_id,
                expected_reset_state_id,
            ):
                raise RuntimeError(
                    "Fixed probes must cover every RoboTwin train task/seed pair "
                    "exactly once"
                )
            self.noise_artifact_writer.save_fixed_probe_context(
                task_id=task_id,
                reset_state_id=reset_state_id,
                state=state,
                pixels=None,
            )
            saved_context = self.noise_artifact_writer.load_fixed_probe_context()
            actor_mean, actor_logstd = self._actor_stats_for_probe_context(
                saved_context
            )
            self.noise_artifact_writer.save_fixed_probe_snapshot(
                epoch=reference_epoch,
                task_id=saved_context["task_id"],
                reset_state_id=saved_context["reset_state_id"],
                actor_mean=actor_mean,
                actor_logstd=actor_logstd,
                establish_reference=True,
                artifact_metadata=reference_metadata,
            )
            print(
                "[robotwin][noise-analysis] established fixed probe reference "
                f"origin={reference_metadata['reference_origin']} "
                f"global_batch={self.start_iter_idx} "
                f"completed_epochs={reference_epoch} "
                f"batch_in_epoch={reference_batch_in_epoch} "
                f"probes={state.shape[0]} root={self.noise_analysis_root}",
                flush=True,
            )
        dist.barrier()

    def _save_fixed_probe_epoch_snapshot(self, *, epoch: int) -> dict[str, float]:
        if not self.noise_analysis_enabled:
            return {}
        metrics: dict[str, float] = {}
        if self.rank == 0:
            assert self.noise_artifact_writer is not None
            context = self.noise_artifact_writer.load_fixed_probe_context()
            actor_mean, actor_logstd = self._actor_stats_for_probe_context(context)
            metrics = self.noise_artifact_writer.save_fixed_probe_snapshot(
                epoch=epoch,
                task_id=context["task_id"],
                reset_state_id=context["reset_state_id"],
                actor_mean=actor_mean,
                actor_logstd=actor_logstd,
                establish_reference=False,
            )
        dist.barrier()
        return metrics

    def _build_rollout_noise_arrays(
        self,
        episodes: list[CollectedRobotwinEpisode],
        *,
        first_global_episode_id: int,
        actor_mean: np.ndarray,
        actor_logstd: np.ndarray,
    ) -> dict[str, np.ndarray]:
        noise_rows: list[np.ndarray] = []
        task_ids: list[int] = []
        reset_state_ids: list[int] = []
        episode_ids: list[int] = []
        rollout_indices: list[int] = []
        chunk_indices: list[int] = []
        episode_lengths: list[int] = []
        relative_progress: list[float] = []
        terminal_distance: list[int] = []
        stages: list[int] = []
        successes: list[bool] = []
        rewards: list[float] = []
        returns: list[float] = []
        advantages: list[float] = []
        raw_advantages: list[float] = []
        value_targets: list[float] = []
        ppo_targets_valid: list[bool] = []
        old_logprobs: list[float] = []
        done: list[bool] = []

        for episode_offset, episode in enumerate(episodes):
            episode_length = len(episode.transitions)
            if episode_length <= 0:
                raise ValueError("Collected noise episode must not be empty")
            success = bool(episode.transitions[-1].success)
            for chunk_index, transition in enumerate(episode.transitions):
                noise_rows.append(transition.action.detach().cpu().float().numpy())
                task_ids.append(episode.task_id)
                reset_state_ids.append(episode.seed)
                episode_ids.append(first_global_episode_id + episode_offset)
                rollout_indices.append(episode.rollout_index)
                chunk_indices.append(chunk_index)
                episode_lengths.append(episode_length)
                relative_progress.append(
                    1.0
                    if episode_length == 1
                    else float(chunk_index) / float(episode_length - 1)
                )
                terminal_distance.append(episode_length - 1 - chunk_index)
                stages.append(min(2, 3 * chunk_index // episode_length))
                successes.append(success)
                rewards.append(float(transition.reward.item()))
                returns.append(float(transition.returns))
                advantages.append(float(transition.advantage))
                raw_advantages.append(float(transition.advantage_raw))
                value_targets.append(float(transition.value_target))
                ppo_targets_valid.append(self.multitask_algorithm == "ppo")
                old_logprobs.append(float(transition.old_logprob.item()))
                done.append(bool(transition.done.item()))

        noise = np.stack(noise_rows).astype(np.float32, copy=False)
        if actor_mean.shape != noise.shape or actor_logstd.shape != noise.shape:
            raise ValueError(
                "Rollout actor statistics must align with noise rows, got "
                f"noise={noise.shape}, mean={actor_mean.shape}, "
                f"logstd={actor_logstd.shape}"
            )
        return {
            "noise": noise,
            "actor_mean": actor_mean.astype(np.float32, copy=False),
            "actor_logstd": actor_logstd.astype(np.float32, copy=False),
            "task_id": np.asarray(task_ids, dtype=np.int16),
            "reset_state_id": np.asarray(reset_state_ids, dtype=np.int64),
            "episode_id": np.asarray(episode_ids, dtype=np.int64),
            "rollout_index": np.asarray(rollout_indices, dtype=np.int16),
            "chunk_index": np.asarray(chunk_indices, dtype=np.int16),
            "episode_length": np.asarray(episode_lengths, dtype=np.int16),
            "relative_progress": np.asarray(relative_progress, dtype=np.float32),
            "terminal_distance": np.asarray(terminal_distance, dtype=np.int16),
            "stage": np.asarray(stages, dtype=np.int8),
            "success": np.asarray(successes, dtype=np.bool_),
            "reward": np.asarray(rewards, dtype=np.float32),
            "return": np.asarray(returns, dtype=np.float32),
            "advantage": np.asarray(advantages, dtype=np.float32),
            "advantage_raw": np.asarray(raw_advantages, dtype=np.float32),
            "value_target": np.asarray(value_targets, dtype=np.float32),
            "ppo_target_valid": np.asarray(ppo_targets_valid, dtype=np.bool_),
            "old_logprob": np.asarray(old_logprobs, dtype=np.float32),
            "done": np.asarray(done, dtype=np.bool_),
        }

    @staticmethod
    def _episode_metrics(episodes: list[CollectedRobotwinEpisode]) -> dict[str, float]:
        total = len(episodes)
        scenario_count = len(
            {(episode.task_id, episode.seed) for episode in episodes}
        )
        successes = sum(
            int(bool(episode.transitions[-1].success)) for episode in episodes
        )
        chunks = sum(len(episode.transitions) for episode in episodes)
        return_sum = sum(
            float(transition.reward.item())
            for episode in episodes
            for transition in episode.transitions
        )
        return {
            "total_scenarios": float(scenario_count),
            "total_trajectories": float(total),
            "success_trajectories": float(successes),
            "success_rate": float(successes / total) if total else 0.0,
            "transition_count": float(chunks),
            "average_chunks_per_trajectory": float(chunks / total) if total else 0.0,
            "return_per_trajectory": float(return_sum / total) if total else 0.0,
            "task_count": float(len({episode.task_id for episode in episodes})),
            "rollouts_per_scenario_observed": (
                float(total / scenario_count) if scenario_count else 0.0
            ),
        }

    @staticmethod
    def _eval_summary_metrics(
        summaries: list[RobotwinEvalEpisodeSummary],
    ) -> dict[str, float]:
        total = len(summaries)
        scenario_count = len(
            {(summary.task_id, summary.seed) for summary in summaries}
        )
        successes = sum(int(summary.success) for summary in summaries)
        reset_failures = sum(int(summary.reset_failed) for summary in summaries)
        chunks = sum(summary.transition_count for summary in summaries)
        return_sum = sum(summary.return_sum for summary in summaries)
        return {
            "total_scenarios": float(scenario_count),
            "total_trajectories": float(total),
            "success_trajectories": float(successes),
            "success_rate": float(successes / total) if total else 0.0,
            "reset_failure_trajectories": float(reset_failures),
            "reset_failure_rate": (
                float(reset_failures / total) if total else 0.0
            ),
            "transition_count": float(chunks),
            "average_chunks_per_trajectory": float(chunks / total) if total else 0.0,
            "return_per_trajectory": float(return_sum / total) if total else 0.0,
            "task_count": float(len({summary.task_id for summary in summaries})),
            "rollouts_per_scenario_observed": (
                float(total / scenario_count) if scenario_count else 0.0
            ),
        }

    def _replay_metrics(self) -> dict[str, float]:
        metrics = {
            "replay_size": float(len(self.replay_buffer)),
            "success_replay_size": float(self.replay_buffer.success_size()),
            "failure_replay_size": float(self.replay_buffer.failure_size()),
            "success_replay_effective_size": float(
                self.replay_buffer.success_effective_size()
            ),
            "failure_replay_effective_size": float(
                self.replay_buffer.failure_effective_size()
            ),
            "recent_success": float(self.replay_buffer.recent_success_rate()),
            "replay_ready": float(
                self.replay_buffer.ready(self.local_minibatch_size)
            ),
        }
        if self.multitask_replay_mode == TASK_AWARE_REPLAY_MODE:
            replay_task_sizes = {
                task_id: {"success": sizes[0], "failure": sizes[1]}
                for task_id, sizes in self.replay_buffer.task_sizes().items()
            }
        else:
            replay_task_sizes = {
                task_id: {"success": 0, "failure": 0}
                for task_id in self.multitask_task_ids
            }
            for transition in self.replay_buffer.success_buffer.data:
                replay_task_sizes[int(transition.task_id)]["success"] += 1
            for transition in self.replay_buffer.failure_buffer.data:
                replay_task_sizes[int(transition.task_id)]["failure"] += 1
        for task_id, sizes in replay_task_sizes.items():
            metrics[f"replay_task_{task_id:02d}_success_size"] = float(
                sizes["success"]
            )
            metrics[f"replay_task_{task_id:02d}_failure_size"] = float(
                sizes["failure"]
            )
        return metrics

    def _train_metrics(
        self,
        *,
        new_transition_count: int,
        update_metrics: dict[str, float],
        pre_update_replay_metrics: dict[str, float],
    ) -> dict[str, float]:
        metrics = {
            "transition_count": float(new_transition_count),
            "replay_size": float(
                pre_update_replay_metrics.get("replay_size", 0.0)
            ),
            "success_replay_size": float(
                pre_update_replay_metrics.get("success_replay_size", 0.0)
            ),
            "failure_replay_size": float(
                pre_update_replay_metrics.get("failure_replay_size", 0.0)
            ),
            "balanced_replay_ready": float(
                pre_update_replay_metrics.get("replay_ready", 0.0)
            ),
        }
        if self.multitask_algorithm in {"awr"}:
            metrics["awr_skipped"] = float(
                update_metrics.get(
                    "awr_skipped",
                    0.0
                    if float(update_metrics.get("actor_updates", 0.0)) > 0.0
                    else 1.0,
                )
            )
        elif self.multitask_algorithm == "ppo":
            metrics.update(
                {
                    "ppo_skipped": (
                        0.0
                        if float(update_metrics.get("actor_updates", 0.0)) > 0.0
                        else 1.0
                    ),
                    "success_effective_replay_size": float(
                        pre_update_replay_metrics.get(
                            "success_replay_effective_size",
                            0.0,
                        )
                    ),
                    "failure_effective_replay_size": float(
                        pre_update_replay_metrics.get(
                            "failure_replay_effective_size",
                            0.0,
                        )
                    ),
                }
            )
        elif self.multitask_algorithm == "sac":
            metrics["sac_skipped"] = (
                0.0
                if float(update_metrics.get("critic_updates", 0.0)) > 0.0
                else 1.0
            )
        else:
            raise RuntimeError(
                f"Unsupported multitask algorithm: {self.multitask_algorithm}"
            )
        return metrics

    def _finalize_replay_update(self, metrics: dict[str, float]) -> None:
        consume_sample_metrics = getattr(
            self.replay_buffer,
            "consume_sample_metrics",
            None,
        )
        if consume_sample_metrics is not None:
            metrics.update(consume_sample_metrics())
        if (
            self.multitask_algorithm == "ppo"
            and self.multitask_replay_mode == TASK_AWARE_REPLAY_MODE
            and float(metrics.get("actor_updates", 0.0)) > 0.0
        ):
            metrics["ppo_consumed_replay_size"] = float(len(self.replay_buffer))
            metrics["ppo_consumed_success_replay_size"] = float(
                self.replay_buffer.success_size()
            )
            metrics["ppo_consumed_failure_replay_size"] = float(
                self.replay_buffer.failure_size()
            )
            self.replay_buffer.clear()
            metrics["ppo_replay_cleared"] = 1.0
        elif self.multitask_algorithm == "ppo":
            metrics["ppo_replay_cleared"] = 0.0

    def _run_centralized_update(
        self,
        new_transition_count: int,
    ) -> dict[str, float]:
        if self.rank != 0:
            return {}
        if self.multitask_algorithm in {"awr", "ppo"}:
            self.actor_updates_per_iter = _round_nonnegative_count(
                self.actor_update_ratio
                * float(new_transition_count)
                / float(self.global_minibatch_size),
                name="robotwin_multitask_actor_updates_per_iter",
                min_count=1,
            )
            self.additional_value_updates_per_iter = _round_nonnegative_count(
                self.additional_value_update_ratio
                * float(new_transition_count)
                / float(self.global_minibatch_size),
                name="robotwin_multitask_additional_value_updates_per_iter",
                min_count=0,
            )
            metrics = (
                self._run_awr_epoch()
                if self.multitask_algorithm in {"awr"}
                else self._run_ppo_epoch()
            )
            if not metrics:
                metrics.update(self._gpu_training_time_metrics([]))
            self._finalize_replay_update(metrics)
            return metrics
        if self.multitask_algorithm != "sac":
            raise RuntimeError(
                f"Unsupported multitask algorithm: {self.multitask_algorithm}"
            )

        self._reset_stream_iter_accumulators()
        self._stream_iter_local_new_chunks = float(new_transition_count)
        self._stream_iter_global_new_chunks = float(new_transition_count)
        self.streaming_critic_update_budget += (
            self.sac_utd_ratio
            * float(new_transition_count)
            / float(self.global_minibatch_size)
        )
        planned_updates = int(math.floor(self.streaming_critic_update_budget + 1.0e-9))
        if planned_updates > 0 and self._global_sac_replay_ready():
            metrics = self._run_sac_updates(planned_updates)
            actual_updates = float(metrics.get("critic_updates", 0.0))
            if actual_updates > 0.0:
                self.streaming_critic_update_budget = max(
                    0.0,
                    self.streaming_critic_update_budget - actual_updates,
                )
                self._stream_iter_update_events += 1.0
                self._record_stream_sac_metrics(metrics)
            else:
                self._stream_iter_not_ready_events += 1.0
        elif planned_updates > 0:
            self._stream_iter_not_ready_events += 1.0
        metrics = self._finalize_stream_sac_metrics()
        self._finalize_replay_update(metrics)
        return metrics

    @staticmethod
    def _module_state_tensors(module: torch.nn.Module):
        yield from module.parameters()
        yield from module.buffers()

    def _broadcast_module(self, module: torch.nn.Module | None) -> None:
        if module is None:
            return
        module = module.module if hasattr(module, "module") else module
        for tensor in self._module_state_tensors(module):
            dist.broadcast(tensor.data, src=0)

    def _broadcast_trainable_state(self) -> None:
        self._broadcast_module(getattr(self, "actor", None))
        self._broadcast_module(getattr(self, "value_net", None))
        self._broadcast_module(getattr(self, "critic", None))
        self._broadcast_module(getattr(self, "target_critic", None))
        self._broadcast_module(getattr(self, "entropy_temp", None))

    def _local_train_seed_state(self) -> dict[str, Any]:
        blacklist = getattr(self, "_train_seed_blacklist", {})
        cursors = getattr(self, "_train_seed_replacement_cursors", {})
        return {
            "blacklist": {
                int(task_id): sorted(int(seed) for seed in seeds)
                for task_id, seeds in blacklist.items()
                if seeds
            },
            "replacement_cursors": {
                int(task_id): int(cursor)
                for task_id, cursor in cursors.items()
            },
        }

    def _synchronize_train_seed_blacklist(self) -> None:
        if not dist.is_available() or not dist.is_initialized():
            return
        local_blacklist = self._local_train_seed_state()["blacklist"]
        gathered: list[dict[int, list[int]] | None] = [None] * int(self.world_size)
        dist.all_gather_object(
            gathered,
            local_blacklist,
            group=self._cpu_collective_group,
        )
        merged: dict[int, set[int]] = {}
        for rank_blacklist in gathered:
            if rank_blacklist is None:
                raise RuntimeError("RoboTwin blacklist synchronization omitted a rank")
            for task_id, seeds in rank_blacklist.items():
                merged.setdefault(int(task_id), set()).update(
                    int(seed) for seed in seeds
                )
        previous = {
            int(task_id): {int(seed) for seed in seeds}
            for task_id, seeds in getattr(self, "_train_seed_blacklist", {}).items()
        }
        self._train_seed_blacklist = merged
        added = {
            task_id: sorted(seeds - previous.get(task_id, set()))
            for task_id, seeds in merged.items()
            if seeds - previous.get(task_id, set())
        }
        if added:
            print(
                "[robotwin][multitask][seed-blacklist-sync] "
                f"rank={self.rank} added={added}",
                flush=True,
            )

    def _checkpoint_train_seed_states(self) -> list[dict[str, Any]]:
        local_state = self._local_train_seed_state()
        if not dist.is_available() or not dist.is_initialized():
            return [local_state]
        states: list[dict[str, Any] | None] = [None] * int(self.world_size)
        dist.all_gather_object(
            states,
            local_state,
            group=getattr(self, "_cpu_collective_group", None),
        )
        if any(state is None for state in states):
            raise RuntimeError("RoboTwin checkpoint omitted a rank seed state")
        return [dict(state) for state in states if state is not None]

    def _restore_local_train_seed_state(self, state: Any) -> None:
        if not isinstance(state, dict):
            raise TypeError("RoboTwin train seed state must be a mapping")
        raw_blacklist = state.get("blacklist", {})
        raw_cursors = state.get("replacement_cursors", {})
        if not isinstance(raw_blacklist, dict) or not isinstance(raw_cursors, dict):
            raise TypeError("RoboTwin train seed state fields must be mappings")
        valid_task_ids = {int(task_id) for task_id in self.train_manifest.task_ids}
        blacklist: dict[int, set[int]] = {}
        for raw_task_id, raw_seeds in raw_blacklist.items():
            task_id = int(raw_task_id)
            if task_id not in valid_task_ids or not isinstance(raw_seeds, list):
                raise ValueError("Invalid RoboTwin train seed blacklist entry")
            valid_seeds = {
                int(episode.seed)
                for episode in self.train_manifest.episodes_for_task(task_id)
            }
            seeds = {int(seed) for seed in raw_seeds}
            if not seeds.issubset(valid_seeds):
                raise ValueError(
                    "RoboTwin train seed blacklist contains seeds outside the manifest"
                )
            blacklist[task_id] = seeds
        cursors: dict[int, int] = {}
        for raw_task_id, raw_cursor in raw_cursors.items():
            task_id = int(raw_task_id)
            if task_id not in valid_task_ids:
                raise ValueError("Invalid RoboTwin train seed replacement cursor task")
            pool_size = len(self.train_manifest.episodes_for_task(task_id))
            cursor = int(raw_cursor)
            if not 0 <= cursor < pool_size:
                raise ValueError("RoboTwin train seed replacement cursor is out of range")
            cursors[task_id] = cursor
        self._train_seed_blacklist = blacklist
        self._train_seed_replacement_cursors = cursors

    def _prepare_checkpoint_boundary(self) -> int:
        discarded = int(self.replay_buffer.discard_pending())
        self._train_obs = None
        self._train_dsrl_states = None
        self._train_prefix = None
        self._train_episode_steps_by_env.zero_()
        self._checkpoint_environment_state = {
            "schema": "robotwin_multitask_manifest_checkpoint_v4",
            "train_manifest_sha256": self.train_manifest.sha256,
            "eval_manifest_sha256": self.eval_manifest.sha256,
            "schedule": self.multitask_schedule,
            "replay_mode": self.multitask_replay_mode,
            "scenarios_per_rank": self.scenarios_per_rank,
            "concurrent_scenarios_per_rank": self.concurrent_scenarios_per_rank,
            "rollouts_per_scenario": self.rollouts_per_scenario,
            "concurrent_rollouts_per_scenario": (
                self.concurrent_rollouts_per_scenario
            ),
            "train_seed_states_by_rank": self._checkpoint_train_seed_states(),
        }
        return discarded

    def _restore_checkpoint_boundary(self, environment_state: Any) -> None:
        if not isinstance(environment_state, dict):
            raise TypeError("RoboTwin multitask checkpoint environment state is invalid")
        schema = environment_state.get("schema")
        if schema not in {
            "robotwin_multitask_manifest_checkpoint_v2",
            "robotwin_multitask_manifest_checkpoint_v3",
            "robotwin_multitask_manifest_checkpoint_v4",
        }:
            raise ValueError("Unsupported RoboTwin multitask checkpoint boundary")
        if environment_state.get("train_manifest_sha256") != self.train_manifest.sha256:
            raise ValueError("RoboTwin train manifest changed since checkpoint")
        if environment_state.get("eval_manifest_sha256") != self.eval_manifest.sha256:
            raise ValueError("RoboTwin eval manifest changed since checkpoint")
        expected_contract = {
            "schedule": self.multitask_schedule,
            "replay_mode": self.multitask_replay_mode,
            "scenarios_per_rank": self.scenarios_per_rank,
            "concurrent_scenarios_per_rank": self.concurrent_scenarios_per_rank,
            "rollouts_per_scenario": self.rollouts_per_scenario,
            "concurrent_rollouts_per_scenario": (
                self.concurrent_rollouts_per_scenario
            ),
        }
        if schema == "robotwin_multitask_manifest_checkpoint_v2":
            legacy_pipeline = str(environment_state.get("data_pipeline", ""))
            try:
                schedule, replay_mode = _ROBOTWIN_V2_CHECKPOINT_CONTRACTS[
                    legacy_pipeline
                ]
            except KeyError as exc:
                raise ValueError(
                    "Unsupported legacy RoboTwin multitask data pipeline: "
                    f"{legacy_pipeline!r}"
                ) from exc
            actual_contract = {
                "schedule": schedule,
                "replay_mode": replay_mode,
                "scenarios_per_rank": environment_state.get(
                    "scenarios_per_rank"
                ),
                "concurrent_scenarios_per_rank": environment_state.get(
                    "concurrent_scenarios_per_rank"
                ),
                "rollouts_per_scenario": environment_state.get(
                    "rollouts_per_scenario"
                ),
                "concurrent_rollouts_per_scenario": environment_state.get(
                    "concurrent_rollouts_per_scenario"
                ),
            }
        else:
            actual_contract = {
                key: environment_state.get(key) for key in expected_contract
            }
        if actual_contract["concurrent_rollouts_per_scenario"] is None:
            actual_contract["concurrent_rollouts_per_scenario"] = (
                environment_state.get("rollouts_per_scenario")
            )
        if actual_contract != expected_contract:
            raise ValueError(
                "RoboTwin multitask rollout contract changed since checkpoint: "
                f"{actual_contract} != {expected_contract}"
            )
        if schema == "robotwin_multitask_manifest_checkpoint_v4":
            states = environment_state.get("train_seed_states_by_rank")
            if not isinstance(states, list) or not states:
                raise ValueError("RoboTwin checkpoint omitted train seed states")
            rank = int(getattr(self, "rank", 0))
            if rank >= len(states):
                raise ValueError(
                    "RoboTwin checkpoint train seed state count does not cover rank"
                )
            self._restore_local_train_seed_state(states[rank])
        else:
            self._train_seed_blacklist = {}
            self._train_seed_replacement_cursors = {}
        self._train_obs = None
        self._train_dsrl_states = None
        self._train_prefix = None

    def _evaluate_manifest(
        self,
        *,
        record_reset_failures: bool = False,
    ) -> dict[str, float]:
        local_summaries: list[RobotwinEvalEpisodeSummary] = []
        local_rollout_metric_state = _empty_rollout_metric_state()
        for local_block_index, block_index in enumerate(
            self.eval_plan.block_indices_for_rank(self.rank)
        ):
            block = self.eval_plan.blocks[block_index]
            pending_episodes = list(block.episodes)
            while pending_episodes:
                pending_block = RobotwinTaskBlock(
                    task_id=block.task_id,
                    task_name=block.task_name,
                    episodes=tuple(pending_episodes),
                )
                assignment = RobotwinScenarioAssignment(
                    epoch=0,
                    rollout_batch_in_epoch=local_block_index,
                    blocks=(pending_block,),
                )
                try:
                    local_episodes, block_rollout_metric_state = (
                        self._collect_assignment(
                            assignment,
                            deterministic=True,
                            eval_mode=True,
                        )
                    )
                    _merge_rollout_metric_state(
                        local_rollout_metric_state,
                        block_rollout_metric_state,
                    )
                except RobotwinResetSeedExhaustedError as exc:
                    if not record_reset_failures:
                        raise
                    matching_indices = [
                        index
                        for index, episode in enumerate(pending_episodes)
                        if episode.seed == exc.seed
                    ]
                    if exc.task_name != block.task_name or len(matching_indices) != 1:
                        raise RuntimeError(
                            "RoboTwin eval reset failure did not identify exactly one "
                            "pending manifest scenario: "
                            f"task={exc.task_name} seed={exc.seed} "
                            f"block_task={block.task_name} matches={matching_indices}"
                        ) from exc
                    failed_episode = pending_episodes.pop(matching_indices[0])
                    local_summaries.append(
                        RobotwinEvalEpisodeSummary(
                            task_id=failed_episode.task_id,
                            seed=failed_episode.seed,
                            success=False,
                            transition_count=0,
                            return_sum=0.0,
                            reset_failed=True,
                        )
                    )
                    print(
                        "[robotwin][multitask][eval-reset-failure] "
                        f"rank={self.rank} "
                        f"task={failed_episode.task_id}:{failed_episode.task_name} "
                        f"seed={failed_episode.seed} env_index={exc.env_index} "
                        f"actor_lifetimes={exc.actor_rebuild_attempts + 1} "
                        "action=record_failure_and_continue",
                        flush=True,
                    )
                    continue
                local_summaries.extend(
                    RobotwinEvalEpisodeSummary(
                        task_id=episode.task_id,
                        seed=episode.seed,
                        success=bool(episode.transitions[-1].success),
                        transition_count=len(episode.transitions),
                        return_sum=sum(
                            float(transition.reward.item())
                            for transition in episode.transitions
                        ),
                    )
                    for episode in local_episodes
                )
                break
        all_summaries = self._gather_eval_summaries(local_summaries)
        rollout_metric_state = self._gather_rollout_metric_state(
            local_rollout_metric_state
        )
        metrics: dict[str, float] = {}
        coverage_error: str | None = None
        if self.rank == 0:
            expected = sorted(
                (episode.task_id, episode.seed)
                for episode in self.eval_manifest.episodes
            )
            actual = sorted(
                (summary.task_id, summary.seed) for summary in all_summaries
            )
            if actual != expected:
                coverage_error = (
                    "Training-time RoboTwin evaluation did not exactly cover the "
                    "eval manifest"
                )
            else:
                overall = self._eval_summary_metrics(all_summaries)
                if (
                    float(rollout_metric_state.get("total_trajectories", 0.0))
                    <= 0.0
                    and all_summaries
                ):
                    fallback_step_count = float(
                        sum(summary.transition_count for summary in all_summaries)
                        * int(getattr(self, "num_execute_steps", 1))
                    )
                    rollout_metric_state.update(
                        {
                            "return_sum": float(
                                sum(summary.return_sum for summary in all_summaries)
                            ),
                            "env_step_count": fallback_step_count,
                            "completed_length_sum": fallback_step_count,
                        }
                    )
                overall.update(
                    _rollout_metrics_from_state(
                        rollout_metric_state,
                        total_trajectories=overall["total_trajectories"],
                        success_trajectories=overall["success_trajectories"],
                    )
                )
                metrics.update(
                    {f"eval/{key}": value for key, value in overall.items()}
                )
                for task_id in self.eval_manifest.task_ids:
                    task_summaries = [
                        summary
                        for summary in all_summaries
                        if summary.task_id == task_id
                    ]
                    task_metrics = self._eval_summary_metrics(task_summaries)
                    for key, value in task_metrics.items():
                        metrics[f"eval/task_{task_id:02d}_{key}"] = value
        payload: list[Any] = [
            {"coverage_error": coverage_error, "metrics": metrics}
            if self.rank == 0
            else None
        ]
        dist.broadcast_object_list(payload, src=0, group=self._cpu_collective_group)
        result = payload[0]
        if not isinstance(result, dict):
            raise TypeError("RoboTwin eval metric broadcast is invalid")
        if result.get("coverage_error") is not None:
            raise RuntimeError(str(result["coverage_error"]))
        broadcast_metrics = result.get("metrics")
        if not isinstance(broadcast_metrics, dict):
            raise TypeError("RoboTwin eval metrics are invalid")
        return dict(broadcast_metrics)

    @staticmethod
    def _console_update_metric_summary(metrics: dict[str, float]) -> str:
        metric_keys = (
            "actor_loss",
            "ppo_loss",
            "critic_loss",
            "value_loss",
            "entropy",
            "actor_entropy",
            "approx_kl",
            "alpha",
            "actor_updates",
            "value_updates",
            "critic_updates",
            "alpha_updates",
        )
        count_keys = {
            "actor_updates",
            "value_updates",
            "critic_updates",
            "alpha_updates",
        }
        fields = []
        for key in metric_keys:
            if key not in metrics:
                continue
            value = float(metrics[key])
            fields.append(
                f"{key}={value:.0f}" if key in count_keys else f"{key}={value:.6f}"
            )
        return " ".join(fields)

    @staticmethod
    def _console_eval_task_summary(
        metrics: dict[str, float],
        task_ids: tuple[int, ...],
    ) -> str:
        return ",".join(
            f"{task_id}:{metrics[f'eval/task_{task_id:02d}_success_rate']:.4f}"
            for task_id in task_ids
        )

    def _console_rollout_schedule_summary(self, iter_idx: int) -> str:
        estimated_loads = self.scenario_scheduler.estimated_batch_chunk_rounds(
            iter_idx
        )
        rank_summaries = []
        for rank, estimated_load in enumerate(estimated_loads):
            assignment = self.scenario_scheduler.assignment(iter_idx, rank)
            task_counts = ",".join(
                f"{block.task_id}x{len(block.episodes)}"
                for block in assignment.blocks
            )
            rank_summaries.append(
                f"r{rank}={estimated_load}c/"
                f"{assignment.num_scenarios}s/"
                f"{len(assignment.blocks)}b[{task_counts}]"
            )
        return " ".join(rank_summaries)

    def run(self) -> None:
        self._initialize_metric_logger(self.start_iter_idx)
        if self.multitask_algorithm == "sac":
            self._set_sac_noise_action_epoch(
                self.start_iter_idx
                // self.scenario_scheduler.rollout_batches_per_epoch
            )
        if self.only_eval:
            eval_metrics = self._evaluate_manifest()
            if self.rank == 0:
                assert self.metric_logger is not None
                self.metric_logger.log(eval_metrics, step=self.start_iter_idx)
                self.metric_logger.finish()
            dist.barrier()
            dist.destroy_process_group()
            return

        self._initialize_fixed_noise_probes()
        for iter_idx in range(self.start_iter_idx, self.max_iters):
            assignment = self.scenario_scheduler.assignment(iter_idx, self.rank)
            if self.multitask_algorithm == "sac":
                self._set_sac_noise_action_epoch(assignment.epoch)
            if self.rank == 0 and bool(
                self.multitask_cfg.get("log_rollout_groups", True)
            ):
                print(
                    "[robotwin][multitask][rollout-schedule] "
                    f"global_batch={iter_idx + 1}/{self.max_iters} "
                    f"epoch={assignment.epoch + 1}/"
                    f"{self.scenario_scheduler.epochs} "
                    f"batch={assignment.rollout_batch_in_epoch + 1}/"
                    f"{self.scenario_scheduler.rollout_batches_per_epoch} "
                    f"schedule={self.multitask_schedule} "
                    f"replay_mode={self.multitask_replay_mode} "
                    "advantage_normalization="
                    f"{self.multitask_advantage_normalization_mode} "
                    "estimated_chunk_rounds="
                    f"{self._console_rollout_schedule_summary(iter_idx)}",
                    flush=True,
                )
            local_episodes, local_rollout_metric_state = self._collect_assignment(
                assignment,
                deterministic=False,
                eval_mode=False,
            )
            self._synchronize_train_seed_blacklist()
            global_episodes = self._gather_episodes(local_episodes)
            rollout_metric_state = self._gather_rollout_metric_state(
                local_rollout_metric_state
            )
            first_global_episode_id = (
                iter_idx
                * self.world_size
                * self.scenarios_per_rank
                * self.rollouts_per_scenario
            )
            rollout_actor_mean: np.ndarray | None = None
            rollout_actor_logstd: np.ndarray | None = None
            if self.rank == 0 and self.noise_analysis_enabled:
                rollout_actor_mean, rollout_actor_logstd = (
                    self._actor_stats_for_transitions(global_episodes)
                )
            new_transition_count = self._ingest_episodes(global_episodes)
            rollout_metrics: dict[str, float] = {}
            pre_update_replay_metrics: dict[str, float] = {}
            if self.rank == 0:
                rollout_metrics.update(self._episode_metrics(global_episodes))
                rollout_metrics.update(
                    _rollout_metrics_from_state(rollout_metric_state)
                )
                pre_update_replay_metrics = self._replay_metrics()
                rollout_metrics["recent_success"] = float(
                    pre_update_replay_metrics["recent_success"]
                )
                if global_episodes:
                    rollout_metrics["noise_latent_abs_max"] = max(
                        float(transition.action.abs().max().item())
                        for episode in global_episodes
                        for transition in episode.transitions
                    )

            epoch = assignment.epoch
            batch_in_epoch = assignment.rollout_batch_in_epoch + 1
            if self.rank == 0:
                print(
                    "[robotwin][multitask][train-update-start] "
                    f"algorithm={self.multitask_algorithm} "
                    f"global_batch={iter_idx + 1}/{self.max_iters} "
                    f"epoch={epoch + 1}/{self.scenario_scheduler.epochs} "
                    f"batch={batch_in_epoch}/"
                    f"{self.scenario_scheduler.rollout_batches_per_epoch} "
                    f"new_chunks={new_transition_count} "
                    f"replay={len(self.replay_buffer)} "
                    f"success_buf={self.replay_buffer.success_size()} "
                    f"failure_buf={self.replay_buffer.failure_size()} "
                    f"replay_ready="
                    f"{int(self.replay_buffer.ready(self.local_minibatch_size))}",
                    flush=True,
                )
            update_started_at = time.monotonic()
            update_metrics = self._run_centralized_update(new_transition_count)
            update_elapsed_sec = time.monotonic() - update_started_at
            if self.rank == 0:
                update_summary = self._console_update_metric_summary(update_metrics)
                print(
                    "[robotwin][multitask][train-update-result] "
                    f"algorithm={self.multitask_algorithm} "
                    f"global_batch={iter_idx + 1}/{self.max_iters} "
                    f"epoch={epoch + 1}/{self.scenario_scheduler.epochs} "
                    f"batch={batch_in_epoch}/"
                    f"{self.scenario_scheduler.rollout_batches_per_epoch} "
                    f"status={'updated' if update_metrics else 'skipped'} "
                    f"elapsed_sec={update_elapsed_sec:.1f}"
                    f"{' ' + update_summary if update_summary else ''}",
                    flush=True,
                )
            self._broadcast_trainable_state()

            epoch_finished = (
                batch_in_epoch == self.scenario_scheduler.rollout_batches_per_epoch
            )
            noise_analysis_metrics: dict[str, float] = {}
            if self.rank == 0 and self.noise_analysis_enabled:
                assert self.noise_artifact_writer is not None
                assert rollout_actor_mean is not None
                assert rollout_actor_logstd is not None
                rollout_arrays = self._build_rollout_noise_arrays(
                    global_episodes,
                    first_global_episode_id=first_global_episode_id,
                    actor_mean=rollout_actor_mean,
                    actor_logstd=rollout_actor_logstd,
                )
                artifact_metadata: dict[str, Any] | None = None
                if self.multitask_algorithm in {"awr"}:
                    rollout_arrays.update(
                        self._compute_awr_rollout_diagnostics(global_episodes)
                    )
                    artifact_metadata = {
                        "awr_diagnostic_phase": (
                            "after_update_stage_value_on_new_rollout"
                        ),
                        "awr_update_applied": bool(
                            update_metrics.get("actor_updates", 0.0) > 0.0
                        ),
                        "awr_diagnostic_population": "full_new_rollout_batch",
                        "awr_diagnostic_normalization_scope": (
                            self.advantage_normalization_mode
                        ),
                        "awr_diagnostic_weight_source": (
                            "normalized_advantage"
                            if self.advantage_normalization_mode
                            != RAW_ADVANTAGE_NORMALIZATION
                            else "raw_advantage"
                        ),
                        "awr_loss_mode": self.awr_loss_mode,
                        "awr_beta": float(self.awr_beta),
                    }
                noise_analysis_metrics.update(
                    self.noise_artifact_writer.save_rollout_batch(
                        epoch=epoch + 1,
                        batch_in_epoch=batch_in_epoch,
                        global_batch=iter_idx + 1,
                        arrays=rollout_arrays,
                        artifact_metadata=artifact_metadata,
                    )
                )

            if epoch_finished and self.noise_analysis_enabled:
                if self.rank == 0:
                    assert self.noise_artifact_writer is not None
                    noise_analysis_metrics.update(
                        self.noise_artifact_writer.save_epoch_summary(epoch=epoch + 1)
                    )
                noise_analysis_metrics.update(
                    self._save_fixed_probe_epoch_snapshot(epoch=epoch + 1)
                )
            eval_due = self._epoch_interval_due(
                epoch=epoch,
                epoch_finished=epoch_finished,
                interval_epochs=self.eval_interval_epochs,
            )
            save_reasons = self._checkpoint_save_reasons(
                epoch=epoch,
                epoch_finished=epoch_finished,
                save_interval_epochs=self.save_interval_epochs,
                eval_due=eval_due,
                final_iteration=iter_idx + 1 == self.max_iters,
            )
            if save_reasons:
                self._save_checkpoint(
                    iter_idx=iter_idx,
                    save_reason="+".join(save_reasons),
                )

            eval_metrics: dict[str, float] = {}
            if eval_due:
                if self.rank == 0:
                    print(
                        "[robotwin][multitask][eval-start] "
                        f"epoch={epoch + 1}/{self.scenario_scheduler.epochs} "
                        f"global_batch={iter_idx + 1}/{self.max_iters} "
                        f"scenarios={len(self.eval_manifest.episodes)} "
                        f"blocks={self.eval_plan.total_blocks} "
                        f"logical_rounds={self.eval_plan.logical_rounds} "
                        f"scenarios_per_rank={self.eval_scenarios_per_rank}",
                        flush=True,
                    )
                eval_started_at = time.monotonic()
                eval_metrics = self._evaluate_manifest(record_reset_failures=True)
                eval_elapsed_sec = time.monotonic() - eval_started_at
                if self.rank == 0:
                    task_summary = self._console_eval_task_summary(
                        eval_metrics,
                        self.eval_manifest.task_ids,
                    )
                    eval_trajectories = eval_metrics["eval/total_trajectories"]
                    eval_successes = eval_metrics["eval/success_trajectories"]
                    eval_reset_failures = eval_metrics[
                        "eval/reset_failure_trajectories"
                    ]
                    print(
                        "[robotwin][multitask][eval-result] "
                        f"epoch={epoch + 1}/{self.scenario_scheduler.epochs} "
                        f"global_batch={iter_idx + 1}/{self.max_iters} "
                        f"success_rate={eval_metrics['eval/success_rate']:.4f} "
                        f"success={eval_successes:.0f}/{eval_trajectories:.0f} "
                        f"reset_failures={eval_reset_failures:.0f} "
                        f"elapsed_sec={eval_elapsed_sec:.1f} "
                        f"task_success={task_summary}",
                        flush=True,
                    )

            if self.rank == 0:
                assert self.metric_logger is not None
                post_update_replay_metrics = self._replay_metrics()
                metrics = {
                    f"rollout/{key}": value for key, value in rollout_metrics.items()
                }
                for task_id in self.multitask_task_ids:
                    task_metrics = self._episode_metrics(
                        [
                            episode
                            for episode in global_episodes
                            if episode.task_id == task_id
                        ]
                    )
                    metrics.update(
                        {
                            f"rollout/task_{task_id:02d}_{key}": value
                            for key, value in task_metrics.items()
                        }
                    )
                metrics.update(
                    {f"train/{key}": value for key, value in update_metrics.items()}
                )
                metrics.update(eval_metrics)
                metrics.update(noise_analysis_metrics)
                metrics.update(
                    {
                        "train/new_transition_count": float(new_transition_count),
                        "train/global_rollout_batch": float(iter_idx + 1),
                        "train/epoch": float(epoch + 1),
                        "train/rollout_batch_in_epoch": float(
                            batch_in_epoch
                        ),
                        "train/epoch_progress": float(epoch)
                        + float(batch_in_epoch)
                        / float(
                            self.scenario_scheduler.rollout_batches_per_epoch
                        ),
                    }
                )
                metrics.update(
                    {
                        f"train/{key}": value
                        for key, value in post_update_replay_metrics.items()
                    }
                )
                metrics.update(
                    {
                        f"train/pre_update_{key}": value
                        for key, value in pre_update_replay_metrics.items()
                    }
                )
                metrics.update(
                    {
                        f"train/post_update_{key}": value
                        for key, value in post_update_replay_metrics.items()
                    }
                )
                metrics.update(
                    {
                        f"train/{key}": value
                        for key, value in self._train_metrics(
                            new_transition_count=new_transition_count,
                            update_metrics=update_metrics,
                            pre_update_replay_metrics=(
                                pre_update_replay_metrics
                            ),
                        ).items()
                    }
                )
                self.metric_logger.log(metrics, step=iter_idx)
                print(
                    "[robotwin][multitask][global-batch] "
                    f"algorithm={self.multitask_algorithm} "
                    f"schedule={self.multitask_schedule} "
                    f"replay_mode={self.multitask_replay_mode} "
                    f"global_batch={iter_idx + 1}/{self.max_iters} "
                    f"epoch={epoch + 1}/{self.scenario_scheduler.epochs} "
                    f"batch={batch_in_epoch}/"
                    f"{self.scenario_scheduler.rollout_batches_per_epoch} "
                    f"scenarios={rollout_metrics.get('total_scenarios', 0):.0f} "
                    f"trajectories={rollout_metrics.get('total_trajectories', 0):.0f} "
                    f"success={rollout_metrics.get('success_rate', 0.0):.4f} "
                    f"new_chunks={new_transition_count} "
                    f"success_buf={self.replay_buffer.success_size()} "
                    f"failure_buf={self.replay_buffer.failure_size()} "
                    f"success_effective="
                    f"{self.replay_buffer.success_effective_size()} "
                    f"failure_effective="
                    f"{self.replay_buffer.failure_effective_size()} "
                    f"recent_success="
                    f"{self.replay_buffer.recent_success_rate():.4f}",
                    flush=True,
                )

        dist.barrier()
        if self.rank == 0:
            assert self.metric_logger is not None
            self.metric_logger.finish()
        dist.destroy_process_group()

    @staticmethod
    def _epoch_interval_due(
        *,
        epoch: int,
        epoch_finished: bool,
        interval_epochs: int,
    ) -> bool:
        return (
            bool(epoch_finished)
            and int(interval_epochs) > 0
            and (int(epoch) + 1) % int(interval_epochs) == 0
        )

    @classmethod
    def _checkpoint_save_reasons(
        cls,
        *,
        epoch: int,
        epoch_finished: bool,
        save_interval_epochs: int,
        eval_due: bool,
        final_iteration: bool,
    ) -> tuple[str, ...]:
        reasons: list[str] = []
        if cls._epoch_interval_due(
            epoch=epoch,
            epoch_finished=epoch_finished,
            interval_epochs=save_interval_epochs,
        ):
            reasons.append("interval")
        if eval_due:
            reasons.append("pre_eval")
        if final_iteration:
            reasons.append("final")
        return tuple(reasons)


class RobotwinDSRLMultitaskAWRTrainer(
    RobotwinMultitaskActorLearnerMixin,
    DSRLAWRTrainer,
):
    multitask_algorithm = "awr"


class RobotwinDSRLMultitaskPPOTrainer(
    RobotwinMultitaskActorLearnerMixin,
    DSRLPPOTrainer,
):
    multitask_algorithm = "ppo"


class RobotwinDSRLMultitaskSACTrainer(
    RobotwinMultitaskActorLearnerMixin,
    DSRLSACTrainer,
):
    multitask_algorithm = "sac"


__all__ = [
    "CollectedRobotwinEpisode",
    "GLOBAL_REPLAY_MODE",
    "HORIZON_BALANCED_SCHEDULE",
    "MIXED_TASK_SCHEDULE",
    "ROBOTWIN_MULTITASK_REPLAY_MODES",
    "ROBOTWIN_MULTITASK_SCHEDULES",
    "RobotwinDSRLMultitaskAWRTrainer",
    "RobotwinDSRLMultitaskPPOTrainer",
    "RobotwinDSRLMultitaskSACTrainer",
    "RobotwinManifestScheduler",
    "RobotwinScenarioAssignment",
    "RobotwinTaskBlock",
    "TASK_AWARE_REPLAY_MODE",
    "TASK_BLOCKED_SCHEDULE",
    "_default_advantage_normalization_mode",
    "_resolve_multitask_schedule_and_replay",
]
