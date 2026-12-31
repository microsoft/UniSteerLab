# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified for the NSL release.

from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import DictConfig, OmegaConf

from src.runners.dsrl_awr import LiberoDSRLAWRTrainer
from src.runners.dsrl_awr_loss import (
    compute_awr_active_mask,
)
from src.runners.dsrl_base import (
    GPU_TRAINING_TIME_SEMANTICS,
    _round_nonnegative_count,
)
from src.runners.dsrl_ppo import (
    PPO_FRESH_ON_POLICY,
    LiberoDSRLPPOTrainer,
)
from src.runners.dsrl_replay import (
    CompletedTrajectoryReplayBuffer,
    SuccessFailureReplayBuffer,
    SuccessFailureSACReplayBuffer,
    TaskAwareSuccessFailureReplayBuffer,
    TaskAwareSuccessFailureSACReplayBuffer,
    Transition,
    UniformCompletedReplayBuffer,
    resolve_replay_capacity,
)
from src.runners.dsrl_sac import LiberoDSRLSACTrainer
from src.runners.dsrl_value import predict_values
from src.utils.container_resource_monitor import ContainerResourceMonitor
from src.utils.noise_distribution_logging import NoiseDistributionArtifactWriter
from src.utils.reset_id_logging import (
    ParallelEnvResetIdLogger,
    ParallelEnvTrajectoryOutcomeLogger,
)

TASK_BLOCKED_GLOBAL_SPLIT = "task_blocked_global_split"
MIXED_TASK_TASK_AWARE_SPLIT = "mixed_task_task_aware_split"
MIXED_TASK_TASK_AWARE_EMPIRICAL = "mixed_task_task_aware_empirical"
TASK_BLOCKED_GLOBAL_UNIFORM = "task_blocked_global_uniform"
MULTITASK_DATA_PIPELINES = {
    MIXED_TASK_TASK_AWARE_EMPIRICAL,
    TASK_BLOCKED_GLOBAL_UNIFORM,
    TASK_BLOCKED_GLOBAL_SPLIT,
    MIXED_TASK_TASK_AWARE_SPLIT,
}


def _atomic_publish_payload(
    output_path: Path,
    payload: bytes,
    *,
    local_prefix: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    local_fd, local_name = tempfile.mkstemp(prefix=local_prefix)
    local_path = Path(local_name)
    publish_path = output_path.with_name(
        f".{output_path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex}"
    )
    try:
        with os.fdopen(local_fd, "wb") as file_obj:
            file_obj.write(payload)
            file_obj.flush()
            os.fsync(file_obj.fileno())
        shutil.copyfile(local_path, publish_path)
        if publish_path.read_bytes() != payload:
            raise OSError(f"Published payload verification failed: {publish_path}")
        os.replace(publish_path, output_path)
    finally:
        local_path.unlink(missing_ok=True)
        publish_path.unlink(missing_ok=True)


@dataclass(frozen=True)
class TaskScenarioBlock:
    task_id: int
    reset_state_ids: tuple[int, ...]


@dataclass(frozen=True)
class ScenarioAssignment:
    epoch: int
    rollout_batch_in_epoch: int
    blocks: tuple[TaskScenarioBlock, ...]

    @property
    def num_scenarios(self) -> int:
        return sum(len(block.reset_state_ids) for block in self.blocks)


@dataclass(frozen=True)
class CollectedEpisode:
    task_id: int
    reset_state_id: int
    rollout_index: int
    transitions: tuple[Transition, ...]


class Libero10ScenarioScheduler:
    """Deterministic full-coverage LIBERO-10 actor-learner schedule."""

    def __init__(
        self,
        *,
        task_ids: tuple[int, ...],
        num_initial_states: int,
        scenarios_per_rank: int,
        world_size: int,
        epochs: int,
        seed: int,
    ) -> None:
        if len(task_ids) == 0:
            raise ValueError("task_ids must not be empty")
        if len(set(task_ids)) != len(task_ids):
            raise ValueError(f"task_ids must be unique, got {task_ids}")
        if any(task_id < 0 for task_id in task_ids):
            raise ValueError(f"task_ids must be non-negative, got {task_ids}")
        if num_initial_states <= 0:
            raise ValueError("num_initial_states must be > 0")
        if scenarios_per_rank <= 0:
            raise ValueError("scenarios_per_rank must be > 0")
        if world_size <= 0:
            raise ValueError("world_size must be > 0")
        if epochs <= 0:
            raise ValueError("epochs must be > 0")

        self.task_ids = task_ids
        self.num_initial_states = int(num_initial_states)
        self.scenarios_per_rank = int(scenarios_per_rank)
        self.world_size = int(world_size)
        self.epochs = int(epochs)
        self.seed = int(seed)
        self.total_scenarios = len(task_ids) * self.num_initial_states
        self.max_scenarios_per_rollout_batch = self.world_size * self.scenarios_per_rank
        self.rollout_batches_per_epoch = math.ceil(
            self.total_scenarios / self.max_scenarios_per_rollout_batch
        )
        self.max_iters = self.epochs * self.rollout_batches_per_epoch

    @staticmethod
    def _group_task_blocks(
        scenarios: list[tuple[int, int]],
    ) -> tuple[TaskScenarioBlock, ...]:
        blocks: list[TaskScenarioBlock] = []
        for task_id, reset_state_id in scenarios:
            if blocks and blocks[-1].task_id == task_id:
                previous = blocks[-1]
                blocks[-1] = TaskScenarioBlock(
                    task_id=task_id,
                    reset_state_ids=previous.reset_state_ids + (reset_state_id,),
                )
            else:
                blocks.append(
                    TaskScenarioBlock(
                        task_id=task_id,
                        reset_state_ids=(reset_state_id,),
                    )
                )
        return tuple(blocks)

    def _epoch_assignments(self, epoch: int) -> list[ScenarioAssignment]:
        if epoch < 0 or epoch >= self.epochs:
            raise ValueError(f"epoch must be in [0, {self.epochs}), got {epoch}")
        epoch_rng = np.random.default_rng(self.seed + epoch * 1_000_003 + 17)
        task_order = epoch_rng.permutation(self.task_ids)
        epoch_scenarios: list[tuple[int, int]] = []
        for task_id_value in task_order:
            task_id = int(task_id_value)
            task_rng = np.random.default_rng(
                self.seed + epoch * 1009 + task_id * 100_003
            )
            epoch_scenarios.extend(
                (task_id, int(reset_state_id))
                for reset_state_id in task_rng.permutation(self.num_initial_states)
            )

        assignments: list[ScenarioAssignment] = []
        for rollout_batch in range(self.rollout_batches_per_epoch):
            batch_begin = rollout_batch * self.max_scenarios_per_rollout_batch
            batch_end = min(
                batch_begin + self.max_scenarios_per_rollout_batch,
                self.total_scenarios,
            )
            batch_scenarios = epoch_scenarios[batch_begin:batch_end]
            base_count, extra_count = divmod(len(batch_scenarios), self.world_size)
            logical_rank_order = epoch_rng.permutation(self.world_size)
            cursor = 0
            batch_assignments: list[ScenarioAssignment | None] = [
                None
            ] * self.world_size
            for logical_rank, rank_value in enumerate(logical_rank_order):
                rank = int(rank_value)
                scenario_count = base_count + int(logical_rank < extra_count)
                rank_scenarios = batch_scenarios[cursor : cursor + scenario_count]
                cursor += scenario_count
                if not rank_scenarios:
                    raise RuntimeError(
                        "each rollout rank must receive at least one scenario; "
                        f"batch={rollout_batch} rank={rank}"
                    )
                batch_assignments[rank] = ScenarioAssignment(
                    epoch=epoch,
                    rollout_batch_in_epoch=rollout_batch,
                    blocks=self._group_task_blocks(rank_scenarios),
                )
            if cursor != len(batch_scenarios):
                raise RuntimeError(
                    f"assigned {cursor} scenarios, expected {len(batch_scenarios)}"
                )
            if any(assignment is None for assignment in batch_assignments):
                raise RuntimeError(
                    f"rollout batch {rollout_batch} has an unassigned rank"
                )
            assignments.extend(
                assignment for assignment in batch_assignments if assignment is not None
            )
        return assignments

    def assignment(self, iter_idx: int, rank: int) -> ScenarioAssignment:
        if iter_idx < 0 or iter_idx >= self.max_iters:
            raise ValueError(
                f"iter_idx must be in [0, {self.max_iters}), got {iter_idx}"
            )
        if rank < 0 or rank >= self.world_size:
            raise ValueError(f"rank must be in [0, {self.world_size}), got {rank}")
        epoch, rollout_batch_in_epoch = divmod(iter_idx, self.rollout_batches_per_epoch)
        assignment_index = rollout_batch_in_epoch * self.world_size + rank
        return self._epoch_assignments(epoch)[assignment_index]


class Libero10MixedTaskScenarioScheduler(Libero10ScenarioScheduler):
    """Balanced 64-scenario batches with at most two task blocks per rank."""

    _FULL_BATCH_TEMPLATE = (
        ((0, 7), (1, 1)),
        ((1, 6), (2, 2)),
        ((2, 5), (3, 3)),
        ((3, 4), (4, 4)),
        ((4, 2), (5, 6)),
        ((6, 6), (7, 2)),
        ((7, 4), (8, 4)),
        ((8, 2), (9, 6)),
    )
    _FINAL_BATCH_TEMPLATE = (
        ((0, 6), (1, 1)),
        ((1, 5), (2, 2)),
        ((2, 3), (3, 4)),
        ((3, 1), (4, 5)),
        ((5, 5), (6, 1)),
        ((6, 4), (7, 2)),
        ((7, 3), (8, 4)),
        ((8, 1), (9, 5)),
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        expected = {
            "task_ids": tuple(range(10)),
            "num_initial_states": 50,
            "scenarios_per_rank": 8,
            "world_size": 8,
            "rollout_batches_per_epoch": 8,
        }
        actual = {
            "task_ids": self.task_ids,
            "num_initial_states": self.num_initial_states,
            "scenarios_per_rank": self.scenarios_per_rank,
            "world_size": self.world_size,
            "rollout_batches_per_epoch": self.rollout_batches_per_epoch,
        }
        if actual != expected:
            raise ValueError(
                "mixed-task scheduler is defined for the LIBERO-10 500-scenario, "
                f"8-rank schedule; expected={expected}, got={actual}"
            )

    def _pack_batch(
        self,
        *,
        epoch: int,
        rollout_batch: int,
        task_order: tuple[int, ...],
        batch_scenarios: list[tuple[int, int]],
        epoch_rng: np.random.Generator,
    ) -> list[ScenarioAssignment]:
        scenarios_by_task = {task_id: [] for task_id in self.task_ids}
        for task_id, reset_state_id in batch_scenarios:
            scenarios_by_task[task_id].append(reset_state_id)

        if len(batch_scenarios) == 64:
            high_count, low_count = 7, 6
            expected_high_tasks = 4
            template = self._FULL_BATCH_TEMPLATE
        elif len(batch_scenarios) == 52:
            high_count, low_count = 6, 5
            expected_high_tasks = 2
            template = self._FINAL_BATCH_TEMPLATE
        else:
            raise ValueError(
                f"mixed-task rollout batch must contain 64 or 52 scenarios, got {len(batch_scenarios)}"
            )

        high_tasks = tuple(
            task_id
            for task_id in task_order
            if len(scenarios_by_task[task_id]) == high_count
        )
        low_tasks = tuple(
            task_id
            for task_id in task_order
            if len(scenarios_by_task[task_id]) == low_count
        )
        if (
            len(high_tasks) != expected_high_tasks
            or len(low_tasks) != 10 - expected_high_tasks
        ):
            counts = {
                task_id: len(scenarios_by_task[task_id]) for task_id in self.task_ids
            }
            raise RuntimeError(
                "mixed-task batch does not have the required balanced task quotas: "
                f"counts={counts}"
            )
        ordered_tasks = high_tasks + low_tasks
        task_cursors = dict.fromkeys(self.task_ids, 0)
        logical_assignments: list[ScenarioAssignment] = []
        for rank_template in template:
            blocks: list[TaskScenarioBlock] = []
            for task_position, amount in rank_template:
                task_id = ordered_tasks[task_position]
                begin = task_cursors[task_id]
                end = begin + amount
                reset_state_ids = tuple(scenarios_by_task[task_id][begin:end])
                if len(reset_state_ids) != amount:
                    raise RuntimeError(
                        f"task {task_id} packing requested {amount} scenarios, got {len(reset_state_ids)}"
                    )
                blocks.append(
                    TaskScenarioBlock(
                        task_id=task_id,
                        reset_state_ids=reset_state_ids,
                    )
                )
                task_cursors[task_id] = end
            logical_assignments.append(
                ScenarioAssignment(
                    epoch=epoch,
                    rollout_batch_in_epoch=rollout_batch,
                    blocks=tuple(blocks),
                )
            )

        for task_id in self.task_ids:
            if task_cursors[task_id] != len(scenarios_by_task[task_id]):
                raise RuntimeError(
                    f"task {task_id} packed {task_cursors[task_id]} of "
                    f"{len(scenarios_by_task[task_id])} scenarios"
                )
        if any(
            assignment.num_scenarios > self.scenarios_per_rank
            or len(assignment.blocks) > 2
            for assignment in logical_assignments
        ):
            raise RuntimeError("mixed-task rank packing violated rank capacity")

        rank_order = [int(value) for value in epoch_rng.permutation(self.world_size)]
        physical_assignments: list[ScenarioAssignment | None] = [None] * self.world_size
        for logical_rank, physical_rank in enumerate(rank_order):
            physical_assignments[physical_rank] = logical_assignments[logical_rank]
        if any(assignment is None for assignment in physical_assignments):
            raise RuntimeError("mixed-task rank packing left an unassigned rank")
        return [
            assignment for assignment in physical_assignments if assignment is not None
        ]

    def _epoch_assignments(self, epoch: int) -> list[ScenarioAssignment]:
        if epoch < 0 or epoch >= self.epochs:
            raise ValueError(f"epoch must be in [0, {self.epochs}), got {epoch}")
        epoch_rng = np.random.default_rng(self.seed + epoch * 1_000_003 + 17)
        task_order = tuple(int(value) for value in epoch_rng.permutation(self.task_ids))
        reset_orders = {
            task_id: tuple(
                int(value)
                for value in np.random.default_rng(
                    self.seed + epoch * 1009 + task_id * 100_003
                ).permutation(self.num_initial_states)
            )
            for task_id in self.task_ids
        }
        epoch_scenarios = [
            (task_id, reset_orders[task_id][state_round])
            for state_round in range(self.num_initial_states)
            for task_id in task_order
        ]

        assignments: list[ScenarioAssignment] = []
        for rollout_batch in range(self.rollout_batches_per_epoch):
            batch_begin = rollout_batch * self.max_scenarios_per_rollout_batch
            batch_end = min(
                batch_begin + self.max_scenarios_per_rollout_batch,
                self.total_scenarios,
            )
            assignments.extend(
                self._pack_batch(
                    epoch=epoch,
                    rollout_batch=rollout_batch,
                    task_order=task_order,
                    batch_scenarios=epoch_scenarios[batch_begin:batch_end],
                    epoch_rng=epoch_rng,
                )
            )
        return assignments


def partition_reset_state_ids(
    *,
    num_initial_states: int,
    world_size: int,
    rank: int,
) -> tuple[int, ...]:
    if num_initial_states <= 0:
        raise ValueError("num_initial_states must be > 0")
    if world_size <= 0:
        raise ValueError("world_size must be > 0")
    if rank < 0 or rank >= world_size:
        raise ValueError(f"rank must be in [0, {world_size}), got {rank}")
    base_count, extra_count = divmod(num_initial_states, world_size)
    local_count = base_count + int(rank < extra_count)
    start = rank * base_count + min(rank, extra_count)
    return tuple(range(start, start + local_count))


def configure_multitask_epoch_runtime(cfg: DictConfig) -> Libero10ScenarioScheduler:
    multitask_cfg = cfg.runner.get("multitask_actor_learner", None)
    if multitask_cfg is None or not bool(multitask_cfg.enabled):
        raise ValueError(
            "runner.multitask_actor_learner.enabled must be true for this runner"
        )
    data_pipeline = str(multitask_cfg.get("data_pipeline", TASK_BLOCKED_GLOBAL_SPLIT))
    if data_pipeline not in MULTITASK_DATA_PIPELINES:
        raise ValueError(
            "multitask_actor_learner.data_pipeline must be one of "
            f"{sorted(MULTITASK_DATA_PIPELINES)}, got {data_pipeline!r}"
        )
    rollouts_per_scenario = int(multitask_cfg.rollouts_per_scenario)
    concurrent_scenarios_per_rank = int(multitask_cfg.concurrent_scenarios_per_rank)
    if rollouts_per_scenario <= 0:
        raise ValueError("multitask rollouts_per_scenario must be > 0")
    if concurrent_scenarios_per_rank <= 0:
        raise ValueError("multitask concurrent_scenarios_per_rank must be > 0")
    cfg.runner.train_envs_per_device = (
        rollouts_per_scenario * concurrent_scenarios_per_rank
    )
    scheduler_class = (
        Libero10MixedTaskScenarioScheduler
        if data_pipeline in {MIXED_TASK_TASK_AWARE_SPLIT, MIXED_TASK_TASK_AWARE_EMPIRICAL}
        else Libero10ScenarioScheduler
    )
    scheduler = scheduler_class(
        task_ids=tuple(int(value) for value in multitask_cfg.task_ids),
        num_initial_states=int(multitask_cfg.num_initial_states),
        scenarios_per_rank=int(multitask_cfg.scenarios_per_rank),
        world_size=int(multitask_cfg.rollout_ranks),
        epochs=int(multitask_cfg.epochs),
        seed=int(multitask_cfg.seed),
    )
    eval_interval_epochs = int(multitask_cfg.eval_interval_epochs)
    save_interval_epochs = int(multitask_cfg.save_interval_epochs)
    if eval_interval_epochs <= 0:
        raise ValueError(
            f"multitask eval_interval_epochs must be > 0, got {eval_interval_epochs}"
        )
    if save_interval_epochs <= 0:
        raise ValueError(
            f"multitask save_interval_epochs must be > 0, got {save_interval_epochs}"
        )
    cfg.runner.max_iters = scheduler.max_iters
    cfg.runner.val_check_interval = (
        eval_interval_epochs * scheduler.rollout_batches_per_epoch
    )
    cfg.runner.save_interval = (
        save_interval_epochs * scheduler.rollout_batches_per_epoch
    )
    return scheduler


def group_complete_episodes(
    transitions: list[Transition],
    *,
    num_envs: int,
) -> list[list[Transition]]:
    episodes = [[] for _ in range(num_envs)]
    for transition in transitions:
        if transition.env_id < 0 or transition.env_id >= num_envs:
            raise ValueError(
                f"transition env_id={transition.env_id} is outside [0, {num_envs})"
            )
        episodes[transition.env_id].append(transition)
    for env_id, episode in enumerate(episodes):
        if not episode:
            raise ValueError(f"env {env_id} produced an empty episode")
        if not bool(episode[-1].done.item()):
            raise ValueError(f"env {env_id} episode does not end with done=True")
        if any(bool(transition.done.item()) for transition in episode[:-1]):
            raise ValueError(
                f"env {env_id} episode contains an early terminal transition"
            )
    return episodes


def label_scenario_rollouts(
    *,
    task_id: int,
    reset_state_ids: tuple[int, ...],
    scenario_episodes: list[list[Transition]],
    rollouts_per_scenario: int,
) -> list[CollectedEpisode]:
    expected_episode_count = len(reset_state_ids) * rollouts_per_scenario
    if len(scenario_episodes) != expected_episode_count:
        raise ValueError(
            "scenario episode count mismatch: "
            f"got {len(scenario_episodes)}, expected {expected_episode_count}"
        )
    labeled: list[CollectedEpisode] = []
    for scenario_offset, reset_state_id in enumerate(reset_state_ids):
        episode_begin = scenario_offset * rollouts_per_scenario
        scenario_episode_group = scenario_episodes[
            episode_begin : episode_begin + rollouts_per_scenario
        ]
        labeled.extend(
            CollectedEpisode(
                task_id=task_id,
                reset_state_id=reset_state_id,
                rollout_index=rollout_index,
                transitions=tuple(episode),
            )
            for rollout_index, episode in enumerate(scenario_episode_group)
        )
    return labeled


def pack_complete_episodes(episodes: list[CollectedEpisode]) -> dict[str, Any]:
    if not episodes:
        raise ValueError("episodes must not be empty")
    flat = [transition for episode in episodes for transition in episode.transitions]
    if not flat:
        raise ValueError("episodes must contain transitions")
    has_pixels = flat[0].pixels is not None
    has_next_pixels = flat[0].next_pixels is not None
    if any((transition.pixels is not None) != has_pixels for transition in flat):
        raise ValueError("pixels presence must be consistent across packed transitions")
    if any(
        (transition.next_pixels is not None) != has_next_pixels for transition in flat
    ):
        raise ValueError(
            "next_pixels presence must be consistent across packed transitions"
        )
    packed: dict[str, Any] = {
        "lengths": torch.tensor(
            [len(episode.transitions) for episode in episodes], dtype=torch.int32
        ),
        "success": torch.tensor(
            [bool(episode.transitions[-1].success) for episode in episodes],
            dtype=torch.bool,
        ),
        "task_id": torch.tensor(
            [episode.task_id for episode in episodes], dtype=torch.int16
        ),
        "reset_state_id": torch.tensor(
            [episode.reset_state_id for episode in episodes], dtype=torch.int16
        ),
        "rollout_index": torch.tensor(
            [episode.rollout_index for episode in episodes], dtype=torch.int16
        ),
        "state": torch.stack([transition.state for transition in flat]),
        "next_state": torch.stack([transition.next_state for transition in flat]),
        "action": torch.stack([transition.action for transition in flat]),
        "old_logprob": torch.stack([transition.old_logprob for transition in flat]),
        "reward": torch.stack([transition.reward for transition in flat]),
        "done": torch.stack([transition.done for transition in flat]),
        "executed_steps": torch.tensor(
            [transition.executed_steps for transition in flat], dtype=torch.int16
        ),
    }
    if has_pixels:
        packed["pixels"] = torch.stack([transition.pixels for transition in flat])
    if has_next_pixels:
        packed["next_pixels"] = torch.stack(
            [transition.next_pixels for transition in flat]
        )
    return packed


def unpack_complete_episodes(packed: dict[str, Any]) -> list[CollectedEpisode]:
    required = {
        "lengths",
        "success",
        "task_id",
        "reset_state_id",
        "rollout_index",
        "state",
        "next_state",
        "action",
        "old_logprob",
        "reward",
        "done",
        "executed_steps",
    }
    missing = required - set(packed)
    if missing:
        raise KeyError(f"packed episodes are missing fields: {sorted(missing)}")
    lengths = [int(value) for value in packed["lengths"].tolist()]
    successes = [bool(value) for value in packed["success"].tolist()]
    task_ids = [int(value) for value in packed["task_id"].tolist()]
    reset_state_ids = [int(value) for value in packed["reset_state_id"].tolist()]
    rollout_indices = [int(value) for value in packed["rollout_index"].tolist()]
    episode_field_lengths = {
        len(lengths),
        len(successes),
        len(task_ids),
        len(reset_state_ids),
        len(rollout_indices),
    }
    if len(episode_field_lengths) != 1:
        raise ValueError("packed episode metadata fields must have equal length")
    total = sum(lengths)
    transition_fields = required - {
        "lengths",
        "success",
        "task_id",
        "reset_state_id",
        "rollout_index",
    }
    for field in transition_fields:
        if int(packed[field].shape[0]) != total:
            raise ValueError(
                f"packed field {field} has {packed[field].shape[0]} rows, expected {total}"
            )
    episodes: list[CollectedEpisode] = []
    cursor = 0
    for length, success, task_id, reset_state_id, rollout_index in zip(
        lengths,
        successes,
        task_ids,
        reset_state_ids,
        rollout_indices,
        strict=True,
    ):
        if length <= 0:
            raise ValueError(f"packed episode length must be > 0, got {length}")
        episode: list[Transition] = []
        for offset in range(length):
            index = cursor + offset
            episode.append(
                Transition(
                    state=packed["state"][index].clone(),
                    next_state=packed["next_state"][index].clone(),
                    action=packed["action"][index].clone(),
                    old_logprob=packed["old_logprob"][index].clone(),
                    reward=packed["reward"][index].clone(),
                    done=packed["done"][index].clone(),
                    executed_steps=int(packed["executed_steps"][index].item()),
                    success=success and offset == length - 1,
                    pixels=(
                        packed["pixels"][index].clone() if "pixels" in packed else None
                    ),
                    next_pixels=(
                        packed["next_pixels"][index].clone()
                        if "next_pixels" in packed
                        else None
                    ),
                )
            )
        if not bool(episode[-1].done.item()):
            raise ValueError("unpacked episode does not end with done=True")
        episodes.append(
            CollectedEpisode(
                task_id=task_id,
                reset_state_id=reset_state_id,
                rollout_index=rollout_index,
                transitions=tuple(episode),
            )
        )
        cursor += length
    return episodes


class MultiTaskActorLearnerMixin:
    centralized_actor_learner = True
    multitask_algorithm: str

    def __init__(self, cfg: DictConfig):
        self.scenario_scheduler = configure_multitask_epoch_runtime(cfg)
        multitask_cfg = cfg.runner.get("multitask_actor_learner", None)
        assert multitask_cfg is not None
        self.multitask_data_pipeline = str(
            multitask_cfg.get("data_pipeline", TASK_BLOCKED_GLOBAL_SPLIT)
        )
        self.ppo_clear_replay_after_cycle = bool(
            multitask_cfg.get("ppo_clear_replay_after_cycle", False)
        )
        if self.ppo_clear_replay_after_cycle and self.multitask_algorithm != "ppo":
            raise ValueError("ppo_clear_replay_after_cycle is only valid for PPO")
        super().__init__(cfg)
        self.multitask_cfg = multitask_cfg
        noise_analysis_cfg = multitask_cfg.get("noise_analysis", None)
        if noise_analysis_cfg is None:
            raise ValueError("multitask_actor_learner.noise_analysis is required")
        self.noise_analysis_enabled = bool(noise_analysis_cfg.enabled)
        self.noise_analysis_actor_batch_size = int(noise_analysis_cfg.actor_batch_size)
        if self.noise_analysis_actor_batch_size <= 0:
            raise ValueError(
                "noise_analysis.actor_batch_size must be > 0, got "
                f"{self.noise_analysis_actor_batch_size}"
            )
        self.noise_analysis_root = self.log_path / "noise_analysis"
        self.eval_metrics_dir = self.log_path / "eval_metrics"
        self.noise_artifact_writer = (
            NoiseDistributionArtifactWriter(self.noise_analysis_root)
            if self.rank == 0 and self.noise_analysis_enabled
            else None
        )
        resource_monitor_cfg = multitask_cfg.get("resource_monitor", None)
        if resource_monitor_cfg is None:
            raise ValueError("multitask_actor_learner.resource_monitor is required")
        self.resource_monitor_enabled = bool(resource_monitor_cfg.enabled)
        self.resource_monitor_sample_interval_sec = float(
            resource_monitor_cfg.sample_interval_sec
        )
        self.resource_monitor = (
            ContainerResourceMonitor(
                output_path=self.log_path / "resource_metrics.jsonl",
                sample_interval_sec=self.resource_monitor_sample_interval_sec,
            )
            if self.rank == 0 and self.resource_monitor_enabled
            else None
        )
        self.rollouts_per_scenario = int(multitask_cfg.rollouts_per_scenario)
        self.scenarios_per_rank = int(multitask_cfg.scenarios_per_rank)
        self.concurrent_scenarios_per_rank = int(
            multitask_cfg.concurrent_scenarios_per_rank
        )
        expected_train_envs = (
            self.rollouts_per_scenario * self.concurrent_scenarios_per_rank
        )
        if self.train_envs_per_device != expected_train_envs:
            raise ValueError(
                "runner.train_envs_per_device must equal rollouts_per_scenario * "
                "concurrent_scenarios_per_rank, got "
                f"{self.train_envs_per_device} vs {self.rollouts_per_scenario} * "
                f"{self.concurrent_scenarios_per_rank}"
            )
        configured_world_size = int(multitask_cfg.rollout_ranks)
        if configured_world_size != self.world_size:
            raise ValueError(
                "multitask rollout_ranks must equal torch world size, "
                f"got {configured_world_size} and {self.world_size}"
            )
        task_ids = tuple(int(value) for value in multitask_cfg.task_ids)
        if set(task_ids) != set(range(10)) or len(task_ids) != 10:
            raise ValueError(
                "multitask actor-learner requires all LIBERO-10 task IDs exactly once, "
                f"got {task_ids}"
            )
        local_eval_state_count = len(
            partition_reset_state_ids(
                num_initial_states=self.scenario_scheduler.num_initial_states,
                world_size=self.world_size,
                rank=self.rank,
            )
        )
        if self.eval_envs_per_device < local_eval_state_count:
            raise ValueError(
                "runner.eval_envs_per_device must cover this rank's exact evaluation "
                f"partition, got capacity={self.eval_envs_per_device}, "
                f"required={local_eval_state_count}"
            )
        if (
            self.multitask_algorithm == "ppo"
            and self.ppo_training_mode != PPO_FRESH_ON_POLICY
            and not self.ppo_split_replay_enabled
            and not isinstance(self.replay_buffer, UniformCompletedReplayBuffer)
        ):
            raise ValueError(
                "split-replay multitask PPO requires algorithm.split_replay"
            )
        if (
            self.multitask_algorithm == "awr" and not self.awr_split_replay_enabled
            and not isinstance(self.replay_buffer, UniformCompletedReplayBuffer)
        ):
            raise ValueError("multitask AWR requires algorithm.split_replay")
        if (
            self.multitask_algorithm == "sac" and not self.sac_split_replay_enabled
            and not isinstance(self.replay_buffer, UniformCompletedReplayBuffer)
        ):
            raise ValueError("multitask SAC requires enabled dsrl_sac_split_replay")

        self.max_train_chunks_per_episode = math.ceil(
            self.train_max_steps_per_traj / self.num_execute_steps
        )
        self.max_eval_chunks_per_episode = math.ceil(
            self.eval_max_steps_per_traj / self.num_execute_steps
        )
        self._active_train_task_id = int(self.task_id)
        self._active_eval_task_id = (
            int(self.task_id) if self.eval_env is not None else None
        )
        if self.eval_env is not None:
            self.eval_env.close()
            self.eval_env = None
            self._active_eval_task_id = None
        self._global_episode_counter = 0
        self._broadcast_actor()

        if self.rank == 0:
            if (
                self.multitask_algorithm == "ppo"
                and self.ppo_training_mode == PPO_FRESH_ON_POLICY
            ):
                compute_budget = f"ppo_update_epochs={self.ppo_update_epochs}"
            elif self.multitask_algorithm in {"ppo", "awr"}:
                compute_budget = (
                    f"actor_update_ratio={self.actor_update_ratio:g} "
                    "additional_value_update_ratio="
                    f"{self.additional_value_update_ratio:g}"
                )
            else:
                compute_budget = (
                    f"sac_utd_ratio={self.sac_utd_ratio:g} "
                    f"sac_actor_update_interval={self.sac_actor_update_interval}"
                )
            print(
                "[dsrl][multitask-actor-learner] "
                f"algorithm={self.multitask_algorithm} tasks={list(task_ids)} "
                f"data_pipeline={self.multitask_data_pipeline} "
                f"epochs={self.scenario_scheduler.epochs} "
                "rollout_batches_per_epoch="
                f"{self.scenario_scheduler.rollout_batches_per_epoch} "
                "max_scenarios_per_rollout_batch="
                f"{self.scenario_scheduler.max_scenarios_per_rollout_batch} "
                f"rollouts_per_scenario={self.rollouts_per_scenario} "
                "concurrent_scenarios_per_rank="
                f"{self.concurrent_scenarios_per_rank} "
                f"train_envs_per_device={self.train_envs_per_device} "
                f"eval_env_capacity_per_device={self.eval_envs_per_device} "
                f"total_rollout_batches={self.max_iters} "
                f"eval_every_epochs={int(multitask_cfg.eval_interval_epochs)} "
                f"save_every_epochs={int(multitask_cfg.save_interval_epochs)} "
                f"compute_budget=({compute_budget}) "
                f"gpu_training_time_semantics={GPU_TRAINING_TIME_SEMANTICS} "
                f"resource_monitor={self.resource_monitor_enabled} "
                "resource_monitor_interval_sec="
                f"{self.resource_monitor_sample_interval_sec:g}",
                flush=True,
            )

    def _create_split_replay_buffer(
        self,
        *,
        success_capacity: int,
        failure_capacity: int,
        success_sample_ratio: float,
    ) -> SuccessFailureReplayBuffer | TaskAwareSuccessFailureReplayBuffer | UniformCompletedReplayBuffer:
        if self.multitask_data_pipeline == TASK_BLOCKED_GLOBAL_UNIFORM:
            return UniformCompletedReplayBuffer(
                capacity=success_capacity + failure_capacity,
                num_envs=self.train_envs_per_device, verbose=self.rank == 0,
            )
        if self.multitask_data_pipeline == TASK_BLOCKED_GLOBAL_SPLIT:
            return SuccessFailureReplayBuffer(
                success_capacity=success_capacity,
                failure_capacity=failure_capacity,
                num_envs=self.train_envs_per_device,
                success_sample_ratio=success_sample_ratio,
                verbose=self.rank == 0,
            )
        return TaskAwareSuccessFailureReplayBuffer(
            task_ids=self.scenario_scheduler.task_ids,
            outcome_sampling=(
                "empirical" if self.multitask_data_pipeline == MIXED_TASK_TASK_AWARE_EMPIRICAL
                else "balanced"
            ),
            success_capacity=success_capacity,
            failure_capacity=failure_capacity,
            num_envs=self.train_envs_per_device,
            success_sample_ratio=success_sample_ratio,
            verbose=self.rank == 0,
        )

    def _create_sac_split_replay_buffer(
        self,
        *,
        success_capacity: int,
        failure_capacity: int,
        success_sample_ratio: float,
        recent_success_window: int,
    ) -> SuccessFailureSACReplayBuffer | TaskAwareSuccessFailureSACReplayBuffer | UniformCompletedReplayBuffer:
        if self.multitask_data_pipeline == TASK_BLOCKED_GLOBAL_UNIFORM:
            return UniformCompletedReplayBuffer(
                capacity=success_capacity + failure_capacity,
                num_envs=self.train_envs_per_device, verbose=self.rank == 0,
                recent_success_window=recent_success_window,
            )
        if self.multitask_data_pipeline == TASK_BLOCKED_GLOBAL_SPLIT:
            return SuccessFailureSACReplayBuffer(
                success_capacity=success_capacity,
                failure_capacity=failure_capacity,
                num_envs=self.train_envs_per_device,
                success_sample_ratio=success_sample_ratio,
                verbose=self.rank == 0,
                recent_success_window=recent_success_window,
            )
        return TaskAwareSuccessFailureSACReplayBuffer(
            task_ids=self.scenario_scheduler.task_ids,
            outcome_sampling=(
                "empirical" if self.multitask_data_pipeline == MIXED_TASK_TASK_AWARE_EMPIRICAL
                else "balanced"
            ),
            success_capacity=success_capacity,
            failure_capacity=failure_capacity,
            num_envs=self.train_envs_per_device,
            success_sample_ratio=success_sample_ratio,
            verbose=self.rank == 0,
            recent_success_window=recent_success_window,
        )

    def _multitask_transitions_per_update_upper_bound(self) -> int:
        cfg = self.cfg.runner.multitask_actor_learner
        return (
            int(cfg.rollout_ranks)
            * int(cfg.scenarios_per_rank)
            * int(cfg.rollouts_per_scenario)
            * math.ceil(self.train_max_steps_per_traj / self.num_execute_steps)
        )

    def _resolve_split_replay_capacity(self, capacity_in_iters: float) -> int:
        return resolve_replay_capacity(
            local_transitions_per_iter=self._multitask_transitions_per_update_upper_bound(),
            num_envs=self.train_envs_per_device,
            capacity_in_iters=capacity_in_iters,
        )

    def _resolve_sac_split_replay_capacity(self, capacity_in_iters: float) -> int:
        return resolve_replay_capacity(
            local_transitions_per_iter=self._multitask_transitions_per_update_upper_bound(),
            num_envs=self.train_envs_per_device,
            capacity_in_iters=capacity_in_iters,
        )

    def _broadcast_actor(self) -> None:
        actor = self._module(self.actor)
        for parameter in actor.parameters():
            dist.broadcast(parameter.data, src=0)
        for buffer in actor.buffers():
            dist.broadcast(buffer.data, src=0)
        if self.multitask_algorithm == "sac":
            actor_update_count = torch.tensor(
                self.total_sac_actor_updates,
                dtype=torch.int64,
                device=self.device,
            )
            dist.broadcast(actor_update_count, src=0)
            self.total_sac_actor_updates = int(actor_update_count.item())

    def _close_task_env(self, *, eval_mode: bool) -> None:
        attr_name = "eval_env" if eval_mode else "env"
        active_attr = "_active_eval_task_id" if eval_mode else "_active_train_task_id"
        current_env = getattr(self, attr_name)
        if current_env is not None:
            current_env.close()
        setattr(self, attr_name, None)
        setattr(self, active_attr, None)
        if not eval_mode:
            self._train_obs = None
            self._train_dsrl_states = None
            self._train_vla_context = None
            self._train_episode_steps_by_env.zero_()

    def _replace_task_env(
        self,
        *,
        task_id: int,
        eval_mode: bool,
        num_envs: int,
    ) -> None:
        if num_envs <= 0:
            raise ValueError(f"num_envs must be > 0, got {num_envs}")
        attr_name = "eval_env" if eval_mode else "env"
        active_attr = "_active_eval_task_id" if eval_mode else "_active_train_task_id"
        current_task = getattr(self, active_attr)
        current_env = getattr(self, attr_name)
        if (
            current_task == task_id
            and current_env is not None
            and int(current_env.num_envs) == num_envs
        ):
            return
        self._close_task_env(eval_mode=eval_mode)
        env_cfg_source = self.cfg.env.eval if eval_mode else self.cfg.env.train
        env_cfg = OmegaConf.create(OmegaConf.to_container(env_cfg_source, resolve=True))
        env_cfg.specific_task_id = int(task_id)
        env_cfg.total_num_envs = int(num_envs)
        replacement = self._build_ray_env(env_cfg)
        setattr(self, attr_name, replacement)
        setattr(self, active_attr, int(task_id))

    def _begin_eval_pool(self) -> None:
        self._close_task_env(eval_mode=False)
        self._close_task_env(eval_mode=True)

    def _end_eval_pool(self) -> None:
        self._close_task_env(eval_mode=True)
        self._replace_task_env(
            task_id=self.task_id,
            eval_mode=False,
            num_envs=self.train_envs_per_device,
        )

    def _prepare_checkpoint_boundary(self) -> int:
        self._close_task_env(eval_mode=True)
        self._replace_task_env(
            task_id=self.task_id,
            eval_mode=False,
            num_envs=self.train_envs_per_device,
        )
        return super()._prepare_checkpoint_boundary()

    @staticmethod
    def _metric_moments(mean: float, std: float, count: float) -> tuple[float, float]:
        return mean * count, (std * std + mean * mean) * count

    def _collect_local_scenarios(
        self,
        assignment: ScenarioAssignment,
    ) -> tuple[list[CollectedEpisode], torch.Tensor, torch.Tensor]:
        episodes: list[CollectedEpisode] = []
        # [episodes, success, chunks, reward_sum, executed_steps,
        #  noise_sum, noise_sq_sum, noise_count, actor_mean_sum,
        #  actor_mean_sq_sum, actor_logstd_sum, actor_logstd_sq_sum, actor_count]
        stats = torch.zeros(13, dtype=torch.float64)
        task_counts = torch.zeros((10, 2), dtype=torch.float64)
        local_scenario_index = 0
        for block in assignment.blocks:
            for group_begin in range(
                0,
                len(block.reset_state_ids),
                self.concurrent_scenarios_per_rank,
            ):
                grouped_reset_state_ids = block.reset_state_ids[
                    group_begin : group_begin + self.concurrent_scenarios_per_rank
                ]
                rollout_env_count = (
                    len(grouped_reset_state_ids) * self.rollouts_per_scenario
                )
                self._replace_task_env(
                    task_id=block.task_id,
                    eval_mode=False,
                    num_envs=rollout_env_count,
                )
                expanded_reset_state_ids = [
                    reset_state_id
                    for reset_state_id in grouped_reset_state_ids
                    for _ in range(self.rollouts_per_scenario)
                ]
                transitions, metrics = self._collect_rollouts(
                    env=self.env,
                    total_chunks=self.max_train_chunks_per_episode,
                    deterministic=False,
                    save_video=False,
                    mode="multitask_train",
                    reset_state_ids=expanded_reset_state_ids,
                    stop_when_all_envs_done=True,
                    preserve_train_state=False,
                    notify_rollout_hooks=False,
                    reduce_metrics=False,
                    show_progress=False,
                    enable_event_logging=True,
                    event_task_id=block.task_id,
                    reset_id_logger=self.rollout_reset_id_logger,
                    trajectory_outcome_logger=(self.rollout_trajectory_outcome_logger),
                )
                scenario_episodes = group_complete_episodes(
                    transitions,
                    num_envs=rollout_env_count,
                )
                episodes.extend(
                    label_scenario_rollouts(
                        task_id=block.task_id,
                        reset_state_ids=grouped_reset_state_ids,
                        scenario_episodes=scenario_episodes,
                        rollouts_per_scenario=self.rollouts_per_scenario,
                    )
                )
                local_scenario_index += len(grouped_reset_state_ids)
                episode_count = float(len(scenario_episodes))
                success_count = sum(
                    float(episode[-1].success) for episode in scenario_episodes
                )
                transition_count = float(len(transitions))
                action_count = transition_count * float(self.dsrl_actor_output_dim)
                stats[0] += episode_count
                stats[1] += success_count
                stats[2] += transition_count
                stats[3] += float(metrics["return_per_traj_running"]) * episode_count
                stats[4] += float(metrics["average_length"]) * episode_count
                flat_actions = torch.stack(
                    [transition.action for transition in transitions]
                )
                stats[5] += float(flat_actions.sum().item())
                stats[6] += float((flat_actions * flat_actions).sum().item())
                stats[7] += float(flat_actions.numel())
                mean_sum, mean_sq_sum = self._metric_moments(
                    float(metrics["actor_mean_mean"]),
                    float(metrics["actor_mean_std"]),
                    action_count,
                )
                logstd_sum, logstd_sq_sum = self._metric_moments(
                    float(metrics["actor_logstd_mean"]),
                    float(metrics["actor_logstd_std"]),
                    action_count,
                )
                stats[8] += mean_sum
                stats[9] += mean_sq_sum
                stats[10] += logstd_sum
                stats[11] += logstd_sq_sum
                stats[12] += action_count
                task_counts[block.task_id, 0] += episode_count
                task_counts[block.task_id, 1] += success_count
                if self.rank == 0:
                    print(
                        "[dsrl][multitask-actor-learner][rollout] "
                        f"epoch={assignment.epoch + 1}/"
                        f"{self.scenario_scheduler.epochs} "
                        f"batch={assignment.rollout_batch_in_epoch + 1}/"
                        f"{self.scenario_scheduler.rollout_batches_per_epoch} "
                        f"task={block.task_id} "
                        f"scenarios={local_scenario_index - len(grouped_reset_state_ids) + 1}-"
                        f"{local_scenario_index}/{assignment.num_scenarios} "
                        f"reset_states={list(grouped_reset_state_ids)} "
                        f"envs={rollout_env_count} chunks={len(transitions)} "
                        f"success={int(success_count)}/{len(scenario_episodes)}",
                        flush=True,
                    )
        return episodes, stats, task_counts

    def _gather_global_episodes(
        self,
        local_episodes: list[CollectedEpisode],
    ) -> list[CollectedEpisode]:
        packed = pack_complete_episodes(local_episodes)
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
        global_episodes: list[CollectedEpisode] = []
        for rank, rank_payload in enumerate(gathered):
            if rank_payload is None:
                raise RuntimeError(f"rank {rank} did not provide packed episodes")
            global_episodes.extend(unpack_complete_episodes(rank_payload))
        return global_episodes

    def _persist_local_rollout_payload(
        self,
        *,
        episodes: list[CollectedEpisode],
        global_batch: int,
    ) -> None:
        del episodes, global_batch

    def _ingest_global_episodes(self, episodes: list[CollectedEpisode]) -> int:
        if self.rank != 0:
            return 0
        if (
            self.multitask_algorithm == "ppo"
            and (
                isinstance(self.replay_buffer, CompletedTrajectoryReplayBuffer)
                or getattr(self, "ppo_clear_replay_after_cycle", False)
            )
            and len(self.replay_buffer) != 0
        ):
            raise RuntimeError(
                "fresh_on_policy replay must be empty before ingesting a rollout batch"
            )
        transition_count = 0
        for collected_episode in episodes:
            episode = list(collected_episode.transitions)
            env_id = self._global_episode_counter % self.replay_buffer.num_envs
            self._global_episode_counter += 1
            if isinstance(
                self.replay_buffer,
                TaskAwareSuccessFailureReplayBuffer,
            ):
                self.replay_buffer.add_completed_trajectory(
                    episode,
                    task_id=collected_episode.task_id,
                    gamma=self.chunk_gamma,
                    env_id=env_id,
                )
                transition_count += len(episode)
            elif isinstance(self.replay_buffer, SuccessFailureReplayBuffer):
                self.replay_buffer.add_completed_trajectory(
                    episode,
                    gamma=self.chunk_gamma,
                    env_id=env_id,
                )
                transition_count += len(episode)
            elif isinstance(self.replay_buffer, CompletedTrajectoryReplayBuffer):
                self.replay_buffer.add_completed_trajectory(
                    episode,
                    gamma=self.chunk_gamma,
                    env_id=env_id,
                )
                transition_count += len(episode)
            elif isinstance(
                self.replay_buffer,
                TaskAwareSuccessFailureSACReplayBuffer,
            ):
                transition_count += self.replay_buffer.add_completed_trajectory(
                    episode,
                    task_id=collected_episode.task_id,
                    gamma=self.chunk_gamma,
                    env_id=env_id,
                )
            elif isinstance(self.replay_buffer, SuccessFailureSACReplayBuffer):
                transition_count += self.replay_buffer.add_completed_trajectory(
                    episode,
                    gamma=self.chunk_gamma,
                    env_id=env_id,
                )
            else:
                raise TypeError(
                    "unsupported multitask actor-learner replay buffer: "
                    f"{type(self.replay_buffer).__name__}"
                )
        return transition_count

    def _actor_stats_for_transitions(
        self,
        episodes: list[CollectedEpisode],
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.rank != 0:
            raise RuntimeError("Only rank 0 may evaluate gathered rollout actor stats")
        transitions = [
            transition for episode in episodes for transition in episode.transitions
        ]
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
        episodes: list[CollectedEpisode],
    ) -> dict[str, np.ndarray]:
        if self.rank != 0:
            raise RuntimeError("Only rank 0 may compute AWR rollout diagnostics")
        if self.multitask_algorithm != "awr":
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
        raw_advantages = returns - value_pred
        normalized_advantages = self._normalize_and_clip_advantages(
            raw_advantages,
            do_adv_norm=self.do_adv_norm,
            adv_norm_eps=self.adv_norm_eps,
            advantage_clip=self.advantage_clip,
        )
        awr_weights = self._compute_awr_weights(
            raw_advantages,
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

    def _collect_local_fixed_probe_context(self) -> dict[str, np.ndarray]:
        task_ids: list[int] = []
        reset_state_ids: list[int] = []
        states: list[np.ndarray] = []
        pixels: list[np.ndarray] = []
        local_reset_state_ids = partition_reset_state_ids(
            num_initial_states=self.scenario_scheduler.num_initial_states,
            world_size=self.world_size,
            rank=self.rank,
        )
        self._begin_eval_pool()
        try:
            with torch.no_grad():
                for task_id in self.scenario_scheduler.task_ids:
                    self._replace_task_env(
                        task_id=task_id,
                        eval_mode=True,
                        num_envs=len(local_reset_state_ids),
                    )
                    assert self.eval_env is not None
                    observation, _ = self.eval_env.reset(
                        reset_state_ids=list(local_reset_state_ids)
                    )
                    context = self.generator.encode_observation(observation)
                    state = self._extract_dsrl_state(context, observation)
                    actor_pixels = self._extract_actor_pixels(observation)
                    if int(state.shape[0]) != len(local_reset_state_ids):
                        raise ValueError(
                            "Fixed probe state batch does not match reset partition: "
                            f"got {state.shape[0]}, expected {len(local_reset_state_ids)}"
                        )
                    for local_index, reset_state_id in enumerate(local_reset_state_ids):
                        task_ids.append(task_id)
                        reset_state_ids.append(reset_state_id)
                        states.append(state[local_index].detach().cpu().float().numpy())
                        if actor_pixels is not None:
                            pixels.append(actor_pixels[local_index].numpy())
        finally:
            self._end_eval_pool()

        payload = {
            "task_id": np.asarray(task_ids, dtype=np.int16),
            "reset_state_id": np.asarray(reset_state_ids, dtype=np.int16),
            "state": np.stack(states).astype(np.float32, copy=False),
        }
        if self.uses_actor_pixels:
            if len(pixels) != len(states):
                raise RuntimeError("Fixed probe pixel/state counts do not match")
            payload["pixels"] = np.stack(pixels).astype(np.uint8, copy=False)
        return payload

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
        probe_status = torch.tensor(
            probe_status_value,
            dtype=torch.int64,
            device=self.device,
        )
        dist.broadcast(probe_status, src=0)
        if int(probe_status.item()) < 0:
            raise RuntimeError(
                "Fixed probe reference exists without its immutable context"
            )
        if int(probe_status.item()) == 2:
            if self.rank == 0:
                assert self.noise_artifact_writer is not None
                context = self.noise_artifact_writer.load_fixed_probe_context()
                expected_count = self.scenario_scheduler.total_scenarios
                if int(context["state"].shape[0]) != expected_count:
                    raise ValueError(
                        "Fixed probe context count mismatch: "
                        f"found {context['state'].shape[0]}, expected {expected_count}"
                    )
            dist.barrier()
            return

        if self.start_iter_idx != 0:
            raise RuntimeError(
                "Cannot establish the initial actor reference while resuming from "
                f"rollout batch {self.start_iter_idx}; restore the original "
                "noise_analysis/fixed_probes artifacts or start from iteration 0"
            )

        if int(probe_status.item()) == 1:
            if self.rank == 0:
                assert self.noise_artifact_writer is not None
                saved_context = self.noise_artifact_writer.load_fixed_probe_context()
                actor_mean, actor_logstd = self._actor_stats_for_probe_context(
                    saved_context
                )
                self.noise_artifact_writer.save_fixed_probe_snapshot(
                    epoch=0,
                    task_id=saved_context["task_id"],
                    reset_state_id=saved_context["reset_state_id"],
                    actor_mean=actor_mean,
                    actor_logstd=actor_logstd,
                    establish_reference=True,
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
            pixel_payloads = [payload.get("pixels") for payload in rank_payloads]
            if self.uses_actor_pixels:
                if any(value is None for value in pixel_payloads):
                    raise RuntimeError("A fixed-probe rank payload is missing pixels")
                fixed_pixels = np.concatenate(pixel_payloads)
            else:
                fixed_pixels = None

            order = np.lexsort((reset_state_id, task_id))
            task_id = task_id[order]
            reset_state_id = reset_state_id[order]
            state = state[order]
            if fixed_pixels is not None:
                fixed_pixels = fixed_pixels[order]
            expected_task_id = np.repeat(
                np.asarray(self.scenario_scheduler.task_ids, dtype=np.int16),
                self.scenario_scheduler.num_initial_states,
            )
            expected_reset_state_id = np.tile(
                np.arange(
                    self.scenario_scheduler.num_initial_states,
                    dtype=np.int16,
                ),
                len(self.scenario_scheduler.task_ids),
            )
            if not np.array_equal(task_id, expected_task_id) or not np.array_equal(
                reset_state_id,
                expected_reset_state_id,
            ):
                raise RuntimeError(
                    "Fixed probe identities must cover every LIBERO-10 task/reset pair "
                    "exactly once"
                )
            self.noise_artifact_writer.save_fixed_probe_context(
                task_id=task_id,
                reset_state_id=reset_state_id,
                state=state,
                pixels=fixed_pixels,
            )
            saved_context = self.noise_artifact_writer.load_fixed_probe_context()
            actor_mean, actor_logstd = self._actor_stats_for_probe_context(
                saved_context
            )
            self.noise_artifact_writer.save_fixed_probe_snapshot(
                epoch=0,
                task_id=saved_context["task_id"],
                reset_state_id=saved_context["reset_state_id"],
                actor_mean=actor_mean,
                actor_logstd=actor_logstd,
                establish_reference=True,
            )
            print(
                "[dsrl][noise-analysis] saved initial fixed probe reference "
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
        episodes: list[CollectedEpisode],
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
                reset_state_ids.append(episode.reset_state_id)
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
                f"noise={noise.shape}, mean={actor_mean.shape}, logstd={actor_logstd.shape}"
            )
        return {
            "noise": noise,
            "actor_mean": actor_mean.astype(np.float32, copy=False),
            "actor_logstd": actor_logstd.astype(np.float32, copy=False),
            "task_id": np.asarray(task_ids, dtype=np.int16),
            "reset_state_id": np.asarray(reset_state_ids, dtype=np.int16),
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

    def _global_rollout_metrics(
        self,
        local_stats: torch.Tensor,
        local_task_counts: torch.Tensor,
    ) -> dict[str, float]:
        stats = local_stats.to(self.device)
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        task_counts = local_task_counts.to(self.device)
        dist.all_reduce(task_counts, op=dist.ReduceOp.SUM)

        episodes = max(float(stats[0].item()), 1.0)
        steps = max(float(stats[4].item()), 1.0)
        noise_count = max(float(stats[7].item()), 1.0)
        actor_count = max(float(stats[12].item()), 1.0)
        noise_mean = float(stats[5].item()) / noise_count
        noise_var = max(float(stats[6].item()) / noise_count - noise_mean**2, 0.0)
        actor_mean = float(stats[8].item()) / actor_count
        actor_mean_var = max(
            float(stats[9].item()) / actor_count - actor_mean**2,
            0.0,
        )
        actor_logstd = float(stats[10].item()) / actor_count
        actor_logstd_var = max(
            float(stats[11].item()) / actor_count - actor_logstd**2,
            0.0,
        )
        metrics = {
            "return_per_step": float(stats[3].item()) / steps,
            "return_per_traj_running": float(stats[3].item()) / episodes,
            "average_length_running": float(stats[4].item()) / episodes,
            "average_length": float(stats[4].item()) / episodes,
            "success_rate": float(stats[1].item()) / episodes,
            "total_trajectories": float(stats[0].item()),
            "success_trajectories": float(stats[1].item()),
            "transition_count": float(stats[2].item()),
            "noise_latent_mean": noise_mean,
            "noise_latent_std": math.sqrt(noise_var),
            "actor_mean_mean": actor_mean,
            "actor_mean_std": math.sqrt(actor_mean_var),
            "actor_logstd_mean": actor_logstd,
            "actor_logstd_std": math.sqrt(actor_logstd_var),
        }
        for task_id in self.scenario_scheduler.task_ids:
            count = float(task_counts[task_id, 0].item())
            if count > 0.0:
                metrics[f"task_{task_id}_success_rate"] = (
                    float(task_counts[task_id, 1].item()) / count
                )
                metrics[f"task_{task_id}_trajectories"] = count
        return metrics

    def _run_centralized_update(self, new_transition_count: int) -> dict[str, float]:
        if self.rank != 0:
            return {}
        if (
            self.multitask_algorithm == "ppo"
            and self.ppo_training_mode == PPO_FRESH_ON_POLICY
        ):
            metrics = self._run_ppo_epoch()
            if not metrics:
                metrics.update(self._gpu_training_time_metrics([]))
            return metrics
        if self.multitask_algorithm in {"ppo", "awr"}:
            self.actor_updates_per_iter = _round_nonnegative_count(
                self.actor_update_ratio
                * float(new_transition_count)
                / float(self.global_minibatch_size),
                name="multitask_actor_updates_per_iter",
                min_count=1,
            )
            self.additional_value_updates_per_iter = _round_nonnegative_count(
                self.additional_value_update_ratio
                * float(new_transition_count)
                / float(self.global_minibatch_size),
                name="multitask_additional_value_updates_per_iter",
                min_count=0,
            )
            metrics = (
                self._run_ppo_epoch()
                if self.multitask_algorithm == "ppo"
                else self._run_awr_epoch()
            )
            if not metrics:
                metrics.update(self._gpu_training_time_metrics([]))
            return metrics

        self._reset_stream_iter_accumulators()
        self._stream_iter_local_new_chunks = float(new_transition_count)
        self._stream_iter_global_new_chunks = float(new_transition_count)
        self.streaming_critic_update_budget += (
            self.sac_utd_ratio
            * float(new_transition_count)
            / float(self.global_minibatch_size)
        )
        planned = int(math.floor(self.streaming_critic_update_budget + 1e-9))
        if planned > 0 and self._global_sac_replay_ready():
            metrics = self._run_sac_updates(planned)
            actual = float(metrics.get("critic_updates", 0.0))
            if actual > 0.0:
                self.streaming_critic_update_budget = max(
                    0.0,
                    self.streaming_critic_update_budget - actual,
                )
                self._stream_iter_update_events += 1.0
                self._record_stream_sac_metrics(metrics)
            else:
                self._stream_iter_not_ready_events += 1.0
        elif planned > 0:
            self._stream_iter_not_ready_events += 1.0
        return self._finalize_stream_sac_metrics()

    def _finalize_replay_update(
        self,
        update_metrics: dict[str, float],
    ) -> None:
        task_aware_replay = isinstance(
            self.replay_buffer,
            (
                TaskAwareSuccessFailureReplayBuffer,
                TaskAwareSuccessFailureSACReplayBuffer,
            ),
        )
        if task_aware_replay:
            update_metrics.update(self.replay_buffer.consume_sample_metrics())

        if self.multitask_algorithm != "ppo":
            return
        if getattr(self, "ppo_clear_replay_after_cycle", False):
            replay_size = float(len(self.replay_buffer))
            update_applied = float(update_metrics.get("actor_updates", 0.0)) > 0.0
            update_metrics["ppo_replay_cleared"] = 1.0
            update_metrics["ppo_consumed_replay_size"] = replay_size if update_applied else 0.0
            update_metrics["ppo_discarded_replay_size"] = 0.0 if update_applied else replay_size
            self.replay_buffer.clear()
            return
        if not task_aware_replay and not isinstance(
            self.replay_buffer,
            CompletedTrajectoryReplayBuffer,
        ):
            return

        update_applied = float(update_metrics.get("actor_updates", 0.0)) > 0.0
        update_metrics["ppo_replay_cleared"] = float(update_applied)
        if not update_applied:
            if (
                isinstance(self.replay_buffer, CompletedTrajectoryReplayBuffer)
                and self.rank == 0
                and len(self.replay_buffer) > 0
            ):
                raise RuntimeError(
                    "fresh_on_policy PPO did not update the collected rollout batch"
                )
            return
        update_metrics["ppo_consumed_replay_size"] = float(len(self.replay_buffer))
        if task_aware_replay:
            update_metrics["ppo_consumed_success_replay_size"] = float(
                self.replay_buffer.success_size()
            )
            update_metrics["ppo_consumed_failure_replay_size"] = float(
                self.replay_buffer.failure_size()
            )
        self.replay_buffer.clear()

    def _current_replay_partition_sizes(self) -> tuple[int, int]:
        if (
            isinstance(self.replay_buffer, CompletedTrajectoryReplayBuffer)
            and not isinstance(self.replay_buffer, UniformCompletedReplayBuffer)
        ):
            if len(self.replay_buffer) != 0:
                raise RuntimeError(
                    "fresh_on_policy PPO replay must be empty after its cycle update"
                )
            return 0, 0
        return (
            int(self.replay_buffer.success_size()),
            int(self.replay_buffer.failure_size()),
        )

    @staticmethod
    def _validate_eval_event_payload(
        event_path: Path,
        *,
        event_name: str,
        expected_keys: set[tuple[int, int]],
        expected_rank: int,
        expected_attempt_id: str,
    ) -> bytes:
        payload = event_path.read_bytes()
        records = [
            json.loads(line)
            for line in payload.decode("utf-8").splitlines()
            if line.strip()
        ]
        actual_keys: list[tuple[int, int]] = []
        for record in records:
            if str(record.get("mode")) != "eval":
                raise ValueError(
                    f"{event_name} contains non-eval record: {record}"
                )
            if int(record.get("rank", -1)) != expected_rank:
                raise ValueError(
                    f"{event_name} contains wrong rank record: {record}"
                )
            if str(record.get("attempt_id")) != expected_attempt_id:
                raise ValueError(
                    f"{event_name} contains wrong attempt_id record: {record}"
                )
            if "task_id" not in record or "reset_id" not in record:
                raise ValueError(
                    f"{event_name} record lacks task_id/reset_id: {record}"
                )
            actual_keys.append((int(record["task_id"]), int(record["reset_id"])))

        actual_key_set = set(actual_keys)
        if len(actual_keys) != len(actual_key_set):
            raise ValueError(f"{event_name} contains duplicate task/reset records")
        if actual_key_set != expected_keys:
            missing = sorted(expected_keys - actual_key_set)
            extra = sorted(actual_key_set - expected_keys)
            raise ValueError(
                f"{event_name} task/reset coverage mismatch: "
                f"missing={missing} extra={extra}"
            )
        return payload

    def _publish_eval_event_epoch_files(
        self,
        *,
        local_reset_event_path: Path,
        local_outcome_event_path: Path,
        local_reset_state_ids: tuple[int, ...],
        epoch: int,
        global_step: int,
    ) -> None:
        expected_keys = {
            (int(task_id), int(reset_state_id))
            for task_id in self.scenario_scheduler.task_ids
            for reset_state_id in local_reset_state_ids
        }
        file_stem = (
            f"epoch_{epoch:04d}_global_step_{global_step:06d}_rank_{self.rank:02d}"
        )
        reset_payload = self._validate_eval_event_payload(
            local_reset_event_path,
            event_name="eval reset events",
            expected_keys=expected_keys,
            expected_rank=self.rank,
            expected_attempt_id=self.attempt_id,
        )
        outcome_payload = self._validate_eval_event_payload(
            local_outcome_event_path,
            event_name="eval trajectory outcomes",
            expected_keys=expected_keys,
            expected_rank=self.rank,
            expected_attempt_id=self.attempt_id,
        )
        _atomic_publish_payload(
            self.log_path / "eval_reset_ids" / f"{file_stem}.jsonl",
            reset_payload,
            local_prefix="dsrl-eval-reset-events-",
        )
        _atomic_publish_payload(
            self.log_path / "eval_trajectory_outcomes" / f"{file_stem}.jsonl",
            outcome_payload,
            local_prefix="dsrl-eval-outcomes-",
        )

    def _evaluate_multitask(
        self,
        *,
        epoch: int,
        global_step: int,
    ) -> dict[str, float]:
        counts = torch.zeros((10, 2), dtype=torch.float64, device=self.device)
        local_reset_state_ids = tuple(
            partition_reset_state_ids(
                num_initial_states=self.scenario_scheduler.num_initial_states,
                world_size=self.world_size,
                rank=self.rank,
            )
        )
        with tempfile.TemporaryDirectory(
            prefix=f"dsrl-eval-events-rank-{self.rank:02d}-"
        ) as temp_dir:
            temp_root = Path(temp_dir)
            local_reset_event_path = temp_root / "reset_events.jsonl"
            local_outcome_event_path = temp_root / "trajectory_outcomes.jsonl"
            reset_id_logger = ParallelEnvResetIdLogger(
                local_reset_event_path,
                rank=self.rank,
                local_num_envs=self.eval_envs_per_device,
                mode="eval",
                attempt_id=self.attempt_id,
            )
            outcome_logger = ParallelEnvTrajectoryOutcomeLogger(
                local_outcome_event_path,
                rank=self.rank,
                local_num_envs=self.eval_envs_per_device,
                mode="eval",
                attempt_id=self.attempt_id,
            )

            self._begin_eval_pool()
            try:
                for task_id in self.scenario_scheduler.task_ids:
                    self._replace_task_env(
                        task_id=task_id,
                        eval_mode=True,
                        num_envs=len(local_reset_state_ids),
                    )
                    assert self.eval_env is not None
                    transitions, _ = self._collect_rollouts(
                        env=self.eval_env,
                        total_chunks=self.max_eval_chunks_per_episode,
                        deterministic=True,
                        save_video=False,
                        mode="multitask_eval",
                        reset_state_ids=list(local_reset_state_ids),
                        stop_when_all_envs_done=True,
                        preserve_train_state=False,
                        notify_rollout_hooks=False,
                        reduce_metrics=False,
                        show_progress=False,
                        enable_event_logging=True,
                        event_task_id=task_id,
                        reset_id_logger=reset_id_logger,
                        trajectory_outcome_logger=outcome_logger,
                    )
                    episodes = group_complete_episodes(
                        transitions,
                        num_envs=len(local_reset_state_ids),
                    )
                    counts[task_id, 0] += float(len(episodes))
                    counts[task_id, 1] += sum(
                        float(episode[-1].success) for episode in episodes
                    )
            finally:
                self._end_eval_pool()

            self._publish_eval_event_epoch_files(
                local_reset_event_path=local_reset_event_path,
                local_outcome_event_path=local_outcome_event_path,
                local_reset_state_ids=local_reset_state_ids,
                epoch=epoch,
                global_step=global_step,
            )
        dist.all_reduce(counts, op=dist.ReduceOp.SUM)
        metrics: dict[str, float] = {}
        total_count = 0.0
        total_success = 0.0
        for task_id in self.scenario_scheduler.task_ids:
            count = float(counts[task_id, 0].item())
            success = float(counts[task_id, 1].item())
            if count != float(self.scenario_scheduler.num_initial_states):
                raise RuntimeError(
                    f"task {task_id} evaluated {count} scenarios; "
                    f"expected {self.scenario_scheduler.num_initial_states}"
                )
            metrics[f"eval/task_{task_id}_success_rate"] = success / count
            metrics[f"eval/task_{task_id}_success_count"] = success
            metrics[f"eval/task_{task_id}_trajectory_count"] = count
            total_count += count
            total_success += success
        metrics["eval/success_rate"] = total_success / total_count
        metrics["eval/success_count"] = total_success
        metrics["eval/total_trajectories"] = total_count
        return metrics

    def _write_eval_metrics_epoch_file(
        self,
        eval_metrics: dict[str, float],
        *,
        metric_step: int,
        global_step: int,
        epoch: int,
    ) -> None:
        if self.rank != 0:
            return
        task_ids = tuple(int(task_id) for task_id in self.scenario_scheduler.task_ids)
        task_success_rates = {
            str(task_id): float(eval_metrics[f"eval/task_{task_id}_success_rate"])
            for task_id in task_ids
        }
        task_success_counts = {
            str(task_id): int(eval_metrics[f"eval/task_{task_id}_success_count"])
            for task_id in task_ids
        }
        task_trajectory_counts = {
            str(task_id): int(eval_metrics[f"eval/task_{task_id}_trajectory_count"])
            for task_id in task_ids
        }
        record = {
            "schema_version": 1,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "attempt_id": self.attempt_id,
            "config_signature": self.checkpoint_config_signature,
            "task_suite_name": self.task_suite_name,
            "policy_mode": "deterministic_actor_mean",
            "metric_step": int(metric_step),
            "global_step": int(global_step),
            "epoch": int(epoch),
            "total_trajectories": int(eval_metrics["eval/total_trajectories"]),
            "success_count": int(eval_metrics["eval/success_count"]),
            "success_rate": float(eval_metrics["eval/success_rate"]),
            "task_success_rates": task_success_rates,
            "task_success_counts": task_success_counts,
            "task_trajectory_counts": task_trajectory_counts,
        }
        payload = (json.dumps(record, indent=2, sort_keys=True) + "\n").encode("utf-8")
        output_path = self.eval_metrics_dir / (
            f"epoch_{epoch:04d}_global_step_{global_step:06d}.json"
        )
        _atomic_publish_payload(
            output_path,
            payload,
            local_prefix="dsrl-eval-metrics-",
        )

    def run(self) -> None:
        if self.start_iter_idx == self.max_iters and not self.only_eval:
            if self.rank == 0:
                print(
                    "[dsrl][multitask-actor-learner] training already complete",
                    flush=True,
                )
            dist.barrier()
            dist.destroy_process_group()
            return

        self._initialize_metric_logger(self.start_iter_idx)
        if self.multitask_algorithm == "sac":
            self._set_sac_noise_action_epoch(
                self.start_iter_idx // self.scenario_scheduler.rollout_batches_per_epoch
            )
        if self.resource_monitor is not None:
            self.resource_monitor.start()
            print(
                "[dsrl][resource-monitor] started "
                f"interval_sec={self.resource_monitor_sample_interval_sec:g} "
                f"output={self.resource_monitor.output_path} "
                f"cpu_capacity_cores={self.resource_monitor.cpu_capacity_cores:g}",
                flush=True,
            )
        if self.only_eval:
            completed_rollout_batches = int(self.start_iter_idx)
            eval_epoch = (
                completed_rollout_batches
                // self.scenario_scheduler.rollout_batches_per_epoch
            )
            eval_metrics = self._evaluate_multitask(
                epoch=eval_epoch,
                global_step=completed_rollout_batches,
            )
            if self.rank == 0:
                assert self.metric_logger is not None
                self._write_eval_metrics_epoch_file(
                    eval_metrics,
                    metric_step=completed_rollout_batches,
                    global_step=completed_rollout_batches,
                    epoch=eval_epoch,
                )
                if self.resource_monitor is not None:
                    self.resource_monitor.stop()
                    eval_metrics.update(
                        self.resource_monitor.summarize_since_last_log()
                    )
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
                rollout_used_initial_sac_bypass = (
                    self._sac_initial_rollout_bypass_active(
                        deterministic=False,
                        for_update=False,
                    )
                )
                sac_actor_updates_before_rollout = self.total_sac_actor_updates
            else:
                rollout_used_initial_sac_bypass = False
                sac_actor_updates_before_rollout = 0
            local_episodes, local_stats, local_task_counts = (
                self._collect_local_scenarios(assignment)
            )
            self._persist_local_rollout_payload(
                episodes=local_episodes,
                global_batch=iter_idx + 1,
            )
            global_episodes = self._gather_global_episodes(local_episodes)
            first_global_episode_id = (
                assignment.epoch * self.scenario_scheduler.total_scenarios
                + assignment.rollout_batch_in_epoch
                * self.scenario_scheduler.max_scenarios_per_rollout_batch
            ) * self.rollouts_per_scenario
            rollout_actor_mean: np.ndarray | None = None
            rollout_actor_logstd: np.ndarray | None = None
            if self.rank == 0 and self.noise_analysis_enabled:
                rollout_actor_mean, rollout_actor_logstd = (
                    self._actor_stats_for_transitions(global_episodes)
                )
            new_transition_count = self._ingest_global_episodes(global_episodes)
            rollout_metrics = self._global_rollout_metrics(
                local_stats,
                local_task_counts,
            )
            if self.rank == 0 and global_episodes:
                rollout_metrics["noise_latent_abs_max"] = max(
                    float(transition.action.abs().max().item())
                    for episode in global_episodes
                    for transition in episode.transitions
                )
            if self.multitask_algorithm == "sac":
                rollout_metrics["sac_initial_rollout_bypass"] = float(
                    rollout_used_initial_sac_bypass
                )
                rollout_metrics["sac_actor_updates_before_rollout"] = float(
                    sac_actor_updates_before_rollout
                )
            update_metrics = self._run_centralized_update(new_transition_count)
            self._finalize_replay_update(update_metrics)
            self._broadcast_actor()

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
                if self.multitask_algorithm == "awr":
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
                            "full_new_rollout_batch"
                        ),
                        "awr_diagnostic_weight_source": "raw_advantage",
                        "awr_loss_mode": self.awr_loss_mode,
                        "awr_beta": float(self.awr_beta),
                    }
                noise_analysis_metrics.update(
                    self.noise_artifact_writer.save_rollout_batch(
                        epoch=assignment.epoch + 1,
                        batch_in_epoch=assignment.rollout_batch_in_epoch + 1,
                        global_batch=iter_idx + 1,
                        arrays=rollout_arrays,
                        artifact_metadata=artifact_metadata,
                    )
                )

            epoch_complete = (
                assignment.rollout_batch_in_epoch + 1
                == self.scenario_scheduler.rollout_batches_per_epoch
            )
            if epoch_complete and self.noise_analysis_enabled:
                if self.rank == 0:
                    assert self.noise_artifact_writer is not None
                    noise_analysis_metrics.update(
                        self.noise_artifact_writer.save_epoch_summary(
                            epoch=assignment.epoch + 1
                        )
                    )
                noise_analysis_metrics.update(
                    self._save_fixed_probe_epoch_snapshot(epoch=assignment.epoch + 1)
                )

            eval_metrics: dict[str, float] = {}
            if (
                self.val_check_interval > 0
                and (iter_idx + 1) % self.val_check_interval == 0
            ):
                eval_metrics = self._evaluate_multitask(
                    epoch=assignment.epoch + 1,
                    global_step=iter_idx + 1,
                )

            if self.rank == 0:
                assert self.metric_logger is not None
                success_replay_size, failure_replay_size = (
                    self._current_replay_partition_sizes()
                )
                if eval_metrics:
                    self._write_eval_metrics_epoch_file(
                        eval_metrics,
                        metric_step=iter_idx,
                        global_step=iter_idx + 1,
                        epoch=assignment.epoch + 1,
                    )
                metrics_to_log = {
                    f"rollout/{key}": value for key, value in rollout_metrics.items()
                }
                metrics_to_log.update(
                    {f"train/{key}": value for key, value in update_metrics.items()}
                )
                metrics_to_log.update(eval_metrics)
                metrics_to_log.update(noise_analysis_metrics)
                if self.resource_monitor is not None:
                    metrics_to_log.update(
                        self.resource_monitor.summarize_since_last_log()
                    )
                metrics_to_log.update(
                    {
                        "train/replay_size": float(len(self.replay_buffer)),
                        "train/success_replay_size": float(success_replay_size),
                        "train/failure_replay_size": float(failure_replay_size),
                        "train/new_transition_count": float(new_transition_count),
                        "train/global_rollout_batch": float(iter_idx + 1),
                        "train/epoch": float(assignment.epoch + 1),
                        "train/rollout_batch_in_epoch": float(
                            assignment.rollout_batch_in_epoch + 1
                        ),
                        "train/epoch_progress": float(assignment.epoch)
                        + float(assignment.rollout_batch_in_epoch + 1)
                        / float(self.scenario_scheduler.rollout_batches_per_epoch),
                    }
                )
                self.metric_logger.log(metrics_to_log, step=iter_idx)
                print(
                    "[dsrl][multitask-actor-learner] "
                    f"global_batch={iter_idx + 1}/{self.max_iters} "
                    f"epoch={assignment.epoch + 1}/"
                    f"{self.scenario_scheduler.epochs} "
                    f"batch={assignment.rollout_batch_in_epoch + 1}/"
                    f"{self.scenario_scheduler.rollout_batches_per_epoch} "
                    f"trajectories={rollout_metrics['total_trajectories']:.0f} "
                    f"success={rollout_metrics['success_rate']:.4f} "
                    f"new_chunks={new_transition_count} "
                    f"success_buf={success_replay_size} "
                    f"failure_buf={failure_replay_size}",
                    flush=True,
                )

            save_reasons: list[str] = []
            if (iter_idx + 1) % self.save_interval == 0:
                save_reasons.append("interval")
            if iter_idx + 1 == self.max_iters:
                save_reasons.append("final")
            if save_reasons:
                self._save_checkpoint(
                    iter_idx=iter_idx,
                    save_reason="+".join(save_reasons),
                )

        dist.barrier()
        if self.rank == 0:
            assert self.metric_logger is not None
            if self.resource_monitor is not None:
                self.resource_monitor.stop()
            self.metric_logger.finish()
        dist.destroy_process_group()


class LiberoDSRLMultitaskPPOTrainer(
    MultiTaskActorLearnerMixin,
    LiberoDSRLPPOTrainer,
):
    multitask_algorithm = "ppo"


class LiberoDSRLMultitaskAWRTrainer(
    MultiTaskActorLearnerMixin,
    LiberoDSRLAWRTrainer,
):
    multitask_algorithm = "awr"


class LiberoDSRLMultitaskSACTrainer(
    MultiTaskActorLearnerMixin,
    LiberoDSRLSACTrainer,
):
    multitask_algorithm = "sac"
