# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
#
# Modified for the NSL release.

from __future__ import annotations

import copy
import math
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel

from src.runners.dsrl_value import predict_values


@dataclass(eq=False)
class Transition:
    state: torch.Tensor
    next_state: torch.Tensor
    action: torch.Tensor
    old_logprob: torch.Tensor
    reward: torch.Tensor
    done: torch.Tensor
    executed_steps: int = 0
    success: bool = False
    env_id: int = -1
    effective: bool = False
    returns: float = 0.0
    mc_return_valid: bool = False
    advantage: float = 0.0
    advantage_raw: float = 0.0
    value_target: float = 0.0
    task_id: int = -1
    pixels: torch.Tensor | None = None
    next_pixels: torch.Tensor | None = None


@dataclass(frozen=True)
class CompletedReplayTrajectory:
    success: bool
    transitions: tuple[Transition, ...]


def transition_to_state(transition: Transition) -> dict[str, Any]:
    state = {
        field_name: copy.deepcopy(getattr(transition, field_name))
        for field_name in Transition.__dataclass_fields__
    }
    for optional_field in (
        "pixels",
        "next_pixels",
    ):
        if state[optional_field] is None:
            state.pop(optional_field)
    return state


def transition_from_state(state: Any) -> Transition:
    if not isinstance(state, dict):
        raise TypeError(f"transition state must be a mapping, got {type(state).__name__}")
    expected_fields = set(Transition.__dataclass_fields__)
    optional_fields = {
        "task_id",
        "executed_steps",
        "pixels",
        "next_pixels",
    }
    required_fields = expected_fields - optional_fields
    actual_fields = set(state)
    if not required_fields.issubset(actual_fields) or not actual_fields.issubset(
        expected_fields
    ):
        raise ValueError(
            "transition state fields mismatch: "
            f"required={sorted(required_fields)}, optional={sorted(optional_fields)}, "
            f"actual={sorted(state)}"
        )
    return Transition(
        **{
            key: copy.deepcopy(state[key])
            for key in expected_fields
            if key in state
        }
    )


def transition_sequence_to_state(
    transitions: list[Transition],
    *,
    encoder: Callable[[Transition], dict[str, Any]] = transition_to_state,
) -> list[dict[str, Any]]:
    return [encoder(transition) for transition in transitions]


def transition_sequence_from_state(
    states: Any,
    *,
    decoder: Callable[[Any], Transition] = transition_from_state,
) -> list[Transition]:
    if not isinstance(states, list):
        raise TypeError(
            f"transition sequence state must be a list, got {type(states).__name__}"
        )
    return [decoder(state) for state in states]


def indices_for_transition_subset(
    data: list[Transition],
    subset: list[Transition],
    *,
    label: str,
) -> list[int]:
    indices_by_identity = {id(transition): index for index, transition in enumerate(data)}
    indices: list[int] = []
    for transition in subset:
        try:
            indices.append(indices_by_identity[id(transition)])
        except KeyError as exc:
            raise ValueError(f"{label} contains a transition not present in replay data") from exc
    return indices


def transition_subset_from_indices(
    data: list[Transition],
    indices: Any,
    *,
    label: str,
) -> list[Transition]:
    if not isinstance(indices, list):
        raise TypeError(f"{label} indices must be a list")
    subset: list[Transition] = []
    for raw_index in indices:
        index = int(raw_index)
        if index < 0 or index >= len(data):
            raise ValueError(
                f"{label} transition index {index} is outside replay size {len(data)}"
            )
        subset.append(data[index])
    return subset


def resolve_replay_capacity(
    *,
    local_transitions_per_iter: int,
    num_envs: int,
    capacity_in_iters: float,
) -> int:
    capacity = int(math.ceil(float(local_transitions_per_iter) * float(capacity_in_iters)))
    if capacity % int(num_envs) != 0:
        capacity = (
            (capacity + int(num_envs) - 1) // int(num_envs)
        ) * int(num_envs)
    return capacity


def _split_capacity_across_tasks(
    capacity: int,
    *,
    task_ids: tuple[int, ...],
    num_envs: int,
) -> dict[int, int]:
    if capacity <= 0 or capacity % num_envs != 0:
        raise ValueError(
            f"capacity={capacity} must be positive and divisible by num_envs={num_envs}"
        )
    capacity_units = capacity // num_envs
    if capacity_units < len(task_ids):
        raise ValueError(
            "task-aware replay capacity must provide at least one num_envs-sized "
            f"unit per task, got capacity={capacity}, num_envs={num_envs}, "
            f"tasks={len(task_ids)}"
        )
    base_units, extra_units = divmod(capacity_units, len(task_ids))
    return {
        task_id: (base_units + int(index < extra_units)) * num_envs
        for index, task_id in enumerate(task_ids)
    }


def _rotating_equal_quotas(
    total: int,
    *,
    task_ids: tuple[int, ...],
    offset: int,
) -> dict[int, int]:
    if total < 0:
        raise ValueError(f"quota total must be non-negative, got {total}")
    base, extra = divmod(total, len(task_ids))
    quotas = dict.fromkeys(task_ids, base)
    for index in range(extra):
        task_id = task_ids[(offset + index) % len(task_ids)]
        quotas[task_id] += 1
    return quotas


def _task_outcome_quotas(
    batch_size: int,
    *,
    task_ids: tuple[int, ...],
    sample_call_index: int,
) -> dict[int, tuple[int, int]]:
    if batch_size <= 0 or batch_size % 2 != 0:
        raise ValueError(
            f"task-aware 50:50 replay requires a positive even batch size, got {batch_size}"
        )
    per_outcome = batch_size // 2
    success_quotas = _rotating_equal_quotas(
        per_outcome,
        task_ids=task_ids,
        offset=sample_call_index,
    )
    success_remainder = per_outcome % len(task_ids)
    failure_quotas = _rotating_equal_quotas(
        per_outcome,
        task_ids=task_ids,
        offset=sample_call_index + success_remainder,
    )
    return {
        task_id: (success_quotas[task_id], failure_quotas[task_id])
        for task_id in task_ids
    }


def _task_sampling_quotas(
    batch_size: int,
    *,
    task_ids: tuple[int, ...],
    sample_call_index: int,
    outcome_sampling: str,
    task_sizes: dict[int, tuple[int, int]],
) -> dict[int, tuple[int, int]]:
    quotas = _task_outcome_quotas(
        batch_size, task_ids=task_ids, sample_call_index=sample_call_index,
    )
    if outcome_sampling == "balanced":
        return quotas
    # Binomial outcome counts + uniform draws within each outcome are exactly
    # uniform chunk draws within the task, while retaining equal task quotas.
    for task_id, (success_quota, failure_quota) in quotas.items():
        success_count, failure_count = task_sizes[task_id]
        total = success_count + failure_count
        if total <= 0:
            raise ValueError(f"Task {task_id} has no replay entries")
        task_quota = success_quota + failure_quota
        successes = int(np.random.binomial(task_quota, success_count / total))
        quotas[task_id] = (successes, task_quota - successes)
    return quotas


def _validate_task_trajectory(
    trajectory: list[Transition],
    *,
    task_id: int,
    valid_task_ids: tuple[int, ...],
) -> None:
    if task_id not in valid_task_ids:
        raise ValueError(f"task_id={task_id} is not in configured tasks {valid_task_ids}")
    if not trajectory:
        raise ValueError("completed trajectory must not be empty")
    for transition in trajectory:
        if transition.task_id not in {-1, task_id}:
            raise ValueError(
                "trajectory contains a conflicting task ID: "
                f"expected {task_id}, got {transition.task_id}"
            )
        transition.task_id = task_id


class ReplayBuffer:
    def __init__(
        self,
        capacity: int,
        num_envs: int,
        verbose: bool,
    ):
        assert capacity % num_envs == 0, (
            f"replay capacity={capacity} must be divisible by num_envs={num_envs}"
        )
        self.capacity = capacity
        self.num_envs = num_envs
        self.verbose = verbose

        self.data: list[Transition] = []
        self.env_queues: list[list[Transition]] = [[] for _ in range(num_envs)]
        self._pending_by_env: list[list[Transition]] = [[] for _ in range(num_envs)]
        self._recent_success = deque(maxlen=100)

    def __len__(self) -> int:
        return len(self.data)

    def _remove_entry(self, entry: Transition) -> None:
        env_id = entry.env_id
        if entry in self.env_queues[env_id]:
            self.env_queues[env_id].remove(entry)
        if entry in self._pending_by_env[env_id]:
            self._pending_by_env[env_id].remove(entry)

    def _append_entry(self, entry: Transition) -> None:
        self.data.append(entry)
        self.env_queues[entry.env_id].append(entry)
        while len(self.data) > self.capacity:
            dropped = self.data.pop(0)
            self._remove_entry(dropped)

    def _mark_completed_trajectory(self, trajectory: list[Transition], gamma: float) -> None:
        running_return = 0.0
        for transition in reversed(trajectory):
            running_return = float(transition.reward) + gamma * running_return
            transition.returns = running_return
            transition.effective = True

        success = bool(trajectory[-1].success)
        self._recent_success.append(1 if success else 0)

    def recent_success_rate(self) -> float:
        total = len(self._recent_success)
        if total == 0:
            return 0.0
        return float(sum(self._recent_success)) / float(total)

    def add_rollout(self, transitions: list[Transition], gamma: float) -> None:
        for transition_idx, transition in enumerate(transitions):
            env_id = transition_idx % self.num_envs
            transition.env_id = env_id
            transition.effective = False
            transition.returns = 0.0
            transition.advantage = 0.0
            transition.advantage_raw = 0.0
            transition.value_target = 0.0

            self._append_entry(transition)
            self._pending_by_env[env_id].append(transition)

            if bool(transition.done):
                finished = self._pending_by_env[env_id]
                assert finished, "pending trajectory should not be empty when done=True"
                self._mark_completed_trajectory(finished, gamma)
                self._pending_by_env[env_id] = []

    def effective_entries(self) -> list[Transition]:
        return [transition for transition in self.data if transition.effective]

    def _effective_entries(self) -> list[Transition]:
        return self.effective_entries()

    def prepare_gae_targets(
        self,
        value_model: DistributedDataParallel,
        device: torch.device,
        gamma: float,
        gae_lambda: float,
        do_adv_norm: bool,
        adv_norm_eps: float,
        advantage_clip: float,
        gpu_timings: list[tuple[torch.cuda.Event, torch.cuda.Event]],
    ) -> int:
        effective_entries = self.effective_entries()
        if not effective_entries:
            return 0

        states = torch.stack([entry.state for entry in effective_entries], dim=0).to(
            device
        )
        next_states = torch.stack(
            [entry.next_state for entry in effective_entries], dim=0
        ).to(device)

        start_event = None
        if device.type == "cuda":
            with torch.cuda.device(device):
                start_event = torch.cuda.Event(enable_timing=True)
                start_event.record()
        with torch.no_grad():
            values_device = predict_values(value_model, states).detach()
            next_values_device = predict_values(value_model, next_states).detach()
        if start_event is not None:
            with torch.cuda.device(device):
                end_event = torch.cuda.Event(enable_timing=True)
                end_event.record()
            gpu_timings.append((start_event, end_event))
        values = values_device.cpu()
        next_values = next_values_device.cpu()

        next_value_by_id: dict[int, float] = {}
        for index, entry in enumerate(effective_entries):
            entry_value = float(values[index].item())
            entry_next_value = float(next_values[index].item())
            entry.value_target = entry_value
            entry.advantage = 0.0
            entry.returns = entry.returns
            next_value_by_id[id(entry)] = entry_next_value

        for env_id in range(self.num_envs):
            env_entries = [entry for entry in self.env_queues[env_id] if entry.effective]
            if not env_entries:
                continue

            gae = 0.0
            for entry in reversed(env_entries):
                done_mask = 0.0 if bool(entry.done) else 1.0
                delta = (
                    float(entry.reward)
                    + gamma * next_value_by_id[id(entry)] * done_mask
                    - entry.value_target
                )
                gae = delta + gamma * gae_lambda * done_mask * gae
                entry.advantage_raw = gae
                entry.advantage = gae
                entry.value_target = gae + entry.value_target

        if do_adv_norm:
            advantages = torch.tensor(
                [entry.advantage for entry in effective_entries], dtype=torch.float32
            )
            mean = float(advantages.mean().item())
            std = float(advantages.std(unbiased=False).item())
            denom = std + adv_norm_eps
            for entry in effective_entries:
                normalized_adv = (entry.advantage - mean) / denom
                entry.advantage = float(
                    np.clip(normalized_adv, -advantage_clip, advantage_clip)
                )

        return len(effective_entries)

    def sample(self, batch_size: int) -> list[Transition]:
        effective_entries = self.effective_entries()
        assert effective_entries, "No effective transitions available in replay buffer"
        indices = np.random.choice(len(effective_entries), size=batch_size, replace=True)
        return [effective_entries[int(index)] for index in indices]

    def discard_pending(self) -> int:
        pending_transitions = [
            transition
            for pending in self._pending_by_env
            for transition in pending
        ]
        pending_ids = {id(transition) for transition in pending_transitions}
        if pending_ids:
            self.data = [
                transition for transition in self.data if id(transition) not in pending_ids
            ]
            self.env_queues = [
                [transition for transition in queue if id(transition) not in pending_ids]
                for queue in self.env_queues
            ]
        for pending in self._pending_by_env:
            pending.clear()
        return len(pending_transitions)

    def clear(self) -> None:
        self.data.clear()
        for queue in self.env_queues:
            queue.clear()
        for pending in self._pending_by_env:
            pending.clear()
        self._recent_success.clear()

    def state_dict(
        self,
        *,
        transition_encoder: Callable[
            [Transition], dict[str, Any]
        ] = transition_to_state,
    ) -> dict[str, Any]:
        return {
            "type": type(self).__name__,
            "capacity": int(self.capacity),
            "num_envs": int(self.num_envs),
            "data": transition_sequence_to_state(
                self.data,
                encoder=transition_encoder,
            ),
            "env_queue_indices": [
                indices_for_transition_subset(
                    self.data,
                    queue,
                    label=f"env_queues[{env_id}]",
                )
                for env_id, queue in enumerate(self.env_queues)
            ],
            "pending_indices": [
                indices_for_transition_subset(
                    self.data,
                    pending,
                    label=f"pending_by_env[{env_id}]",
                )
                for env_id, pending in enumerate(self._pending_by_env)
            ],
            "recent_success": list(self._recent_success),
            "recent_success_maxlen": self._recent_success.maxlen,
        }

    def load_state_dict(
        self,
        state: Any,
        *,
        transition_decoder: Callable[[Any], Transition] = transition_from_state,
    ) -> None:
        if not isinstance(state, dict):
            raise TypeError(f"replay state must be a mapping, got {type(state).__name__}")
        if state.get("type") != type(self).__name__:
            raise ValueError(
                f"replay type mismatch: checkpoint={state.get('type')!r}, "
                f"current={type(self).__name__!r}"
            )
        if int(state.get("capacity", -1)) != self.capacity:
            raise ValueError(
                f"replay capacity mismatch: checkpoint={state.get('capacity')}, "
                f"current={self.capacity}"
            )
        if int(state.get("num_envs", -1)) != self.num_envs:
            raise ValueError(
                f"replay num_envs mismatch: checkpoint={state.get('num_envs')}, "
                f"current={self.num_envs}"
            )

        data = transition_sequence_from_state(
            state.get("data"),
            decoder=transition_decoder,
        )
        if len(data) > self.capacity:
            raise ValueError(
                f"checkpoint replay size {len(data)} exceeds capacity {self.capacity}"
            )
        env_queue_indices = state.get("env_queue_indices")
        pending_indices = state.get("pending_indices")
        if not isinstance(env_queue_indices, list) or len(env_queue_indices) != self.num_envs:
            raise ValueError("env_queue_indices must contain one list per environment")
        if not isinstance(pending_indices, list) or len(pending_indices) != self.num_envs:
            raise ValueError("pending_indices must contain one list per environment")
        env_queues = [
            transition_subset_from_indices(
                data,
                indices,
                label=f"env_queues[{env_id}]",
            )
            for env_id, indices in enumerate(env_queue_indices)
        ]
        pending_by_env = [
            transition_subset_from_indices(
                data,
                indices,
                label=f"pending_by_env[{env_id}]",
            )
            for env_id, indices in enumerate(pending_indices)
        ]
        recent_success_maxlen = int(state.get("recent_success_maxlen", 0))
        if recent_success_maxlen != self._recent_success.maxlen:
            raise ValueError(
                "recent-success window mismatch: "
                f"checkpoint={recent_success_maxlen}, current={self._recent_success.maxlen}"
            )

        self.data = data
        self.env_queues = env_queues
        self._pending_by_env = pending_by_env
        self._recent_success = deque(
            (int(value) for value in state.get("recent_success", [])),
            maxlen=recent_success_maxlen,
        )


class CompletedTrajectoryReplayBuffer(ReplayBuffer):
    def add_completed_trajectory(
        self,
        trajectory: list[Transition],
        *,
        gamma: float,
        env_id: int,
    ) -> None:
        if not trajectory:
            raise ValueError("completed trajectory must not be empty")
        if not (0 <= env_id < self.num_envs):
            raise ValueError(f"env_id must be in [0, {self.num_envs}), got {env_id}")
        if not bool(trajectory[-1].done):
            raise ValueError("completed trajectory must end with done=True")

        for transition in trajectory:
            transition.env_id = env_id
            transition.effective = False
            transition.returns = 0.0
            transition.advantage = 0.0
            transition.advantage_raw = 0.0
            transition.value_target = 0.0
            self._append_entry(transition)

        self._mark_completed_trajectory(trajectory, gamma)

    def effective_size(self) -> int:
        return len(self.effective_entries())


class UniformCompletedReplayBuffer(CompletedTrajectoryReplayBuffer):
    """One FIFO capacity, uniform chunk sampling, with explicit episode labels.

    Shared by multitask PPO/AWR/SAC; complete-episode ingestion preserves MC
    targets and the existing per-environment GAE boundaries.
    """

    def __init__(
        self, *, capacity: int, num_envs: int, verbose: bool,
        recent_success_window: int = 100,
    ) -> None:
        if capacity <= 0 or num_envs <= 0 or recent_success_window <= 0:
            raise ValueError("Replay capacity, num_envs and success window must be positive")
        super().__init__(capacity=capacity, num_envs=num_envs, verbose=verbose)
        self._recent_success = deque(maxlen=recent_success_window)
        self._episode_outcomes: dict[int, bool] = {}

    def _remove_entry(self, entry: Transition) -> None:
        super()._remove_entry(entry)
        self._episode_outcomes.pop(id(entry), None)

    def add_completed_trajectory(
        self, trajectory: list[Transition], *, gamma: float, env_id: int,
    ) -> None:
        super().add_completed_trajectory(trajectory, gamma=gamma, env_id=env_id)
        outcome = bool(trajectory[-1].success)
        for transition in trajectory:
            transition.mc_return_valid = True
        # Only this suffix remains resident if one episode exceeds capacity.
        for transition in trajectory[-self.capacity:]:
            self._episode_outcomes[id(transition)] = outcome

    def ready(self, batch_size: int) -> bool:
        if batch_size <= 0:
            raise ValueError("Replay batch_size must be positive")
        return len(self) > 0

    def effective_entries(self) -> list[Transition]:
        # Every entry is ingested as part of a completed episode. Avoid an
        # O(capacity) filter on every SAC/AWR minibatch draw.
        return self.data

    def sample_with_outcomes(self, batch_size: int) -> list[tuple[Transition, bool]]:
        return [(entry, self._outcome(entry)) for entry in self.sample(batch_size)]

    def _outcome(self, entry: Transition) -> bool:
        return self._episode_outcomes[id(entry)]

    def success_size(self) -> int:
        return sum(self._outcome(entry) for entry in self.data)

    def failure_size(self) -> int:
        return len(self) - self.success_size()

    def clear(self) -> None:
        super().clear()
        self._episode_outcomes.clear()

    def state_dict(self, **kwargs) -> dict[str, Any]:
        state = super().state_dict(**kwargs)
        state["episode_outcomes"] = [self._outcome(entry) for entry in self.data]
        return state

    def load_state_dict(self, state: Any, **kwargs) -> None:
        super().load_state_dict(state, **kwargs)
        outcomes = state.get("episode_outcomes")
        if (not isinstance(outcomes, list) or len(outcomes) != len(self.data)
                or any(not isinstance(outcome, bool) for outcome in outcomes)):
            raise ValueError("Uniform replay requires one episode outcome per chunk")
        self._episode_outcomes = {
            id(entry): outcome for entry, outcome in zip(self.data, outcomes)
        }
        for entry in self.data:
            if not entry.mc_return_valid:
                raise ValueError("Uniform completed replay requires valid MC returns")


class SuccessFailureReplayBuffer:
    def __init__(
        self,
        *,
        success_capacity: int,
        failure_capacity: int,
        num_envs: int,
        success_sample_ratio: float,
        verbose: bool,
        recent_success_window: int = 100,
    ):
        if success_capacity <= 0:
            raise ValueError(f"success_capacity must be > 0, got {success_capacity}")
        if failure_capacity <= 0:
            raise ValueError(f"failure_capacity must be > 0, got {failure_capacity}")
        if num_envs <= 0:
            raise ValueError(f"num_envs must be > 0, got {num_envs}")
        if not (0.0 < success_sample_ratio < 1.0):
            raise ValueError(
                "success_sample_ratio must be in (0, 1), "
                f"got {success_sample_ratio}"
            )
        if recent_success_window <= 0:
            raise ValueError(
                f"recent_success_window must be > 0, got {recent_success_window}"
            )

        self.num_envs = num_envs
        self.verbose = verbose
        self.success_sample_ratio = float(success_sample_ratio)
        self.success_buffer = CompletedTrajectoryReplayBuffer(
            capacity=success_capacity,
            num_envs=num_envs,
            verbose=verbose,
        )
        self.failure_buffer = CompletedTrajectoryReplayBuffer(
            capacity=failure_capacity,
            num_envs=num_envs,
            verbose=verbose,
        )
        self._pending_by_env: list[list[Transition]] = [[] for _ in range(num_envs)]
        self._recent_success = deque(maxlen=recent_success_window)

    def __len__(self) -> int:
        return len(self.success_buffer) + len(self.failure_buffer)

    def success_size(self) -> int:
        return len(self.success_buffer)

    def failure_size(self) -> int:
        return len(self.failure_buffer)

    def success_effective_size(self) -> int:
        return self.success_buffer.effective_size()

    def failure_effective_size(self) -> int:
        return self.failure_buffer.effective_size()

    def failure_entries(self) -> list[Transition]:
        return self.failure_buffer.data

    def recent_success_rate(self) -> float:
        total = len(self._recent_success)
        if total == 0:
            return 0.0
        return float(sum(self._recent_success)) / float(total)

    def balanced_batch_sizes(self, batch_size: int) -> tuple[int, int]:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")

        success_batch_size = int(batch_size * self.success_sample_ratio)
        failure_batch_size = batch_size - success_batch_size
        if success_batch_size <= 0 or failure_batch_size <= 0:
            raise ValueError(
                "Balanced replay split produced a zero-sized side, "
                f"got success_batch_size={success_batch_size}, "
                f"failure_batch_size={failure_batch_size}, batch_size={batch_size}"
            )
        if math.isclose(self.success_sample_ratio, 0.5) and success_batch_size != failure_batch_size:
            raise ValueError(
                "success_sample_ratio=0.5 requires an even batch_size for exact 1:1 sampling, "
                f"got batch_size={batch_size}"
            )
        return success_batch_size, failure_batch_size

    def _balanced_batch_sizes(self, batch_size: int) -> tuple[int, int]:
        return self.balanced_batch_sizes(batch_size)

    def ready(self, batch_size: int) -> bool:
        self.balanced_batch_sizes(batch_size)
        return self.success_effective_size() > 0 and self.failure_effective_size() > 0

    def add_rollout(
        self,
        transitions: list[Transition],
        gamma: float,
    ) -> list[CompletedReplayTrajectory]:
        completed_trajectories: list[CompletedReplayTrajectory] = []
        for transition_idx, transition in enumerate(transitions):
            env_id = transition_idx % self.num_envs
            transition.env_id = env_id
            transition.effective = False
            transition.returns = 0.0
            transition.advantage = 0.0
            transition.advantage_raw = 0.0
            transition.value_target = 0.0
            self._pending_by_env[env_id].append(transition)

            if bool(transition.done):
                finished = self._pending_by_env[env_id]
                if not finished:
                    raise AssertionError(
                        "pending trajectory should not be empty when done=True"
                    )
                is_success = bool(finished[-1].success)
                target_buffer = self.success_buffer if is_success else self.failure_buffer
                target_buffer.add_completed_trajectory(
                    finished,
                    gamma=gamma,
                    env_id=env_id,
                )
                completed_trajectories.append(
                    CompletedReplayTrajectory(
                        success=is_success,
                        transitions=tuple(finished),
                    )
                )
                self._recent_success.append(1 if is_success else 0)
                self._pending_by_env[env_id] = []
        return completed_trajectories

    def add_completed_trajectory(
        self,
        trajectory: list[Transition],
        *,
        gamma: float,
        env_id: int = 0,
    ) -> CompletedReplayTrajectory:
        if not trajectory:
            raise ValueError("completed trajectory must not be empty")
        is_success = bool(trajectory[-1].success)
        target_buffer = self.success_buffer if is_success else self.failure_buffer
        target_buffer.add_completed_trajectory(
            trajectory,
            gamma=gamma,
            env_id=env_id,
        )
        completed = CompletedReplayTrajectory(
            success=is_success,
            transitions=tuple(trajectory),
        )
        self._recent_success.append(1 if is_success else 0)
        return completed

    def prepare_gae_targets(
        self,
        value_model,
        device: torch.device,
        gamma: float,
        gae_lambda: float,
        do_adv_norm: bool,
        adv_norm_eps: float,
        advantage_clip: float,
        gpu_timings: list[tuple[torch.cuda.Event, torch.cuda.Event]],
    ) -> int:
        success_count = self.success_buffer.prepare_gae_targets(
            value_model=value_model,
            device=device,
            gamma=gamma,
            gae_lambda=gae_lambda,
            do_adv_norm=False,
            adv_norm_eps=adv_norm_eps,
            advantage_clip=advantage_clip,
            gpu_timings=gpu_timings,
        )
        failure_count = self.failure_buffer.prepare_gae_targets(
            value_model=value_model,
            device=device,
            gamma=gamma,
            gae_lambda=gae_lambda,
            do_adv_norm=False,
            adv_norm_eps=adv_norm_eps,
            advantage_clip=advantage_clip,
            gpu_timings=gpu_timings,
        )

        if success_count == 0 or failure_count == 0:
            return 0

        effective_entries = (
            self.success_buffer.effective_entries()
            + self.failure_buffer.effective_entries()
        )
        if do_adv_norm:
            advantages = torch.tensor(
                [entry.advantage for entry in effective_entries],
                dtype=torch.float32,
            )
            mean = float(advantages.mean().item())
            std = float(advantages.std(unbiased=False).item())
            denom = std + adv_norm_eps
            for entry in effective_entries:
                normalized_adv = (entry.advantage - mean) / denom
                entry.advantage = float(
                    np.clip(normalized_adv, -advantage_clip, advantage_clip)
                )

        return success_count + failure_count

    def sample_with_outcomes(
        self,
        batch_size: int,
    ) -> list[tuple[Transition, bool]]:
        success_batch_size, failure_batch_size = self.balanced_batch_sizes(batch_size)
        if not self.ready(batch_size):
            raise AssertionError(
                "Balanced split replay requires both success and failure buffers to have "
                "effective transitions before sampling"
            )

        labeled_batch = [
            (transition, True)
            for transition in self.success_buffer.sample(success_batch_size)
        ] + [
            (transition, False)
            for transition in self.failure_buffer.sample(failure_batch_size)
        ]
        shuffled_indices = np.random.permutation(len(labeled_batch))
        return [labeled_batch[int(index)] for index in shuffled_indices]

    def sample(self, batch_size: int) -> list[Transition]:
        return [
            transition
            for transition, _ in self.sample_with_outcomes(batch_size)
        ]

    def discard_pending(self) -> int:
        discarded = sum(len(pending) for pending in self._pending_by_env)
        for pending in self._pending_by_env:
            pending.clear()
        return discarded

    def clear(self) -> None:
        self.success_buffer.clear()
        self.failure_buffer.clear()
        self.discard_pending()
        self._recent_success.clear()

    def state_dict(
        self,
        *,
        transition_encoder: Callable[
            [Transition], dict[str, Any]
        ] = transition_to_state,
    ) -> dict[str, Any]:
        return {
            "type": type(self).__name__,
            "num_envs": int(self.num_envs),
            "success_sample_ratio": float(self.success_sample_ratio),
            "success_buffer": self.success_buffer.state_dict(
                transition_encoder=transition_encoder
            ),
            "failure_buffer": self.failure_buffer.state_dict(
                transition_encoder=transition_encoder
            ),
            "pending_by_env": [
                transition_sequence_to_state(
                    pending,
                    encoder=transition_encoder,
                )
                for pending in self._pending_by_env
            ],
            "recent_success": list(self._recent_success),
            "recent_success_maxlen": self._recent_success.maxlen,
        }

    def load_state_dict(
        self,
        state: Any,
        *,
        transition_decoder: Callable[[Any], Transition] = transition_from_state,
    ) -> None:
        if not isinstance(state, dict):
            raise TypeError("split replay state must be a mapping")
        if state.get("type") != type(self).__name__:
            raise ValueError(
                f"split replay type mismatch: checkpoint={state.get('type')!r}, "
                f"current={type(self).__name__!r}"
            )
        if int(state.get("num_envs", -1)) != self.num_envs:
            raise ValueError("split replay num_envs mismatch")
        if not math.isclose(
            float(state.get("success_sample_ratio", -1.0)),
            self.success_sample_ratio,
        ):
            raise ValueError("split replay success_sample_ratio mismatch")
        pending_states = state.get("pending_by_env")
        if not isinstance(pending_states, list) or len(pending_states) != self.num_envs:
            raise ValueError("pending_by_env must contain one list per environment")
        recent_success_maxlen = int(state.get("recent_success_maxlen", 0))
        if recent_success_maxlen != self._recent_success.maxlen:
            raise ValueError("split replay recent-success window mismatch")

        self.success_buffer.load_state_dict(
            state.get("success_buffer"),
            transition_decoder=transition_decoder,
        )
        self.failure_buffer.load_state_dict(
            state.get("failure_buffer"),
            transition_decoder=transition_decoder,
        )
        self._pending_by_env = [
            transition_sequence_from_state(
                pending_state,
                decoder=transition_decoder,
            )
            for pending_state in pending_states
        ]
        self._recent_success = deque(
            (int(value) for value in state.get("recent_success", [])),
            maxlen=recent_success_maxlen,
        )


class TaskAwareSuccessFailureReplayBuffer:
    """Per-task, per-outcome replay with task-balanced minibatch sampling."""

    def __init__(
        self,
        *,
        task_ids: tuple[int, ...],
        success_capacity: int,
        failure_capacity: int,
        num_envs: int,
        success_sample_ratio: float,
        verbose: bool,
        recent_success_window: int = 100,
        outcome_sampling: str = "balanced",
    ) -> None:
        if not task_ids or len(set(task_ids)) != len(task_ids):
            raise ValueError(f"task_ids must be non-empty and unique, got {task_ids}")
        if not math.isclose(success_sample_ratio, 0.5):
            raise ValueError(
                "task-aware replay currently defines exact 50:50 outcome sampling, "
                f"got success_sample_ratio={success_sample_ratio}"
            )
        if recent_success_window <= 0:
            raise ValueError(
                f"recent_success_window must be > 0, got {recent_success_window}"
            )
        if outcome_sampling not in {"balanced", "empirical"}:
            raise ValueError(f"Unknown outcome_sampling: {outcome_sampling!r}")
        self.outcome_sampling = outcome_sampling
        self.task_ids = tuple(int(task_id) for task_id in task_ids)
        self.num_envs = int(num_envs)
        self.verbose = bool(verbose)
        self.success_sample_ratio = float(success_sample_ratio)
        self.success_capacities = _split_capacity_across_tasks(
            success_capacity,
            task_ids=self.task_ids,
            num_envs=self.num_envs,
        )
        self.failure_capacities = _split_capacity_across_tasks(
            failure_capacity,
            task_ids=self.task_ids,
            num_envs=self.num_envs,
        )
        self.success_buffers = {
            task_id: CompletedTrajectoryReplayBuffer(
                capacity=self.success_capacities[task_id],
                num_envs=self.num_envs,
                verbose=self.verbose,
            )
            for task_id in self.task_ids
        }
        self.failure_buffers = {
            task_id: CompletedTrajectoryReplayBuffer(
                capacity=self.failure_capacities[task_id],
                num_envs=self.num_envs,
                verbose=self.verbose,
            )
            for task_id in self.task_ids
        }
        self._recent_success = deque(maxlen=recent_success_window)
        self._sample_call_index = 0
        self._sample_counts = np.zeros((len(self.task_ids), 2), dtype=np.int64)
        self._sample_unique_counts = np.zeros(
            (len(self.task_ids), 2), dtype=np.int64
        )

    def __len__(self) -> int:
        return self.success_size() + self.failure_size()

    def success_size(self) -> int:
        return sum(len(buffer) for buffer in self.success_buffers.values())

    def failure_size(self) -> int:
        return sum(len(buffer) for buffer in self.failure_buffers.values())

    def success_effective_size(self) -> int:
        return sum(buffer.effective_size() for buffer in self.success_buffers.values())

    def failure_effective_size(self) -> int:
        return sum(buffer.effective_size() for buffer in self.failure_buffers.values())

    def failure_entries(self) -> list[Transition]:
        return [
            transition
            for task_id in self.task_ids
            for transition in self.failure_buffers[task_id].data
        ]

    def recent_success_rate(self) -> float:
        if not self._recent_success:
            return 0.0
        return float(sum(self._recent_success)) / float(len(self._recent_success))

    def task_sizes(self) -> dict[int, tuple[int, int]]:
        return {
            task_id: (
                self.success_buffers[task_id].effective_size(),
                self.failure_buffers[task_id].effective_size(),
            )
            for task_id in self.task_ids
        }

    def ready(self, batch_size: int) -> bool:
        _task_outcome_quotas(
            batch_size,
            task_ids=self.task_ids,
            sample_call_index=self._sample_call_index,
        )
        task_sizes = self.task_sizes()
        all_tasks_present = all(
            success_count + failure_count > 0
            for success_count, failure_count in task_sizes.values()
        )
        return (
            all_tasks_present
            and (
                self.outcome_sampling == "empirical"
                or (
                    self.success_effective_size() > 0
                    and self.failure_effective_size() > 0
                )
            )
        )

    def balanced_batch_sizes(self, batch_size: int) -> tuple[int, int]:
        _task_outcome_quotas(
            batch_size,
            task_ids=self.task_ids,
            sample_call_index=self._sample_call_index,
        )
        return batch_size // 2, batch_size // 2

    def _balanced_batch_sizes(self, batch_size: int) -> tuple[int, int]:
        return self.balanced_batch_sizes(batch_size)

    def add_completed_trajectory(
        self,
        trajectory: list[Transition],
        *,
        task_id: int,
        gamma: float,
        env_id: int = 0,
    ) -> CompletedReplayTrajectory:
        _validate_task_trajectory(
            trajectory,
            task_id=task_id,
            valid_task_ids=self.task_ids,
        )
        is_success = bool(trajectory[-1].success)
        target_buffer = (
            self.success_buffers[task_id]
            if is_success
            else self.failure_buffers[task_id]
        )
        target_buffer.add_completed_trajectory(
            trajectory,
            gamma=gamma,
            env_id=env_id,
        )
        self._recent_success.append(1 if is_success else 0)
        return CompletedReplayTrajectory(
            success=is_success,
            transitions=tuple(trajectory),
        )

    def prepare_gae_targets(
        self,
        value_model,
        device: torch.device,
        gamma: float,
        gae_lambda: float,
        do_adv_norm: bool,
        adv_norm_eps: float,
        advantage_clip: float,
        gpu_timings: list[tuple[torch.cuda.Event, torch.cuda.Event]],
    ) -> int:
        if any(
            self.success_buffers[task_id].effective_size()
            + self.failure_buffers[task_id].effective_size()
            == 0
            for task_id in self.task_ids
        ):
            return 0
        success_count = 0
        failure_count = 0
        for task_id in self.task_ids:
            success_count += self.success_buffers[task_id].prepare_gae_targets(
                value_model=value_model,
                device=device,
                gamma=gamma,
                gae_lambda=gae_lambda,
                do_adv_norm=False,
                adv_norm_eps=adv_norm_eps,
                advantage_clip=advantage_clip,
                gpu_timings=gpu_timings,
            )
            failure_count += self.failure_buffers[task_id].prepare_gae_targets(
                value_model=value_model,
                device=device,
                gamma=gamma,
                gae_lambda=gae_lambda,
                do_adv_norm=False,
                adv_norm_eps=adv_norm_eps,
                advantage_clip=advantage_clip,
                gpu_timings=gpu_timings,
            )
        if self.outcome_sampling == "balanced" and (
            success_count == 0 or failure_count == 0
        ):
            return 0

        effective_entries = [
            transition
            for task_id in self.task_ids
            for buffer in (
                self.success_buffers[task_id],
                self.failure_buffers[task_id],
            )
            for transition in buffer.effective_entries()
        ]
        if do_adv_norm:
            advantages = torch.tensor(
                [transition.advantage for transition in effective_entries],
                dtype=torch.float32,
            )
            mean = float(advantages.mean().item())
            std = float(advantages.std(unbiased=False).item())
            denom = std + adv_norm_eps
            for transition in effective_entries:
                transition.advantage = float(
                    np.clip(
                        (transition.advantage - mean) / denom,
                        -advantage_clip,
                        advantage_clip,
                    )
                )
        return success_count + failure_count

    def sample_with_outcomes(
        self,
        batch_size: int,
    ) -> list[tuple[Transition, bool]]:
        if not self.ready(batch_size):
            raise AssertionError(
                f"Task-aware replay is not ready for {self.outcome_sampling} sampling"
            )
        quotas = _task_sampling_quotas(
            batch_size, task_ids=self.task_ids,
            sample_call_index=self._sample_call_index,
            outcome_sampling=self.outcome_sampling,
            task_sizes=self.task_sizes() if self.outcome_sampling == "empirical" else {},
        )
        labeled_batch: list[tuple[Transition, bool]] = []
        for task_index, task_id in enumerate(self.task_ids):
            success_quota, failure_quota = quotas[task_id]
            success_buffer = self.success_buffers[task_id]
            failure_buffer = self.failure_buffers[task_id]
            has_success = success_buffer.effective_size() > 0
            has_failure = failure_buffer.effective_size() > 0
            if not has_success:
                failure_quota += success_quota
                success_quota = 0
            if not has_failure:
                success_quota += failure_quota
                failure_quota = 0

            success_samples = success_buffer.sample(success_quota) if success_quota else []
            failure_samples = failure_buffer.sample(failure_quota) if failure_quota else []
            self._sample_counts[task_index, 0] += len(success_samples)
            self._sample_counts[task_index, 1] += len(failure_samples)
            self._sample_unique_counts[task_index, 0] += len(
                {id(transition) for transition in success_samples}
            )
            self._sample_unique_counts[task_index, 1] += len(
                {id(transition) for transition in failure_samples}
            )
            labeled_batch.extend((transition, True) for transition in success_samples)
            labeled_batch.extend((transition, False) for transition in failure_samples)

        if len(labeled_batch) != batch_size:
            raise RuntimeError(
                f"task-aware sampler produced {len(labeled_batch)} rows, expected {batch_size}"
            )
        self._sample_call_index += 1
        shuffled_indices = np.random.permutation(len(labeled_batch))
        return [labeled_batch[int(index)] for index in shuffled_indices]

    def sample(self, batch_size: int) -> list[Transition]:
        return [
            transition
            for transition, _ in self.sample_with_outcomes(batch_size)
        ]

    def consume_sample_metrics(self) -> dict[str, float]:
        metrics: dict[str, float] = {}
        task_sizes = self.task_sizes()
        for task_index, task_id in enumerate(self.task_ids):
            resident_success, resident_failure = task_sizes[task_id]
            metrics[f"replay_task_{task_id}_success_size"] = float(resident_success)
            metrics[f"replay_task_{task_id}_failure_size"] = float(resident_failure)
            for outcome_index, label in enumerate(("success", "failure")):
                draws = int(self._sample_counts[task_index, outcome_index])
                unique = int(self._sample_unique_counts[task_index, outcome_index])
                metrics[f"sample_task_{task_id}_{label}_count"] = float(draws)
                metrics[f"sample_task_{task_id}_{label}_unique_fraction"] = (
                    float(unique) / float(draws) if draws > 0 else 0.0
                )
        self._sample_counts.fill(0)
        self._sample_unique_counts.fill(0)
        return metrics

    def discard_pending(self) -> int:
        return sum(
            buffer.discard_pending()
            for task_id in self.task_ids
            for buffer in (
                self.success_buffers[task_id],
                self.failure_buffers[task_id],
            )
        )

    def clear(self) -> None:
        for task_id in self.task_ids:
            for buffer in (
                self.success_buffers[task_id],
                self.failure_buffers[task_id],
            ):
                buffer.data.clear()
                for queue in buffer.env_queues:
                    queue.clear()
                for pending in buffer._pending_by_env:
                    pending.clear()
                buffer._recent_success.clear()
        self._recent_success.clear()

    def state_dict(
        self,
        *,
        transition_encoder: Callable[
            [Transition], dict[str, Any]
        ] = transition_to_state,
    ) -> dict[str, Any]:
        return {
            "type": type(self).__name__,
            **(
                {"outcome_sampling": self.outcome_sampling}
                if self.outcome_sampling != "balanced" else {}
            ),
            "task_ids": list(self.task_ids),
            "num_envs": self.num_envs,
            "success_sample_ratio": self.success_sample_ratio,
            "success_capacities": dict(self.success_capacities),
            "failure_capacities": dict(self.failure_capacities),
            "success_buffers": {
                str(task_id): self.success_buffers[task_id].state_dict(
                    transition_encoder=transition_encoder
                )
                for task_id in self.task_ids
            },
            "failure_buffers": {
                str(task_id): self.failure_buffers[task_id].state_dict(
                    transition_encoder=transition_encoder
                )
                for task_id in self.task_ids
            },
            "recent_success": list(self._recent_success),
            "recent_success_maxlen": self._recent_success.maxlen,
            "sample_call_index": self._sample_call_index,
        }

    def load_state_dict(
        self,
        state: Any,
        *,
        transition_decoder: Callable[[Any], Transition] = transition_from_state,
    ) -> None:
        if not isinstance(state, dict) or state.get("type") != type(self).__name__:
            raise ValueError("task-aware split replay type mismatch")
        if state.get("outcome_sampling", "balanced") != self.outcome_sampling:
            raise ValueError("Replay outcome sampling mode mismatch")
        if tuple(int(value) for value in state.get("task_ids", [])) != self.task_ids:
            raise ValueError("task-aware split replay task IDs mismatch")
        if int(state.get("num_envs", -1)) != self.num_envs:
            raise ValueError("task-aware split replay num_envs mismatch")
        if not math.isclose(
            float(state.get("success_sample_ratio", -1.0)),
            self.success_sample_ratio,
        ):
            raise ValueError("task-aware split replay success ratio mismatch")
        if {
            int(key): int(value)
            for key, value in state.get("success_capacities", {}).items()
        } != self.success_capacities:
            raise ValueError("task-aware success replay capacities mismatch")
        if {
            int(key): int(value)
            for key, value in state.get("failure_capacities", {}).items()
        } != self.failure_capacities:
            raise ValueError("task-aware failure replay capacities mismatch")
        success_states = state.get("success_buffers")
        failure_states = state.get("failure_buffers")
        if not isinstance(success_states, dict) or not isinstance(failure_states, dict):
            raise ValueError("task-aware replay child states must be mappings")
        for task_id in self.task_ids:
            self.success_buffers[task_id].load_state_dict(
                success_states.get(str(task_id)),
                transition_decoder=transition_decoder,
            )
            self.failure_buffers[task_id].load_state_dict(
                failure_states.get(str(task_id)),
                transition_decoder=transition_decoder,
            )
        recent_success_maxlen = int(state.get("recent_success_maxlen", 0))
        if recent_success_maxlen != self._recent_success.maxlen:
            raise ValueError("task-aware replay recent-success window mismatch")
        self._recent_success = deque(
            (int(value) for value in state.get("recent_success", [])),
            maxlen=recent_success_maxlen,
        )
        self._sample_call_index = int(state.get("sample_call_index", 0))
        if self._sample_call_index < 0:
            raise ValueError("task-aware replay sample_call_index must be non-negative")
        self._sample_counts.fill(0)
        self._sample_unique_counts.fill(0)


class SACLiteReplayBuffer:
    def __init__(
        self,
        capacity: int,
        num_envs: int,
        recent_success_window: int,
        verbose: bool,
    ):
        if capacity <= 0:
            raise ValueError(f"capacity must be > 0, got {capacity}")
        if num_envs <= 0:
            raise ValueError(f"num_envs must be > 0, got {num_envs}")
        if capacity % num_envs != 0:
            raise ValueError(
                f"replay capacity={capacity} must be divisible by num_envs={num_envs}"
            )
        if recent_success_window <= 0:
            raise ValueError(
                f"recent_success_window must be > 0, got {recent_success_window}"
            )
        self.capacity = capacity
        self.num_envs = num_envs
        self.verbose = verbose
        self.data: list[Transition] = []
        self._pending_by_env: list[list[Transition]] = [[] for _ in range(num_envs)]
        self._recent_success = deque(maxlen=recent_success_window)

    def __len__(self) -> int:
        return len(self.data)

    def _remove_entry(self, entry: Transition) -> None:
        env_id = entry.env_id
        if env_id >= 0 and entry in self._pending_by_env[env_id]:
            self._pending_by_env[env_id].remove(entry)

    def _append_entry(self, entry: Transition) -> None:
        self.data.append(entry)
        while len(self.data) > self.capacity:
            dropped = self.data.pop(0)
            self._remove_entry(dropped)

    def _mark_completed_trajectory(self, trajectory: list[Transition], gamma: float) -> None:
        running_return = 0.0
        for transition in reversed(trajectory):
            running_return = float(transition.reward.item()) + float(gamma) * running_return
            transition.returns = running_return
            transition.mc_return_valid = True

        success = bool(trajectory[-1].success)
        self._recent_success.append(1 if success else 0)

    def add_rollout(self, transitions: list[Transition], gamma: float) -> int:
        for transition_idx, transition in enumerate(transitions):
            transition.env_id = transition_idx % self.num_envs
            transition.effective = True
            transition.returns = 0.0
            transition.mc_return_valid = False
            transition.advantage = 0.0
            transition.advantage_raw = 0.0
            transition.value_target = 0.0
            self._append_entry(transition)
            self._pending_by_env[transition.env_id].append(transition)
            if bool(transition.done.item()):
                finished = self._pending_by_env[transition.env_id]
                assert finished, "pending trajectory should not be empty when done=True"
                self._mark_completed_trajectory(finished, gamma)
                self._pending_by_env[transition.env_id] = []
        return len(transitions)

    def recent_success_rate(self) -> float:
        total = len(self._recent_success)
        if total == 0:
            return 0.0
        return float(sum(self._recent_success)) / float(total)

    def sample(self, batch_size: int) -> list[Transition]:
        if not self.data:
            raise AssertionError("No transitions available in replay buffer")
        indices = np.random.choice(len(self.data), size=batch_size, replace=True)
        return [self.data[int(index)] for index in indices]

    def discard_pending(self) -> int:
        pending_transitions = [
            transition
            for pending in self._pending_by_env
            for transition in pending
        ]
        pending_ids = {id(transition) for transition in pending_transitions}
        if pending_ids:
            self.data = [
                transition for transition in self.data if id(transition) not in pending_ids
            ]
        for pending in self._pending_by_env:
            pending.clear()
        return len(pending_transitions)

    def state_dict(self) -> dict[str, Any]:
        return {
            "type": type(self).__name__,
            "capacity": int(self.capacity),
            "num_envs": int(self.num_envs),
            "data": transition_sequence_to_state(self.data),
            "pending_indices": [
                indices_for_transition_subset(
                    self.data,
                    pending,
                    label=f"pending_by_env[{env_id}]",
                )
                for env_id, pending in enumerate(self._pending_by_env)
            ],
            "recent_success": list(self._recent_success),
            "recent_success_maxlen": self._recent_success.maxlen,
        }

    def load_state_dict(self, state: Any) -> None:
        if not isinstance(state, dict) or state.get("type") != type(self).__name__:
            raise ValueError("SAC replay type mismatch")
        if int(state.get("capacity", -1)) != self.capacity:
            raise ValueError("SAC replay capacity mismatch")
        if int(state.get("num_envs", -1)) != self.num_envs:
            raise ValueError("SAC replay num_envs mismatch")
        data = transition_sequence_from_state(state.get("data"))
        if len(data) > self.capacity:
            raise ValueError("SAC checkpoint replay exceeds current capacity")
        pending_indices = state.get("pending_indices")
        if not isinstance(pending_indices, list) or len(pending_indices) != self.num_envs:
            raise ValueError("SAC pending_indices must contain one list per environment")
        recent_success_maxlen = int(state.get("recent_success_maxlen", 0))
        if recent_success_maxlen != self._recent_success.maxlen:
            raise ValueError("SAC recent-success window mismatch")
        self.data = data
        self._pending_by_env = [
            transition_subset_from_indices(
                data,
                indices,
                label=f"pending_by_env[{env_id}]",
            )
            for env_id, indices in enumerate(pending_indices)
        ]
        self._recent_success = deque(
            (int(value) for value in state.get("recent_success", [])),
            maxlen=recent_success_maxlen,
        )


class CompletedTrajectorySACReplayBuffer:
    def __init__(
        self,
        capacity: int,
        num_envs: int,
        verbose: bool,
    ):
        if capacity <= 0:
            raise ValueError(f"capacity must be > 0, got {capacity}")
        if num_envs <= 0:
            raise ValueError(f"num_envs must be > 0, got {num_envs}")
        if capacity % num_envs != 0:
            raise ValueError(
                f"replay capacity={capacity} must be divisible by num_envs={num_envs}"
            )
        self.capacity = capacity
        self.num_envs = num_envs
        self.verbose = verbose
        self.data: list[Transition] = []

    def __len__(self) -> int:
        return len(self.data)

    def _append_entry(self, entry: Transition) -> None:
        self.data.append(entry)
        while len(self.data) > self.capacity:
            self.data.pop(0)

    def add_completed_trajectory(
        self,
        trajectory: list[Transition],
        *,
        gamma: float,
        env_id: int,
    ) -> int:
        if not trajectory:
            raise ValueError("completed trajectory must not be empty")
        if not (0 <= env_id < self.num_envs):
            raise ValueError(f"env_id must be in [0, {self.num_envs}), got {env_id}")
        if not bool(trajectory[-1].done.item()):
            raise ValueError("completed trajectory must end with done=True")

        running_return = 0.0
        for transition in reversed(trajectory):
            transition.env_id = env_id
            transition.effective = True
            transition.advantage = 0.0
            transition.advantage_raw = 0.0
            transition.value_target = 0.0
            running_return = float(transition.reward.item()) + float(gamma) * running_return
            transition.returns = running_return
            transition.mc_return_valid = True

        for transition in trajectory:
            self._append_entry(transition)
        return len(trajectory)

    def sample(self, batch_size: int) -> list[Transition]:
        if not self.data:
            raise AssertionError("No transitions available in replay buffer")
        indices = np.random.choice(len(self.data), size=batch_size, replace=True)
        return [self.data[int(index)] for index in indices]

    def state_dict(self) -> dict[str, Any]:
        return {
            "type": type(self).__name__,
            "capacity": int(self.capacity),
            "num_envs": int(self.num_envs),
            "data": transition_sequence_to_state(self.data),
        }

    def load_state_dict(self, state: Any) -> None:
        if not isinstance(state, dict) or state.get("type") != type(self).__name__:
            raise ValueError("completed SAC replay type mismatch")
        if int(state.get("capacity", -1)) != self.capacity:
            raise ValueError("completed SAC replay capacity mismatch")
        if int(state.get("num_envs", -1)) != self.num_envs:
            raise ValueError("completed SAC replay num_envs mismatch")
        data = transition_sequence_from_state(state.get("data"))
        if len(data) > self.capacity:
            raise ValueError("completed SAC checkpoint replay exceeds current capacity")
        self.data = data


class SuccessFailureSACReplayBuffer:
    def __init__(
        self,
        *,
        success_capacity: int,
        failure_capacity: int,
        num_envs: int,
        success_sample_ratio: float,
        verbose: bool,
        recent_success_window: int,
    ):
        if success_capacity <= 0:
            raise ValueError(f"success_capacity must be > 0, got {success_capacity}")
        if failure_capacity <= 0:
            raise ValueError(f"failure_capacity must be > 0, got {failure_capacity}")
        if num_envs <= 0:
            raise ValueError(f"num_envs must be > 0, got {num_envs}")
        if not (0.0 < success_sample_ratio < 1.0):
            raise ValueError(
                "success_sample_ratio must be in (0, 1), "
                f"got {success_sample_ratio}"
            )
        if recent_success_window <= 0:
            raise ValueError(
                f"recent_success_window must be > 0, got {recent_success_window}"
            )

        self.num_envs = num_envs
        self.verbose = verbose
        self.success_sample_ratio = float(success_sample_ratio)
        self.success_buffer = CompletedTrajectorySACReplayBuffer(
            capacity=success_capacity,
            num_envs=num_envs,
            verbose=verbose,
        )
        self.failure_buffer = CompletedTrajectorySACReplayBuffer(
            capacity=failure_capacity,
            num_envs=num_envs,
            verbose=verbose,
        )
        self._pending_by_env: list[list[Transition]] = [[] for _ in range(num_envs)]
        self._recent_success = deque(maxlen=recent_success_window)

    def __len__(self) -> int:
        return len(self.success_buffer) + len(self.failure_buffer)

    def success_size(self) -> int:
        return len(self.success_buffer)

    def failure_size(self) -> int:
        return len(self.failure_buffer)

    def recent_success_rate(self) -> float:
        total = len(self._recent_success)
        if total == 0:
            return 0.0
        return float(sum(self._recent_success)) / float(total)

    def balanced_batch_sizes(self, batch_size: int) -> tuple[int, int]:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")

        success_batch_size = int(batch_size * self.success_sample_ratio)
        failure_batch_size = batch_size - success_batch_size
        if success_batch_size <= 0 or failure_batch_size <= 0:
            raise ValueError(
                "Balanced replay split produced a zero-sized side, "
                f"got success_batch_size={success_batch_size}, "
                f"failure_batch_size={failure_batch_size}, batch_size={batch_size}"
            )
        if math.isclose(self.success_sample_ratio, 0.5) and success_batch_size != failure_batch_size:
            raise ValueError(
                "success_sample_ratio=0.5 requires an even batch_size for exact 1:1 sampling, "
                f"got batch_size={batch_size}"
            )
        return success_batch_size, failure_batch_size

    def _balanced_batch_sizes(self, batch_size: int) -> tuple[int, int]:
        return self.balanced_batch_sizes(batch_size)

    def ready(self, batch_size: int) -> bool:
        self.balanced_batch_sizes(batch_size)
        return self.success_size() > 0 and self.failure_size() > 0

    def add_rollout(self, transitions: list[Transition], gamma: float) -> int:
        completed_transition_count = 0
        for transition_idx, transition in enumerate(transitions):
            env_id = transition_idx % self.num_envs
            transition.env_id = env_id
            transition.effective = False
            transition.returns = 0.0
            transition.mc_return_valid = False
            transition.advantage = 0.0
            transition.advantage_raw = 0.0
            transition.value_target = 0.0
            self._pending_by_env[env_id].append(transition)

            if bool(transition.done.item()):
                finished = self._pending_by_env[env_id]
                if not finished:
                    raise AssertionError(
                        "pending trajectory should not be empty when done=True"
                    )
                is_success = bool(finished[-1].success)
                target_buffer = self.success_buffer if is_success else self.failure_buffer
                completed_transition_count += target_buffer.add_completed_trajectory(
                    finished,
                    gamma=gamma,
                    env_id=env_id,
                )
                self._recent_success.append(1 if is_success else 0)
                self._pending_by_env[env_id] = []
        return completed_transition_count

    def add_completed_trajectory(
        self,
        trajectory: list[Transition],
        *,
        gamma: float,
        env_id: int = 0,
    ) -> int:
        if not trajectory:
            raise ValueError("completed trajectory must not be empty")
        is_success = bool(trajectory[-1].success)
        target_buffer = self.success_buffer if is_success else self.failure_buffer
        completed_transition_count = target_buffer.add_completed_trajectory(
            trajectory,
            gamma=gamma,
            env_id=env_id,
        )
        self._recent_success.append(1 if is_success else 0)
        return completed_transition_count

    def sample(self, batch_size: int) -> list[Transition]:
        success_batch_size, failure_batch_size = self.balanced_batch_sizes(batch_size)
        if not self.ready(batch_size):
            raise AssertionError(
                "Balanced split replay requires both success and failure buffers before sampling"
            )

        batch = self.success_buffer.sample(success_batch_size) + self.failure_buffer.sample(
            failure_batch_size
        )
        shuffled_indices = np.random.permutation(len(batch))
        return [batch[int(index)] for index in shuffled_indices]

    def discard_pending(self) -> int:
        discarded = sum(len(pending) for pending in self._pending_by_env)
        for pending in self._pending_by_env:
            pending.clear()
        return discarded

    def state_dict(self) -> dict[str, Any]:
        return {
            "type": type(self).__name__,
            "num_envs": int(self.num_envs),
            "success_sample_ratio": float(self.success_sample_ratio),
            "success_buffer": self.success_buffer.state_dict(),
            "failure_buffer": self.failure_buffer.state_dict(),
            "pending_by_env": [
                transition_sequence_to_state(pending)
                for pending in self._pending_by_env
            ],
            "recent_success": list(self._recent_success),
            "recent_success_maxlen": self._recent_success.maxlen,
        }

    def load_state_dict(self, state: Any) -> None:
        if not isinstance(state, dict) or state.get("type") != type(self).__name__:
            raise ValueError("split SAC replay type mismatch")
        if int(state.get("num_envs", -1)) != self.num_envs:
            raise ValueError("split SAC replay num_envs mismatch")
        if not math.isclose(
            float(state.get("success_sample_ratio", -1.0)),
            self.success_sample_ratio,
        ):
            raise ValueError("split SAC replay success_sample_ratio mismatch")
        pending_states = state.get("pending_by_env")
        if not isinstance(pending_states, list) or len(pending_states) != self.num_envs:
            raise ValueError("split SAC pending_by_env must contain one list per environment")
        recent_success_maxlen = int(state.get("recent_success_maxlen", 0))
        if recent_success_maxlen != self._recent_success.maxlen:
            raise ValueError("split SAC recent-success window mismatch")
        self.success_buffer.load_state_dict(state.get("success_buffer"))
        self.failure_buffer.load_state_dict(state.get("failure_buffer"))
        self._pending_by_env = [
            transition_sequence_from_state(pending_state)
            for pending_state in pending_states
        ]
        self._recent_success = deque(
            (int(value) for value in state.get("recent_success", [])),
            maxlen=recent_success_maxlen,
        )


class TaskAwareSuccessFailureSACReplayBuffer:
    """SAC replay with independent task/outcome retention and balanced sampling."""

    def __init__(
        self,
        *,
        task_ids: tuple[int, ...],
        success_capacity: int,
        failure_capacity: int,
        num_envs: int,
        success_sample_ratio: float,
        verbose: bool,
        recent_success_window: int,
        outcome_sampling: str = "balanced",
    ) -> None:
        if not task_ids or len(set(task_ids)) != len(task_ids):
            raise ValueError(f"task_ids must be non-empty and unique, got {task_ids}")
        if not math.isclose(success_sample_ratio, 0.5):
            raise ValueError(
                "task-aware SAC replay currently defines exact 50:50 outcome sampling, "
                f"got success_sample_ratio={success_sample_ratio}"
            )
        if recent_success_window <= 0:
            raise ValueError(
                f"recent_success_window must be > 0, got {recent_success_window}"
            )
        if outcome_sampling not in {"balanced", "empirical"}:
            raise ValueError(f"Unknown outcome_sampling: {outcome_sampling!r}")
        self.outcome_sampling = outcome_sampling
        self.task_ids = tuple(int(task_id) for task_id in task_ids)
        self.num_envs = int(num_envs)
        self.verbose = bool(verbose)
        self.success_sample_ratio = float(success_sample_ratio)
        self.success_capacities = _split_capacity_across_tasks(
            success_capacity,
            task_ids=self.task_ids,
            num_envs=self.num_envs,
        )
        self.failure_capacities = _split_capacity_across_tasks(
            failure_capacity,
            task_ids=self.task_ids,
            num_envs=self.num_envs,
        )
        self.success_buffers = {
            task_id: CompletedTrajectorySACReplayBuffer(
                capacity=self.success_capacities[task_id],
                num_envs=self.num_envs,
                verbose=self.verbose,
            )
            for task_id in self.task_ids
        }
        self.failure_buffers = {
            task_id: CompletedTrajectorySACReplayBuffer(
                capacity=self.failure_capacities[task_id],
                num_envs=self.num_envs,
                verbose=self.verbose,
            )
            for task_id in self.task_ids
        }
        self._recent_success = deque(maxlen=recent_success_window)
        self._sample_call_index = 0
        self._sample_counts = np.zeros((len(self.task_ids), 2), dtype=np.int64)
        self._sample_unique_counts = np.zeros(
            (len(self.task_ids), 2), dtype=np.int64
        )

    def __len__(self) -> int:
        return self.success_size() + self.failure_size()

    def success_size(self) -> int:
        return sum(len(buffer) for buffer in self.success_buffers.values())

    def failure_size(self) -> int:
        return sum(len(buffer) for buffer in self.failure_buffers.values())

    def recent_success_rate(self) -> float:
        if not self._recent_success:
            return 0.0
        return float(sum(self._recent_success)) / float(len(self._recent_success))

    def task_sizes(self) -> dict[int, tuple[int, int]]:
        return {
            task_id: (
                len(self.success_buffers[task_id]),
                len(self.failure_buffers[task_id]),
            )
            for task_id in self.task_ids
        }

    def ready(self, batch_size: int) -> bool:
        _task_outcome_quotas(
            batch_size,
            task_ids=self.task_ids,
            sample_call_index=self._sample_call_index,
        )
        task_sizes = self.task_sizes()
        all_tasks_present = all(
            success_count + failure_count > 0
            for success_count, failure_count in task_sizes.values()
        )
        return (
            all_tasks_present
            and (
                self.outcome_sampling == "empirical"
                or (self.success_size() > 0 and self.failure_size() > 0)
            )
        )

    def balanced_batch_sizes(self, batch_size: int) -> tuple[int, int]:
        _task_outcome_quotas(
            batch_size,
            task_ids=self.task_ids,
            sample_call_index=self._sample_call_index,
        )
        return batch_size // 2, batch_size // 2

    def _balanced_batch_sizes(self, batch_size: int) -> tuple[int, int]:
        return self.balanced_batch_sizes(batch_size)

    def add_completed_trajectory(
        self,
        trajectory: list[Transition],
        *,
        task_id: int,
        gamma: float,
        env_id: int = 0,
    ) -> int:
        _validate_task_trajectory(
            trajectory,
            task_id=task_id,
            valid_task_ids=self.task_ids,
        )
        is_success = bool(trajectory[-1].success)
        target_buffer = (
            self.success_buffers[task_id]
            if is_success
            else self.failure_buffers[task_id]
        )
        added = target_buffer.add_completed_trajectory(
            trajectory,
            gamma=gamma,
            env_id=env_id,
        )
        self._recent_success.append(1 if is_success else 0)
        return added

    def sample(self, batch_size: int) -> list[Transition]:
        if not self.ready(batch_size):
            raise AssertionError(
                f"Task-aware SAC replay is not ready for {self.outcome_sampling} sampling"
            )
        quotas = _task_sampling_quotas(
            batch_size, task_ids=self.task_ids,
            sample_call_index=self._sample_call_index,
            outcome_sampling=self.outcome_sampling,
            task_sizes=self.task_sizes() if self.outcome_sampling == "empirical" else {},
        )
        batch: list[Transition] = []
        for task_index, task_id in enumerate(self.task_ids):
            success_quota, failure_quota = quotas[task_id]
            success_buffer = self.success_buffers[task_id]
            failure_buffer = self.failure_buffers[task_id]
            if len(success_buffer) == 0:
                failure_quota += success_quota
                success_quota = 0
            if len(failure_buffer) == 0:
                success_quota += failure_quota
                failure_quota = 0
            success_samples = success_buffer.sample(success_quota) if success_quota else []
            failure_samples = failure_buffer.sample(failure_quota) if failure_quota else []
            self._sample_counts[task_index, 0] += len(success_samples)
            self._sample_counts[task_index, 1] += len(failure_samples)
            self._sample_unique_counts[task_index, 0] += len(
                {id(transition) for transition in success_samples}
            )
            self._sample_unique_counts[task_index, 1] += len(
                {id(transition) for transition in failure_samples}
            )
            batch.extend(success_samples)
            batch.extend(failure_samples)
        if len(batch) != batch_size:
            raise RuntimeError(
                f"task-aware SAC sampler produced {len(batch)} rows, expected {batch_size}"
            )
        self._sample_call_index += 1
        shuffled_indices = np.random.permutation(len(batch))
        return [batch[int(index)] for index in shuffled_indices]

    def consume_sample_metrics(self) -> dict[str, float]:
        metrics: dict[str, float] = {}
        task_sizes = self.task_sizes()
        for task_index, task_id in enumerate(self.task_ids):
            resident_success, resident_failure = task_sizes[task_id]
            metrics[f"replay_task_{task_id}_success_size"] = float(resident_success)
            metrics[f"replay_task_{task_id}_failure_size"] = float(resident_failure)
            for outcome_index, label in enumerate(("success", "failure")):
                draws = int(self._sample_counts[task_index, outcome_index])
                unique = int(self._sample_unique_counts[task_index, outcome_index])
                metrics[f"sample_task_{task_id}_{label}_count"] = float(draws)
                metrics[f"sample_task_{task_id}_{label}_unique_fraction"] = (
                    float(unique) / float(draws) if draws > 0 else 0.0
                )
        self._sample_counts.fill(0)
        self._sample_unique_counts.fill(0)
        return metrics

    def discard_pending(self) -> int:
        return 0

    def clear(self) -> None:
        for task_id in self.task_ids:
            self.success_buffers[task_id].data.clear()
            self.failure_buffers[task_id].data.clear()
        self._recent_success.clear()

    def state_dict(self) -> dict[str, Any]:
        return {
            "type": type(self).__name__,
            **(
                {"outcome_sampling": self.outcome_sampling}
                if self.outcome_sampling != "balanced" else {}
            ),
            "task_ids": list(self.task_ids),
            "num_envs": self.num_envs,
            "success_sample_ratio": self.success_sample_ratio,
            "success_capacities": dict(self.success_capacities),
            "failure_capacities": dict(self.failure_capacities),
            "success_buffers": {
                str(task_id): self.success_buffers[task_id].state_dict()
                for task_id in self.task_ids
            },
            "failure_buffers": {
                str(task_id): self.failure_buffers[task_id].state_dict()
                for task_id in self.task_ids
            },
            "recent_success": list(self._recent_success),
            "recent_success_maxlen": self._recent_success.maxlen,
            "sample_call_index": self._sample_call_index,
        }

    def load_state_dict(self, state: Any) -> None:
        if not isinstance(state, dict) or state.get("type") != type(self).__name__:
            raise ValueError("task-aware SAC replay type mismatch")
        if state.get("outcome_sampling", "balanced") != self.outcome_sampling:
            raise ValueError("Replay outcome sampling mode mismatch")
        if tuple(int(value) for value in state.get("task_ids", [])) != self.task_ids:
            raise ValueError("task-aware SAC replay task IDs mismatch")
        if int(state.get("num_envs", -1)) != self.num_envs:
            raise ValueError("task-aware SAC replay num_envs mismatch")
        if not math.isclose(
            float(state.get("success_sample_ratio", -1.0)),
            self.success_sample_ratio,
        ):
            raise ValueError("task-aware SAC replay success ratio mismatch")
        if {
            int(key): int(value)
            for key, value in state.get("success_capacities", {}).items()
        } != self.success_capacities:
            raise ValueError("task-aware SAC success capacities mismatch")
        if {
            int(key): int(value)
            for key, value in state.get("failure_capacities", {}).items()
        } != self.failure_capacities:
            raise ValueError("task-aware SAC failure capacities mismatch")
        success_states = state.get("success_buffers")
        failure_states = state.get("failure_buffers")
        if not isinstance(success_states, dict) or not isinstance(failure_states, dict):
            raise ValueError("task-aware SAC child states must be mappings")
        for task_id in self.task_ids:
            self.success_buffers[task_id].load_state_dict(success_states.get(str(task_id)))
            self.failure_buffers[task_id].load_state_dict(failure_states.get(str(task_id)))
        recent_success_maxlen = int(state.get("recent_success_maxlen", 0))
        if recent_success_maxlen != self._recent_success.maxlen:
            raise ValueError("task-aware SAC recent-success window mismatch")
        self._recent_success = deque(
            (int(value) for value in state.get("recent_success", [])),
            maxlen=recent_success_maxlen,
        )
        self._sample_call_index = int(state.get("sample_call_index", 0))
        if self._sample_call_index < 0:
            raise ValueError("task-aware SAC sample_call_index must be non-negative")
        self._sample_counts.fill(0)
        self._sample_unique_counts.fill(0)


__all__ = [
    "CompletedReplayTrajectory",
    "CompletedTrajectoryReplayBuffer",
    "CompletedTrajectorySACReplayBuffer",
    "ReplayBuffer",
    "UniformCompletedReplayBuffer",
    "SACLiteReplayBuffer",
    "SuccessFailureReplayBuffer",
    "SuccessFailureSACReplayBuffer",
    "TaskAwareSuccessFailureReplayBuffer",
    "TaskAwareSuccessFailureSACReplayBuffer",
    "Transition",
    "indices_for_transition_subset",
    "resolve_replay_capacity",
    "transition_from_state",
    "transition_sequence_from_state",
    "transition_sequence_to_state",
    "transition_subset_from_indices",
    "transition_to_state",
]
