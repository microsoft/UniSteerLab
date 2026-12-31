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
from pathlib import Path
from typing import Any, Iterable


def build_reset_events(
    reset_ids_by_env: Iterable[int | None],
    *,
    source: str,
) -> list[dict[str, int | str]]:
    events: list[dict[str, int | str]] = []
    for env_idx, reset_id in enumerate(reset_ids_by_env):
        if reset_id is None:
            continue
        events.append(
            {
                "env_idx": int(env_idx),
                "reset_id": int(reset_id),
                "source": str(source),
            }
        )
    return events


def extract_reset_events(info: Any) -> list[dict[str, int | str]]:
    if not isinstance(info, dict):
        return []

    direct_events = info.get("reset_events")
    if direct_events is not None:
        normalized_events: list[dict[str, int | str]] = []
        for event in direct_events:
            if event is None:
                continue
            normalized_events.append(
                {
                    "env_idx": int(event["env_idx"]),
                    "reset_id": int(event["reset_id"]),
                    "source": str(event.get("source", "unknown")),
                }
            )
        return normalized_events

    ray_actor_info = info.get("ray_actor_info")
    if ray_actor_info is None:
        return []

    merged_events: list[dict[str, int | str]] = []
    for actor_env_idx, actor_info in enumerate(ray_actor_info):
        for event in extract_reset_events(actor_info):
            merged_events.append(
                {
                    "env_idx": int(actor_env_idx),
                    "reset_id": int(event["reset_id"]),
                    "source": str(event.get("source", "unknown")),
                }
            )
    return merged_events


def build_completed_trajectory_events(
    reset_ids_by_env: Iterable[int | None],
) -> list[dict[str, int]]:
    events: list[dict[str, int]] = []
    for env_idx, reset_id in enumerate(reset_ids_by_env):
        if reset_id is None:
            continue
        events.append(
            {
                "env_idx": int(env_idx),
                "reset_id": int(reset_id),
            }
        )
    return events


def extract_completed_trajectory_events(info: Any) -> list[dict[str, int]]:
    if not isinstance(info, dict):
        return []

    direct_events = info.get("used_init_state_ids_after_dones")
    if direct_events is not None:
        return build_completed_trajectory_events(direct_events)

    ray_actor_info = info.get("ray_actor_info")
    if ray_actor_info is None:
        return []

    merged_events: list[dict[str, int]] = []
    for actor_env_idx, actor_info in enumerate(ray_actor_info):
        for event in extract_completed_trajectory_events(actor_info):
            merged_events.append(
                {
                    "env_idx": int(actor_env_idx),
                    "reset_id": int(event["reset_id"]),
                }
            )
    return merged_events


class ParallelEnvResetIdLogger:
    def __init__(
        self,
        output_path: Path,
        *,
        rank: int,
        local_num_envs: int,
        mode: str,
        attempt_id: str | None = None,
    ) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.rank = int(rank)
        self.local_num_envs = int(local_num_envs)
        self.mode = str(mode)
        self.attempt_id = None if attempt_id is None else str(attempt_id)
        self.global_env_offset = self.rank * self.local_num_envs
        self._sequence_by_env = [0 for _ in range(self.local_num_envs)]

    def log_info(
        self,
        info: Any,
        *,
        chunk_idx: int | None,
        step_idx: int | None,
        task_id: int | None = None,
    ) -> None:
        events = extract_reset_events(info)
        if not events:
            return

        with self.output_path.open("a", encoding="utf-8") as file_obj:
            for event in events:
                local_env_idx = int(event["env_idx"])
                if local_env_idx < 0 or local_env_idx >= self.local_num_envs:
                    raise ValueError(
                        f"local_env_idx={local_env_idx} is out of range for local_num_envs={self.local_num_envs}"
                    )

                record = {
                    "mode": self.mode,
                    "rank": self.rank,
                    "local_env_idx": local_env_idx,
                    "global_env_idx": self.global_env_offset + local_env_idx,
                    "sequence_idx": int(self._sequence_by_env[local_env_idx]),
                    "reset_id": int(event["reset_id"]),
                    "source": str(event.get("source", "unknown")),
                }
                if self.attempt_id is not None:
                    record["attempt_id"] = self.attempt_id
                if task_id is not None:
                    record["task_id"] = int(task_id)
                if chunk_idx is not None:
                    record["chunk_idx"] = int(chunk_idx)
                if step_idx is not None:
                    record["step_idx"] = int(step_idx)

                file_obj.write(json.dumps(record, sort_keys=True) + "\n")
                self._sequence_by_env[local_env_idx] += 1


class ParallelEnvTrajectoryOutcomeLogger:
    def __init__(
        self,
        output_path: Path,
        *,
        rank: int,
        local_num_envs: int,
        mode: str,
        attempt_id: str | None = None,
    ) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.rank = int(rank)
        self.local_num_envs = int(local_num_envs)
        self.mode = str(mode)
        self.attempt_id = None if attempt_id is None else str(attempt_id)
        self.global_env_offset = self.rank * self.local_num_envs
        self._completed_sequence_by_env = [0 for _ in range(self.local_num_envs)]

    def log_step(
        self,
        info: Any,
        *,
        terminations_by_env: list[bool],
        truncations_by_env: list[bool],
        chunk_idx: int,
        step_idx: int,
        task_id: int | None = None,
    ) -> None:
        events = extract_completed_trajectory_events(info)
        if not events:
            return

        self._log_events(
            events,
            terminations_by_env=terminations_by_env,
            truncations_by_env=truncations_by_env,
            chunk_idx=chunk_idx,
            step_idx=step_idx,
            task_id=task_id,
        )

    def log_explicit_step(
        self,
        reset_ids_by_env: list[int],
        *,
        terminations_by_env: list[bool],
        truncations_by_env: list[bool],
        eligible_by_env: list[bool],
        chunk_idx: int,
        step_idx: int,
        task_id: int | None = None,
    ) -> None:
        active_num_envs = len(terminations_by_env)
        if len(reset_ids_by_env) != active_num_envs:
            raise ValueError(
                "reset IDs and termination batches must have equal length, "
                f"got {len(reset_ids_by_env)} vs {active_num_envs}"
            )
        if len(eligible_by_env) != active_num_envs:
            raise ValueError(
                "eligibility and termination batches must have equal length, "
                f"got {len(eligible_by_env)} vs {active_num_envs}"
            )
        events = [
            {"env_idx": env_idx, "reset_id": int(reset_ids_by_env[env_idx])}
            for env_idx in range(active_num_envs)
            if eligible_by_env[env_idx]
            and (terminations_by_env[env_idx] or truncations_by_env[env_idx])
        ]
        if not events:
            return
        self._log_events(
            events,
            terminations_by_env=terminations_by_env,
            truncations_by_env=truncations_by_env,
            chunk_idx=chunk_idx,
            step_idx=step_idx,
            task_id=task_id,
        )

    def _log_events(
        self,
        events: list[dict[str, int]],
        *,
        terminations_by_env: list[bool],
        truncations_by_env: list[bool],
        chunk_idx: int,
        step_idx: int,
        task_id: int | None,
    ) -> None:

        active_num_envs = len(terminations_by_env)
        if active_num_envs <= 0 or active_num_envs > self.local_num_envs:
            raise ValueError(
                "terminations_by_env length must be in [1, local_num_envs], "
                f"got {active_num_envs} vs {self.local_num_envs}"
            )
        if len(truncations_by_env) != active_num_envs:
            raise ValueError(
                "termination and truncation batches must have equal length, "
                f"got {active_num_envs} vs {len(truncations_by_env)}"
            )

        with self.output_path.open("a", encoding="utf-8") as file_obj:
            for event in events:
                local_env_idx = int(event["env_idx"])
                if local_env_idx < 0 or local_env_idx >= active_num_envs:
                    raise ValueError(
                        f"local_env_idx={local_env_idx} is out of range for "
                        f"active_num_envs={active_num_envs}"
                    )

                terminated = bool(terminations_by_env[local_env_idx])
                truncated = bool(truncations_by_env[local_env_idx])
                if not (terminated or truncated):
                    raise ValueError(
                        "Completed trajectory event requires terminated or truncated to be true, "
                        f"got terminated={terminated} truncated={truncated} for local_env_idx={local_env_idx}"
                    )

                record = {
                    "mode": self.mode,
                    "rank": self.rank,
                    "local_env_idx": local_env_idx,
                    "global_env_idx": self.global_env_offset + local_env_idx,
                    "start_sequence_idx": int(
                        self._completed_sequence_by_env[local_env_idx]
                    ),
                    "reset_id": int(event["reset_id"]),
                    "success": bool(terminated and not truncated),
                    "terminated": terminated,
                    "truncated": truncated,
                    "chunk_idx": int(chunk_idx),
                    "step_idx": int(step_idx),
                }
                if self.attempt_id is not None:
                    record["attempt_id"] = self.attempt_id
                if task_id is not None:
                    record["task_id"] = int(task_id)
                file_obj.write(json.dumps(record, sort_keys=True) + "\n")
                self._completed_sequence_by_env[local_env_idx] += 1
