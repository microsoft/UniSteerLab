from __future__ import annotations

import math
from dataclasses import dataclass

from src.envs.robotwin.manifest import RobotwinEpisodeSpec, RobotwinManifest

ROBOTWIN_EVAL_SCHEDULE_STRATEGY = "balanced_task_blocks_horizon_lpt_v2"


@dataclass(frozen=True)
class RobotwinTaskBlock:
    task_id: int
    task_name: str
    episodes: tuple[RobotwinEpisodeSpec, ...]

    @property
    def estimated_steps(self) -> int:
        return sum(int(episode.horizon) for episode in self.episodes)


@dataclass(frozen=True)
class RobotwinEvalPlan:
    max_episodes_per_block: int
    world_size: int
    blocks: tuple[RobotwinTaskBlock, ...]
    rank_block_indices: tuple[tuple[int, ...], ...]

    @property
    def total_blocks(self) -> int:
        return len(self.blocks)

    @property
    def logical_rounds(self) -> int:
        return max((len(indices) for indices in self.rank_block_indices), default=0)

    @property
    def max_block_episodes(self) -> int:
        return max((len(block.episodes) for block in self.blocks), default=0)

    @property
    def episodes_per_rank(self) -> tuple[int, ...]:
        return tuple(
            sum(len(self.blocks[index].episodes) for index in indices)
            for indices in self.rank_block_indices
        )

    @property
    def estimated_steps_per_rank(self) -> tuple[int, ...]:
        return tuple(
            sum(self.blocks[index].estimated_steps for index in indices)
            for indices in self.rank_block_indices
        )

    def metadata(self) -> dict[str, object]:
        return {
            "strategy": ROBOTWIN_EVAL_SCHEDULE_STRATEGY,
            "total_blocks": self.total_blocks,
            "logical_rounds": self.logical_rounds,
            "max_block_episodes": self.max_block_episodes,
            "episodes_per_rank": list(self.episodes_per_rank),
            "estimated_steps_per_rank": list(self.estimated_steps_per_rank),
        }

    def block_indices_for_rank(self, rank: int) -> tuple[int, ...]:
        if not 0 <= rank < self.world_size:
            raise IndexError(f"RoboTwin eval rank is outside plan: {rank}")
        return self.rank_block_indices[rank]

def build_robotwin_eval_plan(
    manifest: RobotwinManifest,
    *,
    max_episodes_per_block: int,
    world_size: int,
) -> RobotwinEvalPlan:
    if max_episodes_per_block <= 0 or world_size <= 0:
        raise ValueError("RoboTwin eval block size and world size must be positive")
    blocks: list[RobotwinTaskBlock] = []
    for task_id in manifest.task_ids:
        episodes = manifest.episodes_for_task(task_id)
        minimum_block_count = math.ceil(
            len(episodes) / max_episodes_per_block
        )
        block_count = max(
            minimum_block_count,
            min(world_size, len(episodes)),
        )
        base_size, larger_block_count = divmod(len(episodes), block_count)
        block_sizes = [base_size + 1] * larger_block_count + [base_size] * (
            block_count - larger_block_count
        )
        start = 0
        for block_size in block_sizes:
            block_episodes = episodes[start : start + block_size]
            blocks.append(
                RobotwinTaskBlock(
                    task_id=int(task_id),
                    task_name=block_episodes[0].task_name,
                    episodes=block_episodes,
                )
            )
            start += block_size

    rank_block_indices: list[list[int]] = [[] for _ in range(world_size)]
    rank_estimated_steps = [0] * world_size
    rank_episode_counts = [0] * world_size
    available_ranks_by_task = {
        task_id: set(range(world_size)) for task_id in manifest.task_ids
    }
    ordered_block_indices = sorted(
        range(len(blocks)),
        key=lambda index: (
            -blocks[index].estimated_steps,
            -len(blocks[index].episodes),
            index,
        ),
    )
    for block_index in ordered_block_indices:
        block = blocks[block_index]
        available_ranks = available_ranks_by_task[block.task_id]
        if not available_ranks:
            available_ranks.update(range(world_size))
        rank = min(
            available_ranks,
            key=lambda candidate: (
                rank_estimated_steps[candidate],
                rank_episode_counts[candidate],
                len(rank_block_indices[candidate]),
                candidate,
            ),
        )
        available_ranks.remove(rank)
        rank_block_indices[rank].append(block_index)
        rank_estimated_steps[rank] += block.estimated_steps
        rank_episode_counts[rank] += len(block.episodes)

    return RobotwinEvalPlan(
        max_episodes_per_block=int(max_episodes_per_block),
        world_size=int(world_size),
        blocks=tuple(blocks),
        rank_block_indices=tuple(tuple(indices) for indices in rank_block_indices),
    )


__all__ = [
    "ROBOTWIN_EVAL_SCHEDULE_STRATEGY",
    "RobotwinEvalPlan",
    "RobotwinTaskBlock",
    "build_robotwin_eval_plan",
]
