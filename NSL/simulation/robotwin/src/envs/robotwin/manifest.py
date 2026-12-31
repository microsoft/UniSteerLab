from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

SCHEMA_VERSION = "robotwin_multitask_manifest_v1"
DIFFICULTY_TO_TASK_CONFIG = {
    "easy": "demo_clean",
    "hard": "demo_randomized",
}


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def manifest_payload_sha256(payload: dict[str, Any]) -> str:
    unsigned = dict(payload)
    unsigned.pop("manifest_sha256", None)
    return hashlib.sha256(_canonical_json(unsigned).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class RobotwinEpisodeSpec:
    task_id: int
    task_name: str
    task_config: str
    runtime_eval_mode: bool
    horizon: int
    seed: int
    instruction: str
    instruction_split: str
    expert_plan_success: bool | None
    expert_task_success: bool | None

    @classmethod
    def from_mapping(cls, value: Any) -> "RobotwinEpisodeSpec":
        if not isinstance(value, dict):
            raise TypeError("RoboTwin manifest episode must be a mapping")
        required = {
            "task_id",
            "task_name",
            "task_config",
            "runtime_eval_mode",
            "horizon",
            "seed",
            "instruction",
            "instruction_split",
            "expert_plan_success",
            "expert_task_success",
        }
        if set(value) != required:
            raise ValueError(
                "RoboTwin manifest episode fields mismatch: "
                f"expected={sorted(required)} actual={sorted(value)}"
            )
        episode = cls(
            task_id=int(value["task_id"]),
            task_name=str(value["task_name"]).strip(),
            task_config=str(value["task_config"]).strip(),
            runtime_eval_mode=bool(value["runtime_eval_mode"]),
            horizon=int(value["horizon"]),
            seed=int(value["seed"]),
            instruction=str(value["instruction"]).strip(),
            instruction_split=str(value["instruction_split"]).strip(),
            expert_plan_success=(
                None
                if value["expert_plan_success"] is None
                else bool(value["expert_plan_success"])
            ),
            expert_task_success=(
                None
                if value["expert_task_success"] is None
                else bool(value["expert_task_success"])
            ),
        )
        episode.validate()
        return episode

    def validate(self) -> None:
        if self.task_id < 0:
            raise ValueError(f"task_id must be nonnegative, got {self.task_id}")
        if not self.task_name:
            raise ValueError("task_name must not be empty")
        if self.task_config not in set(DIFFICULTY_TO_TASK_CONFIG.values()):
            raise ValueError(f"Unsupported RoboTwin task_config: {self.task_config}")
        if self.horizon <= 0:
            raise ValueError(f"horizon must be positive, got {self.horizon}")
        if self.seed < 0:
            raise ValueError(f"seed must be nonnegative, got {self.seed}")
        if not self.instruction:
            raise ValueError("instruction must not be empty")
        if self.instruction_split not in {"seen", "unseen", "task_name"}:
            raise ValueError(
                "instruction_split must be seen, unseen, or task_name, got "
                f"{self.instruction_split!r}"
            )

    def to_mapping(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "task_name": self.task_name,
            "task_config": self.task_config,
            "runtime_eval_mode": self.runtime_eval_mode,
            "horizon": self.horizon,
            "seed": self.seed,
            "instruction": self.instruction,
            "instruction_split": self.instruction_split,
            "expert_plan_success": self.expert_plan_success,
            "expert_task_success": self.expert_task_success,
        }


@dataclass(frozen=True)
class RobotwinManifest:
    path: Path
    name: str
    split: str
    difficulty: str
    formal: bool
    metadata: dict[str, Any]
    episodes: tuple[RobotwinEpisodeSpec, ...]
    rejected_candidates: tuple[dict[str, Any], ...]
    sha256: str

    @classmethod
    def load(cls, path: str | Path) -> "RobotwinManifest":
        manifest_path = Path(path).expanduser().resolve()
        payload = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise TypeError(f"RoboTwin manifest must be a mapping: {manifest_path}")
        if payload.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported RoboTwin manifest schema in {manifest_path}: "
                f"{payload.get('schema_version')!r}"
            )
        expected_hash = manifest_payload_sha256(payload)
        actual_hash = str(payload.get("manifest_sha256", ""))
        if actual_hash != expected_hash:
            raise ValueError(
                f"RoboTwin manifest hash mismatch: {actual_hash} != {expected_hash}"
            )
        episodes_raw = payload.get("episodes")
        if not isinstance(episodes_raw, list) or not episodes_raw:
            raise ValueError("RoboTwin manifest episodes must be a nonempty list")
        rejected_raw = payload.get("rejected_candidates", [])
        if not isinstance(rejected_raw, list):
            raise TypeError("RoboTwin rejected_candidates must be a list")
        metadata = payload.get("metadata")
        if not isinstance(metadata, dict):
            raise TypeError("RoboTwin manifest metadata must be a mapping")
        manifest = cls(
            path=manifest_path,
            name=str(payload.get("name", "")).strip(),
            split=str(payload.get("split", "")).strip(),
            difficulty=str(payload.get("difficulty", "")).strip(),
            formal=bool(payload.get("formal", False)),
            metadata=metadata,
            episodes=tuple(
                RobotwinEpisodeSpec.from_mapping(episode) for episode in episodes_raw
            ),
            rejected_candidates=tuple(dict(item) for item in rejected_raw),
            sha256=actual_hash,
        )
        manifest.validate()
        return manifest

    def validate(self) -> None:
        if not self.name:
            raise ValueError("RoboTwin manifest name must not be empty")
        if self.split not in {"train", "eval"}:
            raise ValueError(f"RoboTwin manifest split must be train/eval: {self.split}")
        if self.difficulty not in DIFFICULTY_TO_TASK_CONFIG:
            raise ValueError(f"Unsupported RoboTwin difficulty: {self.difficulty}")
        expected_task_config = DIFFICULTY_TO_TASK_CONFIG[self.difficulty]
        task_name_by_id: dict[int, str] = {}
        task_id_by_name: dict[str, int] = {}
        seen_episode_keys: set[tuple[str, int]] = set()
        for episode in self.episodes:
            if episode.task_config != expected_task_config:
                raise ValueError(
                    f"Manifest difficulty={self.difficulty} requires "
                    f"task_config={expected_task_config}, got {episode.task_config}"
                )
            existing_name = task_name_by_id.setdefault(
                episode.task_id, episode.task_name
            )
            existing_id = task_id_by_name.setdefault(
                episode.task_name, episode.task_id
            )
            if existing_name != episode.task_name or existing_id != episode.task_id:
                raise ValueError("RoboTwin task ID/name mapping is inconsistent")
            episode_key = (episode.task_name, episode.seed)
            if episode_key in seen_episode_keys:
                raise ValueError(f"Duplicate RoboTwin task/seed pair: {episode_key}")
            seen_episode_keys.add(episode_key)
            if self.formal and (
                episode.expert_plan_success is not True
                or episode.expert_task_success is not True
            ):
                raise ValueError(
                    "Formal RoboTwin manifests require successful expert planning "
                    f"and task completion: {episode.task_name}/{episode.seed}"
                )

    @property
    def task_ids(self) -> tuple[int, ...]:
        return tuple(sorted({episode.task_id for episode in self.episodes}))

    @property
    def task_names(self) -> tuple[str, ...]:
        by_id = {episode.task_id: episode.task_name for episode in self.episodes}
        return tuple(by_id[task_id] for task_id in sorted(by_id))

    def episodes_for_task(self, task_id_or_name: int | str) -> tuple[RobotwinEpisodeSpec, ...]:
        if isinstance(task_id_or_name, int):
            episodes = tuple(
                episode
                for episode in self.episodes
                if episode.task_id == task_id_or_name
            )
        else:
            task_name = str(task_id_or_name)
            episodes = tuple(
                episode
                for episode in self.episodes
                if episode.task_name == task_name
            )
        if not episodes:
            raise KeyError(f"Task is absent from RoboTwin manifest: {task_id_or_name}")
        return episodes

    def task_counts(self) -> dict[str, int]:
        return {
            task_name: len(self.episodes_for_task(task_name))
            for task_name in self.task_names
        }


def build_manifest_payload(
    *,
    name: str,
    split: str,
    difficulty: str,
    formal: bool,
    metadata: dict[str, Any],
    episodes: Iterable[RobotwinEpisodeSpec],
    rejected_candidates: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "name": str(name),
        "split": str(split),
        "difficulty": str(difficulty),
        "formal": bool(formal),
        "metadata": dict(metadata),
        "episodes": [episode.to_mapping() for episode in episodes],
        "rejected_candidates": [dict(item) for item in rejected_candidates],
    }
    payload["manifest_sha256"] = manifest_payload_sha256(payload)
    return payload


def write_manifest(path: str | Path, payload: dict[str, Any]) -> Path:
    output_path = Path(path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    RobotwinManifest.load(output_path)
    return output_path


def validate_manifest_pair(
    train_manifest: RobotwinManifest,
    eval_manifest: RobotwinManifest,
) -> None:
    if train_manifest.split != "train" or eval_manifest.split != "eval":
        raise ValueError("RoboTwin manifest pair requires train and eval splits")
    if train_manifest.difficulty != eval_manifest.difficulty:
        raise ValueError("RoboTwin train/eval manifest difficulty must match")
    if train_manifest.task_names != eval_manifest.task_names:
        raise ValueError("RoboTwin train/eval manifest tasks must match")
    train_scenarios = {
        (episode.task_name, episode.seed) for episode in train_manifest.episodes
    }
    eval_scenarios = {
        (episode.task_name, episode.seed) for episode in eval_manifest.episodes
    }
    overlap = sorted(train_scenarios & eval_scenarios)
    if overlap:
        raise ValueError(
            "RoboTwin train/eval task-seed pairs overlap: "
            f"{overlap[:20]}{'...' if len(overlap) > 20 else ''}"
        )


def validate_manifest_set(manifests: Iterable[RobotwinManifest]) -> None:
    by_key: dict[tuple[str, str], RobotwinManifest] = {}
    for manifest in manifests:
        key = (manifest.difficulty, manifest.split)
        if key in by_key:
            raise ValueError(f"Duplicate RoboTwin manifest role: {key}")
        by_key[key] = manifest
    required = {
        (difficulty, split)
        for difficulty in DIFFICULTY_TO_TASK_CONFIG
        for split in ("train", "eval")
    }
    if set(by_key) != required:
        raise ValueError(
            f"Expected easy/hard train/eval manifests, got {sorted(by_key)}"
        )
    reference_tasks = by_key[("easy", "train")].task_names
    for key, manifest in by_key.items():
        if manifest.task_names != reference_tasks:
            raise ValueError(
                f"RoboTwin manifest task set/order mismatch for {key}: "
                f"{manifest.task_names} != {reference_tasks}"
            )
    for difficulty in DIFFICULTY_TO_TASK_CONFIG:
        validate_manifest_pair(
            by_key[(difficulty, "train")],
            by_key[(difficulty, "eval")],
        )


__all__ = [
    "DIFFICULTY_TO_TASK_CONFIG",
    "RobotwinEpisodeSpec",
    "RobotwinManifest",
    "SCHEMA_VERSION",
    "build_manifest_payload",
    "manifest_payload_sha256",
    "validate_manifest_pair",
    "validate_manifest_set",
    "write_manifest",
]
