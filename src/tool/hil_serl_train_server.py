"""
HIL-SERL-style rollout-driven learner service.

This server is intentionally separate from the DSRL training path. It ingests
real-robot rollout directories, assigns success-tail rewards from trajectory metadata,
populates:

- online replay buffer
- intervention/demo replay buffer

and runs HIL-SERL/RLPD-style mixed SAC updates.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests
from flask import Flask, Response, request
from loguru import logger
from src.tool.checkpoint_security import checkpoint_management, checkpoint_request_headers, checkpoint_tag, local_checkpoint_path
from src.tool.rollout_security import RolloutPathError, rollout_path_error_response, rollout_tree

try:
    from omegaconf import OmegaConf, open_dict
except Exception:  # pragma: no cover
    OmegaConf = None

    from contextlib import contextmanager

    @contextmanager
    def open_dict(cfg):
        yield cfg

from src.dataset.dataset import FinetuneDataset, load_traj_proprio_action
from src.trainer.HilSerlTrainer import HilSerlTrainer, ReplayBuffer


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _json_response(payload: Dict[str, Any], status: int = 200) -> Response:
    return Response(
        response=json.dumps(payload, default=_json_default),
        status=status,
        mimetype="application/json",
    )


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _map_local_to_uri(path: str, local_prefix: Optional[str], uri_prefix: Optional[str]) -> str:
    if not local_prefix or not uri_prefix:
        return path
    lp = str(local_prefix).rstrip("/") + "/"
    up = str(uri_prefix).rstrip("/") + "/"
    p = str(path)
    if p.startswith(lp):
        return up + p[len(lp):]
    return path


def _ssh_mkdir_p(target: str, remote_dir: str) -> bool:
    ssh_bin = os.environ.get("SSH_BIN", "ssh")
    cmd = [ssh_bin, target, "mkdir", "-p", remote_dir]
    try:
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        logger.error("ssh not found. Set SSH_BIN or add ssh to PATH.")
        return False

    if result.returncode != 0:
        logger.error(f"ssh mkdir failed (code {result.returncode}): {result.stdout.strip()}")
        return False
    return True


def _scp_copy(src: str, dst: str) -> bool:
    scp_bin = os.environ.get("SCP_BIN", "scp")
    cmd = [scp_bin, src, dst]
    try:
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        logger.error("scp not found. Set SCP_BIN or add scp to PATH.")
        return False

    if result.returncode != 0:
        logger.error(f"scp failed (code {result.returncode}): {result.stdout.strip()}")
        return False
    return True


@dataclass
class HilSerlServerConfig:
    auto_train: bool = True
    checkpoint_dir: str = "./logs/hil_serl_checkpoint"
    keep_last_n_checkpoints: int = 5
    ckpt_local_prefix: Optional[str] = None
    ckpt_uri_prefix: Optional[str] = None
    scp: bool = False
    scp_infer_target: Optional[str] = None
    scp_infer_checkpoint_dir: Optional[str] = None
    infer_server_url: Optional[str] = None
    image_key: str = "primary_image_crop"
    wrist_key: Optional[str] = None
    image_extension: str = "jpg"
    updates_per_cycle: int = 1
    success_reward_tail_ratio: float = 0.2
    demo_traj_dirs: Tuple[str, ...] = ()
    offline_demo_prefill_root: Optional[str] = None
    offline_demo_prefill_trajs: int = 0
    reward_sidecar_name: str = "hil_serl_reward_result.json"

    @classmethod
    def from_cfg(cls, cfg: Any, *, checkpoint_dir: Optional[str] = None) -> "HilSerlServerConfig":
        section = _cfg_get(cfg, "hil_serl_server", {})
        get = section.get if isinstance(section, dict) else lambda k, d=None: getattr(section, k, d)
        finetune_cfg = _cfg_get(_cfg_get(cfg, "data", None), "finetune", None)
        demo_dirs_cfg = get("demo_traj_dirs", ()) or ()
        return cls(
            auto_train=bool(get("auto_train", True)),
            checkpoint_dir=str(checkpoint_dir or get("checkpoint_dir", "./logs/hil_serl_checkpoint")),
            keep_last_n_checkpoints=int(get("keep_last_n_checkpoints", 5)),
            ckpt_local_prefix=str(get("ckpt_local_prefix", "")).strip() or None,
            ckpt_uri_prefix=str(get("ckpt_uri_prefix", "")).strip() or None,
            scp=bool(get("scp", False)),
            scp_infer_target=str(get("scp_infer_target", "")).strip() or None,
            scp_infer_checkpoint_dir=str(get("scp_infer_checkpoint_dir", "")).strip() or None,
            infer_server_url=str(get("infer_server_url", _cfg_get(cfg, "infer_server_url", ""))).strip() or None,
            image_key=str(get("image_key", _cfg_get(finetune_cfg, "image_key", "primary_image_crop"))),
            wrist_key=(str(get("wrist_key")).strip() if get("wrist_key", _cfg_get(finetune_cfg, "wrist_key", None)) not in (None, "", "null") else None),
            image_extension=str(get("image_extension", _cfg_get(finetune_cfg, "extension", "jpg"))),
            updates_per_cycle=int(get("updates_per_cycle", 1)),
            success_reward_tail_ratio=float(get("success_reward_tail_ratio", 0.2)),
            demo_traj_dirs=tuple(str(v) for v in demo_dirs_cfg),
            offline_demo_prefill_root=(
                str(
                    get(
                        "offline_demo_prefill_root",
                        _cfg_get(finetune_cfg, "stats_data_path", _cfg_get(finetune_cfg, "data_path", "")),
                    )
                ).strip()
                or None
            ),
            offline_demo_prefill_trajs=int(get("offline_demo_prefill_trajs", 0)),
            reward_sidecar_name=str(get("reward_sidecar_name", "hil_serl_reward_result.json")),
        )


class HilSerlTrainService:
    def __init__(self, cfg: Any, *, server_cfg: HilSerlServerConfig):
        self.cfg = cfg
        self.server_cfg = server_cfg
        self.checkpoint_dir = Path(server_cfg.checkpoint_dir).expanduser().resolve()
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.infer_server_url = (
            os.environ.get("INFER_SERVER_URL")
            or self.server_cfg.infer_server_url
            or _cfg_get(cfg, "infer_server_url", None)
        )
        self.seed = int(_cfg_get(cfg, "seed", 42))
        self.offline_demo_rng = np.random.default_rng(self.seed)

        self.trainer = HilSerlTrainer(cfg)
        self.replay_buffer = ReplayBuffer(self.trainer.cfg.replay_capacity)
        self.demo_buffer = ReplayBuffer(self.trainer.cfg.demo_capacity)

        self.lock = threading.RLock()
        self.started_at = time.time()
        self.last_metrics: Dict[str, Any] = {}
        self.last_checkpoint_path: Optional[str] = None
        self.last_checkpoint_uri: Optional[str] = None
        self.last_error: Optional[str] = None
        self.transitions_received = 0
        self.demo_transitions_received = 0
        self.rollouts_received = 0
        self._job_lock = threading.Lock()
        self._busy = False
        self._last_job: Dict[str, Any] = {}

        if self.server_cfg.scp:
            logger.info(
                "[hil_serl_train_server] SCP checkpoint transport enabled "
                f"(infer_target={self.server_cfg.scp_infer_target}, "
                f"infer_checkpoint_dir={self.server_cfg.scp_infer_checkpoint_dir})"
            )
        logger.info(
            "[hil_serl_train_server] auto_train="
            f"{self.server_cfg.auto_train}"
        )

        if self.server_cfg.demo_traj_dirs:
            self._preload_demo_trajs()
        if self.server_cfg.offline_demo_prefill_trajs > 0:
            logger.info(
                "[hil_serl_train_server] offline demo prefill enabled "
                f"root={self.server_cfg.offline_demo_prefill_root} "
                f"target_trajs={int(self.server_cfg.offline_demo_prefill_trajs)} "
                f"success_reward_tail_ratio={float(self.server_cfg.success_reward_tail_ratio):.3f}"
            )
            self._prefill_offline_demo_trajs()

    def _preload_demo_trajs(self) -> None:
        total = 0
        for root in self.server_cfg.demo_traj_dirs:
            root_dir = Path(str(root)).expanduser().resolve()
            rollout_dataset = self._build_rollout_dataset(root_dir)
            for traj_dir in self._discover_rollout_trajectory_dirs(root_dir):
                result = self._ingest_demo_traj_dir(traj_dir, rollout_dataset)
                total += int(result["num_demo_transitions"])
        logger.info(f"[hil_serl_train_server] preloaded {total} demo transitions into demo buffer")

    def _prefill_offline_demo_trajs(self) -> None:
        if self.server_cfg.offline_demo_prefill_trajs <= 0:
            return
        if not self.server_cfg.offline_demo_prefill_root:
            raise ValueError(
                "hil_serl_server.offline_demo_prefill_root must be set when offline_demo_prefill_trajs > 0"
            )

        root_dir = Path(str(self.server_cfg.offline_demo_prefill_root)).expanduser().resolve()
        candidate_dirs = self._discover_rollout_trajectory_dirs(root_dir)
        target = int(self.server_cfg.offline_demo_prefill_trajs)
        if target >= len(candidate_dirs):
            selected_dirs = list(candidate_dirs)
        else:
            selected_dirs = [
                Path(path)
                for path in self.offline_demo_rng.choice(candidate_dirs, size=target, replace=False).tolist()
            ]

        logger.info(
            "[hil_serl_train_server] offline demo prefill sampling "
            f"candidate_trajs={len(candidate_dirs)} "
            f"selected_trajs={len(selected_dirs)} "
            f"seed={self.seed}"
        )

        total_transitions = 0
        for traj_dir in selected_dirs:
            rollout_dataset = self._build_rollout_dataset(traj_dir)
            result = self._ingest_demo_traj_dir(traj_dir, rollout_dataset)
            total_transitions += int(result["num_demo_transitions"])

        logger.info(
            "[hil_serl_train_server] offline demo prefill complete "
            f"root={root_dir} selected_trajs={len(selected_dirs)} "
            f"demo_transitions={total_transitions}"
        )

    @staticmethod
    def _is_traj_dir(path: Path) -> bool:
        return path.is_dir() and (path / "action.npy").exists() and (path / "images").is_dir()

    def _discover_rollout_trajectory_dirs(self, root_dir: Path) -> List[Path]:
        root_dir = Path(root_dir).expanduser().resolve()
        if not root_dir.exists():
            raise FileNotFoundError(f"trajectory_dir not found: {root_dir}")
        if not root_dir.is_dir():
            raise NotADirectoryError(f"trajectory_dir is not a directory: {root_dir}")
        if self._is_traj_dir(root_dir):
            return [root_dir]

        traj_dirs: List[Path] = []
        for action_path in sorted(root_dir.rglob("action.npy")):
            traj_dir = action_path.parent.resolve()
            if ".dsrl_segments" in traj_dir.parts:
                continue
            if self._is_traj_dir(traj_dir):
                traj_dirs.append(traj_dir)

        dedup = sorted({p for p in traj_dirs}, key=lambda p: str(p))
        if not dedup:
            raise FileNotFoundError(
                f"Could not find any original trajectory directories with action.npy/images under {root_dir}"
            )
        return dedup

    @staticmethod
    def _load_traj_task_instruction(traj_dir: Path) -> str:
        txt = traj_dir / "task_instruction.txt"
        if txt.exists():
            return txt.read_text(encoding="utf-8").strip()
        meta_json = traj_dir / "meta.json"
        if meta_json.exists():
            payload = json.loads(meta_json.read_text(encoding="utf-8"))
            task = str(payload.get("task", "")).strip()
            if task:
                return task
        raise FileNotFoundError(f"Could not find task instruction under {traj_dir}")

    @staticmethod
    def _load_traj_meta(traj_dir: Path) -> Dict[str, Any]:
        meta_path = traj_dir / "meta.json"
        if not meta_path.exists():
            return {}
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise TypeError(f"Invalid trajectory meta payload in {meta_path}")
        return payload

    def _load_hil_serl_reward_sidecar(self, traj_dir: Path) -> Optional[Dict[str, Any]]:
        sidecar_path = traj_dir / str(self.server_cfg.reward_sidecar_name)
        if not sidecar_path.exists():
            return None
        payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise TypeError(f"Invalid HIL-SERL reward sidecar in {sidecar_path}")
        return payload

    @staticmethod
    def _load_is_human_flags(traj_dir: Path, num_steps: int) -> np.ndarray:
        is_human_path = traj_dir / "is_human.npy"
        if not is_human_path.exists():
            return np.zeros((num_steps,), dtype=bool)
        is_human = np.asarray(np.load(is_human_path), dtype=bool).reshape(-1)
        if int(is_human.shape[0]) != int(num_steps):
            raise ValueError(
                f"is_human.npy length mismatch for {traj_dir}: "
                f"{int(is_human.shape[0])} vs num_steps={int(num_steps)}"
            )
        return is_human

    def _clone_finetune_cfg_for_rollout(self, rollout_root: Path):
        finetune_cfg = _cfg_get(_cfg_get(self.cfg, "data", None), "finetune", None)
        if finetune_cfg is None:
            raise ValueError("cfg.data.finetune is required for hil_serl_train_server")

        if OmegaConf is not None:
            cfg_local = OmegaConf.create(OmegaConf.to_container(finetune_cfg, resolve=False))
        else:
            cfg_local = copy.deepcopy(finetune_cfg)

        cfg_local.data_path = str(rollout_root)
        cfg_local.use_img_aug = False
        cfg_local.enable_image_cache = False
        cfg_local.load_rl_meta = False
        cfg_local.require_rl_meta = False
        cfg_local.force_regenerate_meta = False
        return cfg_local

    @staticmethod
    def _sample_to_observation(sample: Dict[str, Any]) -> Dict[str, Any]:
        observation = {
            "image_primary": np.asarray(sample["image_primary"], dtype=np.uint8),
            "proprio": np.asarray(sample["proprio"], dtype=np.float32),
            "state_mask": np.asarray(sample["state_mask"], dtype=bool),
            "action_mask": np.asarray(sample["action_mask"], dtype=bool),
            "instruction": str(sample["instruction"]),
        }
        if "image_wrist" in sample and sample["image_wrist"] is not None:
            observation["image_wrist"] = np.asarray(sample["image_wrist"], dtype=np.uint8)
        return observation

    @staticmethod
    def _success_tail_step_rewards(
        *,
        num_steps: int,
        success: bool,
        tail_ratio: float,
    ) -> Tuple[np.ndarray, Optional[int]]:
        if int(num_steps) <= 0:
            raise ValueError(f"num_steps must be positive, got {num_steps}")
        if not (0.0 < float(tail_ratio) <= 1.0):
            raise ValueError(
                f"hil_serl_server.success_reward_tail_ratio must be in (0, 1], got {tail_ratio}"
            )

        rewards = np.zeros((int(num_steps),), dtype=np.float32)
        if not bool(success):
            return rewards, None

        tail_len = max(1, int(np.ceil(float(num_steps) * float(tail_ratio))))
        tail_start = max(0, int(num_steps) - int(tail_len))
        rewards[tail_start:] = 1.0
        return rewards, int(tail_start)

    def _build_rollout_dataset(self, rollout_root: Path) -> FinetuneDataset:
        finetune_cfg = self._clone_finetune_cfg_for_rollout(rollout_root)
        return FinetuneDataset(finetune_cfg, train=True)

    @staticmethod
    def _find_contiguous_segments(flags: np.ndarray) -> List[Tuple[bool, int, int]]:
        if flags.ndim != 1 or flags.size <= 0:
            raise ValueError(f"is_human flags must be 1D non-empty, got shape={list(flags.shape)}")

        segments: List[Tuple[bool, int, int]] = []
        start = 0
        current = bool(flags[0])
        for idx in range(1, int(flags.shape[0])):
            value = bool(flags[idx])
            if value == current:
                continue
            segments.append((current, int(start), int(idx)))
            start = int(idx)
            current = value
        segments.append((current, int(start), int(flags.shape[0])))
        return segments

    @staticmethod
    def _build_state_indices(
        *,
        decision_step: int,
        history_floor: int,
        state_hist_size: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        raw_indices = np.arange(
            int(decision_step) - int(state_hist_size) + 1,
            int(decision_step) + 1,
            dtype=np.int64,
        )
        state_mask = raw_indices >= int(history_floor)
        clipped = np.clip(raw_indices, int(history_floor), int(decision_step))
        return clipped.astype(np.int64, copy=False), state_mask.astype(bool, copy=False)

    @staticmethod
    def _pad_action_chunk(
        action_chunk: np.ndarray,
        *,
        horizon_steps: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if action_chunk.ndim != 2:
            raise ValueError(f"action_chunk must have shape [T, D], got {list(action_chunk.shape)}")
        valid_len, action_dim = action_chunk.shape
        if valid_len <= 0:
            raise ValueError("action_chunk must contain at least one step")
        if valid_len > int(horizon_steps):
            raise ValueError(f"action_chunk length {valid_len} exceeds horizon_steps={horizon_steps}")

        padded = np.zeros((int(horizon_steps), int(action_dim)), dtype=np.float32)
        padded[:valid_len] = action_chunk.astype(np.float32, copy=False)
        action_mask = np.zeros((int(horizon_steps),), dtype=bool)
        action_mask[:valid_len] = True
        return padded, action_mask

    def _build_observation_for_decision(
        self,
        *,
        traj_dir: Path,
        rollout_dataset: FinetuneDataset,
        proprio: np.ndarray,
        decision_step: int,
        history_floor: int,
        action_mask: np.ndarray,
        instruction: str,
    ) -> Dict[str, Any]:
        state_indices, state_mask = self._build_state_indices(
            decision_step=int(decision_step),
            history_floor=int(history_floor),
            state_hist_size=int(rollout_dataset.state_hist_size),
        )
        image_primary = rollout_dataset._get_images(traj_dir, state_indices.tolist(), rollout_dataset.image_key)

        observation: Dict[str, Any] = {
            "image_primary": np.asarray(image_primary, dtype=np.uint8),
            # Official HIL-SERL on OpenPI uses the frozen OpenPI encoder as a
            # representation backbone, so observations must keep raw robot state.
            # Action chunks remain normalized, but proprio here must stay in the
            # physical robot space so the OpenPI preprocessor can apply its own
            # consistent normalization before encoding.
            "proprio": np.asarray(proprio[state_indices], dtype=np.float32),
            "state_mask": np.asarray(state_mask, dtype=bool),
            "action_mask": np.asarray(action_mask, dtype=bool),
            "instruction": str(instruction),
        }
        if rollout_dataset.wrist_key is not None:
            image_wrist = rollout_dataset._get_images(traj_dir, state_indices.tolist(), rollout_dataset.wrist_key)
            observation["image_wrist"] = np.asarray(image_wrist, dtype=np.uint8)
        return observation

    def _build_transitions_from_traj_dir(
        self,
        traj_dir: Path,
        rollout_dataset: FinetuneDataset,
    ) -> Dict[str, Any]:
        proprio, action = load_traj_proprio_action(
            traj_dir,
            use_gripper_master=True,
        )
        num_steps = int(action.shape[0])
        if int(proprio.shape[0]) != int(num_steps):
            raise ValueError(
                f"Proprio / action length mismatch for {traj_dir}: "
                f"{int(proprio.shape[0])} vs {int(num_steps)}"
            )

        is_human_flags = self._load_is_human_flags(traj_dir, num_steps)
        meta = self._load_traj_meta(traj_dir)
        reward_sidecar = self._load_hil_serl_reward_sidecar(traj_dir)
        reward_summary = reward_sidecar.get("summary", {}) if isinstance(reward_sidecar, dict) else {}
        reward_done = bool(reward_summary.get("done", False))
        reward_done_index_raw = reward_summary.get("done_index", None)
        reward_done_index = None if reward_done_index_raw in (None, "") else int(reward_done_index_raw)

        if reward_done and reward_done_index is not None:
            if not (0 <= int(reward_done_index) < int(num_steps)):
                raise ValueError(
                    f"Reward sidecar done_index out of range for {traj_dir}: {reward_done_index} vs num_steps={num_steps}"
                )
            traj_success = True
            step_rewards = np.zeros((int(num_steps),), dtype=np.float32)
            step_rewards[int(reward_done_index)] = 1.0
            reward_tail_start_step = int(reward_done_index)
        else:
            traj_success = bool(meta.get("success", False))
            step_rewards, reward_tail_start_step = self._success_tail_step_rewards(
                num_steps=num_steps,
                success=traj_success,
                tail_ratio=float(self.server_cfg.success_reward_tail_ratio),
            )

        chunk_specs: List[Dict[str, Any]] = []
        instruction = self._load_traj_task_instruction(traj_dir)
        horizon_steps = int(self.trainer.horizon_steps)
        if int(rollout_dataset.action_future_size) != int(horizon_steps):
            raise ValueError(
                f"HIL-SERL horizon mismatch: trainer={horizon_steps} "
                f"dataset={int(rollout_dataset.action_future_size)}"
            )

        for is_human, segment_start, segment_end in self._find_contiguous_segments(is_human_flags):
            effective_segment_end = int(segment_end)
            if reward_done and reward_done_index is not None:
                effective_segment_end = min(effective_segment_end, int(reward_done_index) + 1)
            chunk_start = int(segment_start)
            while chunk_start < int(effective_segment_end):
                chunk_end = min(int(effective_segment_end), int(chunk_start) + int(horizon_steps))
                raw_action_chunk = action[int(chunk_start):int(chunk_end)]
                padded_action, action_mask = self._pad_action_chunk(
                    np.asarray(raw_action_chunk, dtype=np.float32),
                    horizon_steps=int(horizon_steps),
                )
                normalized_action = np.asarray(
                    rollout_dataset.normalize(padded_action, norm_key="action"),
                    dtype=np.float32,
                )

                chunk_step_rewards = step_rewards[int(chunk_start):int(chunk_end)]
                chunk_reward = float(chunk_step_rewards.max()) if chunk_step_rewards.size else 0.0
                is_done = bool(int(chunk_end) >= int(num_steps))
                if reward_done and reward_done_index is not None and int(chunk_end) >= int(reward_done_index) + 1:
                    is_done = True
                chunk_specs.append(
                    {
                        "action": normalized_action,
                        "is_human": bool(is_human),
                        "step_index": int(chunk_start),
                        "chunk_end": int(chunk_end),
                        "action_mask": np.asarray(action_mask, dtype=bool),
                        "reward": float(chunk_reward),
                        "is_done": bool(is_done),
                    }
                )

                chunk_start = int(chunk_end)

        observations: List[Dict[str, Any]] = []
        for spec in chunk_specs:
            observations.append(
                self._build_observation_for_decision(
                    traj_dir=traj_dir,
                    rollout_dataset=rollout_dataset,
                    proprio=proprio,
                    decision_step=int(spec["step_index"]),
                    history_floor=0,
                    action_mask=np.asarray(spec["action_mask"], dtype=bool),
                    instruction=instruction,
                )
            )

        transitions: List[Dict[str, Any]] = []
        for idx, spec in enumerate(chunk_specs):
            is_done = bool(spec["is_done"])
            has_next = (idx + 1) < len(chunk_specs)
            if has_next and (not is_done):
                next_observation = observations[idx + 1]
                mask = 1.0
            else:
                next_observation = observations[idx]
                mask = 0.0

            transitions.append(
                {
                    "observation": observations[idx],
                    "next_observation": next_observation,
                    "action": spec["action"],
                    "reward": float(spec["reward"]),
                    "mask": float(mask),
                    "done": 1.0 if is_done else 0.0,
                    "is_human": bool(spec["is_human"]),
                    "step_index": int(spec["step_index"]),
                    "chunk_end": int(spec["chunk_end"]),
                }
            )
        return {
            "trajectory_dir": str(traj_dir),
            "num_steps": num_steps,
            "num_samples": len(transitions),
            "success": bool(traj_success),
            "reward_tail_start_step": reward_tail_start_step,
            "is_human_flags": is_human_flags,
            "transitions": transitions,
        }

    def _ingest_demo_traj_dir(self, traj_dir: Path, rollout_dataset: FinetuneDataset) -> Dict[str, Any]:
        traj_data = self._build_transitions_from_traj_dir(traj_dir, rollout_dataset)
        transitions = traj_data["transitions"]
        with self.lock:
            for transition in transitions:
                self.trainer.add_transition(
                    self.demo_buffer,
                    observation=transition["observation"],
                    next_observation=transition["next_observation"],
                    action=transition["action"],
                    reward=transition["reward"],
                    mask=transition["mask"],
                    done=transition["done"],
                )
                self.demo_transitions_received += 1
        return {
            "trajectory_dir": str(traj_dir),
            "num_demo_transitions": len(transitions),
            "num_human_transitions": int(sum(bool(t["is_human"]) for t in transitions)),
        }

    def _ingest_online_rollout_traj_dir(
        self,
        traj_dir: Path,
        rollout_dataset: FinetuneDataset,
    ) -> Dict[str, Any]:
        traj_data = self._build_transitions_from_traj_dir(traj_dir, rollout_dataset)
        transitions = traj_data["transitions"]
        num_replay = 0
        num_demo = 0
        num_model = 0
        with self.lock:
            for transition in transitions:
                is_human = bool(transition["is_human"])
                self.trainer.add_transition(
                    self.replay_buffer,
                    observation=transition["observation"],
                    next_observation=transition["next_observation"],
                    action=transition["action"],
                    reward=transition["reward"],
                    mask=transition["mask"],
                    done=transition["done"],
                )
                self.transitions_received += 1
                num_replay += 1
                if is_human:
                    self.trainer.add_transition(
                        self.demo_buffer,
                        observation=transition["observation"],
                        next_observation=transition["next_observation"],
                        action=transition["action"],
                        reward=transition["reward"],
                        mask=transition["mask"],
                        done=transition["done"],
                    )
                    self.demo_transitions_received += 1
                    num_demo += 1
                else:
                    num_model += 1
        return {
            "trajectory_dir": str(traj_dir),
            "num_replay_transitions": int(num_replay),
            "num_demo_transitions": int(num_demo),
            "num_model_transitions": int(num_model),
            "success": bool(traj_data["success"]),
            "reward_tail_start_step": traj_data["reward_tail_start_step"],
        }

    def _run_updates(self, num_updates: int) -> Dict[str, Any]:
        with self.lock:
            metrics = self.trainer.update_mixed(
                self.replay_buffer,
                self.demo_buffer,
                num_steps=int(num_updates),
            )
            self.last_metrics = dict(metrics)
            return metrics

    def _ready(self, *, replay_size: int, demo_size: int) -> bool:
        return bool(self.trainer.ready(replay_size, demo_size))

    def _default_rollout_num_updates(
        self,
        *,
        num_new_replay_transitions: int,
        num_new_demo_transitions: int,
    ) -> int:
        return max(1, int(num_new_replay_transitions) * int(self.server_cfg.updates_per_cycle))

    def _checkpoint_uri_from_local(self, ckpt_local: str) -> str:
        if not self.server_cfg.scp:
            return _map_local_to_uri(
                ckpt_local,
                self.server_cfg.ckpt_local_prefix,
                self.server_cfg.ckpt_uri_prefix,
            )

        if not self.infer_server_url:
            return ckpt_local

        if not self.server_cfg.scp_infer_target or not self.server_cfg.scp_infer_checkpoint_dir:
            raise ValueError(
                "scp mode requires scp_infer_target and scp_infer_checkpoint_dir on hil_serl_train_server"
            )

        remote_dir = str(Path(self.server_cfg.scp_infer_checkpoint_dir).expanduser())
        if not _ssh_mkdir_p(self.server_cfg.scp_infer_target, remote_dir):
            raise RuntimeError("ssh mkdir for infer scp target failed")

        remote_path = str(Path(remote_dir) / Path(ckpt_local).name)
        if not _scp_copy(ckpt_local, f"{self.server_cfg.scp_infer_target}:{remote_path}"):
            raise RuntimeError("scp checkpoint upload failed")
        return remote_path

    def _reload_infer_checkpoint(self, checkpoint_path: str) -> Dict[str, Any]:
        if not self.infer_server_url:
            return {"status": "skipped", "reason": "infer_server_url not configured"}
        response = requests.post(
            f"{self.infer_server_url.rstrip('/')}/load_hil_serl_checkpoint",
            json={"checkpoint": str(checkpoint_path)},
            headers=checkpoint_request_headers(),
            timeout=600,
        )
        if response.status_code != 200:
            raise RuntimeError(
                f"infer_server /load_hil_serl_checkpoint failed: {response.status_code} {response.text}"
            )
        body = response.json()
        if body.get("status") != "ok":
            raise RuntimeError(f"infer_server returned unexpected load_hil_serl_checkpoint payload: {body}")
        return body

    def _save_checkpoint_locked(self, *, tag: Optional[str] = None, path: Optional[str] = None) -> str:
        if path is None:
            suffix = checkpoint_tag(tag if tag is not None else f"step_{int(self.trainer.update_step):08d}")
            path = str(self.checkpoint_dir / f"hil_serl_{suffix}.pt")
        path = str(local_checkpoint_path(path, root=self.checkpoint_dir, write=True))
        ckpt_path = self.trainer.save_checkpoint(path)
        self.last_checkpoint_path = ckpt_path
        self._prune_old_checkpoints()
        return ckpt_path

    def _prune_old_checkpoints(self) -> None:
        keep = max(0, int(self.server_cfg.keep_last_n_checkpoints))
        if keep <= 0:
            return
        ckpts = sorted(self.checkpoint_dir.glob("hil_serl_*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
        for stale in ckpts[keep:]:
            try:
                stale.unlink()
            except FileNotFoundError:
                pass

    def save_checkpoint(self, *, tag: Optional[str] = None, path: Optional[str] = None) -> str:
        with self.lock:
            return self._save_checkpoint_locked(tag=tag, path=path)

    def load_checkpoint(self, path: str) -> None:
        path = str(local_checkpoint_path(path, root=self.checkpoint_dir))
        with self.lock:
            self.trainer.load_checkpoint(path)
            self.last_checkpoint_path = str(Path(path).expanduser().resolve())
            self.last_checkpoint_uri = str(path)

    def status(self) -> Dict[str, Any]:
        with self.lock:
            replay_size = int(self.replay_buffer.size)
            demo_size = int(self.demo_buffer.size)
            update_step = int(self.trainer.update_step)
        return {
            "uptime_sec": time.time() - self.started_at,
            "auto_train": bool(self.server_cfg.auto_train),
            "busy": bool(self._busy),
            "last_job": self._last_job,
            "replay_size": replay_size,
            "demo_size": demo_size,
            "ready": self._ready(replay_size=replay_size, demo_size=demo_size),
            "transitions_received": int(self.transitions_received),
            "demo_transitions_received": int(self.demo_transitions_received),
            "rollouts_received": int(self.rollouts_received),
            "update_step": update_step,
            "last_metrics": self.last_metrics,
            "last_checkpoint_path": self.last_checkpoint_path,
            "last_checkpoint_uri": self.last_checkpoint_uri,
            "last_error": self.last_error,
            "trainer_cfg": asdict(self.trainer.cfg),
            "server_cfg": asdict(self.server_cfg),
        }

    def train_rollout_root(
        self,
        *,
        trajectory_dir: str,
        request_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        root_dir = Path(str(trajectory_dir)).expanduser().resolve()
        rollout_dirs = self._discover_rollout_trajectory_dirs(root_dir)
        rollout_dataset = self._build_rollout_dataset(root_dir)

        rollout_results: List[Dict[str, Any]] = []
        num_new_replay = 0
        num_new_demo = 0

        for traj_dir in rollout_dirs:
            result = self._ingest_online_rollout_traj_dir(traj_dir, rollout_dataset)
            num_new_replay += int(result["num_replay_transitions"])
            num_new_demo += int(result["num_demo_transitions"])
            rollout_results.append(result)

        self.rollouts_received += 1

        train_metrics = None
        checkpoint = None
        infer_reload = None
        replay_size = int(self.replay_buffer.size)
        demo_size = int(self.demo_buffer.size)
        ready = self._ready(replay_size=replay_size, demo_size=demo_size)
        if self.server_cfg.auto_train and ready:
            num_updates = self._default_rollout_num_updates(
                num_new_replay_transitions=num_new_replay,
                num_new_demo_transitions=num_new_demo,
            )
            if num_updates > 0:
                train_metrics = self._run_updates(num_updates)
                ckpt_local = self.save_checkpoint(tag=str(request_id or f"mixed_{int(time.time())}"))
                ckpt_uri = self._checkpoint_uri_from_local(ckpt_local)
                self.last_checkpoint_uri = ckpt_uri
                checkpoint = {
                    "local": ckpt_local,
                    "uri": ckpt_uri,
                }
                infer_reload = self._reload_infer_checkpoint(ckpt_uri)

        return {
            "request_id": request_id,
            "trajectory_dir": str(root_dir),
            "num_trajectories": len(rollout_dirs),
            "num_new_replay_transitions": int(num_new_replay),
            "num_new_demo_transitions": int(num_new_demo),
            "replay_size": int(self.replay_buffer.size),
            "demo_size": int(self.demo_buffer.size),
            "ready": ready,
            "rollouts": rollout_results,
            "train_metrics": train_metrics,
            "checkpoint": checkpoint,
            "infer_reload": infer_reload,
        }


class HilSerlTrainServerApp:
    def __init__(self, service: HilSerlTrainService):
        self.service = service
        self.app = Flask(__name__)
        self.app.route("/health", methods=["GET"])(self.handle_health)
        self.app.route("/status", methods=["GET"])(self.handle_status)
        self.app.route("/rollout_complete", methods=["POST"])(self.handle_rollout_complete)
        self.app.route("/train_step", methods=["POST"])(self.handle_train_step)
        self.app.route("/save_checkpoint", methods=["POST"])(self.handle_save_checkpoint)
        self.app.route("/load_checkpoint", methods=["POST"])(self.handle_load_checkpoint)
        self.app.route("/latest_checkpoint", methods=["GET"])(self.handle_latest_checkpoint)

    def handle_health(self) -> Response:
        return _json_response({"status": "ok", "service": "hil_serl_train_server"})

    def handle_status(self) -> Response:
        return _json_response({"status": "ok", "service": self.service.status()})

    def handle_rollout_complete(self) -> Response:
        try:
            payload = request.get_json(force=True, silent=False) or {}
            request_id = str(payload.get("request_id", "unknown"))
            if payload.get("model_trajectory_dirs") or payload.get("human_trajectory_dirs"):
                return _json_response(
                    {
                        "status": "error",
                        "message": (
                            "hil_serl_train_server expects unsplit original rollout directories via "
                            "`trajectory_dir`; split model_trajectory_dirs/human_trajectory_dirs are not supported"
                        ),
                    },
                    status=400,
                )
            trajectory_dir = payload.get("trajectory_dir")
            if not trajectory_dir:
                return _json_response({"status": "error", "message": "missing trajectory_dir"}, status=400)
            trajectory_dir = str(rollout_tree(trajectory_dir))

            with self.service._job_lock:
                if self.service._busy:
                    return _json_response({"status": "busy"}, status=409)
                self.service._busy = True

            def _train_job() -> None:
                try:
                    rollout_tree(trajectory_dir)
                    result = self.service.train_rollout_root(
                        trajectory_dir=trajectory_dir,
                        request_id=request_id,
                    )
                    with self.service._job_lock:
                        self.service._last_job = {
                            "status": "ok",
                            "request_id": request_id,
                            "trajectory_dir": trajectory_dir,
                            "result": result,
                        }
                except Exception as exc:
                    logger.exception(f"[hil_serl_train_server] rollout_complete failed: {exc}")
                    self.service.last_error = "Rollout training failed"
                    with self.service._job_lock:
                        self.service._last_job = {
                            "status": "error",
                            "request_id": request_id,
                            "trajectory_dir": trajectory_dir,
                            "message": "Rollout training failed",
                        }
                finally:
                    with self.service._job_lock:
                        self.service._busy = False

            threading.Thread(target=_train_job, daemon=True).start()
            return _json_response({"status": "accepted", "request_id": request_id}, status=202)
        except RolloutPathError:
            return rollout_path_error_response()
        except Exception as exc:
            logger.exception(f"[hil_serl_train_server] rollout_complete request failed: {exc}")
            return _json_response({"status": "error", "message": "Rollout completion failed"}, status=500)

    def handle_train_step(self) -> Response:
        try:
            payload = request.get_json(force=True, silent=False) or {}
            num_updates = int(payload.get("num_updates", self.service.server_cfg.updates_per_cycle))
            if not self.service._ready(
                replay_size=self.service.replay_buffer.size,
                demo_size=self.service.demo_buffer.size,
            ):
                return _json_response(
                    {
                        "status": "error",
                        "message": (
                            f"trainer not ready: replay_size={self.service.replay_buffer.size} "
                            f"demo_size={self.service.demo_buffer.size} "
                            f"training_starts={self.service.trainer.cfg.training_starts}"
                        ),
                    },
                    status=409,
                )
            metrics = self.service._run_updates(num_updates)
            return _json_response({"status": "ok", "result": {"num_updates": num_updates, "train_metrics": metrics}})
        except Exception as exc:
            logger.exception(f"[hil_serl_train_server] train_step failed: {exc}")
            return _json_response({"status": "error", "message": "Training step failed"}, status=500)

    @checkpoint_management
    def handle_save_checkpoint(self) -> Response:
        try:
            payload = request.get_json(force=True, silent=True) or {}
            tag = payload.get("tag")
            path = payload.get("path")
            ckpt_local = self.service.save_checkpoint(tag=str(tag) if tag else None, path=path)
            ckpt_uri = self.service._checkpoint_uri_from_local(ckpt_local)
            self.service.last_checkpoint_uri = ckpt_uri
            return _json_response({"status": "ok", "checkpoint": {"local": ckpt_local, "uri": ckpt_uri}})
        except Exception as exc:
            logger.exception(f"[hil_serl_train_server] save_checkpoint failed: {exc}")
            return _json_response({"status": "error", "message": "Checkpoint save failed"}, status=500)

    @checkpoint_management
    def handle_load_checkpoint(self) -> Response:
        try:
            payload = request.get_json(force=True, silent=False) or {}
            checkpoint = payload.get("checkpoint")
            if not checkpoint:
                return _json_response({"status": "error", "message": "missing checkpoint"}, status=400)
            self.service.load_checkpoint(str(checkpoint))
            return _json_response({"status": "ok", "checkpoint": str(Path(str(checkpoint)).expanduser().resolve())})
        except Exception as exc:
            logger.exception(f"[hil_serl_train_server] load_checkpoint failed: {exc}")
            return _json_response({"status": "error", "message": "Checkpoint load failed"}, status=500)

    def handle_latest_checkpoint(self) -> Response:
        return _json_response(
            {
                "status": "ok",
                "checkpoint": {
                    "local": self.service.last_checkpoint_path,
                    "uri": self.service.last_checkpoint_uri,
                },
            }
        )


def _load_config(path: str):
    if OmegaConf is None:
        raise RuntimeError("OmegaConf is required to load config files for hil_serl_train_server")
    cfg_path = Path(path).expanduser().resolve()
    if not cfg_path.exists():
        raise FileNotFoundError(f"config not found: {cfg_path}")
    return OmegaConf.load(str(cfg_path))


def build_service_from_cli(args: argparse.Namespace) -> HilSerlTrainService:
    cfg = _load_config(args.config)

    with open_dict(cfg):
        if getattr(cfg, "hil_serl_server", None) is None:
            cfg.hil_serl_server = {}
        if getattr(cfg, "hil_serl", None) is None:
            cfg.hil_serl = {}
        if args.resume_checkpoint_path:
            cfg.hil_serl.resume_checkpoint_path = str(Path(args.resume_checkpoint_path).expanduser().resolve())
        if args.infer_server_url:
            cfg.hil_serl_server.infer_server_url = str(args.infer_server_url).rstrip("/")
        if args.ckpt_local_prefix:
            cfg.hil_serl_server.ckpt_local_prefix = args.ckpt_local_prefix
        if args.ckpt_uri_prefix:
            cfg.hil_serl_server.ckpt_uri_prefix = args.ckpt_uri_prefix
        if args.scp:
            cfg.hil_serl_server.scp = True
        if args.scp_infer_target:
            cfg.hil_serl_server.scp_infer_target = args.scp_infer_target
        if args.scp_infer_checkpoint_dir:
            cfg.hil_serl_server.scp_infer_checkpoint_dir = args.scp_infer_checkpoint_dir

    server_cfg = HilSerlServerConfig.from_cfg(cfg, checkpoint_dir=args.checkpoint_dir)
    if args.infer_server_url:
        server_cfg.infer_server_url = str(args.infer_server_url).rstrip("/")
    if args.ckpt_local_prefix:
        server_cfg.ckpt_local_prefix = args.ckpt_local_prefix
    if args.ckpt_uri_prefix:
        server_cfg.ckpt_uri_prefix = args.ckpt_uri_prefix
    if args.scp:
        server_cfg.scp = True
    if args.scp_infer_target:
        server_cfg.scp_infer_target = args.scp_infer_target
    if args.scp_infer_checkpoint_dir:
        server_cfg.scp_infer_checkpoint_dir = args.scp_infer_checkpoint_dir

    if server_cfg.scp and (server_cfg.ckpt_local_prefix or server_cfg.ckpt_uri_prefix):
        raise ValueError("scp mode is exclusive with ckpt_local_prefix/ckpt_uri_prefix")
    if server_cfg.scp and (not server_cfg.scp_infer_target or not server_cfg.scp_infer_checkpoint_dir):
        raise ValueError("scp mode requires scp_infer_target and scp_infer_checkpoint_dir")

    return HilSerlTrainService(cfg, server_cfg=server_cfg)


def main() -> None:
    parser = argparse.ArgumentParser(description="HIL-SERL-style train server")
    parser.add_argument("--config", required=True, help="Path to OmegaConf yaml config")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8011)
    parser.add_argument("--checkpoint_dir", default=None)
    parser.add_argument("--resume_checkpoint_path", default=None, help="Optional HIL actor checkpoint to resume from (e.g. BC pretrain output)")
    parser.add_argument("--infer_server_url", default=None)
    parser.add_argument("--scp", action="store_true", help="Enable scp transport for infer checkpoint reloads")
    parser.add_argument("--scp_infer_target", default=None, help="SSH target for infer host, e.g. user@infer-host")
    parser.add_argument("--scp_infer_checkpoint_dir", default=None, help="Infer-host directory for copied HIL-SERL checkpoints")
    parser.add_argument("--ckpt_local_prefix", default=None)
    parser.add_argument("--ckpt_uri_prefix", default=None)
    args = parser.parse_args()

    service = build_service_from_cli(args)
    app = HilSerlTrainServerApp(service)
    logger.info(f"[hil_serl_train_server] starting on {args.host}:{args.port}")
    app.app.run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
