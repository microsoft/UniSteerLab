"""Standalone real-robot AWR training server."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import msgpack
import numpy as np
import requests
import torch
from flask import Flask, Response, request
from loguru import logger
from src.tool.checkpoint_security import checkpoint_management, checkpoint_tag, local_checkpoint_path
from src.tool.rollout_security import RolloutPathError, rollout_path_error_response, rollout_paths

try:
    from omegaconf import OmegaConf, open_dict
except Exception:  # pragma: no cover
    OmegaConf = None

from src.dataset.dataset import (
    load_traj_image_frame_chw_uint8,
    resolve_traj_image_array_path,
)
from src.tool.dsrl_actor_supervision import build_actor_targets_in_memory
from src.tool.dsrl_train_server import (
    _format_scalar_metrics,
    _json_response,
    _map_local_to_uri,
    _register_omegaconf_resolvers,
)
from src.trainer.AWRTrainer import AWRTrainer


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    if isinstance(cfg, Mapping):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


@dataclass
class AWRServerConfig:
    auto_train: bool = True
    checkpoint_dir: str = "./logs/awr_checkpoint"
    keep_last_n_checkpoints: int = 5
    save_checkpoint_after_round: bool = True
    infer_server_url: Optional[str] = None
    ckpt_local_prefix: Optional[str] = None
    ckpt_uri_prefix: Optional[str] = None
    image_key: str = "primary"
    wrist_key: Optional[str] = "wrist"
    human_decision_stride: int = 10
    actor_fixed_point_refine_lr: float = 1e-2
    actor_lambda_actor_prior: float = 1e-2
    actor_lambda_norm: float = 1e-4

    @classmethod
    def from_cfg(
        cls,
        cfg: Any,
        *,
        checkpoint_dir: Optional[str] = None,
        auto_train: Optional[bool] = None,
    ) -> "AWRServerConfig":
        section = _cfg_get(cfg, "awr_server", {})
        result = cls(
            auto_train=bool(
                _cfg_get(section, "auto_train", True)
                if auto_train is None
                else auto_train
            ),
            checkpoint_dir=str(
                checkpoint_dir
                or _cfg_get(section, "checkpoint_dir", "./logs/awr_checkpoint")
            ),
            keep_last_n_checkpoints=int(_cfg_get(section, "keep_last_n_checkpoints", 5)),
            save_checkpoint_after_round=bool(
                _cfg_get(section, "save_checkpoint_after_round", True)
            ),
            infer_server_url=str(_cfg_get(section, "infer_server_url", "")).strip() or None,
            ckpt_local_prefix=str(_cfg_get(section, "ckpt_local_prefix", "")).strip() or None,
            ckpt_uri_prefix=str(_cfg_get(section, "ckpt_uri_prefix", "")).strip() or None,
            image_key=str(_cfg_get(section, "image_key", "primary")),
            wrist_key=(
                str(_cfg_get(section, "wrist_key")).strip()
                if _cfg_get(section, "wrist_key", None) not in (None, "", "null")
                else None
            ),
            human_decision_stride=int(_cfg_get(section, "human_decision_stride", 10)),
            actor_fixed_point_refine_lr=float(
                _cfg_get(section, "actor_fixed_point_refine_lr", 1e-2)
            ),
            actor_lambda_actor_prior=float(_cfg_get(section, "actor_lambda_actor_prior", 1e-2)),
            actor_lambda_norm=float(_cfg_get(section, "actor_lambda_norm", 1e-4)),
        )
        if result.keep_last_n_checkpoints < 0:
            raise ValueError("awr_server.keep_last_n_checkpoints must be non-negative")
        if result.human_decision_stride <= 0:
            raise ValueError("awr_server.human_decision_stride must be positive")
        if bool(result.ckpt_local_prefix) != bool(result.ckpt_uri_prefix):
            raise ValueError("AWR checkpoint local/URI prefixes must be configured together")
        return result


class AWRTrainService:
    def __init__(
        self,
        cfg: Any,
        *,
        server_cfg: AWRServerConfig,
        actor_checkpoint_path: str,
        inference_agent: Optional[Any] = None,
        trainer: Optional[AWRTrainer] = None,
    ):
        self.cfg = cfg
        self.server_cfg = server_cfg
        self.checkpoint_dir = Path(server_cfg.checkpoint_dir).expanduser().resolve()
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.checkpoint_dir / "metrics.jsonl"
        self.agent = inference_agent or self._build_inference_agent(cfg)
        self.trainer = trainer or AWRTrainer(
            cfg,
            actor_checkpoint_path=actor_checkpoint_path,
            seed=int(_cfg_get(cfg, "seed", 42)),
        )
        self.lock = threading.RLock()
        self._job_lock = threading.Lock()
        self._busy = False
        self._last_job: Dict[str, Any] = {}
        self.started_at = time.time()
        self.episodes_received = 0
        self.transitions_received = 0
        self.last_metrics: Dict[str, Any] = {}
        self.last_checkpoint_path: Optional[str] = None
        self.last_actor_checkpoint_path: Optional[str] = None
        self.last_checkpoint_step = int(self.trainer.update_step)

        logger.info(
            "[awr_train_server] initialized "
            f"checkpoint_dir={self.checkpoint_dir} auto_train={self.server_cfg.auto_train} "
            f"metrics_path={self.metrics_path} "
            f"gamma={self.trainer.cfg.gamma} value_support="
            f"[{self.trainer.cfg.value_v_min},{self.trainer.cfg.value_v_max}] "
            f"value_bins={self.trainer.cfg.value_n_bins}"
        )

    @staticmethod
    def _build_inference_agent(cfg: Any) -> Any:
        from src.agent.inference_agent import InferenceAgent

        with open_dict(cfg):
            cfg.multi_gpu = False
            cfg.gpu_id = int(_cfg_get(cfg, "gpu_id", 0))
        logger.info(
            "[awr_train_server] loading base policy for observation construction and inverse"
        )
        return InferenceAgent(cfg)

    @staticmethod
    def _normalize_traj_dirs(paths: Sequence[str]) -> List[Path]:
        resolved = sorted(
            {Path(str(path)).expanduser().resolve() for path in paths},
            key=lambda path: str(path),
        )
        for path in resolved:
            if not path.is_dir():
                raise FileNotFoundError(f"AWR trajectory directory not found: {path}")
        return resolved

    @staticmethod
    def _load_meta(traj_dir: Path) -> Dict[str, Any]:
        path = traj_dir / "meta.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing AWR trajectory metadata: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or "success" not in payload:
            raise ValueError(f"AWR meta.json must contain a boolean success field: {path}")
        return payload

    def _build_pixels(self, traj_dir: Path, step_index: int) -> np.ndarray:
        primary_path = resolve_traj_image_array_path(traj_dir, self.server_cfg.image_key)
        if not primary_path.is_file():
            raise FileNotFoundError(f"Missing AWR primary image array: {primary_path}")
        primary = load_traj_image_frame_chw_uint8(
            traj_dir,
            self.server_cfg.image_key,
            int(step_index),
        )
        primary_t = torch.from_numpy(primary[None, ...])

        wrist_t = None
        if self.server_cfg.wrist_key:
            wrist_path = resolve_traj_image_array_path(traj_dir, self.server_cfg.wrist_key)
            if wrist_path.is_file():
                wrist = load_traj_image_frame_chw_uint8(
                    traj_dir,
                    self.server_cfg.wrist_key,
                    int(step_index),
                )
                wrist_t = torch.from_numpy(wrist[None, ...])
        return np.asarray(
            self.agent.build_dsrl_pixels(image=primary_t, image_wrist=wrist_t),
            dtype=np.uint8,
        )

    def build_model_episode(self, traj_dir: Path) -> Dict[str, Any]:
        episode_path = traj_dir / "dsrl_episode.msgpack"
        if not episode_path.is_file():
            raise FileNotFoundError(f"Missing model noise episode: {episode_path}")
        payload = msgpack.unpackb(episode_path.read_bytes(), raw=False)
        steps = payload.get("steps") if isinstance(payload, dict) else None
        if not isinstance(steps, list) or not steps:
            raise ValueError(f"Invalid model noise episode: {episode_path}")

        meta = self._load_meta(traj_dir)
        success = bool(meta["success"]) and not bool(meta.get("is_reset", False))
        observations: List[Dict[str, Any]] = []
        noise_actions: List[np.ndarray] = []
        previous_step_index = -1
        for step in steps:
            if not isinstance(step, Mapping):
                raise TypeError(f"Invalid AWR model step in {episode_path}")
            step_index = int(step["step_index"])
            if step_index <= previous_step_index:
                raise ValueError(
                    f"AWR model decision indices must be strictly increasing: {episode_path}"
                )
            previous_step_index = step_index
            observations.append(
                {
                    "pixels": self._build_pixels(traj_dir, step_index),
                    "state": np.asarray(step["state"], dtype=np.float32),
                }
            )
            noise_actions.append(np.asarray(step["noise_action"], dtype=np.float32).reshape(-1))
        return {
            "episode_id": str(payload.get("request_id") or traj_dir.name),
            "trajectory_dir": str(traj_dir),
            "success": success,
            "source": "model",
            "observations": observations,
            "noise_actions": noise_actions,
        }

    def build_human_episodes(
        self,
        traj_dirs: Sequence[Path],
    ) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
        if not traj_dirs:
            return [], {"num_human_samples": 0, "num_target_views": 0}
        for traj_dir in traj_dirs:
            meta = self._load_meta(traj_dir)
            if not bool(meta["success"]) or bool(meta.get("is_reset", False)):
                raise ValueError(f"AWR human inverse requires a successful trajectory: {traj_dir}")

        target_result = build_actor_targets_in_memory(
            self.cfg,
            data_roots=[str(path) for path in traj_dirs],
            trainer=self.trainer,
            agent=self.agent,
            fixed_point_refine_lr=self.server_cfg.actor_fixed_point_refine_lr,
            lambda_actor_prior=self.server_cfg.actor_lambda_actor_prior,
            lambda_norm=self.server_cfg.actor_lambda_norm,
            decision_stride_override=self.server_cfg.human_decision_stride,
            force_original_only=True,
        )
        target_entries = target_result.pop("target_entries", None)
        if not isinstance(target_entries, list):
            raise TypeError("AWR human inverse did not return target_entries")

        grouped: Dict[str, List[Mapping[str, Any]]] = {}
        for entry in target_entries:
            if bool(entry.get("is_augmented", False)):
                raise ValueError("AWR human inverse must contain original observations only")
            grouped.setdefault(str(Path(entry["traj_dir"]).resolve()), []).append(entry)

        expected_dirs = {str(path.resolve()) for path in traj_dirs}
        missing_dirs = sorted(expected_dirs - set(grouped))
        if missing_dirs:
            raise ValueError(
                f"AWR human inverse produced no target for trajectories: {missing_dirs}"
            )

        episodes: List[Dict[str, Any]] = []
        for traj_dir_string, entries in grouped.items():
            ordered = sorted(entries, key=lambda entry: int(entry["step_index"]))
            episodes.append(
                {
                    "episode_id": f"human:{Path(traj_dir_string).name}",
                    "trajectory_dir": traj_dir_string,
                    "success": True,
                    "source": "human",
                    "observations": [
                        {"pixels": entry["pixels"], "state": entry["state"]}
                        for entry in ordered
                    ],
                    "noise_actions": [entry["noise_target"] for entry in ordered],
                }
            )
        return episodes, target_result

    def ingest_episode(self, episode: Mapping[str, Any]) -> int:
        count = self.trainer.add_episode(
            observations=episode["observations"],
            noise_actions=episode["noise_actions"],
            success=bool(episode["success"]),
            source=str(episode["source"]),
        )
        self.episodes_received += 1
        self.transitions_received += count
        logger.info(
            f"[awr_train_server] ingested episode={episode['episode_id']} "
            f"source={episode['source']} success={bool(episode['success'])} chunks={count} "
            f"success_replay={len(self.trainer.replay_buffer.success_buffer)} "
            f"failure_replay={len(self.trainer.replay_buffer.failure_buffer)}"
        )
        return count

    def _save_checkpoint_locked(self, tag: str) -> Dict[str, str]:
        tag = checkpoint_tag(tag)
        state_local = self.trainer.save_checkpoint(
            local_checkpoint_path(self.checkpoint_dir / f"awr_state_{tag}.pt", root=self.checkpoint_dir, write=True)
        )
        actor_local = self.trainer.save_actor_checkpoint(
            local_checkpoint_path(self.checkpoint_dir / f"awr_actor_{tag}.pt", root=self.checkpoint_dir, write=True)
        )
        self.last_checkpoint_path = state_local
        self.last_actor_checkpoint_path = actor_local
        self.last_checkpoint_step = int(self.trainer.update_step)
        keep = int(self.server_cfg.keep_last_n_checkpoints)
        if keep > 0:
            for pattern in ("awr_state_*.pt", "awr_actor_*.pt"):
                checkpoints = sorted(
                    self.checkpoint_dir.glob(pattern),
                    key=lambda path: path.stat().st_mtime,
                    reverse=True,
                )
                for stale in checkpoints[keep:]:
                    stale.unlink(missing_ok=True)
        state_uri = _map_local_to_uri(
            state_local,
            self.server_cfg.ckpt_local_prefix,
            self.server_cfg.ckpt_uri_prefix,
        )
        actor_uri = _map_local_to_uri(
            actor_local,
            self.server_cfg.ckpt_local_prefix,
            self.server_cfg.ckpt_uri_prefix,
        )
        return {
            "state_local": state_local,
            "state_uri": state_uri,
            "actor_local": actor_local,
            "actor_uri": actor_uri,
        }

    def _append_round_metrics(
        self,
        *,
        request_id: str,
        num_model_episodes: int,
        num_human_episodes: int,
        num_new_transitions: int,
        metrics: Mapping[str, Any],
    ) -> None:
        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "request_id": request_id,
            "num_model_episodes": int(num_model_episodes),
            "num_human_episodes": int(num_human_episodes),
            "num_new_transitions": int(num_new_transitions),
            **metrics,
        }
        line = json.dumps(record, sort_keys=True, allow_nan=False)
        with self.metrics_path.open("a", encoding="utf-8") as file:
            file.write(f"{line}\n")
            file.flush()
            os.fsync(file.fileno())

    def _notify_infer_reload(self, checkpoint: str) -> None:
        if not self.server_cfg.infer_server_url:
            return
        from src.tool.checkpoint_security import checkpoint_request_headers

        response = requests.post(
            f"{self.server_cfg.infer_server_url.rstrip('/')}/load_dsrl_actor_checkpoint",
            json={"checkpoint": checkpoint},
            headers=checkpoint_request_headers(),
            timeout=600,
        )
        if response.status_code != 200:
            raise RuntimeError(
                f"AWR infer checkpoint reload failed: {response.status_code} {response.text}"
            )

    def train_mixed_rollout(
        self,
        *,
        model_traj_dirs: Sequence[str],
        human_traj_dirs: Sequence[str],
        request_id: str,
    ) -> Dict[str, Any]:
        model_dirs = self._normalize_traj_dirs(model_traj_dirs)
        human_dirs = self._normalize_traj_dirs(human_traj_dirs)
        if not model_dirs and not human_dirs:
            raise ValueError("AWR rollout contains no model or human trajectories")

        with self.lock:
            episodes = [self.build_model_episode(path) for path in model_dirs]
            human_episodes, human_inverse = self.build_human_episodes(human_dirs)
            episodes.extend(human_episodes)
            num_new_transitions = sum(self.ingest_episode(episode) for episode in episodes)

            result: Dict[str, Any] = {
                "request_id": request_id,
                "num_model_episodes": len(model_dirs),
                "num_human_episodes": len(human_episodes),
                "num_new_transitions": num_new_transitions,
                "human_inverse": human_inverse,
                "ready": self.trainer.ready(),
                "success_replay_size": len(self.trainer.replay_buffer.success_buffer),
                "failure_replay_size": len(self.trainer.replay_buffer.failure_buffer),
            }
            if not self.server_cfg.auto_train or not self.trainer.ready():
                return result

            actor_updates, additional_value_updates = self.trainer.update_counts(
                num_new_transitions
            )
            started_at = time.time()
            metrics = self.trainer.update(
                actor_updates=actor_updates,
                additional_value_updates=additional_value_updates,
            )
            metrics["wall_elapsed_sec"] = time.time() - started_at
            self.last_metrics = metrics
            result["train_metrics"] = metrics
            self._append_round_metrics(
                request_id=request_id,
                num_model_episodes=len(model_dirs),
                num_human_episodes=len(human_episodes),
                num_new_transitions=num_new_transitions,
                metrics=metrics,
            )
            logger.info(
                f"[awr_train_server] round complete request_id={request_id} "
                f"{_format_scalar_metrics(metrics)}"
            )

            if self.server_cfg.save_checkpoint_after_round:
                tag = f"{request_id}_step{self.trainer.update_step}"
                checkpoint = self._save_checkpoint_locked(tag)
                self._notify_infer_reload(checkpoint["actor_uri"])
                result["checkpoint"] = checkpoint
            return result

    def train_steps(self, actor_updates: int, additional_value_updates: int) -> Dict[str, Any]:
        with self.lock:
            metrics = self.trainer.update(
                actor_updates=int(actor_updates),
                additional_value_updates=int(additional_value_updates),
            )
            self.last_metrics = metrics
            return metrics

    def save_checkpoint(self, tag: Optional[str] = None) -> Dict[str, str]:
        with self.lock:
            return self._save_checkpoint_locked(
                tag or f"step{self.trainer.update_step}"
            )

    def load_checkpoint(self, path: str) -> None:
        path = str(local_checkpoint_path(path, root=self.checkpoint_dir))
        with self.lock:
            self.trainer.load_checkpoint(path)
            self.last_checkpoint_path = str(Path(path).expanduser().resolve())
            self.last_checkpoint_step = int(self.trainer.update_step)

    def status(self) -> Dict[str, Any]:
        with self.lock:
            return {
                "uptime_sec": time.time() - self.started_at,
                "busy": self._busy,
                "last_job": self._last_job,
                "episodes_received": self.episodes_received,
                "transitions_received": self.transitions_received,
                "ready": self.trainer.ready(),
                "success_replay_size": len(self.trainer.replay_buffer.success_buffer),
                "failure_replay_size": len(self.trainer.replay_buffer.failure_buffer),
                "update_step": self.trainer.update_step,
                "last_metrics": self.last_metrics,
                "metrics_path": str(self.metrics_path),
                "last_checkpoint_path": self.last_checkpoint_path,
                "last_actor_checkpoint_path": self.last_actor_checkpoint_path,
                "awr_cfg": asdict(self.trainer.cfg),
                "server_cfg": asdict(self.server_cfg),
            }


class AWRTrainServerApp:
    def __init__(self, service: AWRTrainService):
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
        return _json_response({"status": "ok", "service": "awr_train_server"})

    def handle_status(self) -> Response:
        return _json_response({"status": "ok", "service": self.service.status()})

    def handle_rollout_complete(self) -> Response:
        try:
            payload = request.get_json(force=True, silent=False) or {}
            request_id = str(payload.get("request_id") or f"awr_{int(time.time())}")
            model_dirs = rollout_paths(payload.get("model_trajectory_dirs"))
            human_dirs = rollout_paths(payload.get("human_trajectory_dirs"))
            if not model_dirs and not human_dirs:
                raise ValueError(
                    "AWR rollout_complete requires model_trajectory_dirs or "
                    "human_trajectory_dirs"
                )

            with self.service._job_lock:
                if self.service._busy:
                    return _json_response({"status": "busy"}, status=409)
                self.service._busy = True

            def train_job() -> None:
                try:
                    rollout_paths(model_dirs)
                    rollout_paths(human_dirs)
                    result = self.service.train_mixed_rollout(
                        model_traj_dirs=[str(path) for path in model_dirs],
                        human_traj_dirs=[str(path) for path in human_dirs],
                        request_id=request_id,
                    )
                    with self.service._job_lock:
                        self.service._last_job = {
                            "status": "ok",
                            "request_id": request_id,
                            "result": result,
                        }
                except Exception as exc:
                    logger.exception(f"[awr_train_server] rollout training failed: {exc}")
                    with self.service._job_lock:
                        self.service._last_job = {
                            "status": "error",
                            "request_id": request_id,
                            "message": "Rollout training failed",
                        }
                finally:
                    with self.service._job_lock:
                        self.service._busy = False

            threading.Thread(target=train_job, daemon=True).start()
            return _json_response({"status": "accepted", "request_id": request_id}, status=202)
        except RolloutPathError:
            return rollout_path_error_response()
        except Exception as exc:
            logger.exception(f"[awr_train_server] rollout_complete failed: {exc}")
            return _json_response({"status": "error", "message": "Rollout completion failed"}, status=500)

    def handle_train_step(self) -> Response:
        try:
            payload = request.get_json(force=True, silent=False) or {}
            metrics = self.service.train_steps(
                actor_updates=int(payload["actor_updates"]),
                additional_value_updates=int(payload.get("additional_value_updates", 0)),
            )
            return _json_response({"status": "ok", "metrics": metrics})
        except Exception as exc:
            logger.exception(f"[awr_train_server] train_step failed: {exc}")
            return _json_response({"status": "error", "message": "Training step failed"}, status=500)

    @checkpoint_management
    def handle_save_checkpoint(self) -> Response:
        try:
            payload = request.get_json(force=True, silent=True) or {}
            return _json_response(
                {"status": "ok", "checkpoint": self.service.save_checkpoint(payload.get("tag"))}
            )
        except Exception as exc:
            logger.exception(f"[awr_train_server] save_checkpoint failed: {exc}")
            return _json_response({"status": "error", "message": "Checkpoint save failed"}, status=500)

    @checkpoint_management
    def handle_load_checkpoint(self) -> Response:
        try:
            payload = request.get_json(force=True, silent=False) or {}
            path = payload.get("path") or payload.get("checkpoint")
            if not path:
                raise ValueError("Missing AWR checkpoint path")
            self.service.load_checkpoint(str(path))
            return _json_response({"status": "ok", "checkpoint": str(path)})
        except Exception as exc:
            logger.exception(f"[awr_train_server] load_checkpoint failed: {exc}")
            return _json_response({"status": "error", "message": "Checkpoint load failed"}, status=500)

    def handle_latest_checkpoint(self) -> Response:
        return _json_response(
            {
                "status": "ok",
                "state_checkpoint": self.service.last_checkpoint_path,
                "actor_checkpoint": self.service.last_actor_checkpoint_path,
                "update_step": self.service.last_checkpoint_step,
            }
        )


def build_service_from_cli(args: argparse.Namespace) -> AWRTrainService:
    if OmegaConf is None:
        raise ImportError("omegaconf is required to run awr_train_server.py")
    cfg = OmegaConf.load(str(Path(args.config).expanduser().resolve()))
    with open_dict(cfg):
        cfg.inference_checkpoint_path = str(
            args.base_checkpoint
            or _cfg_get(cfg, "inference_checkpoint_path", None)
            or cfg.init_ckpt
        )
        if args.infer_server_url:
            cfg.awr_server.infer_server_url = args.infer_server_url
        if args.ckpt_local_prefix:
            cfg.awr_server.ckpt_local_prefix = args.ckpt_local_prefix
        if args.ckpt_uri_prefix:
            cfg.awr_server.ckpt_uri_prefix = args.ckpt_uri_prefix

    server_cfg = AWRServerConfig.from_cfg(
        cfg,
        checkpoint_dir=args.checkpoint_dir,
        auto_train=args.auto_train,
    )
    service = AWRTrainService(
        cfg,
        server_cfg=server_cfg,
        actor_checkpoint_path=args.actor_checkpoint,
    )
    if args.awr_checkpoint:
        service.load_checkpoint(args.awr_checkpoint)
    return service


def main() -> None:
    _register_omegaconf_resolvers()
    parser = argparse.ArgumentParser(description="Standalone real-robot AWR training server")
    parser.add_argument("--config", required=True)
    parser.add_argument("--base_checkpoint", required=True)
    parser.add_argument("--actor_checkpoint", required=True)
    parser.add_argument("--awr_checkpoint", default=None)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=9300)
    parser.add_argument("--checkpoint_dir", default=None)
    parser.add_argument(
        "--auto_train",
        type=lambda value: str(value).lower() in {"1", "true", "yes"},
        default=None,
    )
    parser.add_argument("--infer_server_url", default=None)
    parser.add_argument("--ckpt_local_prefix", default=None)
    parser.add_argument("--ckpt_uri_prefix", default=None)
    args = parser.parse_args()

    service = build_service_from_cli(args)
    logger.info(f"[awr_train_server] starting Flask app on {args.host}:{args.port}")
    AWRTrainServerApp(service).app.run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
