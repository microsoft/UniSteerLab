"""
Inference Server for original LeRobot PI0 normal-policy rollout.

The /act endpoint always returns the full action chunk as
float32[horizon_steps, action_dim]. The server does not maintain an
infer-side action queue and does not apply select_action() semantics.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import copy
import shutil
import subprocess
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import ParseResult, unquote, urlparse, urlunparse

import msgpack
import numpy as np
import requests
import torch
from PIL import Image
from flask import Flask, Response, request
from loguru import logger

from src.dataset.dataset import get_traj_num_steps
from src.tool.rollout_security import RolloutPathError, rollout_path_error_response, rollout_paths, rollout_tree
from src.tool.checkpoint_security import (
    checkpoint_authorization_error,
    local_checkpoint_path,
    redact_download_output,
    validate_checkpoint_url,
)
from src.tool.recap_reward import RECAP_VALUE_BACKEND, build_recap_reward_sequence
from src.trainer.SACTrainer import SAC_ACTOR_DISTRIBUTION
from src.tool.ppo_rollout import record_ppo_receipt, attach_ppo_receipts
from src.tool.action_awr_rollout import (
    adapter_identity, record_prediction, attach_action_records, copy_segment_record,
)

try:
    from omegaconf import OmegaConf, open_dict
except Exception:  # pragma: no cover
    OmegaConf = None

    @contextmanager
    def open_dict(cfg):
        yield cfg


DSRL_SEGMENT_ROOT_NAME = ".dsrl_segments"
DAGGER_SEGMENT_ROOT_NAME = ".dagger_segments"


class InferenceServer:
    def __init__(
        self,
        cfg,
        rollout_upload_uri_prefix: Optional[str] = None,
        rollout_train_dir_prefix: Optional[str] = None,
        *,
        scp: bool = False,
        scp_train_target: Optional[str] = None,
        scp_rollout_dir_prefix: Optional[str] = None,
    ):
        with open_dict(cfg):
            cfg.gpu_id = 0
            cfg.multi_gpu = False

        self.cfg = cfg
        self.rollout_upload_uri_prefix = (rollout_upload_uri_prefix or "").strip() or None
        self.rollout_train_dir_prefix = (rollout_train_dir_prefix or "").strip() or None
        self.scp_enabled = bool(scp)
        self.scp_train_target = (scp_train_target or "").strip() or None
        self.scp_rollout_dir_prefix = (scp_rollout_dir_prefix or "").strip() or None
        if self.scp_enabled:
            if self.rollout_upload_uri_prefix or self.rollout_train_dir_prefix:
                raise ValueError("scp mode is exclusive with rollout_upload_uri_prefix/rollout_train_dir_prefix")
            if not self.scp_train_target or not self.scp_rollout_dir_prefix:
                raise ValueError("scp mode requires scp_train_target and scp_rollout_dir_prefix")

        self._maybe_redirect_checkpoint()

        logger.info("Loading InferenceAgent...")
        from src.agent.dsrl_actor_agent import DSRLActorAgent
        from src.agent.inference_agent import InferenceAgent

        self.agent = InferenceAgent(cfg)
        self.dsrl_actor = DSRLActorAgent(
            cfg,
            device=self.agent.device,
            deterministic_by_default=bool(getattr(cfg, "dsrl_actor_deterministic", False)),
        )
        self.dsrl_actor_rollout_temperature = float(getattr(cfg, "dsrl_actor_rollout_temperature", 0.0))
        if self.dsrl_actor_rollout_temperature < 0.0:
            raise ValueError(
                f"dsrl_actor_rollout_temperature must be non-negative, got {self.dsrl_actor_rollout_temperature}"
            )
        dsrl_server_cfg = getattr(self.cfg, "dsrl_server", None)
        self.dsrl_initial_rollout_bypass_actor = bool(
            getattr(dsrl_server_cfg, "initial_rollout_bypass_actor", False)
        )
        self.dsrl_num_initial_traj_collect = int(getattr(dsrl_server_cfg, "num_initial_traj_collect", 0))
        if self.dsrl_num_initial_traj_collect < 0:
            raise ValueError(
                f"dsrl_server.num_initial_traj_collect must be non-negative, got "
                f"{self.dsrl_num_initial_traj_collect}"
            )
        self.unisteer_train_server_url = (
            os.environ.get("UNISTEER_TRAIN_SERVER_URL")
            or getattr(self.cfg, "unisteer_train_server_url", None)
        )
        self.awr_train_server_url = (
            os.environ.get("AWR_TRAIN_SERVER_URL")
            or getattr(self.cfg, "awr_train_server_url", None)
        )
        if self.unisteer_train_server_url and self.awr_train_server_url:
            raise ValueError(
                "Configure exactly one online noise trainer: "
                "UNISTEER_TRAIN_SERVER_URL or AWR_TRAIN_SERVER_URL"
            )
        dsrl_actor_ckpt = (
            os.environ.get("DSRL_ACTOR_CHECKPOINT")
            or getattr(self.cfg, "dsrl_actor_checkpoint_path", None)
        )
        if self._uses_action_awr():
            if self.unisteer_train_server_url or self.awr_train_server_url or dsrl_actor_ckpt:
                raise ValueError("Action AWR uses the SFT train_server and native policy, not a noise actor")
            if self.agent.policy_type != "pi05" or self.agent.inference_chunk_size != 50:
                raise ValueError("Action AWR requires Pi05 native 50-step inference")
        if dsrl_actor_ckpt:
            local_dsrl_ckpt = self._maybe_redirect_checkpoint_path(str(dsrl_actor_ckpt))
            self.dsrl_actor.load_checkpoint(
                local_dsrl_ckpt,
                expected_distribution=self._expected_noise_actor_distribution(),
                expected_algorithm="nsl_ppo" if self._uses_nsl_ppo() else None,
            )

        finetune_cfg = getattr(getattr(self.cfg, "data", None), "finetune", None)
        self.reward_server_url = (
            os.environ.get("REWARD_SERVER_URL")
            or getattr(self.cfg, "reward_server_url", None)
        )
        self.unisteer_reward_backend = str(
            getattr(dsrl_server_cfg, "reward_backend", "reward_server")
        ).strip().lower()
        if self.unisteer_reward_backend not in {"reward_server", RECAP_VALUE_BACKEND, "binary_success"}:
            raise ValueError(
                f"Unsupported UniSteer reward backend: {self.unisteer_reward_backend}. "
                f"Expected one of: reward_server, {RECAP_VALUE_BACKEND}, binary_success."
            )
        if self.unisteer_reward_backend == "binary_success":
            if getattr(getattr(self.cfg, "dsrl", None), "trainer", None) not in {"nsl_sac", "nsl_ppo"}:
                raise ValueError("binary_success reward backend requires dsrl.trainer=nsl_sac or nsl_ppo")
        self.dsrl_reward_timeout_sec = float(
            getattr(dsrl_server_cfg, "reward_timeout_sec", getattr(self.cfg, "dsrl_reward_timeout_sec", 1800.0))
        )
        if self.unisteer_reward_backend == RECAP_VALUE_BACKEND:
            if dsrl_server_cfg is None:
                raise ValueError("recap_value requires a dsrl_server config section")
            dsrl_cfg = getattr(self.cfg, "dsrl", None)
            if dsrl_cfg is None:
                raise ValueError("recap_value requires a dsrl config section")
            self.recap_progress_scale = float(getattr(dsrl_server_cfg, "recap_progress_scale"))
            self.recap_max_chunks = int(getattr(dsrl_server_cfg, "recap_max_chunks"))
            recap_discount_horizon = int(getattr(dsrl_server_cfg, "discount_horizon_steps"))
            if recap_discount_horizon <= 0:
                raise ValueError(
                    f"dsrl_server.discount_horizon_steps must be positive, got {recap_discount_horizon}"
                )
            base_discount = float(getattr(dsrl_cfg, "discount"))
            self.recap_discount = float(base_discount ** recap_discount_horizon)
            build_recap_reward_sequence(
                num_chunks=1,
                success=True,
                progress_scale=self.recap_progress_scale,
                max_chunks=self.recap_max_chunks,
                discount=self.recap_discount,
            )
        self.dsrl_image_key = str(
            getattr(dsrl_server_cfg, "image_key", getattr(finetune_cfg, "image_key", "primary_image_crop"))
        )
        self.dsrl_image_extension = str(
            getattr(dsrl_server_cfg, "image_extension", getattr(finetune_cfg, "extension", "jpg"))
        )
        self.dsrl_human_rl_decision_stride = int(
            getattr(dsrl_server_cfg, "human_rl_decision_stride", getattr(self.cfg, "horizon_steps", 16))
        )
        if self.dsrl_human_rl_decision_stride <= 0:
            raise ValueError(
                f"dsrl_server.human_rl_decision_stride must be positive, got {self.dsrl_human_rl_decision_stride}"
            )
        self.dsrl_reward_shaping: Dict[str, Any] = {
            "reward_mode": str(
                getattr(dsrl_server_cfg, "reward_mode", getattr(self.cfg, "dsrl_reward_mode", "delta_progress"))
            ),
            "success_threshold": float(
                getattr(dsrl_server_cfg, "success_threshold", getattr(self.cfg, "dsrl_success_threshold", 0.8))
            ),
            "min_success_frames": int(
                getattr(dsrl_server_cfg, "min_success_frames", getattr(self.cfg, "dsrl_min_success_frames", 1))
            ),
            "success_detection_mode": str(
                getattr(
                    dsrl_server_cfg,
                    "success_detection_mode",
                    getattr(self.cfg, "dsrl_success_detection_mode", "consecutive"),
                )
            ),
            "success_window_size": int(
                getattr(dsrl_server_cfg, "success_window_size", getattr(self.cfg, "dsrl_success_window_size", 1))
            ),
            "done_on_success": bool(
                getattr(dsrl_server_cfg, "done_on_success", getattr(self.cfg, "dsrl_done_on_success", True))
            ),
        }
        success_votes_required = int(
            getattr(dsrl_server_cfg, "success_votes_required", getattr(self.cfg, "dsrl_success_votes_required", 0))
        )
        if success_votes_required > 0:
            self.dsrl_reward_shaping["success_votes_required"] = int(success_votes_required)
        self.dsrl_reset_penalty = float(getattr(dsrl_server_cfg, "reset_penalty", -1.0))

        self.inference_count = 0
        self.last_inference_time = None
        self.rollout_requests: Dict[str, Dict[str, Any]] = {}
        self._rollout_callback: Optional[Callable[[str, str, Dict[str, Any]], None]] = None
        self._rollout_lock = threading.Lock()

        if self.scp_enabled:
            logger.info(
                f"SCP rollout transport enabled: {self.scp_train_target}:{self.scp_rollout_dir_prefix}"
            )
        logger.info("InferenceServer initialized successfully")

    def _uses_nsl_ppo(self) -> bool:
        return getattr(getattr(self.cfg, "dsrl", None), "trainer", None) == "nsl_ppo"

    def _uses_action_awr(self) -> bool:
        return getattr(self.cfg, "online_trainer", "sft") == "action_awr"

    def _action_record_dir(self) -> Path:
        return Path(os.environ.get("INFERENCE_CACHE_DIR", "./models")) / "action_awr_predictions"

    def _ppo_receipt_dir(self) -> Path:
        return Path(os.environ.get("INFERENCE_CACHE_DIR", "./models")) / "ppo_receipts"

    def _expected_noise_actor_distribution(self) -> Optional[str]:
        if self._uses_nsl_ppo():
            return "gaussian"
        if self.awr_train_server_url:
            return "gaussian"
        if getattr(getattr(self.cfg, "dsrl", None), "trainer", None) == "nsl_sac":
            return SAC_ACTOR_DISTRIBUTION
        return None

    def _should_initial_rollout_bypass_actor(self) -> bool:
        if self.dsrl_actor.ready and self.dsrl_actor.runtime.algorithm == "nsl_ppo":
            return False  # The Gaussian PPO actor itself starts at N(0,I).
        if self.dsrl_actor.ready and self.dsrl_actor.runtime.actor_distribution == SAC_ACTOR_DISTRIBUTION:
            return int(self.dsrl_actor.update_step) == 0
        return (
            bool(self.dsrl_initial_rollout_bypass_actor)
            and int(self.dsrl_num_initial_traj_collect) > 0
            and self.dsrl_actor.ready
            and int(self.dsrl_actor.update_step) == 0
        )

    def _maybe_redirect_checkpoint(self) -> None:
        ckpt_path = os.environ.get("INFERENCE_CHECKPOINT") or getattr(self.cfg, "inference_checkpoint_path", None)
        if not ckpt_path:
            return
        local_ckpt = self._maybe_redirect_checkpoint_path(str(ckpt_path))
        with open_dict(self.cfg):
            self.cfg.inference_checkpoint_path = local_ckpt
        os.environ["INFERENCE_CHECKPOINT"] = local_ckpt

    def _maybe_redirect_checkpoint_path(self, ckpt_path: str) -> str:
        if not ckpt_path:
            raise ValueError("Empty ckpt_path")
        if not self._is_remote_uri(ckpt_path):
            return ckpt_path

        validate_checkpoint_url(ckpt_path)
        sas = os.environ.get("INFER_SAS_TOKEN", "").strip()
        if sas:
            ckpt_path = self._append_sas_if_needed(ckpt_path, sas)

        cache_dir = Path(os.environ.get("INFERENCE_CACHE_DIR", "./models")).expanduser().resolve()
        cache_dir.mkdir(parents=True, exist_ok=True)
        local_name = self._checkpoint_name_from_path(ckpt_path)
        local_path = local_checkpoint_path(cache_dir / local_name, root=cache_dir, write=True)
        if local_path.exists():
            logger.info(f"Using cached checkpoint: {local_path}")
            return str(local_path)

        logger.info(f"Downloading checkpoint to: {local_path}")
        if not self._azcopy_copy(ckpt_path, str(local_path)):
            raise RuntimeError("Failed to download checkpoint; check the approved storage location and access")
        return str(local_path)

    @staticmethod
    def _is_remote_uri(path: str) -> bool:
        parsed = urlparse(path)
        return parsed.scheme in ("http", "https")

    @staticmethod
    def _checkpoint_name_from_path(path: str) -> str:
        raw = path.rstrip("/\n")
        parsed = urlparse(raw)
        if parsed.scheme in ("http", "https"):
            clean_path = unquote(parsed.path)
            digest_source = parsed._replace(query="", fragment="").geturl()
        else:
            clean_path = raw
            digest_source = raw
        base = os.path.basename(clean_path) or "checkpoint.pt"
        stem, ext = os.path.splitext(base)
        if not ext:
            ext = ".pt"
        digest = hashlib.sha1(digest_source.encode("utf-8")).hexdigest()[:12]
        return f"{stem[:150]}-{digest}{ext}"

    @staticmethod
    def _append_sas_if_needed(url: str, sas_token: str) -> str:
        token = str(sas_token or "").strip()
        if not token:
            return url
        if token.startswith("?"):
            token = token[1:]
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or "sig=" in (parsed.query or ""):
            return url
        new_query = (parsed.query + "&" if parsed.query else "") + token
        return urlunparse(
            ParseResult(
                scheme=parsed.scheme,
                netloc=parsed.netloc,
                path=parsed.path,
                params=parsed.params,
                query=new_query,
                fragment=parsed.fragment,
            )
        )

    @staticmethod
    def _redact_url_query(url: str) -> str:
        parsed = urlparse(url)
        if not parsed.query:
            return url
        return urlunparse(
            ParseResult(
                scheme=parsed.scheme,
                netloc=parsed.netloc,
                path=parsed.path,
                params=parsed.params,
                query="REDACTED",
                fragment=parsed.fragment,
            )
        )

    @staticmethod
    def _azcopy_copy(src: str, dst: str, recursive: bool = False) -> bool:
        azcopy_bin = os.environ.get("AZCOPY_BIN", "azcopy")
        cmd = [azcopy_bin, "copy", src, dst, "--overwrite=ifSourceNewer"]
        if recursive:
            cmd.append("--recursive=true")
        exclude_regex = os.environ.get("ROLLOUT_AZCOPY_EXCLUDE_REGEX", "").strip()
        if exclude_regex:
            cmd.extend(["--exclude-regex", exclude_regex])
        safe_dst = InferenceServer._redact_url_query(dst)
        safe_src = InferenceServer._redact_url_query(src)
        logger.info(f"azcopy started: src={safe_src}, dst={safe_dst}, recursive={recursive}")
        if exclude_regex:
            logger.info(f"azcopy exclude regex enabled: {exclude_regex}")
        try:
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
        except FileNotFoundError:
            logger.error("azcopy not found. Set AZCOPY_BIN or add azcopy to PATH.")
            return False

        recent_lines: List[str] = []
        assert process.stdout is not None
        for line in process.stdout:
            line = redact_download_output(line.rstrip())
            if not line:
                continue
            recent_lines.append(line)
            recent_lines = recent_lines[-20:]
            logger.info(f"azcopy: {line}")

        return_code = process.wait()
        if return_code != 0:
            tail = "\n".join(recent_lines)
            logger.error(f"azcopy failed (code {return_code}): {tail}")
            return False
        logger.info(f"azcopy completed: src={safe_src}, dst={safe_dst}")
        return True

    @staticmethod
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

    @staticmethod
    def _scp_copy(src: str, dst: str, recursive: bool = False) -> bool:
        scp_bin = os.environ.get("SCP_BIN", "scp")
        cmd = [scp_bin]
        if recursive:
            cmd.append("-r")
        cmd.extend([src, dst])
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

    @staticmethod
    def decompress_image(compressed_bytes: bytes) -> np.ndarray:
        buffer = io.BytesIO(compressed_bytes)
        pil_img = Image.open(buffer).convert("RGB")
        img_array = np.array(pil_img)
        return np.transpose(img_array, (2, 0, 1))

    def _decode_standard_observation(self, decoded: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "image": self.decompress_image(decoded["o"]).reshape(1, 3, 224, 224),
            "image_wrist": self.decompress_image(decoded["w"]).reshape(1, 3, 224, 224) if "w" in decoded else None,
            "proprio": np.frombuffer(decoded["s"], dtype=np.float32).reshape(1, 1, 7),
            "task_description": decoded["t"],
        }

    @staticmethod
    def _parse_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
        images = torch.tensor(payload["image"], dtype=torch.uint8)
        texts = [payload["task_description"]]
        proprio = torch.tensor(payload["proprio"], dtype=torch.float32)
        result = {
            "image": images,
            "proprio": proprio,
            "task_description": texts,
            "image_wrist": None,
        }
        if payload.get("image_wrist") is not None:
            result["image_wrist"] = torch.tensor(payload["image_wrist"], dtype=torch.uint8)
        return result

    def _load_dsrl_actor_checkpoint(self, checkpoint: str) -> str:
        local_ckpt = self._maybe_redirect_checkpoint_path(str(checkpoint))
        logger.info(f"Reloading DSRL actor checkpoint: {local_ckpt}")
        self.dsrl_actor.load_checkpoint(
            local_ckpt,
            expected_distribution=self._expected_noise_actor_distribution(),
            expected_algorithm="nsl_ppo" if self._uses_nsl_ppo() else None,
        )
        return local_ckpt

    def _load_traj_task_instruction(self, traj_dir: Path) -> str:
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
        meta_json = traj_dir / "meta.json"
        if not meta_json.exists():
            return {}
        payload = json.loads(meta_json.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise TypeError(f"Invalid meta.json payload under {traj_dir}")
        return payload

    def _score_dsrl_rollout(
        self,
        *,
        request_id: str,
        trajectory_dir: Path,
        instruction: str,
        decision_indices: List[int],
    ) -> Dict[str, Any]:
        if not self.reward_server_url:
            raise RuntimeError("reward_server_url is not configured for DSRL rollout forwarding")

        payload = {
            "request_id": f"{request_id}_reward_{int(time.time() * 1000)}",
            "instruction": instruction,
            "trajectory_dir": str(trajectory_dir),
            "image_key": str(self.dsrl_image_key),
            "decision_indices": [int(i) for i in decision_indices],
            "shaping": dict(self.dsrl_reward_shaping),
        }
        response = requests.post(
            f"{self.reward_server_url.rstrip('/')}/score_sync",
            json=payload,
            timeout=float(self.dsrl_reward_timeout_sec),
        )
        if response.status_code != 200:
            raise RuntimeError(f"reward_server /score_sync failed: {response.status_code} {response.text}")
        body = response.json()
        if body.get("status") not in {"completed", "ok"}:
            raise RuntimeError(f"reward_server returned unexpected status: {body}")
        result = body.get("result")
        if not isinstance(result, dict):
            raise RuntimeError(f"reward_server missing result payload: {body}")
        return result

    def _build_recap_value_reward_result(
        self,
        *,
        request_id: str,
        trajectory_dir: Path,
        instruction: str,
        decision_indices: List[int],
    ) -> Dict[str, Any]:
        if not decision_indices:
            raise ValueError(f"Cannot build ReCAP reward without decision indices under {trajectory_dir}")

        meta_payload = self._load_traj_meta(trajectory_dir)
        reset_failure = bool(meta_payload.get("is_reset", False))
        trajectory_success = bool(meta_payload.get("success", False)) and not reset_failure
        num_noise_chunks = int(len(decision_indices))
        value_targets, rewards = build_recap_reward_sequence(
            num_chunks=num_noise_chunks,
            success=trajectory_success,
            progress_scale=self.recap_progress_scale,
            max_chunks=self.recap_max_chunks,
            discount=self.recap_discount,
        )
        done_index = int(decision_indices[-1])
        failure_reason = None
        if not trajectory_success:
            failure_reason = str(meta_payload.get("failure_reason", "")).strip().lower() or None
            if reset_failure and failure_reason is None:
                failure_reason = "reset"
        success_scores = [
            bool(trajectory_success and idx == len(decision_indices) - 1)
            for idx in range(len(decision_indices))
        ]
        reward_sum = float(sum(rewards))
        return {
            "request_id": request_id,
            "instruction": instruction,
            "trajectory_dir": str(trajectory_dir),
            "frame_paths": [],
            "frame_timestamps": None,
            "metadata": dict(meta_payload),
            "shaping": {
                "backend": RECAP_VALUE_BACKEND,
                "progress_scale": float(self.recap_progress_scale),
                "max_chunks": int(self.recap_max_chunks),
                "discount": float(self.recap_discount),
            },
            "decision_scores": {
                "decision_indices": [int(i) for i in decision_indices],
                "success": success_scores,
                "value_target": value_targets,
                "reward": rewards,
            },
            "summary": {
                "backend": RECAP_VALUE_BACKEND,
                "num_input_frames": int(get_traj_num_steps(trajectory_dir, self.dsrl_image_key)),
                "num_scored_frames": int(len(decision_indices)),
                "num_noise_chunks": int(num_noise_chunks),
                "reward_mode": RECAP_VALUE_BACKEND,
                "progress_scale": float(self.recap_progress_scale),
                "max_chunks": int(self.recap_max_chunks),
                "discount": float(self.recap_discount),
                "value_target_first": float(value_targets[0]),
                "value_target_last": float(value_targets[-1]),
                "success_max": float(max(success_scores)),
                "reward_sum": reward_sum,
                "done": True,
                "done_index": done_index,
                "success": bool(trajectory_success),
                "failure_reason": failure_reason,
                "reset_failure": bool(reset_failure),
                "terminal": True,
            },
            "backend_result": {
                "backend": RECAP_VALUE_BACKEND,
                "success": bool(trajectory_success),
                "failure_reason": failure_reason,
                "reset_failure": bool(reset_failure),
                "decision_indices": [int(i) for i in decision_indices],
            },
        }

    def _build_dsrl_reward_result(
        self,
        *,
        request_id: str,
        trajectory_dir: Path,
        instruction: str,
        decision_indices: List[int],
    ) -> Dict[str, Any]:
        if self.unisteer_reward_backend == "reward_server":
            return self._score_dsrl_rollout(
                request_id=request_id,
                trajectory_dir=trajectory_dir,
                instruction=instruction,
                decision_indices=decision_indices,
            )
        if self.unisteer_reward_backend == RECAP_VALUE_BACKEND:
            return self._build_recap_value_reward_result(
                request_id=request_id,
                trajectory_dir=trajectory_dir,
                instruction=instruction,
                decision_indices=decision_indices,
            )
        raise AssertionError(f"Unhandled UniSteer reward backend: {self.unisteer_reward_backend}")

    @staticmethod
    def _reward_summary_success(summary: Dict[str, Any]) -> bool:
        if "success" in summary:
            return bool(summary["success"])
        return bool(summary.get("done")) and not bool(summary.get("reset_failure", False))

    @staticmethod
    def _discover_rollout_trajectory_dirs(root_dir: Path) -> List[Path]:
        if (root_dir / "meta.json").exists() or (root_dir / "dsrl_episode.msgpack").exists():
            return [root_dir.resolve()]
        discovered = {
            path.parent.resolve()
            for path in root_dir.rglob("meta.json")
            if DSRL_SEGMENT_ROOT_NAME not in path.parts and DAGGER_SEGMENT_ROOT_NAME not in path.parts
        }
        discovered.update(
            {
                path.parent.resolve()
                for path in root_dir.rglob("dsrl_episode.msgpack")
                if DSRL_SEGMENT_ROOT_NAME not in path.parts and DAGGER_SEGMENT_ROOT_NAME not in path.parts
            }
        )
        return sorted(discovered, key=lambda p: str(p))

    @staticmethod
    def _load_is_human_flags(traj_dir: Path) -> np.ndarray:
        is_human_path = traj_dir / "is_human.npy"
        if not is_human_path.exists():
            raise FileNotFoundError(f"Missing is_human.npy under {traj_dir}")
        flags = np.asarray(np.load(is_human_path)).reshape(-1)
        if int(flags.size) <= 0:
            raise ValueError(f"Empty is_human.npy under {traj_dir}")
        return flags.astype(bool, copy=False)

    @staticmethod
    def _find_contiguous_segments(flags: np.ndarray) -> List[Tuple[bool, int, int]]:
        segments: List[Tuple[bool, int, int]] = []
        start = 0
        current = bool(flags[0])
        for idx in range(1, int(flags.shape[0])):
            value = bool(flags[idx])
            if value == current:
                continue
            segments.append((current, start, idx))
            start = idx
            current = value
        segments.append((current, start, int(flags.shape[0])))
        return segments

    @staticmethod
    def _segment_output_dir(segment_root: Path, traj_dir: Path, segment_idx: int, is_human: bool) -> Path:
        role = "human" if is_human else "model"
        return segment_root / f"{traj_dir.name}__seg_{segment_idx:03d}_{role}"

    @staticmethod
    def _frame_file_map(image_dir: Path) -> Dict[int, Path]:
        mapped: Dict[int, Path] = {}
        for path in sorted(image_dir.iterdir(), key=lambda p: p.name):
            if not path.is_file():
                continue
            try:
                frame_idx = int(path.stem)
            except ValueError:
                continue
            mapped[frame_idx] = path
        return mapped

    @staticmethod
    def _slice_images_for_segment(src_traj_dir: Path, dst_traj_dir: Path, *, start: int, end: int) -> None:
        src_images_root = src_traj_dir / "images"
        if not src_images_root.exists():
            return

        dst_images_root = dst_traj_dir / "images"
        for image_dir in sorted(path for path in src_images_root.iterdir() if path.is_dir()):
            frame_map = InferenceServer._frame_file_map(image_dir)
            if not frame_map:
                continue
            dst_image_dir = dst_images_root / image_dir.name
            dst_image_dir.mkdir(parents=True, exist_ok=True)
            for local_idx, global_idx in enumerate(range(int(start), int(end))):
                src_frame = frame_map.get(int(global_idx))
                if src_frame is None:
                    raise FileNotFoundError(
                        f"Missing frame {global_idx} in {image_dir} while slicing {src_traj_dir}"
                    )
                shutil.copy2(src_frame, dst_image_dir / f"{local_idx}{src_frame.suffix}")

    @staticmethod
    def _slice_npy_files_for_segment(src_traj_dir: Path, dst_traj_dir: Path, *, start: int, end: int, num_frames: int) -> None:
        for npy_path in sorted(src_traj_dir.glob("*.npy")):
            array = np.load(npy_path, mmap_mode="r")
            if array.ndim < 1 or int(array.shape[0]) != int(num_frames):
                continue
            np.save(dst_traj_dir / npy_path.name, np.asarray(array[int(start) : int(end)]))

    @staticmethod
    def _rewrite_meta_for_segment(
        meta_payload: Dict[str, Any],
        *,
        src_traj_dir: Path,
        start: int,
        end: int,
        is_human: bool,
        is_last_segment: bool,
    ) -> Dict[str, Any]:
        segment_success = bool(is_human) or (bool(meta_payload.get("success", False)) and bool(is_last_segment))
        segment_is_reset = bool(meta_payload.get("is_reset", False)) and bool(is_last_segment)
        rewritten = dict(meta_payload)
        rewritten["human_collect"] = bool(is_human)
        rewritten["success"] = bool(segment_success)
        rewritten["is_reset"] = bool(segment_is_reset)
        rewritten["source_traj_dir"] = str(src_traj_dir)
        rewritten["source_frame_start"] = int(start)
        rewritten["source_frame_end"] = int(end)
        rewritten["split_from_is_human"] = True
        segment_length = int(end) - int(start)
        for key in list(rewritten.keys()):
            if key.startswith("num_") and key.endswith("_saved"):
                rewritten[key] = int(segment_length)
        return rewritten

    @staticmethod
    def _write_segment_dsrl_episode(
        src_traj_dir: Path,
        dst_traj_dir: Path,
        *,
        start: int,
        end: int,
        segment_idx: int,
        is_human: bool,
    ) -> bool:
        if is_human:
            return False

        episode_path = src_traj_dir / "dsrl_episode.msgpack"
        if not episode_path.exists():
            raise FileNotFoundError(f"Missing dsrl_episode.msgpack under model trajectory {src_traj_dir}")

        episode_payload = msgpack.unpackb(episode_path.read_bytes(), raw=False)
        if not isinstance(episode_payload, dict):
            raise TypeError(f"Invalid DSRL episode payload in {episode_path}")
        steps = episode_payload.get("steps")
        if not isinstance(steps, list) or not steps:
            raise ValueError(f"Invalid DSRL episode steps in {episode_path}")

        filtered_steps: List[Dict[str, Any]] = []
        for step in steps:
            step_index = int(step["step_index"])
            if int(start) <= step_index < int(end):
                local_step = copy.deepcopy(step)
                local_step["step_index"] = int(step_index - int(start))
                if "action_awr_record" in local_step:
                    copy_segment_record(local_step, src_traj_dir, dst_traj_dir)
                filtered_steps.append(local_step)

        if not filtered_steps:
            return False

        request_id = str(episode_payload.get("request_id") or src_traj_dir.name)
        remapped_payload = dict(episode_payload)
        remapped_payload["request_id"] = f"{request_id}:seg{segment_idx:03d}"
        remapped_payload["steps"] = filtered_steps
        remapped_payload["decision_indices"] = [int(step["step_index"]) for step in filtered_steps]
        (dst_traj_dir / "dsrl_episode.msgpack").write_bytes(msgpack.packb(remapped_payload, use_bin_type=True))
        return True

    def _materialize_segmented_traj(
        self,
        *,
        src_traj_dir: Path,
        dst_traj_dir: Path,
        start: int,
        end: int,
        segment_idx: int,
        is_human: bool,
        is_last_segment: bool,
        num_frames: int,
        meta_payload: Dict[str, Any],
    ) -> bool:
        if int(end) <= int(start):
            return False

        if dst_traj_dir.exists():
            shutil.rmtree(dst_traj_dir)
        dst_traj_dir.mkdir(parents=True, exist_ok=True)

        self._slice_npy_files_for_segment(
            src_traj_dir,
            dst_traj_dir,
            start=int(start),
            end=int(end),
            num_frames=int(num_frames),
        )
        self._slice_images_for_segment(
            src_traj_dir,
            dst_traj_dir,
            start=int(start),
            end=int(end),
        )
        task_path = src_traj_dir / "task_instruction.txt"
        if task_path.exists():
            shutil.copy2(task_path, dst_traj_dir / "task_instruction.txt")
        (dst_traj_dir / "meta.json").write_text(
            json.dumps(
                self._rewrite_meta_for_segment(
                    meta_payload,
                    src_traj_dir=src_traj_dir,
                    start=int(start),
                    end=int(end),
                    is_human=bool(is_human),
                    is_last_segment=bool(is_last_segment),
                ),
                indent=2,
            ),
            encoding="utf-8",
        )
        if is_human:
            return True
        return self._write_segment_dsrl_episode(
            src_traj_dir,
            dst_traj_dir,
            start=int(start),
            end=int(end),
            segment_idx=int(segment_idx),
            is_human=bool(is_human),
        )

    def _partition_dsrl_training_trajs(self, root_dir: Path, traj_dirs: List[Path]) -> Dict[str, List[Path]]:
        model_trajs: List[Path] = []
        human_trajs: List[Path] = []
        segment_root = root_dir / DSRL_SEGMENT_ROOT_NAME
        if segment_root.exists():
            shutil.rmtree(segment_root)

        for traj_dir in traj_dirs:
            meta_payload = self._load_traj_meta(traj_dir)
            has_dsrl_sidecar = (traj_dir / "dsrl_episode.msgpack").exists()
            is_human_flags = self._load_is_human_flags(traj_dir)
            num_frames = int(is_human_flags.shape[0])

            if bool(np.all(is_human_flags)):
                human_trajs.append(traj_dir)
                continue
            if bool(np.all(~is_human_flags)):
                if not has_dsrl_sidecar:
                    raise FileNotFoundError(f"All-model trajectory requires dsrl_episode.msgpack under {traj_dir}")
                model_trajs.append(traj_dir)
                continue

            segments = self._find_contiguous_segments(is_human_flags)
            for segment_idx, (is_human, start, end) in enumerate(segments):
                dst_traj_dir = self._segment_output_dir(segment_root, traj_dir, segment_idx, is_human)
                created = self._materialize_segmented_traj(
                    src_traj_dir=traj_dir,
                    dst_traj_dir=dst_traj_dir,
                    start=int(start),
                    end=int(end),
                    segment_idx=int(segment_idx),
                    is_human=bool(is_human),
                    is_last_segment=segment_idx == len(segments) - 1,
                    num_frames=num_frames,
                    meta_payload=meta_payload,
                )
                if not created:
                    continue
                if is_human:
                    human_trajs.append(dst_traj_dir)
                else:
                    model_trajs.append(dst_traj_dir)

        return {
            "model_trajs": sorted(model_trajs, key=lambda p: str(p)),
            "human_trajs": sorted(human_trajs, key=lambda p: str(p)),
        }

    def _load_dsrl_episode_sidecar(self, trajectory_dir: Path) -> Dict[str, Any]:
        episode_path = trajectory_dir / "dsrl_episode.msgpack"
        if not episode_path.exists():
            raise FileNotFoundError(f"Missing DSRL episode sidecar: {episode_path}")

        episode_payload = msgpack.unpackb(episode_path.read_bytes(), raw=False)
        if not isinstance(episode_payload, dict):
            raise TypeError(f"Invalid DSRL episode payload in {episode_path}")
        steps = episode_payload.get("steps")
        if not isinstance(steps, list) or not steps:
            raise ValueError(f"Invalid DSRL episode steps in {episode_path}")

        task_description = str(
            episode_payload.get("task_description") or self._load_traj_task_instruction(trajectory_dir)
        ).strip()
        if not task_description:
            raise ValueError(f"Missing task_description in {episode_path}")

        decision_indices = episode_payload.get("decision_indices")
        if decision_indices is None:
            decision_indices = [int(step["step_index"]) for step in steps]
        else:
            decision_indices = [int(idx) for idx in decision_indices]

        return {
            "episode_path": str(episode_path),
            "request_id": str(episode_payload.get("request_id") or trajectory_dir.name),
            "task_description": task_description,
            "decision_indices": decision_indices,
            "num_steps": len(steps),
        }

    def _count_human_decision_frames(self, trajectory_dir: Path, *, image_key: str, extension: str) -> int:
        try:
            return int(get_traj_num_steps(trajectory_dir, image_key))
        except FileNotFoundError:
            image_dir = trajectory_dir / "images" / image_key
            if not image_dir.exists():
                raise FileNotFoundError(f"Missing image data for DSRL human reward: {trajectory_dir} image_key={image_key}")
            count = sum(1 for _ in image_dir.glob(f"*.{extension}"))
            if count <= 0:
                raise ValueError(f"No *.{extension} images found under {image_dir}")
            return int(count)

    def _human_dsrl_decision_indices(self, trajectory_dir: Path) -> List[int]:
        finetune_cfg = getattr(getattr(self.cfg, "data", None), "finetune", None)
        image_key = str(getattr(finetune_cfg, "image_key", self.dsrl_image_key))
        extension = str(getattr(finetune_cfg, "extension", self.dsrl_image_extension))
        action_future_size = int(getattr(finetune_cfg, "action_future_size", getattr(self.cfg, "horizon_steps", 16)))
        decision_stride = int(self.dsrl_human_rl_decision_stride)
        min_valid_action = int(getattr(finetune_cfg, "min_valid_action", 1))
        min_valid_state = int(getattr(finetune_cfg, "min_valid_state", 1))

        num_steps = self._count_human_decision_frames(
            trajectory_dir,
            image_key=image_key,
            extension=extension,
        )
        action_indices = np.arange(
            int(min_valid_state) - 1,
            num_steps + int(action_future_size) - int(min_valid_action),
        )
        action_indices = np.lib.stride_tricks.sliding_window_view(action_indices, int(action_future_size), 0)
        action_indices = np.clip(action_indices, 0, num_steps - 1)
        if int(decision_stride) > 1:
            action_indices = action_indices[:: int(decision_stride)]
        if int(action_indices.shape[0]) <= 0:
            raise ValueError(
                f"No human DSRL decision indices generated for {trajectory_dir} "
                f"(num_steps={num_steps}, action_future_size={action_future_size}, decision_stride={decision_stride})"
            )
        return [int(row[0]) for row in action_indices]

    def _apply_dsrl_reset_penalty_if_needed(self, reward_result: Dict[str, Any], *, trajectory_dir: Path) -> None:
        meta_payload = self._load_traj_meta(trajectory_dir)
        if not bool(meta_payload.get("is_reset", False)):
            return

        summary = reward_result.get("summary")
        if isinstance(summary, dict) and str(summary.get("backend", "")) == RECAP_VALUE_BACKEND:
            return

        decision_scores = reward_result.get("decision_scores")
        summary = reward_result.get("summary")
        if not isinstance(decision_scores, dict) or not isinstance(summary, dict):
            raise TypeError(f"Invalid reward result structure for reset penalty injection under {trajectory_dir}")

        rewards = decision_scores.get("reward")
        decision_indices = decision_scores.get("decision_indices")
        if not isinstance(rewards, list) or not rewards:
            raise ValueError(f"Missing non-empty decision_scores.reward for reset penalty injection under {trajectory_dir}")
        if not isinstance(decision_indices, list) or not decision_indices:
            raise ValueError(f"Missing non-empty decision_scores.decision_indices for reset penalty injection under {trajectory_dir}")

        rewards[-1] = float(rewards[-1]) + float(self.dsrl_reset_penalty)
        summary["done"] = True
        summary["done_index"] = int(decision_indices[-1])
        summary["reset_failure"] = True
        summary["reset_penalty"] = float(self.dsrl_reset_penalty)

    def _write_dsrl_reward_sidecar(self, *, trajectory_dir: Path) -> Dict[str, Any]:
        episode_info = self._load_dsrl_episode_sidecar(trajectory_dir)
        reward_result = self._build_dsrl_reward_result(
            request_id=episode_info["request_id"],
            trajectory_dir=trajectory_dir,
            instruction=episode_info["task_description"],
            decision_indices=episode_info["decision_indices"],
        )

        self._apply_dsrl_reset_penalty_if_needed(reward_result, trajectory_dir=trajectory_dir)
        reward_path = trajectory_dir / "dsrl_reward_result.json"
        reward_path.write_text(json.dumps(reward_result, indent=2), encoding="utf-8")

        summary = reward_result.get("summary") or {}
        return {
            "trajectory_dir": str(trajectory_dir),
            "episode_path": episode_info["episode_path"],
            "reward_path": str(reward_path),
            "num_decisions": int(episode_info["num_steps"]),
            "decision_indices": episode_info["decision_indices"],
            "reward_sum": summary.get("reward_sum"),
            "done_index": summary.get("done_index"),
            "success": self._reward_summary_success(summary),
            "reset_failure": bool(summary.get("reset_failure", False)),
        }

    def _write_dsrl_human_reward_sidecar(self, *, trajectory_dir: Path) -> Dict[str, Any]:
        task_description = self._load_traj_task_instruction(trajectory_dir)
        decision_indices = self._human_dsrl_decision_indices(trajectory_dir)
        reward_result = self._build_dsrl_reward_result(
            request_id=trajectory_dir.name,
            trajectory_dir=trajectory_dir,
            instruction=task_description,
            decision_indices=decision_indices,
        )
        self._apply_dsrl_reset_penalty_if_needed(reward_result, trajectory_dir=trajectory_dir)

        reward_path = trajectory_dir / "dsrl_reward_result.json"
        reward_path.write_text(json.dumps(reward_result, indent=2), encoding="utf-8")

        summary = reward_result.get("summary") or {}
        return {
            "trajectory_dir": str(trajectory_dir),
            "episode_path": None,
            "reward_path": str(reward_path),
            "num_decisions": int(len(decision_indices)),
            "decision_indices": decision_indices,
            "reward_sum": summary.get("reward_sum"),
            "done_index": summary.get("done_index"),
            "success": self._reward_summary_success(summary),
            "reset_failure": bool(summary.get("reset_failure", False)),
        }

    def predict_action(self) -> Response:
        t0 = time.time()
        try:
            decoded = msgpack.unpackb(request.get_data(cache=False))
            payload = self._decode_standard_observation(decoded)
            inputs = self._parse_payload(payload)
            action, _ = self.agent.inference(**inputs)
            # /act returns a pure runtime-sized action chunk: float32[inference_chunk_size, action_dim].
            response = msgpack.packb(action.astype(np.float32).tobytes())
            self.inference_count += 1
            self.last_inference_time = time.time()
            logger.debug(f"Inference {self.inference_count}: {time.time() - t0:.3f}s")
            return Response(response=response, status=200)
        except Exception as exc:
            logger.error(f"Prediction error: {exc}")
            import traceback
            traceback.print_exc()
            return Response(response="error", status=500)

    def predict_action_dsrl_full(self) -> Response:
        """Handle /act_dsrl_full endpoint with dsrl_pi0-aligned internal-noise semantics."""
        t0 = time.time()
        try:
            if self._uses_action_awr():
                decoded = msgpack.unpackb(request.get_data(cache=False))
                inputs = self._parse_payload(self._decode_standard_observation(decoded))
                action, info = self.agent.inference(**inputs, record_action_awr=True)
                record_prediction(
                    self._action_record_dir(), inputs=inputs, info=info,
                    io_identity=adapter_identity(self.agent.adapter),
                    checkpoint=self.cfg.inference_checkpoint_path,
                )
                self.inference_count += 1
                self.last_inference_time = time.time()
                return Response(msgpack.packb({
                    "action": np.asarray(action, dtype=np.float32).tobytes(),
                    "meta": {
                        "state": info["state"].reshape(-1).tolist(),
                        "noise_action": info["source_noise"].reshape(-1).tolist(),
                        "inference_chunk_size": self.agent.inference_chunk_size,
                        "sampling_mode": "native_policy",
                    },
                }, use_bin_type=True), status=200)
            if not self.dsrl_actor.ready:
                raise RuntimeError("DSRL actor is not loaded; call /load_dsrl_actor_checkpoint first")

            decoded = msgpack.unpackb(request.get_data(cache=False))
            payload = self._decode_standard_observation(decoded)
            deterministic_override = decoded.get("deterministic", None)
            if deterministic_override is None:
                rollout_temp = float(self.dsrl_actor_rollout_temperature)
                deterministic = bool(self.dsrl_actor.deterministic_by_default and rollout_temp <= 0.0)
                sampling_temperature = None if deterministic else rollout_temp
            else:
                deterministic = bool(deterministic_override)
                sampling_temperature = None

            inputs = self._parse_payload(payload)
            dsrl_observation = self.agent.build_dsrl_observation(**inputs)
            state = np.asarray(dsrl_observation["state"], dtype=np.float32).reshape(-1)
            if self._should_initial_rollout_bypass_actor():
                noise_action, actor_info = self.dsrl_actor.sample_standard_gaussian_noise_action()
            else:
                noise_action, actor_info = self.dsrl_actor.act(
                    dsrl_observation,
                    deterministic=deterministic,
                    temperature=sampling_temperature,
                )
            if self._uses_nsl_ppo():
                record_ppo_receipt(
                    self._ppo_receipt_dir(), observation=dsrl_observation,
                    noise=noise_action, actor_info=actor_info,
                    policy_id=self.dsrl_actor.runtime.policy_id,
                )
            action, info = self.agent.inference_from_noise(
                **inputs,
                noise_action=noise_action,
            )

            resp = {
                "action": np.asarray(action, dtype=np.float32).tobytes(),
                "meta": {
                    "state": state.tolist(),
                    "noise_action": np.asarray(noise_action, dtype=np.float32).reshape(-1).tolist(),
                    "action_pred_norm": np.asarray(info["action_pred_norm"], dtype=np.float32).tolist(),
                    "inference_chunk_size": int(self.agent.inference_chunk_size),
                    "actor_update_step": int(actor_info["update_step"]),
                    "actor_checkpoint_path": actor_info["checkpoint_path"],
                    "deterministic": bool(actor_info["deterministic"]),
                    "sampling_mode": str(actor_info["sampling_mode"]),
                    "sampling_temperature": float(actor_info["sampling_temperature"]),
                    "initial_rollout_bypass_actor": bool(actor_info.get("initial_rollout_bypass_actor", False)),
                },
            }
            response = msgpack.packb(resp, use_bin_type=True)

            self.inference_count += 1
            self.last_inference_time = time.time()
            logger.debug(f"DSRL Full Inference {self.inference_count}: {time.time() - t0:.3f}s")
            return Response(response=response, status=200)
        except Exception as exc:
            logger.error(f"DSRL Full Prediction error: {exc}")
            import traceback
            traceback.print_exc()
            return Response(response="error", status=500)

    def set_rollout_callback(self, callback):
        self._rollout_callback = callback

    def register_rollout_request(self, request_id: str, meta: Dict[str, Any] | None = None):
        self.rollout_requests[request_id] = {
            "status": "pending",
            "start_time": time.time(),
            "meta": meta or {},
            "trajectory_dir": None,
        }
        logger.info(f"Registered rollout request: {request_id}")

    def handle_register_rollout(self) -> Response:
        try:
            data = request.get_json() or {}
            request_id = data.get("request_id") or f"rollout_{uuid.uuid4().hex[:12]}"
            meta = data.get("meta", {}) or {}
            self.register_rollout_request(request_id=request_id, meta=meta)
            return Response(
                response=json.dumps({"status": "ok", "request_id": request_id}),
                status=200,
                mimetype="application/json",
            )
        except Exception as exc:
            logger.error(f"handle_register_rollout error: {exc}")
            return Response(
                response=json.dumps({"status": "error", "message": "Rollout registration failed"}),
                status=500,
                mimetype="application/json",
            )

    @staticmethod
    def _map_remote_to_train_dir(remote_url: str, upload_prefix: Optional[str], train_prefix: Optional[str]) -> Optional[str]:
        if not upload_prefix or not train_prefix:
            return None
        base = urlunparse(urlparse(remote_url)._replace(query="", fragment="")).rstrip("/")
        prefix = urlunparse(urlparse(upload_prefix)._replace(query="", fragment="")).rstrip("/")
        if not base.startswith(prefix + "/"):
            return None
        rel = base[len(prefix) + 1 :]
        return str(Path(train_prefix) / rel)

    @staticmethod
    def _remap_traj_dirs(src_root: Path, dst_root: Path, traj_dirs: list[str]) -> list[str]:
        remapped: list[str] = []
        for traj_dir in traj_dirs:
            relative = Path(traj_dir).resolve().relative_to(src_root.resolve())
            remapped.append(str((dst_root / relative).resolve()))
        return remapped

    def _discover_human_traj_dirs(self, rollout_dir: str | Path) -> list[str]:
        root = Path(rollout_dir).expanduser().resolve()
        if not root.exists():
            return []
        candidate_meta = [root / "meta.json"] if (root / "meta.json").is_file() else sorted(root.rglob("meta.json"))
        human_dirs: list[str] = []
        for meta_path in candidate_meta:
            try:
                payload = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if bool(payload.get("human_collect", False)):
                human_dirs.append(str(meta_path.parent.resolve()))
        return human_dirs

    def handle_rollout_complete(self) -> Response:
        try:
            data = request.get_json() or {}
            request_id = data.get("request_id") or f"rollout_{uuid.uuid4().hex[:12]}"
            trajectory_dir = data.get("trajectory_dir")
            success = bool(data.get("success", True))
            num_trajectories = int(data.get("num_trajectories", 0))
            meta = {
                **self.rollout_requests.get(request_id, {}).get("meta", {}),
                **(data.get("meta", {}) or {}),
                "success": success,
            }
            logger.info(
                f"Rollout complete: request_id={request_id}, "
                f"dir={trajectory_dir}, success={success}, n_traj={num_trajectories}"
            )

            if not trajectory_dir:
                return Response(
                    response=json.dumps({"status": "error", "message": "missing trajectory_dir"}),
                    status=400,
                    mimetype="application/json",
                )

            need_upload = bool(self.rollout_upload_uri_prefix and self.rollout_train_dir_prefix)
            need_scp = bool(self.scp_enabled)
            unisteer_pipeline_enabled = bool(self.unisteer_train_server_url)
            awr_pipeline_enabled = bool(self.awr_train_server_url)
            action_awr_enabled = self._uses_action_awr()
            noise_pipeline_enabled = bool(unisteer_pipeline_enabled or awr_pipeline_enabled or action_awr_enabled)
            for key in (
                "model_trajectory_dirs", "human_trajectory_dirs",
                "dsrl_model_trajectory_dirs", "dsrl_human_trajectory_dirs",
            ):
                if key in data:
                    data[key] = rollout_paths(data[key])
                if key in meta:
                    meta[key] = rollout_paths(meta[key])

            if self._is_remote_uri(str(trajectory_dir)):
                if self._uses_nsl_ppo():
                    raise ValueError("PPO rollout completion requires a local directory to attach inference receipts")
                if awr_pipeline_enabled or action_awr_enabled:
                    raise ValueError(
                        "AWR rollout completion requires a local trajectory directory so the "
                        "infer server can partition model/human segments before upload"
                    )
                mapped_train_dir = self._map_remote_to_train_dir(
                    str(trajectory_dir), self.rollout_upload_uri_prefix, self.rollout_train_dir_prefix
                )
                if mapped_train_dir is None:
                    raise RolloutPathError("Remote rollout must map to a local directory in ROLLOUT_READ_ROOTS")
                final_train_dir = str(rollout_tree(mapped_train_dir))
                payload = {
                    "status": "completed" if (success or noise_pipeline_enabled) else "failed",
                    "trajectory_dir": final_train_dir,
                    "num_trajectories": num_trajectories,
                    "end_time": time.time(),
                    "meta": {**self.rollout_requests.get(request_id, {}).get("meta", {}), **meta},
                }
                with self._rollout_lock:
                    self.rollout_requests[request_id] = payload
                if self._rollout_callback is not None:
                    self._rollout_callback(request_id=request_id, trajectory_dir=final_train_dir, meta=payload)
                return Response(
                    response=json.dumps({"status": "ok", "request_id": request_id}),
                    status=200,
                    mimetype="application/json",
                )

            local_dir = rollout_tree(trajectory_dir)

            discovered_traj_dirs = self._discover_rollout_trajectory_dirs(local_dir)
            if action_awr_enabled:
                attach_action_records(self._action_record_dir(), discovered_traj_dirs)
            if self._uses_nsl_ppo():
                attach_ppo_receipts(self._ppo_receipt_dir(), discovered_traj_dirs)
            model_traj_dirs: List[Path] = []
            dsrl_human_traj_dirs: List[Path] = []
            dagger_human_traj_dirs: List[Path] = []
            has_dsrl_training = False

            if noise_pipeline_enabled:
                dsrl_groups = self._partition_dsrl_training_trajs(local_dir, discovered_traj_dirs)
                model_traj_dirs = dsrl_groups["model_trajs"]
                dsrl_human_traj_dirs = dsrl_groups["human_trajs"]
                has_dsrl_training = bool(model_traj_dirs or dsrl_human_traj_dirs)

                dsrl_rollout_results: List[Dict[str, Any]] = []
                dsrl_human_reward_results: List[Dict[str, Any]] = []
                if unisteer_pipeline_enabled and self.unisteer_reward_backend != "binary_success":
                    if has_dsrl_training and self.unisteer_reward_backend == "reward_server" and not self.reward_server_url:
                        raise RuntimeError(
                            "reward_server_url is not configured, but DSRL training trajectories were recorded"
                        )
                    if model_traj_dirs:
                        dsrl_rollout_results = [
                            self._write_dsrl_reward_sidecar(trajectory_dir=traj_dir)
                            for traj_dir in model_traj_dirs
                        ]
                    if dsrl_human_traj_dirs:
                        dsrl_human_reward_results = [
                            self._write_dsrl_human_reward_sidecar(trajectory_dir=traj_dir)
                            for traj_dir in dsrl_human_traj_dirs
                        ]
                if has_dsrl_training:
                    meta = {
                        **meta,
                        "dsrl_training": bool(unisteer_pipeline_enabled),
                        "awr_training": bool(awr_pipeline_enabled),
                        "action_awr_training": action_awr_enabled,
                        "noise_actor_training": not action_awr_enabled,
                        "dsrl_rollout": bool(model_traj_dirs),
                        "rollout_success": bool(success),
                        "dsrl_model_trajectory_dirs": [str(path) for path in model_traj_dirs],
                        "dsrl_human_trajectory_dirs": [str(path) for path in dsrl_human_traj_dirs],
                        "dsrl_result": {
                            "mode": "scan",
                            "num_rollouts": len(dsrl_rollout_results),
                            "rollouts": dsrl_rollout_results,
                            "num_human_rollouts": len(dsrl_human_reward_results),
                            "human_rollouts": dsrl_human_reward_results,
                        },
                    }
            else:
                dagger_human_traj_dirs = [Path(path) for path in self._discover_human_traj_dirs(local_dir)]

            meta_for_train = {
                **meta,
                "human_trajectory_dirs": [str(path) for path in dagger_human_traj_dirs],
                "dsrl_model_trajectory_dirs": [str(path) for path in model_traj_dirs],
                "dsrl_human_trajectory_dirs": [str(path) for path in dsrl_human_traj_dirs],
            }

            if not success and not has_dsrl_training:
                payload = {
                    "status": "failed",
                    "trajectory_dir": str(local_dir),
                    "num_trajectories": num_trajectories,
                    "end_time": time.time(),
                    "meta": {**self.rollout_requests.get(request_id, {}).get("meta", {}), **meta_for_train},
                }
                with self._rollout_lock:
                    self.rollout_requests[request_id] = payload
                if self._rollout_callback is not None:
                    self._rollout_callback(request_id=request_id, trajectory_dir=str(local_dir), meta=payload)
                return Response(
                    response=json.dumps({"status": "ok", "request_id": request_id}),
                    status=200,
                    mimetype="application/json",
                )

            if self.rollout_train_dir_prefix and str(local_dir).startswith(
                str(self.rollout_train_dir_prefix).rstrip("/") + "/"
            ):
                payload = {
                    "status": "completed",
                    "trajectory_dir": str(local_dir),
                    "num_trajectories": num_trajectories,
                    "end_time": time.time(),
                    "meta": {**self.rollout_requests.get(request_id, {}).get("meta", {}), **meta_for_train},
                }
                with self._rollout_lock:
                    self.rollout_requests[request_id] = payload
                if self._rollout_callback is not None:
                    self._rollout_callback(request_id=request_id, trajectory_dir=str(local_dir), meta=payload)
                return Response(
                    response=json.dumps({"status": "ok", "request_id": request_id}),
                    status=200,
                    mimetype="application/json",
                )

            if need_scp:
                base_name = local_dir.name
                train_root = Path(self.scp_rollout_dir_prefix).expanduser()
                train_dir = str(train_root / base_name)
                mapped_model_dirs = self._remap_traj_dirs(local_dir, Path(train_dir), [str(path) for path in model_traj_dirs])
                mapped_dsrl_human_dirs = self._remap_traj_dirs(
                    local_dir,
                    Path(train_dir),
                    [str(path) for path in dsrl_human_traj_dirs],
                )
                mapped_dagger_human_dirs = self._remap_traj_dirs(
                    local_dir,
                    Path(train_dir),
                    [str(path) for path in dagger_human_traj_dirs],
                )
                meta_for_train = {
                    **meta,
                    "human_trajectory_dirs": mapped_dagger_human_dirs,
                    "dsrl_model_trajectory_dirs": mapped_model_dirs,
                    "dsrl_human_trajectory_dirs": mapped_dsrl_human_dirs,
                }
                payload = {
                    "status": "uploading",
                    "trajectory_dir": train_dir,
                    "trajectory_dir_src": str(local_dir),
                    "trajectory_dir_upload_uri": f"{self.scp_train_target}:{train_root}",
                    "num_trajectories": num_trajectories,
                    "start_time": self.rollout_requests.get(request_id, {}).get("start_time", time.time()),
                    "meta": {**self.rollout_requests.get(request_id, {}).get("meta", {}), **meta_for_train},
                }
                with self._rollout_lock:
                    self.rollout_requests[request_id] = payload

                def _scp_and_callback() -> None:
                    try:
                        rollout_tree(local_dir)
                        if not self._ssh_mkdir_p(self.scp_train_target, str(train_root)):
                            raise RuntimeError("ssh mkdir for rollout scp target failed")
                        if not self._scp_copy(str(local_dir), f"{self.scp_train_target}:{str(train_root).rstrip('/')}/", recursive=True):
                            raise RuntimeError("scp rollout upload failed")
                        with self._rollout_lock:
                            self.rollout_requests[request_id].update({"status": "completed", "end_time": time.time()})
                        if self._rollout_callback is not None:
                            self._rollout_callback(request_id=request_id, trajectory_dir=train_dir, meta=self.rollout_requests[request_id])
                    except RolloutPathError:
                        with self._rollout_lock:
                            self.rollout_requests[request_id].update({
                                "status": "failed", "end_time": time.time(),
                                "upload_error": "Rollout path validation failed",
                            })
                    except Exception as exc:
                        logger.error(f"Rollout scp failed: request_id={request_id} err={exc}")
                        with self._rollout_lock:
                            self.rollout_requests[request_id].update({"status": "failed", "end_time": time.time(), "upload_error": "Rollout upload failed"})
                        if self._rollout_callback is not None:
                            self._rollout_callback(request_id=request_id, trajectory_dir=str(local_dir), meta=self.rollout_requests[request_id])

                threading.Thread(target=_scp_and_callback, daemon=True).start()
                return Response(
                    response=json.dumps({"status": "ok", "request_id": request_id, "uploading": True}),
                    status=200,
                    mimetype="application/json",
                )

            if need_upload:
                base_name = local_dir.name
                upload_prefix = str(self.rollout_upload_uri_prefix).rstrip("/") + "/"
                dest_uri = self._append_sas_if_needed(upload_prefix, os.environ.get("INFER_SAS_TOKEN", "").strip())
                train_dir = str(Path(str(self.rollout_train_dir_prefix)) / base_name)
                remote_folder_uri = upload_prefix + base_name + "/"
                mapped_model_dirs = self._remap_traj_dirs(local_dir, Path(train_dir), [str(path) for path in model_traj_dirs])
                mapped_dsrl_human_dirs = self._remap_traj_dirs(
                    local_dir,
                    Path(train_dir),
                    [str(path) for path in dsrl_human_traj_dirs],
                )
                mapped_dagger_human_dirs = self._remap_traj_dirs(
                    local_dir,
                    Path(train_dir),
                    [str(path) for path in dagger_human_traj_dirs],
                )
                meta_for_train = {
                    **meta,
                    "human_trajectory_dirs": mapped_dagger_human_dirs,
                    "dsrl_model_trajectory_dirs": mapped_model_dirs,
                    "dsrl_human_trajectory_dirs": mapped_dsrl_human_dirs,
                }
                payload = {
                    "status": "uploading",
                    "trajectory_dir": train_dir,
                    "trajectory_dir_src": str(local_dir),
                    "trajectory_dir_upload_uri": self._redact_url_query(remote_folder_uri),
                    "num_trajectories": num_trajectories,
                    "start_time": self.rollout_requests.get(request_id, {}).get("start_time", time.time()),
                    "meta": {**self.rollout_requests.get(request_id, {}).get("meta", {}), **meta_for_train},
                }
                with self._rollout_lock:
                    self.rollout_requests[request_id] = payload

                def _upload_and_callback() -> None:
                    try:
                        rollout_tree(local_dir)
                        ok = self._azcopy_copy(str(local_dir), dest_uri, recursive=True)
                        if not ok:
                            raise RuntimeError("azcopy upload failed")
                        with self._rollout_lock:
                            self.rollout_requests[request_id].update({"status": "completed", "end_time": time.time()})
                        if self._rollout_callback is not None:
                            self._rollout_callback(request_id=request_id, trajectory_dir=train_dir, meta=self.rollout_requests[request_id])
                    except RolloutPathError:
                        with self._rollout_lock:
                            self.rollout_requests[request_id].update({
                                "status": "failed", "end_time": time.time(),
                                "upload_error": "Rollout path validation failed",
                            })
                    except Exception as exc:
                        logger.error(f"Rollout upload failed: request_id={request_id} err={exc}")
                        with self._rollout_lock:
                            self.rollout_requests[request_id].update({"status": "failed", "end_time": time.time(), "upload_error": "Rollout upload failed"})
                        if self._rollout_callback is not None:
                            self._rollout_callback(request_id=request_id, trajectory_dir=str(local_dir), meta=self.rollout_requests[request_id])

                threading.Thread(target=_upload_and_callback, daemon=True).start()
                return Response(
                    response=json.dumps({"status": "ok", "request_id": request_id, "uploading": True}),
                    status=200,
                    mimetype="application/json",
                )

            payload = {
                "status": "completed" if (success or has_dsrl_training) else "failed",
                "trajectory_dir": str(local_dir),
                "num_trajectories": num_trajectories,
                "end_time": time.time(),
                "meta": {**self.rollout_requests.get(request_id, {}).get("meta", {}), **meta_for_train},
            }
            with self._rollout_lock:
                self.rollout_requests[request_id] = payload
            if self._rollout_callback is not None:
                self._rollout_callback(request_id=request_id, trajectory_dir=str(local_dir), meta=payload)
            return Response(
                response=json.dumps({"status": "ok", "request_id": request_id}),
                status=200,
                mimetype="application/json",
            )

        except RolloutPathError:
            return rollout_path_error_response()
        except Exception as exc:
            logger.error(f"Rollout complete handler error: {exc}")
            import traceback
            traceback.print_exc()
            return Response(
                response=json.dumps({"status": "error", "message": "Rollout completion failed"}),
                status=500,
                mimetype="application/json",
            )

    def handle_load_checkpoint(self) -> Response:
        auth_error = checkpoint_authorization_error(request.headers.get("Authorization", ""))
        if auth_error is not None:
            status, message = auth_error
            logger.warning("Checkpoint reload rejected: {}", message)
            return Response(
                response=json.dumps({"status": "error", "message": message}),
                status=status,
                mimetype="application/json",
            )
        try:
            data = request.get_json() or {}
            ckpt = data.get("checkpoint", None)
            if not ckpt:
                return Response(
                    response=json.dumps({"status": "error", "message": "missing checkpoint"}),
                    status=400,
                    mimetype="application/json",
                )
            if not self._is_remote_uri(str(ckpt)):
                ckpt = local_checkpoint_path(ckpt)
            local_ckpt = self._maybe_redirect_checkpoint_path(str(ckpt))
            with open_dict(self.cfg):
                self.cfg.inference_checkpoint_path = local_ckpt
            os.environ["INFERENCE_CHECKPOINT"] = local_ckpt
            logger.info(f"Reloading checkpoint: {local_ckpt}")
            self.agent.load_checkpoint(local_ckpt)
            return Response(
                response=json.dumps({"status": "ok", "checkpoint": local_ckpt}),
                status=200,
                mimetype="application/json",
            )
        except Exception as exc:
            logger.error("Checkpoint reload failed ({})", type(exc).__name__)
            return Response(
                response=json.dumps({"status": "error", "message": "Checkpoint reload failed"}),
                status=500,
                mimetype="application/json",
            )

    def handle_load_dsrl_actor_checkpoint(self) -> Response:
        auth_error = checkpoint_authorization_error(request.headers.get("Authorization", ""))
        if auth_error is not None:
            status, message = auth_error
            logger.warning("Actor checkpoint reload rejected: {}", message)
            return Response(
                response=json.dumps({"status": "error", "message": message}),
                status=status,
                mimetype="application/json",
            )
        try:
            data = request.get_json() or {}
            ckpt = data.get("checkpoint", None)
            if not ckpt:
                return Response(
                    response=json.dumps({"status": "error", "message": "missing checkpoint"}),
                    status=400,
                    mimetype="application/json",
                )

            if not self._is_remote_uri(str(ckpt)):
                ckpt = local_checkpoint_path(ckpt)
            local_ckpt = self._load_dsrl_actor_checkpoint(str(ckpt))
            return Response(
                response=json.dumps({"status": "ok", "checkpoint": local_ckpt, "actor": self.dsrl_actor.status()}),
                status=200,
                mimetype="application/json",
            )
        except Exception as exc:
            logger.error("Actor checkpoint reload failed ({})", type(exc).__name__)
            return Response(
                response=json.dumps({"status": "error", "message": "Actor checkpoint reload failed"}),
                status=500,
                mimetype="application/json",
            )

    def handle_dsrl_actor_status(self) -> Response:
        return Response(
            response=json.dumps({"status": "ok", "actor": self.dsrl_actor.status()}),
            status=200,
            mimetype="application/json",
        )

    def get_rollout_status(self) -> Response:
        request_id = request.args.get("request_id")
        if request_id and request_id in self.rollout_requests:
            return Response(response=json.dumps(self.rollout_requests[request_id]), status=200, mimetype="application/json")
        if request_id:
            return Response(
                response=json.dumps({"status": "unknown", "request_id": request_id}),
                status=404,
                mimetype="application/json",
            )
        return Response(response=json.dumps(self.rollout_requests), status=200, mimetype="application/json")

    def run(self, host: str = "127.0.0.1", port: int = 8000):
        app = Flask(__name__)
        app.route("/act", methods=["POST"])(self.predict_action)
        app.route("/act_dsrl_full", methods=["POST"])(self.predict_action_dsrl_full)
        app.route("/register_rollout", methods=["POST"])(self.handle_register_rollout)
        app.route("/rollout_complete", methods=["POST"])(self.handle_rollout_complete)
        app.route("/rollout_status", methods=["GET"])(self.get_rollout_status)
        app.route("/load_checkpoint", methods=["POST"])(self.handle_load_checkpoint)
        app.route("/load_dsrl_actor_checkpoint", methods=["POST"])(self.handle_load_dsrl_actor_checkpoint)
        app.route("/dsrl_actor_status", methods=["GET"])(self.handle_dsrl_actor_status)
        logger.info(f"Starting inference server on {host}:{port}")
        app.run(host=host, port=port, threaded=False)


def main():
    import argparse
    import requests

    if OmegaConf is None:
        raise ImportError("omegaconf is required to run inference_server.py via CLI")

    OmegaConf.register_new_resolver("eval", eval, replace=True)
    OmegaConf.register_new_resolver("round_up", math.ceil, replace=True)
    OmegaConf.register_new_resolver("round_down", math.floor, replace=True)

    parser = argparse.ArgumentParser(description="Original PI0 Inference Server")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--train_server_url", type=str, default=None)
    parser.add_argument("--unisteer_train_server_url", type=str, default=None)
    parser.add_argument("--awr_train_server_url", type=str, default=None)
    parser.add_argument("--reward_server_url", type=str, default=None)
    parser.add_argument("--inference_chunk_size", type=int, default=None)
    parser.add_argument("--dsrl_reward_mode", type=str, default=None)
    parser.add_argument("--dsrl_success_threshold", type=float, default=None)
    parser.add_argument("--dsrl_min_success_frames", type=int, default=None)
    parser.add_argument("--dsrl_success_detection_mode", type=str, default=None)
    parser.add_argument("--dsrl_success_window_size", type=int, default=None)
    parser.add_argument("--dsrl_success_votes_required", type=int, default=None)
    parser.add_argument("--dsrl_actor_checkpoint", type=str, default=None)
    parser.add_argument("--scp", action="store_true")
    parser.add_argument("--scp_train_target", type=str, default=None)
    parser.add_argument("--scp_rollout_dir_prefix", type=str, default=None)
    parser.add_argument("--rollout_upload_uri_prefix", type=str, default=None)
    parser.add_argument("--rollout_train_dir_prefix", type=str, default=None)
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    if args.checkpoint:
        os.environ["INFERENCE_CHECKPOINT"] = args.checkpoint
    if args.dsrl_actor_checkpoint:
        os.environ["DSRL_ACTOR_CHECKPOINT"] = args.dsrl_actor_checkpoint
    with open_dict(cfg):
        if args.unisteer_train_server_url:
            cfg.unisteer_train_server_url = args.unisteer_train_server_url.rstrip("/")
        if args.awr_train_server_url:
            cfg.awr_train_server_url = args.awr_train_server_url.rstrip("/")
        if args.reward_server_url:
            cfg.reward_server_url = args.reward_server_url.rstrip("/")
        if args.inference_chunk_size is not None:
            cfg.inference_chunk_size = int(args.inference_chunk_size)
        if args.dsrl_reward_mode is not None:
            cfg.dsrl_reward_mode = args.dsrl_reward_mode
        if args.dsrl_success_threshold is not None:
            cfg.dsrl_success_threshold = float(args.dsrl_success_threshold)
        if args.dsrl_min_success_frames is not None:
            cfg.dsrl_min_success_frames = int(args.dsrl_min_success_frames)
        if args.dsrl_success_detection_mode is not None:
            cfg.dsrl_success_detection_mode = args.dsrl_success_detection_mode
        if args.dsrl_success_window_size is not None:
            cfg.dsrl_success_window_size = int(args.dsrl_success_window_size)
        if args.dsrl_success_votes_required is not None:
            cfg.dsrl_success_votes_required = int(args.dsrl_success_votes_required)

    server = InferenceServer(
        cfg,
        rollout_upload_uri_prefix=args.rollout_upload_uri_prefix,
        rollout_train_dir_prefix=args.rollout_train_dir_prefix,
        scp=args.scp,
        scp_train_target=args.scp_train_target,
        scp_rollout_dir_prefix=args.scp_rollout_dir_prefix,
    )

    train_url = (args.train_server_url or getattr(cfg, "train_server_url", "") or "").rstrip("/") or None
    unisteer_train_url = (server.unisteer_train_server_url or "").rstrip("/") or None
    awr_train_url = (server.awr_train_server_url or "").rstrip("/") or None
    if train_url or unisteer_train_url or awr_train_url:
        def _notify_train(request_id: str, trajectory_dir: str, meta: dict):
            meta_payload = meta.get("meta", {}) if isinstance(meta.get("meta"), dict) else {}
            is_dsrl_training = bool(meta_payload.get("dsrl_training", meta_payload.get("dsrl_rollout", False)))
            is_awr_training = bool(meta_payload.get("awr_training", False))
            is_action_awr_training = bool(meta_payload.get("action_awr_training", False))
            if is_dsrl_training and is_awr_training:
                raise RuntimeError("A rollout cannot target both UniSteer and AWR")
            if is_awr_training:
                target_url = awr_train_url
            elif is_dsrl_training:
                target_url = unisteer_train_url
            else:
                target_url = train_url
            if not target_url:
                logger.warning(
                    f"Skipping rollout callback for request_id={request_id}: "
                    "no target training server configured "
                    f"(is_dsrl_training={is_dsrl_training}, is_awr_training={is_awr_training})"
                )
                return

            if is_dsrl_training or is_awr_training or is_action_awr_training:
                model_trajectory_dirs = (
                    meta_payload.get("dsrl_model_trajectory_dirs")
                    or meta_payload.get("model_trajectory_dirs", [])
                )
                human_trajectory_dirs = (
                    meta_payload.get("dsrl_human_trajectory_dirs")
                    or meta_payload.get("human_trajectory_dirs", [])
                )
            else:
                model_trajectory_dirs = meta_payload.get("model_trajectory_dirs", [])
                human_trajectory_dirs = meta_payload.get("human_trajectory_dirs", [])

            payload = {
                "request_id": request_id,
                "trajectory_dir": trajectory_dir,
                "num_trajectories": meta.get("num_trajectories", 0),
                "success": bool(meta_payload.get("success", meta.get("status") == "completed")),
                "model_trajectory_dirs": model_trajectory_dirs,
                "human_trajectory_dirs": human_trajectory_dirs,
                "meta": meta,
            }

            def _post():
                try:
                    if meta.get("status") != "completed":
                        logger.warning(
                            f"Skipping rollout callback for request_id={request_id} because status={meta.get('status')}"
                        )
                        return
                    response = requests.post(f"{target_url}/rollout_complete", json=payload, timeout=10)
                    if response.status_code not in (200, 202):
                        logger.error(f"notify train failed: {response.status_code} {response.text}")
                except Exception as exc:
                    logger.error(f"notify train failed: {exc}")

            threading.Thread(target=_post, daemon=True).start()

        server.set_rollout_callback(_notify_train)
        logger.info(
            "Rollout callback routing enabled: "
            f"sft={train_url or 'disabled'}, unisteer={unisteer_train_url or 'disabled'}, "
            f"awr={awr_train_url or 'disabled'}"
        )

    server.run(host=args.host, port=args.port)


if __name__ == "__main__":
    import math

    main()
