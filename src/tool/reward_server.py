"""
Asynchronous reward-model server.

This server is designed to sit between the rollout-side controller and the
actual reward model implementation. It standardizes:

- async job submission
- request/result persistence
- reward shaping from progress / success scores
- backend pluggability

The first implementation supports four backends:
- mock: deterministic heuristic for local bring-up
- command: invoke an external wrapper process
- http_proxy: forward to another HTTP reward endpoint
- robometer_eval: call an external Robometer eval server

This makes it possible to plug in Robometer later without changing the
controller-facing API.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import logging
import os
import queue
import re
import shlex
import shutil
import subprocess
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import msgpack
import numpy as np
import requests
try:
    from loguru import logger
except Exception:  # pragma: no cover - stdlib fallback for minimal envs
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logger = logging.getLogger("reward_server")

try:
    from flask import Flask, Response, request
except Exception:  # pragma: no cover - optional during non-server unit tests
    Flask = None
    Response = Any
    request = None

try:
    from PIL import Image
except Exception:  # pragma: no cover - optional dependency for mock scoring
    Image = None

from src.dataset.dataset import load_traj_image_sequence
from src.tool.rollout_security import RolloutPathError, local_rollout_path, rollout_path_error_response, rollout_tree


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if isinstance(obj, bytes):
        return base64.b64encode(obj).decode("utf-8")
    if hasattr(obj, "__dict__"):
        return obj.__dict__
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _json_response(payload: Dict[str, Any], status: int = 200) -> Response:
    return Response(
        response=json.dumps(payload, default=_json_default),
        status=status,
        mimetype="application/json",
    )


def _ensure_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _get_by_dotted_path(data: Dict[str, Any], path: str, default: Any = None) -> Any:
    current: Any = data
    for part in path.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return default
    return current


def _safe_float_list(values: Sequence[Any], name: str) -> List[float]:
    try:
        return [float(v) for v in values]
    except Exception as exc:
        raise ValueError(f"{name} must be a list of floats") from exc


def _resolve_frame_paths(paths: Iterable[str]) -> List[str]:
    if not isinstance(paths, list):
        raise RolloutPathError("frame_paths must be provided as a list")
    out = [str(local_rollout_path(p, kind="file")) for p in paths]
    out = sorted(out, key=_natural_sort_key)
    if not out:
        raise ValueError("No frame paths resolved")
    missing = [p for p in out if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"frame_paths contain missing files: {missing[:3]}")
    return out


def _natural_sort_key(value: str) -> List[Any]:
    parts = re.split(r"(\d+)", str(value))
    key: List[Any] = []
    for part in parts:
        if part.isdigit():
            key.append(int(part))
        else:
            key.append(part.lower())
    return key


def _decode_base64_image(data: str) -> bytes:
    if data.startswith("data:"):
        _, b64 = data.split(",", 1)
        data = b64
    return base64.b64decode(data)


def _coerce_hwc_uint8_frame(value: Any) -> np.ndarray:
    if Image is None:
        raise RuntimeError("PIL is required to decode reward frames")

    if isinstance(value, dict):
        value = value.get("bytes")

    if isinstance(value, str):
        raw = _decode_base64_image(value)
        with Image.open(io.BytesIO(raw)) as img:
            return np.asarray(img.convert("RGB"), dtype=np.uint8)

    if isinstance(value, (bytes, bytearray)):
        raw = bytes(value)
        with Image.open(io.BytesIO(raw)) as img:
            return np.asarray(img.convert("RGB"), dtype=np.uint8)

    arr = np.asarray(value)
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 3:
        raise ValueError(f"Expected frame with rank 3, got shape={list(arr.shape)}")
    if arr.shape[-1] in (1, 3):
        pass
    elif arr.shape[0] in (1, 3):
        arr = np.transpose(arr, (1, 2, 0))
    else:
        raise ValueError(f"Expected HWC or CHW frame, got shape={list(arr.shape)}")

    arr = np.asarray(arr, dtype=np.uint8)
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    if arr.shape[-1] != 3:
        raise ValueError(f"Expected RGB frame after conversion, got shape={list(arr.shape)}")
    return np.ascontiguousarray(arr)


def _validate_hwc_uint8_frames_array(frames_array: Any, *, name: str = "frames_array") -> np.ndarray:
    arr = np.asarray(frames_array)
    if arr.ndim != 4:
        raise ValueError(f"{name} must have rank 4, got shape={list(arr.shape)}")
    if arr.shape[-1] in (1, 3):
        pass
    elif arr.shape[1] in (1, 3):
        arr = np.transpose(arr, (0, 2, 3, 1))
    else:
        raise ValueError(f"{name} must be THWC or TCHW, got shape={list(arr.shape)}")

    arr = np.asarray(arr, dtype=np.uint8)
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    if arr.shape[-1] != 3:
        raise ValueError(f"{name} must have 3 channels after conversion, got shape={list(arr.shape)}")
    return np.ascontiguousarray(arr)


def _inline_frames_to_hwc_uint8_array(values: Sequence[Any]) -> np.ndarray:
    frames = [_coerce_hwc_uint8_frame(value) for value in values]
    if not frames:
        raise ValueError("No inline frames provided")
    return np.stack(frames, axis=0).astype(np.uint8, copy=False)


def _frame_paths_to_hwc_uint8_array(frame_paths: Sequence[str]) -> np.ndarray:
    if Image is None:
        raise RuntimeError("PIL is required to load reward frame paths")
    frames: List[np.ndarray] = []
    for frame_path in frame_paths:
        with Image.open(frame_path) as img:
            frames.append(np.asarray(img.convert("RGB"), dtype=np.uint8))
    if not frames:
        raise ValueError("No frame paths provided")
    return np.stack(frames, axis=0).astype(np.uint8, copy=False)


def _materialize_frames_array_to_png_paths(frames_array: Any, frame_dir: Path) -> List[str]:
    if Image is None:
        raise RuntimeError("PIL is required to materialize reward frames")
    frames = _validate_hwc_uint8_frames_array(frames_array)
    frame_dir.mkdir(parents=True, exist_ok=True)
    paths: List[str] = []
    for idx, frame in enumerate(frames):
        path = frame_dir / f"frame_{idx:06d}.png"
        Image.fromarray(frame, mode="RGB").save(path)
        paths.append(str(path.resolve()))
    return paths


def _linspace(start: float, end: float, num: int) -> List[float]:
    num = max(1, int(num))
    if num == 1:
        return [float(end)]
    step = (float(end) - float(start)) / float(num - 1)
    return [float(start) + step * idx for idx in range(num)]


@dataclass
class RewardShapingConfig:
    reward_mode: str = "delta_progress"
    reward_scale: float = 1.0
    initial_progress: float = 0.0
    clip_min: Optional[float] = None
    clip_max: Optional[float] = None
    success_threshold: float = 0.8
    min_success_frames: int = 1
    success_detection_mode: str = "consecutive"
    success_window_size: int = 2
    success_votes_required: Optional[int] = None
    success_bonus: float = 0.0
    failure_penalty: float = 0.0
    done_on_success: bool = True

    @classmethod
    def from_payload(cls, payload: Optional[Dict[str, Any]], default: "RewardShapingConfig") -> "RewardShapingConfig":
        if not payload:
            return cls(**asdict(default))
        payload = dict(payload)
        payload["reward_mode"] = cls.normalize_reward_mode(payload.get("reward_mode", default.reward_mode))
        payload["success_detection_mode"] = cls.normalize_success_detection_mode(
            payload.get("success_detection_mode", default.success_detection_mode)
        )
        merged = asdict(default)
        merged.update(payload)
        return cls(**merged)

    @staticmethod
    def normalize_reward_mode(value: Any) -> str:
        mode = str(value).strip().lower()
        if mode == "progress":
            return "progress"
        if mode == "delta_progress":
            return "delta_progress"
        raise ValueError(f"Unsupported reward_mode: {value}")

    @staticmethod
    def normalize_success_detection_mode(value: Any) -> str:
        mode = str(value).strip().lower()
        if mode == "consecutive":
            return "consecutive"
        if mode == "window_majority":
            return "window_majority"
        raise ValueError(f"Unsupported success_detection_mode: {value}")


@dataclass
class RewardRequest:
    request_id: str
    instruction: str
    frame_paths: List[str] = field(default_factory=list)
    frames_array: Optional[np.ndarray] = None
    frame_timestamps: List[float] = field(default_factory=list)
    video_path: Optional[str] = None
    trajectory_dir: Optional[str] = None
    image_key: Optional[str] = None
    decision_indices: List[int] = field(default_factory=list)
    episode_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    shaping: RewardShapingConfig = field(default_factory=RewardShapingConfig)

    @property
    def num_frames(self) -> int:
        if self.frames_array is not None:
            return int(self.frames_array.shape[0])
        return len(self.frame_paths)


@dataclass
class RewardJob:
    request_id: str
    status: str
    created_at: float
    request_manifest_path: str
    result_path: str
    error_path: str
    backend: str
    instruction: str
    num_frames: int
    episode_id: Optional[str] = None
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    error: Optional[str] = None
    summary: Dict[str, Any] = field(default_factory=dict)


class RewardBackend:
    name = "base"

    def score(self, req: RewardRequest, job_dir: Path) -> Dict[str, Any]:
        raise NotImplementedError


class MockRewardBackend(RewardBackend):
    name = "mock"

    def _score_from_frames_array(self, frames_array: np.ndarray) -> List[float]:
        frames = _validate_hwc_uint8_frames_array(frames_array)
        if int(frames.shape[0]) <= 0:
            return []
        scores = frames.astype(np.float32).mean(axis=(1, 2, 3)) / 255.0

        min_score = float(scores.min())
        centered = [float(score) - min_score for score in scores]
        denom = max(centered) + 1e-6
        progress = [value / denom if denom > 0 else 0.0 for value in centered]
        out: List[float] = []
        running = 0.0
        for value in progress:
            running = max(running, float(value))
            out.append(running)
        return out

    def _score_from_image_paths(self, frame_paths: Sequence[str]) -> List[float]:
        if Image is None:
            return _linspace(0.0, 1.0, num=max(1, len(frame_paths)))
        return self._score_from_frames_array(_frame_paths_to_hwc_uint8_array(frame_paths))

    def score(self, req: RewardRequest, job_dir: Path) -> Dict[str, Any]:
        if req.frames_array is not None:
            progress = self._score_from_frames_array(req.frames_array)
        elif req.frame_paths:
            progress = self._score_from_image_paths(req.frame_paths)
        elif req.video_path:
            progress = _linspace(0.0, 1.0, num=8)
        else:
            raise ValueError("mock backend requires frames_array, frame_paths, or video_path")

        success = list(progress)
        return {
            "progress": progress,
            "success": success,
            "backend_info": {
                "backend": self.name,
                "num_scored_frames": int(len(progress)),
            },
        }


class CommandRewardBackend(RewardBackend):
    name = "command"

    def __init__(
        self,
        command_template: str,
        timeout_sec: float = 300.0,
        use_stdout_json: bool = False,
    ) -> None:
        self.command_template = str(command_template).strip()
        if not self.command_template:
            raise ValueError("command backend requires a non-empty command template")
        self.timeout_sec = float(timeout_sec)
        self.use_stdout_json = bool(use_stdout_json)

    def score(self, req: RewardRequest, job_dir: Path) -> Dict[str, Any]:
        manifest_path = job_dir / "request.json"
        result_path = job_dir / "backend_result.json"
        command_text = self.command_template.format(
            request_id=req.request_id,
            request_path=str(manifest_path),
            result_path=str(result_path),
            job_dir=str(job_dir),
        )
        cmd = shlex.split(command_text)
        logger.info(f"[reward_server] command backend start request_id={req.request_id} cmd={' '.join(cmd)}")
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=self.timeout_sec,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"command backend failed rc={proc.returncode} stderr={proc.stderr.strip() or '<empty>'}"
            )

        if self.use_stdout_json:
            if not proc.stdout.strip():
                raise RuntimeError("command backend produced empty stdout")
            return json.loads(proc.stdout)

        if not result_path.exists():
            raise RuntimeError(
                f"command backend did not create result file: {result_path}. "
                "Use {result_path} in the command template or enable --command_stdout_json."
            )
        return json.loads(result_path.read_text(encoding="utf-8"))


class HTTPProxyRewardBackend(RewardBackend):
    name = "http_proxy"

    def __init__(
        self,
        base_url: str,
        endpoint: str = "/evaluate",
        timeout_sec: float = 300.0,
        progress_field: str = "progress",
        success_field: str = "success",
    ) -> None:
        base = str(base_url).rstrip("/")
        endpoint = "/" + str(endpoint).lstrip("/")
        if not base:
            raise ValueError("http_proxy backend requires --http_backend_url")
        self.url = f"{base}{endpoint}"
        self.timeout_sec = float(timeout_sec)
        self.progress_field = str(progress_field)
        self.success_field = str(success_field)

    def score(self, req: RewardRequest, job_dir: Path) -> Dict[str, Any]:
        frame_paths = req.frame_paths
        if not frame_paths and req.frames_array is not None:
            frame_paths = _materialize_frames_array_to_png_paths(req.frames_array, job_dir / "http_proxy_frames")

        payload = {
            "request_id": req.request_id,
            "instruction": req.instruction,
            "video_path": req.video_path,
            "frame_paths": frame_paths,
            "frame_timestamps": req.frame_timestamps,
            "metadata": req.metadata,
        }
        resp = requests.post(self.url, json=payload, timeout=self.timeout_sec)
        if resp.status_code != 200:
            raise RuntimeError(f"http_proxy backend failed: {resp.status_code} {resp.text}")
        data = resp.json()
        progress = _get_by_dotted_path(data, self.progress_field)
        success = _get_by_dotted_path(data, self.success_field)
        if progress is None:
            raise ValueError(f"progress field '{self.progress_field}' missing in backend response")
        return {
            "progress": progress,
            "success": success if success is not None else progress,
            "backend_info": {
                "backend": self.name,
                "url": self.url,
            },
            "raw_response": data,
        }


class RobometerEvalBackend(RewardBackend):
    name = "robometer_eval"

    def __init__(
        self,
        base_url: str,
        endpoint: str = "/evaluate_batch_npy",
        timeout_sec: float = 300.0,
        frame_fps: float = 4.0,
        ffmpeg_bin: str = "ffmpeg",
        use_frame_steps: bool = False,
        max_frames_per_request: int = 0,
    ) -> None:
        base = str(base_url).rstrip("/")
        endpoint = "/" + str(endpoint).lstrip("/")
        if not base:
            raise ValueError("robometer_eval backend requires --robometer_eval_url")
        self.url = f"{base}{endpoint}"
        self.timeout_sec = float(timeout_sec)
        self.frame_fps = float(frame_fps)
        self.ffmpeg_bin = str(ffmpeg_bin)
        self.use_frame_steps = bool(use_frame_steps)
        self.max_frames_per_request = max(0, int(max_frames_per_request))

    def score(self, req: RewardRequest, job_dir: Path) -> Dict[str, Any]:
        frames_array = self._load_frames_array(req, job_dir)
        num_input_frames = int(frames_array.shape[0])
        if self.max_frames_per_request > 0 and self.use_frame_steps and num_input_frames > self.max_frames_per_request:
            raise ValueError(
                "robometer_eval chunking is incompatible with use_frame_steps=true; "
                "disable use_frame_steps or increase max_frames_per_request"
            )

        if self.max_frames_per_request > 0 and num_input_frames > self.max_frames_per_request:
            chunk_outputs: List[Dict[str, Any]] = []
            progress: List[float] = []
            success: List[float] = []
            chunk_ranges: List[List[int]] = []
            for chunk_idx, start in enumerate(range(0, num_input_frames, self.max_frames_per_request)):
                end = min(num_input_frames, start + self.max_frames_per_request)
                chunk_frames = frames_array[start:end]
                chunk_result = self._score_frames_array(
                    req=req,
                    frames_array=chunk_frames,
                    request_id=f"{req.request_id}_chunk_{chunk_idx:04d}",
                )
                chunk_progress = chunk_result["progress"]
                chunk_success = chunk_result["success"]
                if len(chunk_progress) != int(chunk_frames.shape[0]):
                    raise ValueError(
                        f"robometer_eval returned wrong progress length for chunk {chunk_idx}: "
                        f"frames={int(chunk_frames.shape[0])} progress={len(chunk_progress)}"
                    )
                if len(chunk_success) != len(chunk_progress):
                    raise ValueError(
                        f"robometer_eval returned mismatched success length for chunk {chunk_idx}: "
                        f"progress={len(chunk_progress)} success={len(chunk_success)}"
                    )
                progress.extend(chunk_progress)
                success.extend(chunk_success)
                chunk_outputs.append(chunk_result["raw_response"])
                chunk_ranges.append([int(start), int(end)])
            data = {"chunk_outputs": chunk_outputs}
        else:
            chunk_result = self._score_frames_array(req=req, frames_array=frames_array, request_id=req.request_id)
            progress = chunk_result["progress"]
            success = chunk_result["success"]
            data = chunk_result["raw_response"]
            chunk_ranges = [[0, num_input_frames]]

        backend_info = {
            "backend": self.name,
            "url": self.url,
            "input_kind": "video_path" if req.video_path else "frames",
            "source_video_path": req.video_path,
            "num_input_frames": num_input_frames,
            "use_frame_steps": bool(self.use_frame_steps),
            "max_frames_per_request": int(self.max_frames_per_request),
            "num_chunks": int(len(chunk_ranges)),
            "chunk_ranges": chunk_ranges,
        }

        return {
            "progress": progress,
            "success": success,
            "backend_info": backend_info,
            "raw_response": data,
        }

    def _score_frames_array(
        self,
        *,
        req: RewardRequest,
        frames_array: np.ndarray,
        request_id: str,
    ) -> Dict[str, Any]:
        files, data = self._build_payload(req, frames_array, request_id=request_id)
        resp = requests.post(self.url, files=files, data=data, timeout=self.timeout_sec)
        if resp.status_code != 200:
            raise RuntimeError(f"robometer_eval backend failed: {resp.status_code} {resp.text}")

        payload = resp.json()
        outputs_progress = payload.get("outputs_progress") or {}
        outputs_success = payload.get("outputs_success") or {}

        progress_nested = outputs_progress.get("progress_pred") or []
        progress = progress_nested[0] if progress_nested else []
        if not progress:
            raise ValueError("robometer_eval response missing outputs_progress.progress_pred[0]")

        success_nested = outputs_success.get("success_probs") or []
        success = success_nested[0] if success_nested else progress
        return {
            "progress": [float(v) for v in progress],
            "success": [float(v) for v in success],
            "raw_response": payload,
        }

    def _build_payload(
        self,
        req: RewardRequest,
        frames_array: np.ndarray,
        *,
        request_id: Optional[str] = None,
    ) -> tuple[Dict[str, Any], Dict[str, str]]:
        sample = {
            "sample_type": "progress",
            "trajectory": {
                "frames": {"__numpy_file__": "sample_0_trajectory_frames"},
                "frames_shape": [int(v) for v in frames_array.shape],
                "task": req.instruction,
                "id": str(request_id or req.request_id),
                "metadata": {
                    "subsequence_length": int(frames_array.shape[0]),
                    **dict(req.metadata or {}),
                },
                "video_embeddings": None,
            },
        }
        buf = io.BytesIO()
        np.save(buf, frames_array)
        buf.seek(0)
        files = {
            "sample_0_trajectory_frames": (
                "sample_0_trajectory_frames.npy",
                buf,
                "application/octet-stream",
            )
        }
        data = {
            "sample_0": json.dumps(sample, default=_json_default),
            "use_frame_steps": "true" if self.use_frame_steps else "false",
        }
        return files, data

    def _load_frames_array(self, req: RewardRequest, job_dir: Path) -> np.ndarray:
        if req.frames_array is not None:
            return _validate_hwc_uint8_frames_array(req.frames_array)
        if req.frame_paths:
            return self._frame_paths_to_array(req.frame_paths)
        if req.video_path:
            extracted = self._video_to_frame_paths(req.video_path, job_dir)
            return self._frame_paths_to_array(extracted)
        raise ValueError("robometer_eval requires video_path, frames_array, or frame_paths/trajectory_dir")

    def _frame_paths_to_array(self, frame_paths: Sequence[str]) -> np.ndarray:
        return _frame_paths_to_hwc_uint8_array(frame_paths)

    def _video_to_frame_paths(self, video_path: str, job_dir: Path) -> List[str]:
        frame_dir = job_dir / "robometer_video_frames"
        frame_dir.mkdir(parents=True, exist_ok=True)
        pattern = str(frame_dir / "frame_%06d.jpg")
        cmd = [
            self.ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-vf",
            f"fps={self.frame_fps:.6f}",
            pattern,
        ]
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(
                "ffmpeg failed while extracting Robometer frames: "
                f"rc={result.returncode} stderr={result.stderr.strip() or '<empty>'}"
            )
        extracted = sorted(str(path.resolve()) for path in frame_dir.glob("frame_*.jpg"))
        if not extracted:
            raise RuntimeError(f"ffmpeg extracted zero frames from video: {video_path}")
        return extracted

    def _estimate_fps(self, timestamps: Sequence[float]) -> float:
        if len(timestamps) < 2:
            return self.frame_fps
        deltas = []
        prev = float(timestamps[0])
        for current in timestamps[1:]:
            current_f = float(current)
            delta = current_f - prev
            if delta > 1e-6:
                deltas.append(delta)
            prev = current_f
        if not deltas:
            return self.frame_fps
        deltas = sorted(deltas)
        median = deltas[len(deltas) // 2]
        fps = 1.0 / median
        return min(60.0, max(0.1, fps))


class RewardService:
    def __init__(
        self,
        backend: RewardBackend,
        result_root: str,
        default_image_key: str = "primary_image_crop",
        num_workers: int = 1,
        default_shaping: Optional[RewardShapingConfig] = None,
    ) -> None:
        self.backend = backend
        self.result_root = Path(result_root).expanduser().resolve()
        self.result_root.mkdir(parents=True, exist_ok=True)
        self.default_image_key = str(default_image_key)
        self.default_shaping = default_shaping or RewardShapingConfig()
        self.jobs: Dict[str, RewardJob] = {}
        self.jobs_lock = threading.Lock()
        self.queue: "queue.Queue[RewardRequest]" = queue.Queue()
        self.num_workers = max(1, int(num_workers))
        self._workers: List[threading.Thread] = []
        self._start_workers()

    def _start_workers(self) -> None:
        for worker_idx in range(self.num_workers):
            th = threading.Thread(
                target=self._worker_loop,
                name=f"reward-worker-{worker_idx}",
                daemon=True,
            )
            th.start()
            self._workers.append(th)

    def _worker_loop(self) -> None:
        while True:
            req = self.queue.get()
            try:
                self._process_request(req)
            except Exception as exc:
                logger.exception(f"[reward_server] unexpected worker failure request_id={req.request_id}: {exc}")
                self._mark_failed(req.request_id, "Reward processing failed")
            finally:
                self.queue.task_done()

    def _job_dir(self, request_id: str) -> Path:
        return self.result_root / request_id

    def _mark_running(self, request_id: str) -> None:
        with self.jobs_lock:
            job = self.jobs[request_id]
            job.status = "running"
            job.started_at = time.time()

    def _mark_failed(self, request_id: str, error: str) -> None:
        job_dir = self._job_dir(request_id)
        error_path = job_dir / "error.json"
        error_path.write_text(
            json.dumps({"error": error, "request_id": request_id}, default=_json_default, indent=2),
            encoding="utf-8",
        )
        with self.jobs_lock:
            job = self.jobs[request_id]
            job.status = "failed"
            job.finished_at = time.time()
            job.error = error

    def _process_request(self, req: RewardRequest) -> None:
        self._mark_running(req.request_id)
        job_dir = self._job_dir(req.request_id)
        backend_result = self.backend.score(req, job_dir)
        shaped = self._shape_result(req, backend_result)
        result_path = job_dir / "result.json"
        result_path.write_text(
            json.dumps(shaped, default=_json_default, indent=2),
            encoding="utf-8",
        )

        with self.jobs_lock:
            job = self.jobs[req.request_id]
            job.status = "completed"
            job.finished_at = time.time()
            job.summary = shaped.get("summary", {})

    def _shape_result(self, req: RewardRequest, backend_result: Dict[str, Any]) -> Dict[str, Any]:
        progress = _safe_float_list(_ensure_list(backend_result.get("progress")), "progress")
        if not progress:
            raise ValueError("backend returned empty progress list")

        success_src = backend_result.get("success", list(progress))
        success = _safe_float_list(_ensure_list(success_src), "success")
        if len(success) != len(progress):
            raise ValueError(
                f"success shape mismatch: progress={len(progress)} success={len(success)}"
            )

        shaped_rewards = self._compute_dense_rewards(progress, req.shaping)
        success_detection = self._compute_success_detection(success, req.shaping)
        done_index = success_detection["done_index"]
        if done_index is not None and req.shaping.success_bonus != 0.0:
            shaped_rewards[done_index] += float(req.shaping.success_bonus)
        if done_index is None and req.shaping.failure_penalty != 0.0 and len(shaped_rewards) > 0:
            shaped_rewards[-1] += float(req.shaping.failure_penalty)

        decision_payload = self._compute_decision_level_view(
            req,
            progress,
            success,
            shaped_rewards,
            done_index=done_index,
        )

        summary = {
            "backend": getattr(self.backend, "name", type(self.backend).__name__),
            "num_input_frames": int(req.num_frames),
            "num_scored_frames": int(len(progress)),
            "reward_mode": RewardShapingConfig.normalize_reward_mode(req.shaping.reward_mode),
            "success_detection_mode": RewardShapingConfig.normalize_success_detection_mode(
                req.shaping.success_detection_mode
            ),
            "progress_final": float(progress[-1]),
            "progress_max": float(max(progress)),
            "success_max": float(max(success)),
            "reward_sum": float(sum(shaped_rewards)),
            "done": done_index is not None,
            "done_index": None if done_index is None else int(done_index),
        }

        return {
            "request_id": req.request_id,
            "instruction": req.instruction,
            "frame_paths": req.frame_paths,
            "frames_array_shape": None if req.frames_array is None else [int(v) for v in req.frames_array.shape],
            "frame_timestamps": req.frame_timestamps,
            "video_path": req.video_path,
            "trajectory_dir": req.trajectory_dir,
            "episode_id": req.episode_id,
            "metadata": req.metadata,
            "shaping": asdict(req.shaping),
            "frame_scores": {
                "progress": list(progress),
                "success": list(success),
                "reward": list(shaped_rewards),
            },
            "success_detection": success_detection,
            "decision_scores": decision_payload,
            "summary": summary,
            "backend_result": backend_result,
        }

    @staticmethod
    def _compute_dense_rewards(progress: Sequence[float], shaping: RewardShapingConfig) -> List[float]:
        reward_mode = RewardShapingConfig.normalize_reward_mode(shaping.reward_mode)
        if reward_mode == "progress":
            rewards = [float(p) for p in progress]
        elif reward_mode == "delta_progress":
            rewards = []
            prev = float(shaping.initial_progress)
            for current in progress:
                current_f = float(current)
                rewards.append(current_f - prev)
                prev = current_f
        else:
            raise ValueError(f"Unsupported reward_mode: {shaping.reward_mode}")

        clip_min = shaping.clip_min
        clip_max = shaping.clip_max
        scaled: List[float] = []
        for reward in rewards:
            value = float(reward) * float(shaping.reward_scale)
            if clip_min is not None:
                value = max(float(clip_min), value)
            if clip_max is not None:
                value = min(float(clip_max), value)
            scaled.append(value)
        return scaled

    @staticmethod
    def _compute_success_detection(success: Sequence[float], shaping: RewardShapingConfig) -> Dict[str, Any]:
        threshold = float(shaping.success_threshold)
        detection_mode = RewardShapingConfig.normalize_success_detection_mode(shaping.success_detection_mode)
        success_values = [float(value) for value in success]
        above_threshold = [value >= threshold for value in success_values]
        base: Dict[str, Any] = {
            "done_on_success": bool(shaping.done_on_success),
            "mode": detection_mode,
            "threshold": threshold,
            "done": False,
            "done_index": None,
            "above_threshold": above_threshold,
        }
        if not shaping.done_on_success:
            return base

        if detection_mode == "consecutive":
            required = max(1, int(shaping.min_success_frames))
            streak_by_frame: List[int] = []
            streak = 0
            trigger_window = None
            for idx, value in enumerate(success_values):
                if value >= threshold:
                    streak += 1
                else:
                    streak = 0
                streak_by_frame.append(streak)
                if streak >= required and trigger_window is None:
                    start_idx = idx - required + 1
                    trigger_window = {
                        "start_index": int(start_idx),
                        "end_index": int(idx),
                        "values": success_values[start_idx : idx + 1],
                        "above_threshold": above_threshold[start_idx : idx + 1],
                        "votes": int(required),
                        "votes_required": int(required),
                    }
                    base["done"] = True
                    base["done_index"] = int(idx)
            base["required_consecutive_frames"] = int(required)
            base["streak_by_frame"] = streak_by_frame
            base["trigger_window"] = trigger_window
            return base

        window_size = max(1, int(shaping.success_window_size))
        votes_required = shaping.success_votes_required
        if votes_required is None:
            votes_required = (window_size // 2) + 1
        votes_required = max(1, min(window_size, int(votes_required)))

        window_votes_by_frame: List[Optional[int]] = [None] * len(success_values)
        window_pass_by_frame: List[Optional[bool]] = [None] * len(success_values)
        trigger_window = None
        for idx in range(window_size - 1, len(success_values)):
            start_idx = idx - window_size + 1
            window_mask = above_threshold[start_idx : idx + 1]
            votes = sum(1 for passed in window_mask if passed)
            window_votes_by_frame[idx] = int(votes)
            passed = votes >= votes_required
            window_pass_by_frame[idx] = bool(passed)
            if passed and trigger_window is None:
                trigger_window = {
                    "start_index": int(start_idx),
                    "end_index": int(idx),
                    "values": success_values[start_idx : idx + 1],
                    "above_threshold": window_mask,
                    "votes": int(votes),
                    "votes_required": int(votes_required),
                }
                base["done"] = True
                base["done_index"] = int(idx)

        base["success_window_size"] = int(window_size)
        base["success_votes_required"] = int(votes_required)
        base["window_votes_by_frame"] = window_votes_by_frame
        base["window_pass_by_frame"] = window_pass_by_frame
        base["trigger_window"] = trigger_window
        return base

    @staticmethod
    def _find_done_index(success: Sequence[float], shaping: RewardShapingConfig) -> Optional[int]:
        result = RewardService._compute_success_detection(success, shaping)
        done_index = result.get("done_index")
        if done_index is None:
            return None
        return int(done_index)

    @staticmethod
    def _compute_decision_level_view(
        req: RewardRequest,
        progress: Sequence[float],
        success: Sequence[float],
        rewards: Sequence[float],
        done_index: Optional[int] = None,
    ) -> Dict[str, Any]:
        if not req.decision_indices:
            return {}

        indices = [int(i) for i in req.decision_indices]
        max_idx = len(progress) - 1
        if any(i < 0 or i > max_idx for i in indices):
            raise ValueError(
                f"decision_indices out of range: valid=[0, {max_idx}] got={indices}"
            )
        if any(indices[idx] >= indices[idx + 1] for idx in range(len(indices) - 1)):
            raise ValueError(f"decision_indices must be strictly increasing: got={indices}")

        terminal_frame_exclusive = len(rewards)
        if done_index is not None:
            if done_index < 0 or done_index > max_idx:
                raise ValueError(
                    f"done_index out of range: valid=[0, {max_idx}] got={done_index}"
                )
            terminal_frame_exclusive = min(len(rewards), int(done_index) + 1)

        decision_progress = [float(progress[i]) for i in indices]
        decision_success = [float(success[i]) for i in indices]
        decision_rewards: List[float] = []
        for idx, start in enumerate(indices):
            next_start = indices[idx + 1] if idx + 1 < len(indices) else terminal_frame_exclusive
            chunk_end = min(int(next_start), terminal_frame_exclusive)
            if start >= chunk_end:
                decision_rewards.append(0.0)
                continue
            decision_rewards.append(
                float(sum(float(rewards[frame_idx]) for frame_idx in range(start, chunk_end)))
            )
        return {
            "decision_indices": indices,
            "progress": decision_progress,
            "success": decision_success,
            "reward": decision_rewards,
        }

    def _parse_payload(self, payload: Dict[str, Any], request_id: str) -> RewardRequest:
        instruction = str(
            payload.get("instruction")
            or payload.get("task")
            or payload.get("task_description")
            or ""
        ).strip()
        if not instruction:
            raise ValueError("Missing instruction/task/task_description")

        shaping = RewardShapingConfig.from_payload(payload.get("shaping"), self.default_shaping)
        metadata = dict(payload.get("metadata") or {})

        payload = dict(payload)
        video_path = payload.get("video_path")
        if video_path:
            video_path = str(local_rollout_path(video_path, kind="file"))
            payload["video_path"] = video_path

        trajectory_dir = payload.get("trajectory_dir")
        if trajectory_dir:
            trajectory_dir = str(rollout_tree(trajectory_dir))
            payload["trajectory_dir"] = trajectory_dir

        frame_paths, frames_array = self._materialize_inputs(
            request_id=request_id,
            payload=payload,
        )

        frame_timestamps = payload.get("frame_timestamps") or []
        if frame_timestamps:
            frame_timestamps = _safe_float_list(frame_timestamps, "frame_timestamps")

        decision_indices = [int(i) for i in payload.get("decision_indices", [])]

        req = RewardRequest(
            request_id=request_id,
            instruction=instruction,
            frame_paths=frame_paths,
            frames_array=frames_array,
            frame_timestamps=frame_timestamps,
            video_path=video_path,
            trajectory_dir=trajectory_dir,
            image_key=str(payload.get("image_key") or self.default_image_key),
            decision_indices=decision_indices,
            episode_id=payload.get("episode_id"),
            metadata=metadata,
            shaping=shaping,
        )
        if frame_timestamps and len(frame_timestamps) != req.num_frames:
            raise ValueError(
                f"frame_timestamps length mismatch: frames={req.num_frames} timestamps={len(frame_timestamps)}"
            )
        if req.video_path is None and not req.frame_paths and req.frames_array is None:
            raise ValueError("Request must include one of: frame_paths, frames, frames_b64, trajectory_dir, video_path")
        return req

    @staticmethod
    def _load_traj_dir_frames_array(traj_dir: Path, image_key: str) -> np.ndarray:
        frames = load_traj_image_sequence(traj_dir, image_key, mmap_mode="r")
        if int(frames.shape[0]) <= 0:
            raise ValueError(f"trajectory_dir contains zero frames for image_key={image_key}: {traj_dir}")
        return _validate_hwc_uint8_frames_array(np.transpose(np.asarray(frames, dtype=np.uint8), (0, 2, 3, 1)))

    def _materialize_backend_frame_paths_if_needed(self, req: RewardRequest, job_dir: Path) -> None:
        if req.frames_array is None or req.frame_paths:
            return
        if not isinstance(self.backend, (CommandRewardBackend, HTTPProxyRewardBackend)):
            return
        req.frame_paths = _materialize_frames_array_to_png_paths(req.frames_array, job_dir / "backend_frames")

    def _materialize_inputs(self, request_id: str, payload: Dict[str, Any]) -> tuple[List[str], Optional[np.ndarray]]:
        if payload.get("frame_paths"):
            return _resolve_frame_paths(payload["frame_paths"]), None

        if payload.get("trajectory_dir"):
            traj_dir = rollout_tree(payload["trajectory_dir"])
            image_key = str(payload.get("image_key") or self.default_image_key)
            return [], self._load_traj_dir_frames_array(traj_dir, image_key)

        frames = payload.get("frames")
        frames_b64 = payload.get("frames_b64")
        if frames is None and frames_b64 is None:
            return [], None

        if frames is not None:
            return [], _inline_frames_to_hwc_uint8_array(_ensure_list(frames))

        return [], _inline_frames_to_hwc_uint8_array(_ensure_list(frames_b64))

    def submit(self, payload: Dict[str, Any]) -> RewardJob:
        request_id = str(payload.get("request_id") or f"reward_{uuid.uuid4().hex[:12]}")
        job_dir = self._job_dir(request_id)
        if job_dir.exists():
            raise FileExistsError(f"request_id already exists: {request_id}")
        job_dir.mkdir(parents=True, exist_ok=False)
        try:
            req = self._parse_payload(payload, request_id=request_id)
            self._materialize_backend_frame_paths_if_needed(req, job_dir)
        except Exception:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise

        manifest = {
            "request_id": req.request_id,
            "instruction": req.instruction,
            "frame_paths": req.frame_paths,
            "frames_array_shape": None if req.frames_array is None else [int(v) for v in req.frames_array.shape],
            "frame_timestamps": req.frame_timestamps,
            "video_path": req.video_path,
            "trajectory_dir": req.trajectory_dir,
            "image_key": req.image_key,
            "decision_indices": req.decision_indices,
            "episode_id": req.episode_id,
            "metadata": req.metadata,
            "shaping": asdict(req.shaping),
        }
        manifest_path = job_dir / "request.json"
        manifest_path.write_text(json.dumps(manifest, default=_json_default, indent=2), encoding="utf-8")

        result_path = job_dir / "result.json"
        error_path = job_dir / "error.json"
        job = RewardJob(
            request_id=req.request_id,
            status="pending",
            created_at=time.time(),
            request_manifest_path=str(manifest_path),
            result_path=str(result_path),
            error_path=str(error_path),
            backend=getattr(self.backend, "name", type(self.backend).__name__),
            instruction=req.instruction,
            num_frames=req.num_frames,
            episode_id=req.episode_id,
        )
        with self.jobs_lock:
            self.jobs[req.request_id] = job

        self.queue.put(req)
        return job

    def score_sync(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        job = self.submit(payload)
        while True:
            current = self.get_job(job.request_id)
            if current["status"] in {"completed", "failed"}:
                if current["status"] == "failed":
                    raise RuntimeError(current.get("error") or "reward job failed")
                return current["result"]
            time.sleep(0.05)

    def get_job(self, request_id: str) -> Dict[str, Any]:
        with self.jobs_lock:
            if request_id not in self.jobs:
                raise KeyError(request_id)
            job = self.jobs[request_id]
            snapshot = asdict(job)

        result = None
        if job.status == "completed" and Path(job.result_path).exists():
            result = json.loads(Path(job.result_path).read_text(encoding="utf-8"))
        return {
            **snapshot,
            "queue_size": self.queue.qsize(),
            "result": result,
        }

    def list_jobs(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self.jobs_lock:
            jobs = sorted(self.jobs.values(), key=lambda j: j.created_at, reverse=True)
            jobs = jobs[: max(1, int(limit))]
            return [asdict(job) for job in jobs]

    def health(self) -> Dict[str, Any]:
        with self.jobs_lock:
            status_counts: Dict[str, int] = {}
            for job in self.jobs.values():
                status_counts[job.status] = status_counts.get(job.status, 0) + 1
        return {
            "status": "ok",
            "backend": getattr(self.backend, "name", type(self.backend).__name__),
            "queue_size": self.queue.qsize(),
            "num_workers": self.num_workers,
            "job_count": int(sum(status_counts.values())),
            "status_counts": status_counts,
            "result_root": str(self.result_root),
        }


class RewardServerApp:
    def __init__(self, service: RewardService):
        if Flask is None:
            raise ImportError("flask is required to run RewardServerApp")
        self.service = service
        self.app = Flask(__name__)
        self._register_routes()

    @staticmethod
    def _parse_request_payload() -> Dict[str, Any]:
        content_type = request.headers.get("Content-Type", "")
        if "application/octet-stream" in content_type:
            data = request.get_data(cache=False)
            payload = msgpack.unpackb(data, raw=False, strict_map_key=False)
            if not isinstance(payload, dict):
                raise ValueError("msgpack payload must decode to a dict")
            return payload
        payload = request.get_json(silent=False)
        if not isinstance(payload, dict):
            raise ValueError("JSON payload must be an object")
        return payload

    def _register_routes(self) -> None:
        self.app.route("/submit", methods=["POST"])(self.handle_submit)
        self.app.route("/score_sync", methods=["POST"])(self.handle_score_sync)
        self.app.route("/status/<request_id>", methods=["GET"])(self.handle_status)
        self.app.route("/result/<request_id>", methods=["GET"])(self.handle_result)
        self.app.route("/jobs", methods=["GET"])(self.handle_jobs)
        self.app.route("/health", methods=["GET"])(self.handle_health)

    def handle_submit(self) -> Response:
        try:
            payload = self._parse_request_payload()
            job = self.service.submit(payload)
            return _json_response(
                {
                    "status": "accepted",
                    "request_id": job.request_id,
                    "job": asdict(job),
                },
                status=202,
            )
        except RolloutPathError:
            return rollout_path_error_response()
        except FileExistsError as exc:
            logger.warning(f"[reward_server] duplicate submission: {exc}")
            return _json_response({"status": "error", "message": "Request already exists"}, status=409)
        except Exception as exc:
            logger.exception(f"[reward_server] submit failed: {exc}")
            return _json_response({"status": "error", "message": "Reward submission failed"}, status=400)

    def handle_score_sync(self) -> Response:
        try:
            payload = self._parse_request_payload()
            result = self.service.score_sync(payload)
            return _json_response({"status": "completed", "result": result}, status=200)
        except RolloutPathError:
            return rollout_path_error_response()
        except Exception as exc:
            logger.exception(f"[reward_server] score_sync failed: {exc}")
            return _json_response({"status": "error", "message": "Reward scoring failed"}, status=400)

    def handle_status(self, request_id: str) -> Response:
        try:
            job = self.service.get_job(request_id)
            job.pop("result", None)
            return _json_response({"status": "ok", "job": job}, status=200)
        except KeyError:
            return _json_response({"status": "error", "message": "unknown request_id"}, status=404)

    def handle_result(self, request_id: str) -> Response:
        try:
            job = self.service.get_job(request_id)
            if job["status"] == "completed":
                return _json_response({"status": "completed", "job": job}, status=200)
            if job["status"] == "failed":
                return _json_response({"status": "failed", "job": job}, status=200)
            return _json_response({"status": job["status"], "job": job}, status=202)
        except KeyError:
            return _json_response({"status": "error", "message": "unknown request_id"}, status=404)

    def handle_jobs(self) -> Response:
        limit = int(request.args.get("limit", 100))
        return _json_response({"status": "ok", "jobs": self.service.list_jobs(limit=limit)}, status=200)

    def handle_health(self) -> Response:
        return _json_response(self.service.health(), status=200)


def build_backend(args: argparse.Namespace) -> RewardBackend:
    backend = str(args.backend).strip().lower()
    if backend == "mock":
        return MockRewardBackend()
    if backend == "command":
        return CommandRewardBackend(
            command_template=args.backend_command,
            timeout_sec=args.backend_timeout_sec,
            use_stdout_json=bool(args.command_stdout_json),
        )
    if backend == "http_proxy":
        return HTTPProxyRewardBackend(
            base_url=args.http_backend_url,
            endpoint=args.http_backend_endpoint,
            timeout_sec=args.backend_timeout_sec,
            progress_field=args.http_progress_field,
            success_field=args.http_success_field,
        )
    if backend == "robometer_eval":
        return RobometerEvalBackend(
            base_url=args.robometer_eval_url,
            endpoint=args.robometer_eval_endpoint,
            timeout_sec=args.backend_timeout_sec,
            frame_fps=args.robometer_frame_fps,
            ffmpeg_bin=args.robometer_ffmpeg_bin,
            use_frame_steps=bool(args.robometer_use_frame_steps),
            max_frames_per_request=int(args.robometer_max_frames_per_request),
        )
    raise ValueError(f"Unsupported backend: {args.backend}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Asynchronous reward-model server")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=9100)
    parser.add_argument(
        "--backend",
        type=str,
        default="mock",
        choices=["mock", "command", "http_proxy", "robometer_eval"],
    )
    parser.add_argument("--result_root", type=str, default="./reward_jobs")
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--default_image_key", type=str, default="primary_image_crop")

    parser.add_argument("--backend_timeout_sec", type=float, default=300.0)
    parser.add_argument(
        "--backend_command",
        type=str,
        default="",
        help=(
            "Command template for the command backend. Supported placeholders: "
            "{request_id}, {request_path}, {result_path}, {job_dir}"
        ),
    )
    parser.add_argument("--command_stdout_json", action="store_true")
    parser.add_argument("--http_backend_url", type=str, default="")
    parser.add_argument(
        "--http_backend_endpoint",
        type=str,
        default="/evaluate",
        help="Relative endpoint used by the http_proxy backend",
    )
    parser.add_argument(
        "--http_progress_field",
        type=str,
        default="progress",
        help="Dotted response field for progress, e.g. result.progress",
    )
    parser.add_argument(
        "--http_success_field",
        type=str,
        default="success",
        help="Dotted response field for success score, e.g. result.success",
    )
    parser.add_argument("--robometer_eval_url", type=str, default="")
    parser.add_argument("--robometer_eval_endpoint", type=str, default="/evaluate_batch_npy")
    parser.add_argument("--robometer_frame_fps", type=float, default=4.0)
    parser.add_argument("--robometer_ffmpeg_bin", type=str, default="ffmpeg")
    parser.add_argument("--robometer_use_frame_steps", action="store_true")
    parser.add_argument(
        "--robometer_max_frames_per_request",
        type=int,
        default=0,
        help="Maximum number of frames to send to Robometer in one request; 0 disables chunking",
    )

    parser.add_argument(
        "--reward_mode",
        type=str,
        default="delta_progress",
        choices=["delta_progress", "progress"],
    )
    parser.add_argument("--reward_scale", type=float, default=1.0)
    parser.add_argument("--initial_progress", type=float, default=0.0)
    parser.add_argument("--clip_min", type=float, default=None)
    parser.add_argument("--clip_max", type=float, default=None)
    parser.add_argument("--success_threshold", type=float, default=0.8)
    parser.add_argument("--min_success_frames", type=int, default=1)
    parser.add_argument(
        "--success_detection_mode",
        type=str,
        default="consecutive",
        choices=["consecutive", "window_majority"],
    )
    parser.add_argument("--success_window_size", type=int, default=2)
    parser.add_argument("--success_votes_required", type=int, default=None)
    parser.add_argument("--success_bonus", type=float, default=0.0)
    parser.add_argument("--failure_penalty", type=float, default=0.0)
    parser.add_argument("--done_on_success", dest="done_on_success", action="store_true")
    parser.add_argument("--no_done_on_success", dest="done_on_success", action="store_false")
    parser.set_defaults(done_on_success=True)
    return parser.parse_args()


def main() -> None:
    if Flask is None:
        raise ImportError("flask is required to run reward_server.py")
    args = parse_args()

    backend = build_backend(args)
    shaping = RewardShapingConfig(
        reward_mode=args.reward_mode,
        reward_scale=args.reward_scale,
        initial_progress=args.initial_progress,
        clip_min=args.clip_min,
        clip_max=args.clip_max,
        success_threshold=args.success_threshold,
        min_success_frames=args.min_success_frames,
        success_detection_mode=args.success_detection_mode,
        success_window_size=args.success_window_size,
        success_votes_required=args.success_votes_required,
        success_bonus=args.success_bonus,
        failure_penalty=args.failure_penalty,
        done_on_success=bool(args.done_on_success),
    )

    service = RewardService(
        backend=backend,
        result_root=args.result_root,
        default_image_key=args.default_image_key,
        num_workers=args.num_workers,
        default_shaping=shaping,
    )
    app = RewardServerApp(service)
    logger.info(
        f"Starting reward server on {args.host}:{args.port} "
        f"backend={getattr(backend, 'name', type(backend).__name__)} "
        f"result_root={service.result_root}"
    )
    app.app.run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
