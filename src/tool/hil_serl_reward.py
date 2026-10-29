from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests


def build_hil_serl_reward_shaping(
    *,
    success_threshold: float,
    min_success_frames: int,
    success_detection_mode: str,
    success_window_size: int,
    success_votes_required: Optional[int],
    done_on_success: bool,
) -> Dict[str, Any]:
    shaping: Dict[str, Any] = {
        "reward_mode": "delta_progress",
        "success_threshold": float(success_threshold),
        "min_success_frames": int(min_success_frames),
        "success_detection_mode": str(success_detection_mode),
        "success_window_size": int(success_window_size),
        "done_on_success": bool(done_on_success),
    }
    if success_votes_required is not None:
        shaping["success_votes_required"] = int(success_votes_required)
    return shaping


def compute_hil_serl_success_detection_from_progress(
    *,
    progress_scores: List[float],
    threshold: float,
    detection_mode: str,
    min_success_frames: int,
    success_window_size: int,
    success_votes_required: Optional[int],
    done_on_success: bool,
) -> Dict[str, Any]:
    success_values = [float(value) for value in progress_scores]
    above_threshold = [value >= float(threshold) for value in success_values]
    result: Dict[str, Any] = {
        "done_on_success": bool(done_on_success),
        "mode": str(detection_mode),
        "threshold": float(threshold),
        "done": False,
        "done_index": None,
        "above_threshold": above_threshold,
        "success_source": "progress",
    }
    if not done_on_success:
        return result

    if detection_mode == "consecutive":
        required = max(1, int(min_success_frames))
        streak_by_frame: List[int] = []
        streak = 0
        trigger_window = None
        for idx, passed in enumerate(above_threshold):
            if passed:
                streak += 1
            else:
                streak = 0
            streak_by_frame.append(int(streak))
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
                result["done"] = True
                result["done_index"] = int(idx)
        result["required_consecutive_frames"] = int(required)
        result["streak_by_frame"] = streak_by_frame
        result["trigger_window"] = trigger_window
        return result

    if detection_mode != "window_majority":
        raise ValueError(f"Unsupported HIL-SERL success_detection_mode: {detection_mode}")

    window_size = max(1, int(success_window_size))
    votes_required = success_votes_required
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
            result["done"] = True
            result["done_index"] = int(idx)

    result["success_window_size"] = int(window_size)
    result["success_votes_required"] = int(votes_required)
    result["window_votes_by_frame"] = window_votes_by_frame
    result["window_pass_by_frame"] = window_pass_by_frame
    result["trigger_window"] = trigger_window
    return result


def rewrite_hil_serl_success_from_progress(
    reward_result: Dict[str, Any],
    *,
    default_success_threshold: float,
    default_min_success_frames: int,
    default_success_detection_mode: str,
    default_success_window_size: int,
    default_success_votes_required: Optional[int],
    default_done_on_success: bool,
) -> None:
    frame_scores = reward_result.get("frame_scores")
    if not isinstance(frame_scores, dict):
        raise ValueError("HIL-SERL reward result missing frame_scores")

    progress_scores = frame_scores.get("progress")
    if not isinstance(progress_scores, list) or not progress_scores:
        raise ValueError("HIL-SERL reward result missing non-empty frame_scores.progress")

    shaping = reward_result.get("shaping")
    if not isinstance(shaping, dict):
        raise ValueError("HIL-SERL reward result missing shaping config")

    detection_mode = str(shaping.get("success_detection_mode", default_success_detection_mode))
    threshold = float(shaping.get("success_threshold", default_success_threshold))
    min_success_frames = int(shaping.get("min_success_frames", default_min_success_frames))
    success_window_size = int(shaping.get("success_window_size", default_success_window_size))
    success_votes_required = shaping.get("success_votes_required", default_success_votes_required)
    if success_votes_required in ("", 0):
        success_votes_required = None
    elif success_votes_required is not None:
        success_votes_required = int(success_votes_required)
    done_on_success = bool(shaping.get("done_on_success", default_done_on_success))

    success_detection = compute_hil_serl_success_detection_from_progress(
        progress_scores=[float(value) for value in progress_scores],
        threshold=float(threshold),
        detection_mode=detection_mode,
        min_success_frames=int(min_success_frames),
        success_window_size=int(success_window_size),
        success_votes_required=success_votes_required,
        done_on_success=bool(done_on_success),
    )

    frame_scores["success"] = [float(value) for value in progress_scores]
    reward_result["success_detection"] = success_detection

    summary = reward_result.setdefault("summary", {})
    summary["done"] = bool(success_detection["done"])
    summary["done_index"] = success_detection["done_index"]
    summary["success_source"] = "progress"
    summary.pop("forced_from_meta_success", None)
    summary.pop("forced_tail_steps", None)


def score_hil_serl_trajectory(
    *,
    reward_server_url: str,
    request_id: str,
    trajectory_dir: Path,
    instruction: str,
    image_key: str,
    timeout_sec: float,
    success_threshold: float,
    min_success_frames: int,
    success_detection_mode: str,
    success_window_size: int,
    success_votes_required: Optional[int],
    done_on_success: bool,
) -> Dict[str, Any]:
    if not reward_server_url:
        raise RuntimeError("reward_server_url is not configured for HIL-SERL reward scoring")

    payload = {
        "request_id": f"{request_id}_hil_serl_reward_{int(time.time() * 1000)}",
        "instruction": instruction,
        "trajectory_dir": str(trajectory_dir),
        "image_key": str(image_key),
        "shaping": build_hil_serl_reward_shaping(
            success_threshold=float(success_threshold),
            min_success_frames=int(min_success_frames),
            success_detection_mode=str(success_detection_mode),
            success_window_size=int(success_window_size),
            success_votes_required=success_votes_required,
            done_on_success=bool(done_on_success),
        ),
    }
    response = requests.post(
        f"{reward_server_url.rstrip('/')}/score_sync",
        json=payload,
        timeout=float(timeout_sec),
    )
    if response.status_code != 200:
        raise RuntimeError(f"reward_server /score_sync failed: {response.status_code} {response.text}")
    body = response.json()
    if body.get("status") not in {"completed", "ok"}:
        raise RuntimeError(f"reward_server returned unexpected status: {body}")
    result = body.get("result")
    if not isinstance(result, dict):
        raise RuntimeError(f"reward_server missing result payload: {body}")

    rewrite_hil_serl_success_from_progress(
        result,
        default_success_threshold=float(success_threshold),
        default_min_success_frames=int(min_success_frames),
        default_success_detection_mode=str(success_detection_mode),
        default_success_window_size=int(success_window_size),
        default_success_votes_required=success_votes_required,
        default_done_on_success=bool(done_on_success),
    )
    return result


def write_hil_serl_reward_sidecar(
    *,
    reward_server_url: str,
    request_id: str,
    trajectory_dir: Path,
    instruction: str,
    image_key: str,
    timeout_sec: float,
    success_threshold: float,
    min_success_frames: int,
    success_detection_mode: str,
    success_window_size: int,
    success_votes_required: Optional[int],
    done_on_success: bool,
    reward_sidecar_name: str,
) -> Dict[str, Any]:
    reward_result = score_hil_serl_trajectory(
        reward_server_url=reward_server_url,
        request_id=request_id,
        trajectory_dir=trajectory_dir,
        instruction=instruction,
        image_key=image_key,
        timeout_sec=float(timeout_sec),
        success_threshold=float(success_threshold),
        min_success_frames=int(min_success_frames),
        success_detection_mode=str(success_detection_mode),
        success_window_size=int(success_window_size),
        success_votes_required=success_votes_required,
        done_on_success=bool(done_on_success),
    )
    reward_path = trajectory_dir / str(reward_sidecar_name)
    reward_path.write_text(json.dumps(reward_result, indent=2), encoding="utf-8")
    summary = reward_result.get("summary") or {}
    return {
        "trajectory_dir": str(trajectory_dir),
        "reward_path": str(reward_path),
        "done_index": summary.get("done_index"),
        "success": bool(summary.get("done")),
        "success_source": str(summary.get("success_source", "unknown")),
    }
