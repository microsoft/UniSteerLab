from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import msgpack
import numpy as np
import requests
from flask import Flask, Response, request
from loguru import logger
from omegaconf import OmegaConf
from werkzeug.serving import make_server

from src.tool.inference_server import InferenceServer
from src.tool.recap_reward import RECAP_VALUE_BACKEND, validate_recap_reward_sidecar


class _HttpServerThread:
    def __init__(self, app: Flask, *, host: str, port: int):
        self._server = make_server(host, int(port), app)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._server.shutdown()
        self._thread.join(timeout=5.0)


def _json_response(payload: Dict[str, Any], status: int = 200) -> Response:
    return Response(
        response=json.dumps(payload),
        status=status,
        mimetype="application/json",
    )


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _start_mock_reward_server(cfg: Any, captured: List[Dict[str, Any]]) -> _HttpServerThread:
    app = Flask("mock_reward_server")
    reward_per_decision = float(_cfg_get(cfg, "reward_per_decision", -1.0))

    @app.route("/score_sync", methods=["POST"])
    def score_sync() -> Response:
        payload = request.get_json(force=True, silent=False) or {}
        decision_indices = [int(v) for v in payload.get("decision_indices", [])]
        if not decision_indices:
            return _json_response({"status": "error", "message": "missing decision_indices"}, status=400)
        if not payload.get("trajectory_dir"):
            return _json_response({"status": "error", "message": "missing trajectory_dir"}, status=400)
        if not payload.get("image_key"):
            return _json_response({"status": "error", "message": "missing image_key"}, status=400)

        captured.append(dict(payload))
        rewards = [reward_per_decision for _ in decision_indices]
        result = {
            "decision_scores": {
                "decision_indices": decision_indices,
                "reward": rewards,
                "progress": [0.0 for _ in decision_indices],
                "success": [False for _ in decision_indices],
            },
            "summary": {
                "reward_sum": float(sum(rewards)),
                "done": False,
                "done_index": None,
            },
        }
        return _json_response({"status": "completed", "result": result})

    return _HttpServerThread(
        app,
        host=str(_cfg_get(cfg, "host", "127.0.0.1")),
        port=int(_cfg_get(cfg, "port", 0)),
    )


def _start_mock_unisteer_train_server(captured: List[Dict[str, Any]], cfg: Any) -> _HttpServerThread:
    app = Flask("mock_unisteer_train_server")

    @app.route("/rollout_complete", methods=["POST"])
    def rollout_complete() -> Response:
        payload = request.get_json(force=True, silent=False) or {}
        captured.append(dict(payload))
        return _json_response({"status": "accepted", "request_id": payload.get("request_id", "unknown")}, status=202)

    return _HttpServerThread(
        app,
        host=str(_cfg_get(cfg, "host", "127.0.0.1")),
        port=int(_cfg_get(cfg, "port", 0)),
    )


def _make_is_human_flags(num_frames: int) -> np.ndarray:
    if int(num_frames) < 6:
        raise ValueError(f"num_frames must be >= 6 for mixed model/human/model smoke, got {num_frames}")
    flags = np.zeros(int(num_frames), dtype=bool)
    human_start = max(2, int(num_frames) // 3)
    human_end = min(int(num_frames) - 2, human_start + max(2, int(num_frames) // 3))
    flags[human_start:human_end] = True
    return flags


def _write_synthetic_rollout(cfg: Any) -> Path:
    seed = int(_cfg_get(cfg, "seed", 0))
    rng = np.random.default_rng(seed)
    output_root = Path(str(_cfg_get(cfg, "output_dir", "/tmp/unisteer_pipeline_smoke"))).expanduser()
    rollout_dir = output_root / f"rollout_smoke_{int(time.time() * 1000)}"
    traj_dir = rollout_dir / "traj_000"
    traj_dir.mkdir(parents=True, exist_ok=False)

    num_frames = int(_cfg_get(cfg, "num_frames", 8))
    image_shape = [int(v) for v in list(_cfg_get(cfg, "image_shape", [3, 224, 224]))]
    action_dim = int(_cfg_get(cfg, "action_dim", 7))
    proprio_dim = int(_cfg_get(cfg, "proprio_dim", 7))
    noise_action_dim = int(_cfg_get(cfg, "noise_action_dim", 32))
    task_instruction = str(_cfg_get(cfg, "task_instruction", "debug task"))
    rollout_success = bool(_cfg_get(cfg, "rollout_success", False))

    primary = rng.integers(0, 256, size=(num_frames, *image_shape), dtype=np.uint8)
    wrist = rng.integers(0, 256, size=(num_frames, *image_shape), dtype=np.uint8)
    proprio = rng.normal(size=(num_frames, proprio_dim)).astype(np.float32)
    action = rng.normal(size=(num_frames, action_dim)).astype(np.float32)
    is_human = _make_is_human_flags(num_frames)

    np.save(traj_dir / "primary.npy", primary)
    np.save(traj_dir / "wrist.npy", wrist)
    np.save(traj_dir / "left_arm_poseuler_arm.npy", proprio)
    np.save(traj_dir / "action.npy", action)
    np.save(traj_dir / "gripper_ctrl_smooth.npy", rng.normal(size=(num_frames, 1)).astype(np.float32))
    np.save(traj_dir / "is_human.npy", is_human)

    (traj_dir / "task_instruction.txt").write_text(task_instruction, encoding="utf-8")
    (traj_dir / "meta.json").write_text(
        json.dumps(
            {
                "success": rollout_success,
                "human_collect": False,
                "is_reset": False,
                "num_primary_saved": num_frames,
                "num_wrist_saved": num_frames,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    model_steps = []
    for step_index in np.flatnonzero(~is_human):
        model_steps.append(
            {
                "step_index": int(step_index),
                "state": rng.normal(size=(2055, 1)).astype(np.float32).tolist(),
                "noise_action": rng.normal(size=(noise_action_dim,)).astype(np.float32).tolist(),
            }
        )
    episode = {
        "request_id": "synthetic_dsrl_episode",
        "task_description": task_instruction,
        "decision_indices": [int(step["step_index"]) for step in model_steps],
        "steps": model_steps,
    }
    (traj_dir / "dsrl_episode.msgpack").write_bytes(msgpack.packb(episode, use_bin_type=True))
    return rollout_dir


def _make_inference_shell(*, cfg: Any, reward_server_url: str | None, unisteer_train_server_url: str):
    server = object.__new__(InferenceServer)
    server.rollout_upload_uri_prefix = None
    server.rollout_train_dir_prefix = None
    server.scp_enabled = False
    server.scp_train_target = None
    server.scp_rollout_dir_prefix = None
    server.cfg = SimpleNamespace(
        horizon_steps=50,
        data=SimpleNamespace(
            finetune=SimpleNamespace(
                image_key=str(_cfg_get(cfg, "image_key", "primary")),
                wrist_key=str(_cfg_get(cfg, "wrist_key", "wrist")),
                extension="jpg",
                action_future_size=50,
                min_valid_action=2,
                min_valid_state=1,
            )
        ),
    )
    server.unisteer_train_server_url = str(unisteer_train_server_url)
    server.awr_train_server_url = None
    server.reward_server_url = None if reward_server_url is None else str(reward_server_url)
    dsrl_cfg = _cfg_get(cfg, "dsrl", {})
    dsrl_server_cfg = _cfg_get(cfg, "dsrl_server", {})
    server.unisteer_reward_backend = str(_cfg_get(dsrl_server_cfg, "reward_backend", "reward_server"))
    server.dsrl_reward_timeout_sec = 10.0
    server.dsrl_image_key = str(_cfg_get(cfg, "image_key", "primary"))
    server.dsrl_image_extension = "jpg"
    server.dsrl_human_rl_decision_stride = int(_cfg_get(cfg, "human_rl_decision_stride", 2))
    server.dsrl_reward_shaping = dict(OmegaConf.to_container(_cfg_get(cfg, "reward_shaping", {}), resolve=True))
    server.recap_progress_scale = float(_cfg_get(dsrl_server_cfg, "recap_progress_scale"))
    server.recap_max_chunks = int(_cfg_get(dsrl_server_cfg, "recap_max_chunks"))
    discount_horizon = int(_cfg_get(dsrl_server_cfg, "discount_horizon_steps"))
    server.recap_discount = float(float(_cfg_get(dsrl_cfg, "discount")) ** discount_horizon)
    server.dsrl_reset_penalty = -1.0
    server.rollout_requests = {}
    server._rollout_lock = threading.Lock()

    def callback(request_id: str, trajectory_dir: str, meta: Dict[str, Any]) -> None:
        meta_payload = meta.get("meta", {}) if isinstance(meta.get("meta"), dict) else {}
        if not bool(meta_payload.get("dsrl_training", False)):
            raise RuntimeError(f"Expected UniSteer/DSRL training payload, got meta={meta_payload}")
        payload = {
            "request_id": request_id,
            "trajectory_dir": trajectory_dir,
            "num_trajectories": int(meta.get("num_trajectories", 0)),
            "success": bool(meta_payload.get("success", meta.get("status") == "completed")),
            "model_trajectory_dirs": meta_payload.get("dsrl_model_trajectory_dirs", []),
            "human_trajectory_dirs": meta_payload.get("dsrl_human_trajectory_dirs", []),
            "meta": meta,
        }
        response = requests.post(
            f"{server.unisteer_train_server_url.rstrip('/')}/rollout_complete",
            json=payload,
            timeout=10,
        )
        if response.status_code not in (200, 202):
            raise RuntimeError(f"mock unisteer train server failed: {response.status_code} {response.text}")

    server._rollout_callback = callback
    return server


def _assert_recap_value_reward_sidecar(
    reward_path: Path,
    *,
    expect_success: bool,
) -> None:
    reward_payload = json.loads(reward_path.read_text(encoding="utf-8"))
    summary = reward_payload.get("summary") or {}
    decision_scores = reward_payload.get("decision_scores") or {}
    rewards = decision_scores.get("reward")
    if summary.get("backend") != RECAP_VALUE_BACKEND:
        raise AssertionError(f"expected {RECAP_VALUE_BACKEND} reward backend in {reward_path}, got {summary}")
    if bool(summary.get("success")) != bool(expect_success):
        raise AssertionError(f"unexpected ReCAP success flag in {reward_path}: {summary}")
    if not isinstance(rewards, list) or not rewards:
        raise AssertionError(f"missing ReCAP rewards in {reward_path}")
    validate_recap_reward_sidecar(
        summary=summary,
        decision_scores=decision_scores,
        success=expect_success,
        num_chunks=len(rewards),
    )
    expected_last = 0.0 if expect_success else -1.0
    if abs(float(rewards[-1]) - expected_last) > 1e-6:
        raise AssertionError(f"unexpected ReCAP terminal reward in {reward_path}: {rewards[-1]} vs {expected_last}")


def _assert_smoke_outputs(
    *,
    rollout_dir: Path,
    reward_requests: List[Dict[str, Any]],
    train_requests: List[Dict[str, Any]],
    cfg: Any,
) -> None:
    dsrl_server_cfg = _cfg_get(cfg, "dsrl_server", {})
    reward_backend = str(_cfg_get(dsrl_server_cfg, "reward_backend", "reward_server"))
    if reward_backend == "reward_server" and not reward_requests:
        raise AssertionError("reward server received no requests")
    if reward_backend == RECAP_VALUE_BACKEND and reward_requests:
        raise AssertionError(f"recap_value smoke should not call reward server, got {len(reward_requests)} requests")
    if len(train_requests) != 1:
        raise AssertionError(f"expected exactly one train callback, got {len(train_requests)}")

    train_payload = train_requests[0]
    model_dirs = [Path(path) for path in train_payload.get("model_trajectory_dirs", [])]
    human_dirs = [Path(path) for path in train_payload.get("human_trajectory_dirs", [])]
    if len(model_dirs) != 2:
        raise AssertionError(f"expected two model segments, got {model_dirs}")
    if len(human_dirs) != 1:
        raise AssertionError(f"expected one human segment, got {human_dirs}")

    for model_dir in model_dirs:
        reward_path = model_dir / "dsrl_reward_result.json"
        episode_path = model_dir / "dsrl_episode.msgpack"
        if not reward_path.is_file():
            raise AssertionError(f"missing model reward sidecar: {reward_path}")
        if not episode_path.is_file():
            raise AssertionError(f"missing model episode sidecar: {episode_path}")
        episode = msgpack.unpackb(episode_path.read_bytes(), raw=False)
        steps = episode.get("steps")
        if not isinstance(steps, list) or not steps:
            raise AssertionError(f"model episode has no steps: {episode_path}")
        for step in steps:
            if "state" not in step or "noise_action" not in step:
                raise AssertionError(f"model step missing state/noise_action in {episode_path}")
        if reward_backend == RECAP_VALUE_BACKEND:
            _assert_recap_value_reward_sidecar(
                reward_path,
                expect_success=False,
            )

    for human_dir in human_dirs:
        reward_path = human_dir / "dsrl_reward_result.json"
        meta_path = human_dir / "meta.json"
        if not reward_path.is_file():
            raise AssertionError(f"missing human reward sidecar: {reward_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not bool(meta.get("human_collect", False)):
            raise AssertionError(f"human segment meta did not preserve human_collect=true: {meta_path}")
        if reward_backend == RECAP_VALUE_BACKEND:
            _assert_recap_value_reward_sidecar(
                reward_path,
                expect_success=True,
            )

    if not (rollout_dir / ".dsrl_segments").is_dir():
        raise AssertionError(f"missing .dsrl_segments output under {rollout_dir}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke-test UniSteer infer-side reward/routing closure with synthetic rollout data.")
    parser.add_argument("--config", type=str, default="config/debug_unisteer_pipeline_smoke.yaml")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    cfg = OmegaConf.load(str(Path(args.config).expanduser().resolve()))

    reward_requests: List[Dict[str, Any]] = []
    train_requests: List[Dict[str, Any]] = []
    reward_backend = str(_cfg_get(_cfg_get(cfg, "dsrl_server", {}), "reward_backend", "reward_server"))
    reward_server = None
    if reward_backend == "reward_server":
        reward_server = _start_mock_reward_server(cfg.reward_server, reward_requests)
    train_server = _start_mock_unisteer_train_server(train_requests, cfg.unisteer_train_server)

    if reward_server is not None:
        reward_server.start()
    train_server.start()
    try:
        rollout_dir = _write_synthetic_rollout(cfg)
        logger.info(f"[unisteer_smoke] synthetic rollout: {rollout_dir}")

        inference_server = _make_inference_shell(
            cfg=cfg,
            reward_server_url=None if reward_server is None else reward_server.url,
            unisteer_train_server_url=train_server.url,
        )
        app = Flask("synthetic_inference_request")
        payload = {
            "request_id": "synthetic_unisteer_smoke",
            "trajectory_dir": str(rollout_dir),
            "success": bool(_cfg_get(cfg, "rollout_success", False)),
            "num_trajectories": 1,
        }
        with app.test_request_context("/rollout_complete", method="POST", json=payload):
            response = inference_server.handle_rollout_complete()
            if response.status_code != 200:
                raise RuntimeError(response.get_data(as_text=True))

        _assert_smoke_outputs(
            rollout_dir=rollout_dir,
            reward_requests=reward_requests,
            train_requests=train_requests,
            cfg=cfg,
        )
        logger.info(
            "[unisteer_smoke] ok | "
            f"reward_backend={reward_backend} "
            f"reward_requests={len(reward_requests)} "
            f"model_dirs={len(train_requests[0]['model_trajectory_dirs'])} "
            f"human_dirs={len(train_requests[0]['human_trajectory_dirs'])}"
        )
        print(
            json.dumps(
                {
                    "status": "ok",
                    "rollout_dir": str(rollout_dir),
                    "reward_backend": reward_backend,
                    "reward_requests": len(reward_requests),
                    "train_payload": train_requests[0],
                },
                indent=2,
            )
        )
    finally:
        if reward_server is not None:
            reward_server.stop()
        train_server.stop()


if __name__ == "__main__":
    main()
