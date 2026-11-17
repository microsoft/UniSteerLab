import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Optional, Dict, Any

import requests
from flask import Flask, request, Response
from loguru import logger
from omegaconf import OmegaConf, open_dict

from src.trainer.SFTTrainer import SFTTrainer
from src.trainer.online import build_online_trainer
from src.tool.rollout_security import RolloutPathError, rollout_path_error_response, rollout_paths, rollout_tree


def _map_local_to_uri(path: str, local_prefix: Optional[str], uri_prefix: Optional[str]) -> str:
    if not local_prefix or not uri_prefix:
        return path
    lp = str(local_prefix).rstrip("/") + "/"
    up = str(uri_prefix).rstrip("/") + "/"
    p = str(path)
    if p.startswith(lp):
        return up + p[len(lp):]
    return path


class TrainControlServer:
    def __init__(
        self,
        cfg,
        infer_server_url: Optional[str],
        ckpt_local_prefix: Optional[str],
        ckpt_uri_prefix: Optional[str],
        config_path: Optional[str] = None,
    ):
        self.cfg = cfg
        self.infer_server_url = infer_server_url.rstrip("/") if infer_server_url else None
        self.ckpt_local_prefix = ckpt_local_prefix
        self.ckpt_uri_prefix = ckpt_uri_prefix
        self.config_path = str(Path(config_path).resolve()) if config_path else None
        self.project_root = Path(__file__).resolve().parents[2]
        self.mode = str(self.cfg.get("mode", "online")).lower()
        self.use_multi_gpu_worker = self.mode == "online" and bool(self.cfg.get("multi_gpu", False))

        with open_dict(self.cfg):
            # If you want to start from realrl.init_ckpt by default (lux_debug behavior)
            if getattr(self.cfg, "resume_checkpoint_path", None) in (None, ""):
                realrl = getattr(self.cfg, "realrl", None)
                if realrl is not None and realrl.get("init_ckpt", ""):
                    self.cfg.resume_checkpoint_path = realrl.init_ckpt
                    self.cfg.resume_optimizer = False

        if self.use_multi_gpu_worker:
            self.trainer = None
        else:
            # IMPORTANT: train control server should be single-process; avoid torchrun launching multiple flask instances.
            with open_dict(self.cfg):
                self.cfg.multi_gpu = False
                self.cfg.gpu_id = int(getattr(self.cfg, "gpu_id", 0))
            self.trainer = build_online_trainer(self.cfg)

        self._lock = threading.Lock()
        self._busy = False
        self._last: Dict[str, Any] = {}

    def _train_online_multi_gpu(
        self,
        request_id: str,
        rollout_dir: str,
        human_traj_dirs: Optional[list[str]] = None,
        model_traj_dirs: Optional[list[str]] = None,
    ) -> str:
        if not self.config_path:
            raise RuntimeError("Missing config_path for multi-gpu worker launch")

        nproc_per_node = int(self.cfg.get("nproc_per_node", 0))
        if nproc_per_node <= 0:
            import torch
            nproc_per_node = max(1, torch.cuda.device_count())

        result_dir = Path(self.cfg.get("log_dir", "/tmp")) / "worker_results"
        result_dir.mkdir(parents=True, exist_ok=True)
        safe_request_id = re.sub(r"[^a-zA-Z0-9_.-]", "_", str(request_id))
        result_json = result_dir / f"{safe_request_id}_{int(time.time())}.json"

        cmd = [
            "torchrun",
            "--standalone",
            "--nnodes",
            "1",
            "--nproc_per_node",
            str(nproc_per_node),
            "-m",
            "src.tool.train_worker",
            "--config",
            self.config_path,
            "--rollout_dir",
            rollout_dir,
            "--request_id",
            request_id,
            "--result_json",
            str(result_json),
        ]
        for traj_dir in human_traj_dirs or []:
            cmd.extend(["--human_traj_dir", str(traj_dir)])
        for traj_dir in model_traj_dirs or []:
            cmd.extend(["--model_traj_dir", str(traj_dir)])
        logger.info(f"[train_job] launching multi-gpu worker: {' '.join(cmd)}")
        subprocess.run(cmd, check=True, cwd=str(self.project_root))

        if not result_json.exists():
            raise RuntimeError(f"Worker finished but result file missing: {result_json}")
        data = json.loads(result_json.read_text(encoding="utf-8"))
        ckpt_local = str(data.get("ckpt_local", ""))
        if not ckpt_local:
            raise RuntimeError(f"Worker result has empty ckpt_local: {data}")
        return ckpt_local

    def _train_job(self, payload: Dict[str, Any]) -> None:
        request_id = payload.get("request_id", "unknown")
        rollout_dir = payload["trajectory_dir"]
        human_traj_dirs = [str(path) for path in (payload.get("human_trajectory_dirs") or []) if str(path).strip()]
        model_traj_dirs = [str(path) for path in (payload.get("model_trajectory_dirs") or []) if str(path).strip()]

        try:
            rollout_tree(rollout_dir)
            rollout_paths(human_traj_dirs)
            rollout_paths(model_traj_dirs)
            logger.info(
                f"[train_job] request_id={request_id} rollout_dir={rollout_dir} "
                f"human_traj_dirs={len(human_traj_dirs)}"
            )

            if self.use_multi_gpu_worker:
                ckpt_local = self._train_online_multi_gpu(
                    str(request_id),
                    rollout_dir,
                    human_traj_dirs=human_traj_dirs,
                    model_traj_dirs=model_traj_dirs,
                )
            else:
                if self.trainer is None:
                    raise RuntimeError("trainer is not initialized")
                ckpt_local = self.trainer.train_on_rollout(
                    rollout_dir,
                    human_traj_dirs=human_traj_dirs,
                    model_traj_dirs=model_traj_dirs,
                    request_id=str(request_id),
                )
            if not ckpt_local:
                raise RuntimeError("trainer.train_on_rollout returned empty ckpt path")

            ckpt_uri = _map_local_to_uri(ckpt_local, self.ckpt_local_prefix, self.ckpt_uri_prefix)
            local_prefix_norm = (self.ckpt_local_prefix or "").rstrip("/")
            uri_prefix_norm = (self.ckpt_uri_prefix or "").rstrip("/")
            if (
                self.ckpt_local_prefix
                and self.ckpt_uri_prefix
                and ckpt_uri == ckpt_local
                and local_prefix_norm != uri_prefix_norm
            ):
                raise RuntimeError(
                    f"ckpt_local not under ckpt_local_prefix, cannot map to URI. ckpt_local={ckpt_local} ckpt_local_prefix={self.ckpt_local_prefix}"
                )
            logger.info(f"[train_job] done. ckpt_local={ckpt_local} ckpt_uri={ckpt_uri}")

            # notify infer to reload
            if self.infer_server_url:
                try:
                    from src.tool.checkpoint_security import checkpoint_request_headers

                    r = requests.post(
                        f"{self.infer_server_url}/load_checkpoint",
                        json={"checkpoint": ckpt_uri},
                        headers=checkpoint_request_headers(),
                        timeout=600,
                    )
                    if r.status_code != 200:
                        raise RuntimeError(f"infer load_checkpoint failed: {r.status_code} {r.text}")
                except Exception as e:
                    logger.error(f"[train_job] notify infer failed: {e}")
                    raise

            with self._lock:
                self._last = {
                    "status": "ok",
                    "request_id": request_id,
                    "rollout_dir": rollout_dir,
                    "human_traj_dirs": human_traj_dirs,
                    "ckpt_local": ckpt_local,
                    "ckpt_uri": ckpt_uri,
                }

        except Exception as e:
            logger.error(f"[train_job] failed: {e}")
            with self._lock:
                self._last = {
                    "status": "error",
                    "request_id": request_id,
                    "rollout_dir": rollout_dir,
                    "human_traj_dirs": human_traj_dirs,
                    "message": "Rollout training failed",
                }

        finally:
            with self._lock:
                self._busy = False

    def handle_rollout_complete(self) -> Response:
        """
        POST /rollout_complete
        JSON:
          { "request_id": "...", "trajectory_dir": "/path/to/rollouts/rollout_xxx", ... }
        """
        try:
            payload = request.get_json()

            if payload.get("success", True) is False and self.cfg.get("online_trainer", "sft") == "sft":
                with self._lock:
                    self._last = {"status": "skip_failed_rollout", "payload": payload}
                return Response(json.dumps({"status": "skipped"}), 200, mimetype="application/json")

            rollout_dir = payload.get("trajectory_dir", None)
            if not rollout_dir:
                return Response(json.dumps({"status": "error", "message": "missing trajectory_dir"}), 400, mimetype="application/json")

            payload["trajectory_dir"] = str(rollout_tree(rollout_dir))
            for key in ("model_trajectory_dirs", "human_trajectory_dirs"):
                payload[key] = rollout_paths(payload.get(key))

            with self._lock:
                if self._busy:
                    return Response(json.dumps({"status": "busy"}), 409, mimetype="application/json")
                self._busy = True

            th = threading.Thread(target=self._train_job, args=(payload,), daemon=True)
            th.start()

            return Response(json.dumps({"status": "accepted"}), 202, mimetype="application/json")
        except RolloutPathError:
            return rollout_path_error_response()
        except Exception as e:
            logger.exception(f"[train_server] rollout_complete failed: {e}")
            return Response(json.dumps({"status": "error", "message": "Rollout completion failed"}), 500, mimetype="application/json")

    def handle_status(self) -> Response:
        with self._lock:
            data = {"busy": self._busy, "last": self._last}
        return Response(json.dumps(data), 200, mimetype="application/json")

    def handle_request_rollout(self) -> Response:
        """
        POST /request_rollout
        JSON:
          { "request_id": "optional", "meta": {...} }

        Forward the rollout request to infer server (if configured).
        """
        if not self.infer_server_url:
            return Response(
                json.dumps({"status": "error", "message": "infer_server_url is not set"}),
                400,
                mimetype="application/json",
            )

        try:
            payload = request.get_json() or {}
            r = requests.post(
                f"{self.infer_server_url}/register_rollout",
                json=payload,
                timeout=10,
            )
            return Response(r.text, r.status_code, mimetype="application/json")
        except Exception as e:
            logger.exception(f"[train_server] rollout request failed: {e}")
            return Response(
                json.dumps({"status": "error", "message": "Rollout request failed"}),
                500,
                mimetype="application/json",
            )


def main():
    import argparse
    import math

    OmegaConf.register_new_resolver("eval", eval, replace=True)
    OmegaConf.register_new_resolver("round_up", math.ceil, replace=True)
    OmegaConf.register_new_resolver("round_down", math.floor, replace=True)
    from datetime import datetime
    OmegaConf.register_new_resolver("now", lambda fmt: datetime.now().strftime(fmt), replace=True)

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=9000)
    parser.add_argument("--infer_server_url", type=str, default=None, help="e.g. http://infer_ip:8000")
    parser.add_argument("--ckpt_local_prefix", type=str, default=None, help="e.g. /path/to/exp_pi")
    parser.add_argument("--ckpt_uri_prefix", type=str, default=None, help="e.g. https://storage.example.invalid/checkpoints")
    args = parser.parse_args()
    if args.infer_server_url:
        if not args.ckpt_local_prefix or not args.ckpt_uri_prefix:
            raise ValueError("requires --ckpt_local_prefix and --ckpt_uri_prefix when --infer_server_url is set")

    config_path = str(Path(args.config).resolve())
    cfg = OmegaConf.load(config_path)

    # Convenience: if cfg.mode == "offline", run offline training immediately and exit.
    mode = str(cfg.get("mode", "online")).lower()
    if mode == "offline":
        if bool(cfg.get("multi_gpu", False)):
            nproc_per_node = int(cfg.get("nproc_per_node", 0))
            if nproc_per_node <= 0:
                import torch
                nproc_per_node = max(1, torch.cuda.device_count())
            project_root = Path(__file__).resolve().parents[2]
            cmd = [
                "torchrun",
                "--standalone",
                "--nnodes",
                "1",
                "--nproc_per_node",
                str(nproc_per_node),
                "-m",
                "src.tool.train_worker",
                "--config",
                config_path,
                "--mode",
                "offline",
            ]
            logger.info(f"cfg.mode=offline + multi_gpu=true -> launching: {' '.join(cmd)}")
            subprocess.run(cmd, check=True, cwd=str(project_root))
            return

        logger.info("cfg.mode=offline -> running SFTTrainer.train_offline() and exiting (single GPU).")
        with open_dict(cfg):
            cfg.multi_gpu = False
            cfg.gpu_id = int(getattr(cfg, "gpu_id", 0))
        trainer = SFTTrainer(cfg)
        trainer.train_offline()
        return

    server = TrainControlServer(
        cfg=cfg,
        infer_server_url=args.infer_server_url,
        ckpt_local_prefix=args.ckpt_local_prefix,
        ckpt_uri_prefix=args.ckpt_uri_prefix,
        config_path=config_path,
    )

    app = Flask(__name__)
    app.route("/rollout_complete", methods=["POST"])(server.handle_rollout_complete)
    app.route("/request_rollout", methods=["POST"])(server.handle_request_rollout)
    app.route("/status", methods=["GET"])(server.handle_status)

    logger.info(f"Starting train server on {args.host}:{args.port}")
    app.run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
