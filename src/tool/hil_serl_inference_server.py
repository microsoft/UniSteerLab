"""Dedicated official-HIL-SERL inference server on top of the frozen OpenPI backbone."""

from __future__ import annotations

import io
import json
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import msgpack
import numpy as np
import torch
from PIL import Image
from flask import Flask, Response, request
from loguru import logger

try:
    from omegaconf import OmegaConf, open_dict
except Exception:  # pragma: no cover
    OmegaConf = None

    from contextlib import contextmanager

    @contextmanager
    def open_dict(cfg):
        yield cfg

from src.agent.hil_serl_actor_agent import HilSerlActorAgent
from src.agent.inference_agent import InferenceAgent
from src.tool.hil_serl_reward import write_hil_serl_reward_sidecar
from src.tool.checkpoint_security import checkpoint_management, local_checkpoint_path
from src.tool.rollout_security import RolloutPathError, rollout_path_error_response, rollout_paths, rollout_tree


class HilSerlInferenceServer:
    def __init__(self, cfg: Any):
        with open_dict(cfg):
            cfg.gpu_id = 0
            cfg.multi_gpu = False
        self.cfg = cfg
        self.reward_server_url = str(getattr(cfg, 'reward_server_url', '') or '').rstrip('/') or None
        self.hil_serl_train_server_url = str(getattr(cfg, 'hil_serl_train_server_url', '') or '').rstrip('/') or None
        self.hil_serl_reward_timeout_sec = float(getattr(getattr(cfg, 'hil_serl_server', None), 'reward_timeout_sec', 1800.0))
        self.hil_serl_reward_sidecar_name = str(getattr(getattr(cfg, 'hil_serl_server', None), 'reward_sidecar_name', 'hil_serl_reward_result.json'))
        finetune_cfg = getattr(getattr(cfg, 'data', None), 'finetune', None)
        self.hil_serl_image_key = str(getattr(getattr(cfg, 'hil_serl_server', None), 'image_key', getattr(finetune_cfg, 'image_key', 'primary_image_crop')))
        self.hil_serl_success_threshold = float(getattr(getattr(cfg, 'hil_serl_server', None), 'success_threshold', 0.8))
        self.hil_serl_min_success_frames = int(getattr(getattr(cfg, 'hil_serl_server', None), 'min_success_frames', 1))
        self.hil_serl_success_detection_mode = str(getattr(getattr(cfg, 'hil_serl_server', None), 'success_detection_mode', 'consecutive'))
        self.hil_serl_success_window_size = int(getattr(getattr(cfg, 'hil_serl_server', None), 'success_window_size', 1))
        votes_required = getattr(getattr(cfg, 'hil_serl_server', None), 'success_votes_required', None)
        self.hil_serl_success_votes_required = None if votes_required in (None, '', 0) else int(votes_required)
        self.hil_serl_done_on_success = bool(getattr(getattr(cfg, 'hil_serl_server', None), 'done_on_success', True))

        logger.info('Loading OpenPI backbone inference agent for HIL-SERL...')
        self.backbone_agent = InferenceAgent(cfg)
        self.hil_actor = HilSerlActorAgent(cfg, self.backbone_agent)
        self.rollout_requests: Dict[str, Dict[str, Any]] = {}
        self._rollout_callback: Optional[Callable[[str, str, Dict[str, Any]], None]] = None
        self.inference_count = 0
        self.last_inference_time: float | None = None
        logger.info('HilSerlInferenceServer initialized successfully')

    @staticmethod
    def decompress_image(compressed_bytes: bytes) -> np.ndarray:
        buffer = io.BytesIO(compressed_bytes)
        pil_img = Image.open(buffer).convert('RGB')
        return np.transpose(np.array(pil_img), (2, 0, 1))

    def _decode_standard_observation(self, decoded: Dict[str, Any]) -> Dict[str, Any]:
        return {
            'image': self.decompress_image(decoded['o']).reshape(1, 3, 224, 224),
            'image_wrist': self.decompress_image(decoded['w']).reshape(1, 3, 224, 224) if 'w' in decoded else None,
            'proprio': np.frombuffer(decoded['s'], dtype=np.float32).reshape(1, 1, 7),
            'task_description': decoded['t'],
        }

    @staticmethod
    def _parse_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
        result = {
            'image': torch.tensor(payload['image'], dtype=torch.uint8),
            'proprio': torch.tensor(payload['proprio'], dtype=torch.float32),
            'task_description': [payload['task_description']],
            'image_wrist': None,
        }
        if payload.get('image_wrist') is not None:
            result['image_wrist'] = torch.tensor(payload['image_wrist'], dtype=torch.uint8)
        return result

    @staticmethod
    def _discover_rollout_trajectory_dirs(root_dir: Path) -> list[Path]:
        if (root_dir / 'action.npy').exists() and (root_dir / 'images').is_dir():
            return [root_dir.resolve()]
        discovered = {path.parent.resolve() for path in root_dir.rglob('action.npy') if '.dsrl_segments' not in path.parts and '.dagger_segments' not in path.parts}
        return sorted(discovered, key=lambda p: str(p))

    @staticmethod
    def _load_traj_task_instruction(traj_dir: Path) -> str:
        txt = traj_dir / 'task_instruction.txt'
        if txt.exists():
            return txt.read_text(encoding='utf-8').strip()
        meta_json = traj_dir / 'meta.json'
        if meta_json.exists():
            payload = json.loads(meta_json.read_text(encoding='utf-8'))
            task = str(payload.get('task', '')).strip()
            if task:
                return task
        raise FileNotFoundError(f'Could not find task instruction under {traj_dir}')

    def _write_hil_serl_reward_sidecar(self, *, trajectory_dir: Path) -> Dict[str, Any]:
        if not self.reward_server_url:
            return {
                'trajectory_dir': str(trajectory_dir),
                'reward_path': None,
                'success': False,
                'skipped': True,
                'reason': 'reward_server_url not configured',
            }
        return write_hil_serl_reward_sidecar(
            reward_server_url=self.reward_server_url,
            request_id=trajectory_dir.name,
            trajectory_dir=trajectory_dir,
            instruction=self._load_traj_task_instruction(trajectory_dir),
            image_key=self.hil_serl_image_key,
            timeout_sec=float(self.hil_serl_reward_timeout_sec),
            success_threshold=float(self.hil_serl_success_threshold),
            min_success_frames=int(self.hil_serl_min_success_frames),
            success_detection_mode=str(self.hil_serl_success_detection_mode),
            success_window_size=int(self.hil_serl_success_window_size),
            success_votes_required=self.hil_serl_success_votes_required,
            done_on_success=bool(self.hil_serl_done_on_success),
            reward_sidecar_name=self.hil_serl_reward_sidecar_name,
        )

    def predict_action(self) -> Response:
        t0 = time.time()
        try:
            decoded = msgpack.unpackb(request.get_data(cache=False))
            deterministic = bool(decoded.get('deterministic', False))
            payload = self._decode_standard_observation(decoded)
            inputs = self._parse_payload(payload)
            action, info = self.hil_actor.act(
                image=inputs['image'],
                image_wrist=inputs['image_wrist'],
                proprio=inputs['proprio'],
                task_description=inputs['task_description'],
                deterministic=deterministic,
            )
            response = msgpack.packb(
                {
                    'action': np.asarray(action, dtype=np.float32).tobytes(),
                    'meta': {
                        'action_pred_norm': np.asarray(info['action_pred_norm'], dtype=np.float32).tolist(),
                        'log_prob': np.asarray(info['log_prob'], dtype=np.float32).tolist(),
                        'checkpoint_path': info['checkpoint_path'],
                        'update_step': int(info['update_step']),
                        'deterministic': bool(info['deterministic']),
                    },
                },
                use_bin_type=True,
            )
            self.inference_count += 1
            self.last_inference_time = time.time()
            logger.debug(f'HIL-SERL inference {self.inference_count}: {time.time() - t0:.3f}s')
            return Response(response=response, status=200)
        except Exception as exc:
            logger.exception(f'HIL-SERL prediction error: {exc}')
            return Response(response='error', status=500)

    def set_rollout_callback(self, callback: Callable[[str, str, Dict[str, Any]], None]) -> None:
        self._rollout_callback = callback

    def handle_register_rollout(self) -> Response:
        try:
            data = request.get_json() or {}
            request_id = data.get('request_id') or f'rollout_{uuid.uuid4().hex[:12]}'
            meta = data.get('meta', {}) or {}
            self.rollout_requests[request_id] = {
                'status': 'pending',
                'start_time': time.time(),
                'meta': meta,
                'trajectory_dir': None,
            }
            return Response(response=json.dumps({'status': 'ok', 'request_id': request_id}), status=200, mimetype='application/json')
        except Exception as exc:
            logger.exception(f'handle_register_rollout error: {exc}')
            return Response(response=json.dumps({'status': 'error', 'message': 'Rollout registration failed'}), status=500, mimetype='application/json')

    def handle_rollout_complete(self) -> Response:
        try:
            data = request.get_json() or {}
            request_id = str(data.get('request_id') or '')
            trajectory_dir = str(data.get('trajectory_dir') or '')
            success = bool(data.get('success', False))
            num_trajectories = int(data.get('num_trajectories', 0))
            meta = data.get('meta', {}) or {}
            local_dir = rollout_tree(trajectory_dir)
            for key in ("model_trajectory_dirs", "human_trajectory_dirs"):
                if key in data:
                    data[key] = rollout_paths(data[key])
            traj_dirs = self._discover_rollout_trajectory_dirs(local_dir)
            reward_rollouts = [self._write_hil_serl_reward_sidecar(trajectory_dir=traj_dir) for traj_dir in traj_dirs]
            payload = {
                'status': 'completed' if success else 'failed',
                'trajectory_dir': str(local_dir),
                'num_trajectories': num_trajectories or len(traj_dirs),
                'end_time': time.time(),
                'meta': {
                    **meta,
                    'success': bool(success),
                    'hil_serl_training': True,
                    'hil_serl_result': {
                        'status': 'ok',
                        'num_rollouts': len(reward_rollouts),
                        'rollouts': reward_rollouts,
                    },
                },
            }
            self.rollout_requests[request_id] = payload
            if self._rollout_callback is not None:
                self._rollout_callback(request_id=request_id, trajectory_dir=str(local_dir), meta=payload)
            return Response(response=json.dumps({'status': 'ok', 'request_id': request_id}), status=200, mimetype='application/json')
        except RolloutPathError:
            return rollout_path_error_response()
        except Exception as exc:
            logger.exception(f'HIL-SERL rollout_complete error: {exc}')
            return Response(response=json.dumps({'status': 'error', 'message': 'Rollout completion failed'}), status=500, mimetype='application/json')

    @checkpoint_management
    def handle_load_hil_serl_checkpoint(self) -> Response:
        try:
            data = request.get_json() or {}
            ckpt = data.get('checkpoint', None)
            if not ckpt:
                return Response(response=json.dumps({'status': 'error', 'message': 'missing checkpoint'}), status=400, mimetype='application/json')
            ckpt = local_checkpoint_path(ckpt)
            self.hil_actor.load_checkpoint(str(ckpt))
            return Response(response=json.dumps({'status': 'ok', 'checkpoint': str(Path(ckpt).expanduser().resolve()), 'actor': self.hil_actor.status()}), status=200, mimetype='application/json')
        except Exception as exc:
            logger.exception(f'handle_load_hil_serl_checkpoint error: {exc}')
            return Response(response=json.dumps({'status': 'error', 'message': 'Checkpoint load failed'}), status=500, mimetype='application/json')

    def handle_hil_serl_status(self) -> Response:
        return Response(response=json.dumps({'status': 'ok', 'actor': self.hil_actor.status()}), status=200, mimetype='application/json')

    def get_rollout_status(self) -> Response:
        request_id = request.args.get('request_id')
        if request_id and request_id in self.rollout_requests:
            return Response(response=json.dumps(self.rollout_requests[request_id]), status=200, mimetype='application/json')
        if request_id:
            return Response(response=json.dumps({'status': 'unknown', 'request_id': request_id}), status=404, mimetype='application/json')
        return Response(response=json.dumps(self.rollout_requests), status=200, mimetype='application/json')

    def run(self, host: str = '0.0.0.0', port: int = 8000) -> None:
        app = Flask(__name__)
        app.route('/act', methods=['POST'])(self.predict_action)
        app.route('/act_hil_serl', methods=['POST'])(self.predict_action)
        app.route('/register_rollout', methods=['POST'])(self.handle_register_rollout)
        app.route('/rollout_complete', methods=['POST'])(self.handle_rollout_complete)
        app.route('/rollout_status', methods=['GET'])(self.get_rollout_status)
        app.route('/load_hil_serl_checkpoint', methods=['POST'])(self.handle_load_hil_serl_checkpoint)
        app.route('/hil_serl_status', methods=['GET'])(self.handle_hil_serl_status)
        logger.info(f'Starting HIL-SERL inference server on {host}:{port}')
        app.run(host=host, port=port, threaded=False)


def main() -> None:
    import argparse
    import requests

    if OmegaConf is None:
        raise ImportError('omegaconf is required to run hil_serl_inference_server.py via CLI')

    parser = argparse.ArgumentParser(description='Official HIL-SERL OpenPI inference server')
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--checkpoint', type=str, default=None, help='HIL-SERL actor checkpoint to load at startup')
    parser.add_argument('--host', type=str, default='0.0.0.0')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--hil_serl_train_server_url', type=str, default=None)
    parser.add_argument('--reward_server_url', type=str, default=None)
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    with open_dict(cfg):
        if getattr(cfg, 'hil_serl', None) is None:
            cfg.hil_serl = {}
        if args.checkpoint:
            cfg.hil_serl.resume_checkpoint_path = args.checkpoint
        if args.hil_serl_train_server_url:
            cfg.hil_serl_train_server_url = args.hil_serl_train_server_url.rstrip('/')
        if args.reward_server_url:
            cfg.reward_server_url = args.reward_server_url.rstrip('/')

    server = HilSerlInferenceServer(cfg)
    train_url = (args.hil_serl_train_server_url or getattr(cfg, 'hil_serl_train_server_url', '') or '').rstrip('/') or None
    if train_url:
        def _notify_train(request_id: str, trajectory_dir: str, meta: dict) -> None:
            payload = {
                'request_id': request_id,
                'trajectory_dir': trajectory_dir,
                'num_trajectories': meta.get('num_trajectories', 0),
                'success': bool(meta.get('meta', {}).get('success', meta.get('status') == 'completed')),
                'meta': meta,
            }

            def _post() -> None:
                try:
                    response = requests.post(f'{train_url}/rollout_complete', json=payload, timeout=10)
                    if response.status_code not in (200, 202):
                        logger.error(f'notify HIL-SERL train failed: {response.status_code} {response.text}')
                except Exception as exc:
                    logger.error(f'notify HIL-SERL train failed: {exc}')

            import threading
            threading.Thread(target=_post, daemon=True).start()

        server.set_rollout_callback(_notify_train)
        logger.info(f'HIL-SERL rollout callback routing enabled: hil_serl={train_url}')

    server.run(host=args.host, port=args.port)


if __name__ == '__main__':
    main()
