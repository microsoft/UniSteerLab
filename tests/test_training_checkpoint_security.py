from __future__ import annotations

import ast
from collections import OrderedDict, deque
from collections.abc import Mapping
import copy
from dataclasses import asdict, dataclass, fields
import math
import os
from pathlib import Path
import pickle
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from flask import Flask, Response, request
import numpy as np
import torch

from src.tool.checkpoint_security import (
    checkpoint_management, checkpoint_request_headers, checkpoint_tag, local_checkpoint_path,
)
from src.utils.checkpoint import load_checkpoint_state, save_checkpoint_state
from src.utils.optim import optimizer_to


ROOT = Path(__file__).resolve().parents[1]


def production_class(relative, name, methods=None, **extra):
    tree = ast.parse((ROOT / relative).read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name)
    if methods is not None:
        cls.body = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in methods]
    namespace = dict(
        torch=torch, np=np, Path=Path, os=os, copy=copy, deque=deque,
        threading=threading, asdict=asdict, fields=fields, math=math, optimizer_to=optimizer_to,
        Mapping=Mapping,
        logger=Mock(), request=request, Response=Response,
        checkpoint_management=checkpoint_management, checkpoint_tag=checkpoint_tag,
        local_checkpoint_path=local_checkpoint_path,
        checkpoint_request_headers=checkpoint_request_headers,
        load_checkpoint_state=load_checkpoint_state, save_checkpoint_state=save_checkpoint_state,
    )
    namespace.update(extra)
    exec(compile(ast.Module(body=[cls], type_ignores=[]), relative, "exec"), namespace)
    return namespace[name]


class ForbiddenCheckpoint:
    def __reduce__(self):
        return eval, ("1 + 1",)


@dataclass
class Config:
    device: str = "cpu"
    save_buffer_in_checkpoint: bool = True
    success_replay_capacity: int = 8
    failure_replay_capacity: int = 8
    success_sample_ratio: float = 0.5
    noise_action_limit: float = 1.0
    actor_lr: float = 0.001
    critic_lr: float = 0.001
    alpha_lr: float = 0.001
    actor_distribution: str = "gaussian"
    save_replay_in_checkpoint: bool = True
    awr_loss_mode: str = "standard"
    value_hidden_dim: int = 4
    value_num_layers: int = 1
    value_v_min: float = 0.0
    value_v_max: float = 1.0
    value_n_bins: int = 3


class ReplayState:
    def __init__(self):
        self.payload = {"ptr": 2, "capacity": 4, "rng": np.random.default_rng(42).bit_generator.state,
                        "states": np.arange(12, dtype=np.float32).reshape(4, 3)}
        self.size = 2

    def state_dict(self):
        return self.payload

    def load_state_dict(self, state):
        self.payload = state


class TrainingCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(os.environ, {}, clear=True)
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def assert_state_equal(self, actual, expected):
        self.assertIs(type(actual), type(expected))
        if isinstance(expected, torch.Tensor):
            torch.testing.assert_close(actual, expected)
        elif isinstance(expected, np.ndarray):
            np.testing.assert_array_equal(actual, expected)
            self.assertEqual(actual.dtype, expected.dtype)
        elif isinstance(expected, dict):
            self.assertEqual(actual.keys(), expected.keys())
            for key in expected:
                self.assert_state_equal(actual[key], expected[key])
        elif isinstance(expected, (list, tuple, deque)):
            self.assertEqual(len(actual), len(expected))
            for left, right in zip(actual, expected):
                self.assert_state_equal(left, right)
        else:
            self.assertEqual(actual, expected)

    def test_safe_schema_preserves_replay_rng_and_optimizer(self):
        net = torch.nn.Linear(3, 2)
        optimizer = torch.optim.Adam(net.parameters())
        net(torch.ones(1, 3)).sum().backward()
        optimizer.step()
        rng = np.random.default_rng(42)
        payload = dict(
            actor=net.state_dict(), optimizer=optimizer.state_dict(),
            replay={True: deque([{"pixels": np.arange(24, dtype=np.uint8).reshape(2, 3, 4),
                                  "state": np.arange(4, dtype=np.float32)[::2]}], maxlen=8)},
            scalar=np.float32(0.5), numpy_rng=rng.bit_generator.state,
            torch_rng=torch.get_rng_state(), cursor=3, capacity=8,
            ids=("round-1", "episode-2"), endian=np.array([1, 3], dtype=">i4"),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.pt"
            save_checkpoint_state(payload, path)
            torch.load(path, weights_only=True)
            result = load_checkpoint_state(path)
        self.assert_state_equal(result, payload)
        self.assertEqual(result["replay"][True].maxlen, 8)
        self.assertEqual(result["actor"]._metadata, payload["actor"]._metadata)
        restored = np.random.default_rng()
        restored.bit_generator.state = result["numpy_rng"]
        np.testing.assert_array_equal(rng.integers(100, size=20), restored.integers(100, size=20))

    def test_legacy_tensor_checkpoints_load_but_pickle_and_object_arrays_do_not(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            state = {"actor": {"weight": torch.ones(3)}, "step": 5}
            torch.save(state, path)
            self.assert_state_equal(load_checkpoint_state(path), state)
            torch.save(ForbiddenCheckpoint(), path)
            with self.assertRaises(pickle.UnpicklingError):
                load_checkpoint_state(path)
            with self.assertRaises(ValueError):
                save_checkpoint_state({"replay": np.array([object()], dtype=object)}, path)
            self.assertEqual(list(Path(directory).glob(".checkpoint-*")), [])

    def test_atomic_save_does_not_follow_fixed_temporary_symlink(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            victim = Path(directory) / "unrelated"
            victim.write_text("unchanged")
            path.with_suffix(".pt.tmp").symlink_to(victim)
            save_checkpoint_state({"actor": {}}, path)
            self.assertEqual(victim.read_text(), "unchanged")
            self.assertEqual(load_checkpoint_state(path), {"actor": {}})

    def test_path_boundaries_and_tags(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "checkpoints"
            root.mkdir()
            outside = Path(directory) / "outside.pt"
            outside.touch()
            (root / "link.pt").symlink_to(outside)
            (root / "dirlink").symlink_to(root.parent, target_is_directory=True)
            for path in (outside, root / "../outside.pt", root / "link.pt", root / "dirlink/new.pt"):
                with self.subTest(path=path), self.assertRaises(ValueError):
                    local_checkpoint_path(path, root=root, write=True)
            good = local_checkpoint_path("nested/state.pt", root=root, write=True)
            self.assertEqual(good, root / "nested/state.pt")
            for tag in ("../../outside", "/absolute", "a/b", r"a\b", "", ".", "..", "x" * 129):
                with self.subTest(tag=tag), self.assertRaises(ValueError):
                    checkpoint_tag(tag)
            self.assertEqual(checkpoint_tag("round-1.step_2"), "round-1.step_2")
            os.environ["CHECKPOINT_READ_ROOTS"] = str(outside.parent)
            self.assertEqual(local_checkpoint_path(outside), outside)
            self.assertEqual(local_checkpoint_path("outside.pt"), outside)
            with self.assertRaises(ValueError):
                local_checkpoint_path(outside, root=root, write=True)
            # Reject lexical escapes before any filesystem resolution or user lookup.
            with patch("src.tool.checkpoint_security.os.path.realpath", wraps=os.path.realpath) as resolve:
                with self.assertRaises(ValueError):
                    local_checkpoint_path("../outside.pt", root=root, write=True)
                # Resolving the trusted root is allowed; the untrusted candidate is not resolved.
                self.assertFalse(any("outside.pt" in str(call.args[0]) for call in resolve.call_args_list))

    def test_all_checkpoint_http_handlers_authenticate_before_access(self):
        cases = [
            ("dsrl_train_server", "DSRLTrainServerApp",
             ("handle_save_checkpoint", "handle_load_checkpoint", "handle_load_base_checkpoint")),
            ("awr_train_server", "AWRTrainServerApp", ("handle_save_checkpoint", "handle_load_checkpoint")),
            ("hil_serl_train_server", "HilSerlTrainServerApp", ("handle_save_checkpoint", "handle_load_checkpoint")),
            ("hil_serl_inference_server", "HilSerlInferenceServer", ("handle_load_hil_serl_checkpoint",)),
        ]
        for module, name, methods in cases:
            cls = production_class(f"src/tool/{module}.py", name, methods)
            instance = cls.__new__(cls)
            instance.service = Mock()
            instance.hil_actor = Mock()
            app = Flask(module)
            for method in methods:
                app.add_url_rule("/" + method, view_func=getattr(instance, method), methods=["POST"])
            client = app.test_client()
            for method in methods:
                with self.subTest(module=module, method=method):
                    os.environ.pop("INFERENCE_ADMIN_TOKEN", None)
                    self.assertEqual(client.post("/" + method, json={}).status_code, 503)
                    os.environ["INFERENCE_ADMIN_TOKEN"] = "unit-test-token"
                    self.assertEqual(client.post("/" + method, json={}).status_code, 401)
            self.assertEqual(instance.service.mock_calls, [])
            self.assertEqual(instance.hil_actor.mock_calls, [])

    def test_services_reject_escape_before_trainer_access(self):
        for name in ("DSRL", "HilSerl", "AWR"):
            module = {"DSRL": "dsrl", "HilSerl": "hil_serl", "AWR": "awr"}[name]
            cls = production_class(
                f"src/tool/{module}_train_server.py", f"{name}TrainService",
                {"_save_checkpoint_locked", "load_checkpoint", "load_base_checkpoint"},
            )
            service = cls.__new__(cls)
            with tempfile.TemporaryDirectory() as directory:
                service.checkpoint_dir = Path(directory) / "checkpoints"
                service.checkpoint_dir.mkdir()
                service.trainer = Mock(update_step=1)
                service.agent = Mock()
                service.lock = threading.RLock()
                outside = Path(directory) / "outside.pt"
                outside.touch()
                with self.assertRaises(ValueError):
                    service.load_checkpoint(str(outside))
                with self.assertRaises(ValueError):
                    service._save_checkpoint_locked(tag="../../outside")
                if name != "AWR":
                    with self.assertRaises(ValueError):
                        service._save_checkpoint_locked(path=str(outside))
                if name == "DSRL":
                    with self.assertRaises(ValueError):
                        service.load_base_checkpoint(str(outside))
                self.assertEqual(service.trainer.mock_calls, [])
                self.assertEqual(service.agent.mock_calls, [])

    def test_authorized_training_endpoints_save_and_reload_inside_root(self):
        os.environ["INFERENCE_ADMIN_TOKEN"] = "unit-test-token"
        for module, name in (("dsrl", "DSRL"), ("awr", "AWR"), ("hil_serl", "HilSerl")):
            relative = f"src/tool/{module}_train_server.py"
            service_cls = production_class(
                relative, f"{name}TrainService",
                {"_save_checkpoint_locked", "save_checkpoint", "load_checkpoint"},
                _map_local_to_uri=lambda path, *args: path,
            )
            app_cls = production_class(
                relative, f"{name}TrainServerApp",
                {"handle_save_checkpoint", "handle_load_checkpoint"},
                _json_response=lambda payload, status=200: (payload, status),
            )
            with tempfile.TemporaryDirectory() as directory:
                service = service_cls.__new__(service_cls)
                service.checkpoint_dir = Path(directory)
                service.lock = threading.RLock()
                service.server_cfg = SimpleNamespace(keep_last_n_checkpoints=0, ckpt_local_prefix="", ckpt_uri_prefix="")
                service._prune_old_checkpoints = Mock()
                service._checkpoint_uri_from_local = lambda path: path
                service._parse_request_payload = lambda: request.get_json()
                state = {"actor": {"weight": torch.ones(3)}, "update_step": 7}

                def save(path):
                    save_checkpoint_state(state, path)
                    return str(path)

                service.trainer = Mock(
                    update_step=7, save_checkpoint=Mock(side_effect=save),
                    save_actor_checkpoint=Mock(side_effect=save),
                    load_checkpoint=Mock(side_effect=load_checkpoint_state),
                )
                instance = app_cls.__new__(app_cls)
                instance.service = service
                app = Flask(module)
                app.add_url_rule("/save", view_func=instance.handle_save_checkpoint, methods=["POST"])
                app.add_url_rule("/load", view_func=instance.handle_load_checkpoint, methods=["POST"])
                client = app.test_client()
                headers = checkpoint_request_headers()
                with self.subTest(service=name):
                    response = client.post("/save", json={"tag": "round-1"}, headers=headers)
                    self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
                    path = service.last_checkpoint_path
                    self.assertTrue(Path(path).is_file())
                    response = client.post("/load", json={"checkpoint": path}, headers=headers)
                    self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
                    service.trainer.load_checkpoint.assert_called_once_with(path)

    def test_all_production_loaders_reject_pickle_before_model_access(self):
        cases = [
            ("src/trainer/PPOTrainer.py", "PPOTrainer"),
            ("src/trainer/SACTrainer.py", "SACTrainer"),
            ("src/trainer/DSRLTrainer.py", "DSRLTrainer"),
            ("src/trainer/AWRTrainer.py", "AWRTrainer"),
            ("src/trainer/HilSerlTrainer.py", "HilSerlTrainer"),
            ("src/agent/hil_serl_actor_agent.py", "HilSerlActorAgent"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "malicious.pt"
            torch.save(ForbiddenCheckpoint(), path)
            for relative, name in cases:
                cls = production_class(relative, name, {"load_checkpoint"})
                with self.subTest(loader=name), self.assertRaises(pickle.UnpicklingError):
                    cls.__new__(cls).load_checkpoint(str(path))

    def test_ppo_and_sac_full_resume_preserves_training_state(self):
        cfg = Config()
        replay_cls = production_class("src/trainer/SACTrainer.py", "SACReplay")
        for name in ("PPO", "SAC"):
            cls = production_class(
                f"src/trainer/{name}Trainer.py", f"{name}Trainer",
                {"state_dict", "save_checkpoint", "load_checkpoint"},
                PPOConfig=SimpleNamespace(from_cfg=lambda value: Config(**value)),
                SACConfig=SimpleNamespace(from_cfg=lambda value: Config(**value)),
                SAC_ACTOR_DISTRIBUTION="scaled_tanh_gaussian",
            )
            trainer = cls.__new__(cls)
            trainer.cfg = cfg
            trainer.device = torch.device("cpu")
            trainer.state_dim, trainer.noise_action_dim, trainer.pixel_shape = 3, 2, (2, 2, 3)
            trainer.update_step = 11
            trainer.actor = torch.nn.Linear(3, 2)
            trainer.actor_opt = torch.optim.Adam(trainer.actor.parameters())
            trainer.actor(torch.ones(1, 3)).sum().backward()
            trainer.actor_opt.step()
            if name == "PPO":
                trainer.value_net = torch.nn.Linear(3, 1)
                trainer.value_opt = torch.optim.Adam(trainer.value_net.parameters())
                trainer.policy_id = "policy-123"
                trainer.consumed_rounds, trainer.consumed_episodes = {"round-1"}, {"episode-1"}
                trainer.rng = np.random.default_rng(42)
                trainer.replay_buffer = SimpleNamespace(size=0, clear=Mock())
                trainer._updating = False
            else:
                trainer.critic = torch.nn.Linear(3, 1)
                trainer.target_critic = copy.deepcopy(trainer.critic)
                trainer.critic_opt = torch.optim.Adam(trainer.critic.parameters())
                trainer.base_alpha = torch.tensor(0.01, requires_grad=True)
                trainer.alpha_opt = torch.optim.Adam([trainer.base_alpha])
                trainer.critic_update_step, trainer.update_budget = 20, 2.5
                trainer.replay_buffer = replay_cls(cfg, 42)
                for label in (True, False):
                    trainer.replay_buffer.add([{"observation": {"pixels": np.ones((2, 2, 3), dtype=np.uint8),
                                                               "state": np.ones(3, dtype=np.float32)},
                                               "noise_action": np.ones(2, dtype=np.float32),
                                               "reward": float(label), "returns": float(label)}], label)
            expected = copy.deepcopy(trainer.state_dict())
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "resume.pt"
                trainer.save_checkpoint(path)
                trainer.update_step = 0
                with torch.no_grad():
                    trainer.actor.weight.zero_()
                if name == "PPO":
                    trainer.consumed_rounds.clear()
                    trainer.consumed_episodes.clear()
                    trainer.rng.random(8)
                else:
                    trainer.replay_buffer = replay_cls(cfg, 99)
                    trainer.update_budget = 0
                trainer.load_checkpoint(path)
            self.assert_state_equal(trainer.state_dict(), expected)

    def test_dsrl_awr_and_hil_full_resume_preserves_training_state(self):
        for name in ("DSRL", "AWR", "HilSerl"):
            cfg = Config()
            cls = production_class(
                f"src/trainer/{name}Trainer.py", f"{name}Trainer",
                {"state_dict", "save_checkpoint", "load_checkpoint", "load_state_dict",
                 "_sync_train_config_to_runtime", "_optimizer_lr"},
                AWRConfig=SimpleNamespace(from_cfg=lambda value: cfg),
            )
            trainer = cls.__new__(cls)
            trainer.cfg = cfg
            trainer.device = torch.device("cpu")
            trainer.state_dim, trainer.noise_action_dim, trainer.pixel_shape = 3, 2, (2, 2, 3)
            trainer.update_step = 11
            trainer.actor = torch.nn.Linear(3, 2)
            trainer.actor.action_limit = cfg.noise_action_limit
            trainer.actor.policy = SimpleNamespace(action_limit=cfg.noise_action_limit)
            trainer.critic = torch.nn.Linear(3, 1)
            trainer.target_critic = copy.deepcopy(trainer.critic)
            trainer.actor_opt = torch.optim.Adam(trainer.actor.parameters(), lr=cfg.actor_lr)
            trainer.critic_opt = torch.optim.Adam(trainer.critic.parameters(), lr=cfg.critic_lr)
            trainer.log_alpha = torch.tensor(-2.0, requires_grad=True)
            trainer.alpha_opt = torch.optim.Adam([trainer.log_alpha], lr=cfg.alpha_lr)
            trainer.actor(torch.ones(1, 3)).sum().backward()
            trainer.actor_opt.step()
            trainer.log_alpha.square().backward()
            trainer.alpha_opt.step()
            trainer.replay_buffer = ReplayState()
            if name == "AWR":
                trainer.actor_cfg = cfg
                trainer.value_net = torch.nn.Linear(3, 1)
                trainer.value_opt = torch.optim.Adam(trainer.value_net.parameters())
            elif name == "HilSerl":
                trainer.actor_optimizer = trainer.actor_opt
                trainer.critic_optimizer = trainer.critic_opt
                trainer.alpha_optimizer = trainer.alpha_opt
                trainer.policy = object()
                trainer.policy_type = "pi05"
                trainer.horizon_steps, trainer.action_dim, trainer.gradient_step = 2, 2, 5
                trainer.last_train_metrics = {"loss": 0.25}
            expected = copy.deepcopy(trainer.state_dict())
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "resume.pt"
                trainer.save_checkpoint(path)
                trainer.update_step = 0
                with torch.no_grad():
                    trainer.actor.weight.zero_()
                    trainer.log_alpha.fill_(-9)
                trainer.replay_buffer.payload = {}
                if name == "HilSerl":
                    trainer.gradient_step = 0
                    trainer.last_train_metrics = {}
                    trainer.load_checkpoint(path, resume_optimizer=True)
                else:
                    trainer.load_checkpoint(path)
            with self.subTest(trainer=name):
                self.assert_state_equal(trainer.state_dict(), expected)


if __name__ == "__main__":
    unittest.main()
