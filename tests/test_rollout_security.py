from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import re
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import uuid

from flask import Flask, Response, request
import numpy as np

from src.tool.rollout_security import (
    RolloutPathError,
    local_rollout_path,
    rollout_path_error_response,
    rollout_paths,
    rollout_tree,
)


ROOT = Path(__file__).resolve().parents[1]


def json_response(payload, status=200):
    return Response(json.dumps(payload), status=status, mimetype="application/json")


def production_methods(filename, classname, names, **extra):
    tree = ast.parse((ROOT / "src/tool" / filename).read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == classname)
    cls.body = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = dict(
        Path=Path, os=os, re=re, json=json, time=time, uuid=uuid, np=np,
        request=request, Response=Response, logger=Mock(),
        threading=SimpleNamespace(Thread=Mock()), _json_response=json_response,
        RolloutPathError=RolloutPathError, local_rollout_path=local_rollout_path,
        rollout_tree=rollout_tree, rollout_paths=rollout_paths,
        rollout_path_error_response=rollout_path_error_response,
    )
    namespace.update(extra)
    exec(compile(ast.Module(body=[cls], type_ignores=[]), filename, "exec"), namespace)
    return namespace[classname](), namespace


class RolloutSecurityTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(dir=ROOT / "tests")
        self.addCleanup(directory.cleanup)
        self.base = Path(directory.name)
        self.allowed = self.base / "rollouts"
        self.allowed.mkdir()
        self.outside = self.base / "rollouts-private"
        self.outside.mkdir()
        self.traj = self.allowed / "episode"
        self.traj.mkdir()
        self.frame = self.traj / "frame1.png"
        self.frame.write_bytes(b"test-frame")
        self.secret = self.outside / "secret.png"
        self.secret.write_bytes(b"private")
        environment = patch.dict(os.environ, {"ROLLOUT_READ_ROOTS": str(self.allowed)})
        environment.start()
        self.addCleanup(environment.stop)
        self.app = Flask(__name__)

    def test_explicit_roots_are_separate_from_checkpoint_configuration(self):
        with patch.dict(os.environ, {"ROLLOUT_READ_ROOTS": "", "CHECKPOINT_READ_ROOTS": str(self.allowed)}):
            with self.assertRaisesRegex(RolloutPathError, "Configure ROLLOUT_READ_ROOTS"):
                rollout_tree(self.traj)
        with patch.dict(os.environ, {"ROLLOUT_READ_ROOTS": "relative/root"}):
            with self.assertRaisesRegex(RolloutPathError, "absolute"):
                rollout_tree(self.traj)

    def test_canonical_paths_allow_roots_relative_paths_and_multiple_roots(self):
        self.assertEqual(rollout_tree(self.allowed), self.allowed)
        self.assertEqual(local_rollout_path(self.frame, kind="file"), self.frame)
        relative = os.path.relpath(self.traj, ROOT)
        self.assertEqual(rollout_tree(relative), self.traj)
        with patch.dict(os.environ, {"ROLLOUT_READ_ROOTS": os.pathsep.join(map(str, [self.allowed, self.outside]))}):
            self.assertEqual(local_rollout_path(self.secret, kind="file"), self.secret)
        alias = self.allowed / "alias"
        alias.symlink_to(self.traj, target_is_directory=True)
        self.assertEqual(rollout_paths([str(alias), str(self.traj)]), [str(self.traj)] * 2)

    def test_rejects_traversal_prefix_collisions_wrong_types_and_missing_paths(self):
        for path in [
            self.outside, self.allowed / ".." / self.outside.name,
            self.allowed / "missing", self.frame, "", None, 123, ["episode"],
            "https://example.invalid/episode", "bad\0path",
        ]:
            with self.subTest(path=path), self.assertRaises(RolloutPathError):
                rollout_tree(path)
        for paths in ["episode", {"episode": 1}, [str(self.traj), None]]:
            with self.subTest(paths=paths), self.assertRaises(RolloutPathError):
                rollout_paths(paths)

    def test_checks_all_descendants_before_discovery_including_directory_symlinks(self):
        for target in [self.secret, self.outside]:
            link = self.traj / "escape"
            link.symlink_to(target, target_is_directory=target.is_dir())
            with self.subTest(target=target), self.assertRaises(RolloutPathError):
                rollout_tree(self.allowed)
            link.unlink()
        nested = self.traj / "nested"
        nested.mkdir()
        (nested / "meta.json").symlink_to(self.secret)
        with self.assertRaises(RolloutPathError):
            rollout_tree(self.allowed)

    def training_server(self, filename, classname):
        server, namespace = production_methods(filename, classname, {"handle_rollout_complete"})
        server.service = SimpleNamespace(
            _job_lock=threading.Lock(), _busy=False,
            train_rollout_root=Mock(), train_rollout_dir=Mock(), train_mixed_rollout=Mock(),
        )
        server._lock = threading.Lock()
        server._busy = False
        server.cfg = {}
        server._train_job = Mock()
        return server, namespace

    def test_training_handlers_reject_before_starting_jobs(self):
        for filename, classname in [
            ("dsrl_train_server.py", "DSRLTrainServerApp"),
            ("hil_serl_train_server.py", "HilSerlTrainServerApp"),
            ("train_server.py", "TrainControlServer"),
            ("awr_train_server.py", "AWRTrainServerApp"),
        ]:
            server, namespace = self.training_server(filename, classname)
            if filename == "awr_train_server.py":
                payload = {"model_trajectory_dirs": [str(self.outside)]}
            else:
                payload = {"trajectory_dir": str(self.outside)}
            with self.subTest(filename=filename), self.app.test_request_context(json=payload):
                response = server.handle_rollout_complete()
                self.assertEqual(response.status_code, 400)
                self.assertIn("ROLLOUT_READ_ROOTS", response.get_json()["message"])
                namespace["threading"].Thread.assert_not_called()
                self.assertFalse(server.service._busy)
                self.assertFalse(server._busy)

    def test_training_explicit_lists_cannot_bypass_valid_rollout_root(self):
        for filename, classname in [
            ("dsrl_train_server.py", "DSRLTrainServerApp"),
            ("train_server.py", "TrainControlServer"),
            ("awr_train_server.py", "AWRTrainServerApp"),
        ]:
            for key in ["model_trajectory_dirs", "human_trajectory_dirs"]:
                for value in [[str(self.traj), str(self.outside)], str(self.traj)]:
                    server, namespace = self.training_server(filename, classname)
                    payload = {"trajectory_dir": str(self.traj), key: value}
                    with self.subTest(filename=filename, key=key, value=value), self.app.test_request_context(json=payload):
                        self.assertEqual(server.handle_rollout_complete().status_code, 400)
                        namespace["threading"].Thread.assert_not_called()

    def test_valid_training_requests_preserve_async_shape_and_canonical_lists(self):
        for filename, classname in [
            ("dsrl_train_server.py", "DSRLTrainServerApp"),
            ("hil_serl_train_server.py", "HilSerlTrainServerApp"),
            ("train_server.py", "TrainControlServer"),
            ("awr_train_server.py", "AWRTrainServerApp"),
        ]:
            server, namespace = self.training_server(filename, classname)
            payload = {"trajectory_dir": str(self.traj), "request_id": "test"}
            if filename != "hil_serl_train_server.py":
                payload["model_trajectory_dirs"] = [str(self.traj)]
                payload["human_trajectory_dirs"] = [str(self.traj)]
            with self.subTest(filename=filename), self.app.test_request_context(json=payload):
                response = server.handle_rollout_complete()
                self.assertEqual(response.status_code, 202)
                self.assertEqual(response.get_json()["status"], "accepted")
                thread = namespace["threading"].Thread
                thread.return_value.start.assert_called_once()
                if filename in {"dsrl_train_server.py", "awr_train_server.py"}:
                    thread.call_args.kwargs["target"]()
                    kwargs = server.service.train_mixed_rollout.call_args.kwargs
                    self.assertEqual(kwargs["model_traj_dirs"], [str(self.traj)])
                    self.assertEqual(kwargs["human_traj_dirs"], [str(self.traj)])

    def test_async_training_rechecks_descendants_before_ingestion(self):
        server, namespace = self.training_server("dsrl_train_server.py", "DSRLTrainServerApp")
        with self.app.test_request_context(json={"trajectory_dir": str(self.traj)}):
            self.assertEqual(server.handle_rollout_complete().status_code, 202)
        (self.traj / "dsrl_episode.msgpack").symlink_to(self.secret)
        namespace["threading"].Thread.call_args.kwargs["target"]()
        server.service.train_rollout_dir.assert_not_called()
        self.assertEqual(server.service._last_job["status"], "error")
        self.assertFalse(server.service._busy)

    def inference_server(self, filename, classname):
        server, namespace = production_methods(filename, classname, {"handle_rollout_complete"})
        server.rollout_upload_uri_prefix = None
        server.rollout_train_dir_prefix = None
        server.scp_enabled = False
        server.unisteer_train_server_url = None
        server.awr_train_server_url = None
        server._uses_action_awr = Mock(return_value=False)
        server._uses_nsl_ppo = Mock(return_value=False)
        server._is_remote_uri = lambda path: "://" in path
        server._discover_rollout_trajectory_dirs = Mock(return_value=[])
        server._discover_human_traj_dirs = Mock(return_value=[])
        server._write_hil_serl_reward_sidecar = Mock()
        server._rollout_callback = Mock()
        server._rollout_lock = threading.Lock()
        server.rollout_requests = {}
        return server, namespace

    def test_inference_rejects_symlink_descendants_before_read_upload_or_callback(self):
        (self.traj / "meta.json").symlink_to(self.secret)
        for filename, classname in [
            ("inference_server.py", "InferenceServer"),
            ("hil_serl_inference_server.py", "HilSerlInferenceServer"),
        ]:
            server, namespace = self.inference_server(filename, classname)
            with self.subTest(filename=filename), self.app.test_request_context(json={"trajectory_dir": str(self.traj)}):
                self.assertEqual(server.handle_rollout_complete().status_code, 400)
                server._discover_rollout_trajectory_dirs.assert_not_called()
                server._rollout_callback.assert_not_called()
                namespace["threading"].Thread.assert_not_called()
                self.assertEqual(server.rollout_requests, {})

    def test_valid_local_inference_completes_and_calls_back_with_canonical_directory(self):
        for filename, classname in [
            ("inference_server.py", "InferenceServer"),
            ("hil_serl_inference_server.py", "HilSerlInferenceServer"),
        ]:
            server, _ = self.inference_server(filename, classname)
            with self.subTest(filename=filename), self.app.test_request_context(json={"trajectory_dir": str(self.traj)}):
                self.assertEqual(server.handle_rollout_complete().status_code, 200)
                self.assertEqual(server._rollout_callback.call_args.kwargs["trajectory_dir"], str(self.traj))

    def test_async_upload_rejection_does_not_invoke_failure_callback(self):
        for scp in [True, False]:
            server, namespace = self.inference_server("inference_server.py", "InferenceServer")
            server.scp_enabled = scp
            server.scp_rollout_dir_prefix = str(self.allowed / "destination")
            server.scp_train_target = "test-host"
            server.rollout_train_dir_prefix = str(self.allowed / "destination")
            server.rollout_upload_uri_prefix = "https://example.invalid/rollouts"
            server._remap_traj_dirs = Mock(return_value=[])
            server._append_sas_if_needed = Mock(return_value="https://example.invalid/rollouts")
            server._redact_url_query = lambda value: value
            server._azcopy_copy = Mock()
            server._scp_copy = Mock()
            payload = {"request_id": "test", "trajectory_dir": str(self.traj)}
            with self.subTest(scp=scp), self.app.test_request_context(json=payload):
                self.assertEqual(server.handle_rollout_complete().status_code, 200)
                escaped = self.traj / "meta.json"
                escaped.symlink_to(self.secret)
                try:
                    namespace["threading"].Thread.call_args.kwargs["target"]()
                finally:
                    escaped.unlink()
                server._rollout_callback.assert_not_called()
                server._azcopy_copy.assert_not_called()
                server._scp_copy.assert_not_called()
                self.assertEqual(server.rollout_requests["test"]["status"], "failed")

    def test_remote_inference_requires_validated_mapping_without_fallback(self):
        server, _ = self.inference_server("inference_server.py", "InferenceServer")
        server._map_remote_to_train_dir = Mock(return_value=None)
        payload = {"trajectory_dir": "https://example.invalid/arbitrary"}
        with self.app.test_request_context(json=payload):
            self.assertEqual(server.handle_rollout_complete().status_code, 400)
            server._rollout_callback.assert_not_called()
        server._map_remote_to_train_dir.return_value = str(self.traj)
        with self.app.test_request_context(json=payload):
            self.assertEqual(server.handle_rollout_complete().status_code, 200)
            self.assertEqual(server._rollout_callback.call_args.kwargs["trajectory_dir"], str(self.traj))

    def test_inference_validates_explicit_and_registered_callback_lists(self):
        for key in [
            "model_trajectory_dirs", "human_trajectory_dirs",
            "dsrl_model_trajectory_dirs", "dsrl_human_trajectory_dirs",
        ]:
            for source in ["payload", "meta", "registered"]:
                server, _ = self.inference_server("inference_server.py", "InferenceServer")
                payload = {"request_id": "test", "trajectory_dir": str(self.traj)}
                paths = {key: [str(self.outside)]}
                if source == "registered":
                    server.rollout_requests["test"] = {"meta": paths}
                elif source == "meta":
                    payload["meta"] = paths
                else:
                    payload.update(paths)
                with self.subTest(key=key, source=source), self.app.test_request_context(json=payload):
                    self.assertEqual(server.handle_rollout_complete().status_code, 400)
                    server._discover_rollout_trajectory_dirs.assert_not_called()
                    server._rollout_callback.assert_not_called()

    def reward_service(self):
        tree = ast.parse((ROOT / "src/tool/reward_server.py").read_text())
        helpers = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in {"_resolve_frame_paths", "_natural_sort_key"}]
        namespace = dict(Path=Path, re=re, RolloutPathError=RolloutPathError, local_rollout_path=local_rollout_path)
        exec(compile(ast.Module(body=helpers, type_ignores=[]), "reward-helpers", "exec"), namespace)
        service, namespace = production_methods(
            "reward_server.py", "RewardService", {"_parse_payload", "_materialize_inputs"},
            **namespace,
            RewardShapingConfig=SimpleNamespace(from_payload=Mock(return_value={})),
            RewardRequest=lambda **kwargs: SimpleNamespace(**kwargs),
            _inline_frames_to_hwc_uint8_array=Mock(return_value=np.zeros((1, 2, 2, 3), dtype=np.uint8)),
            _ensure_list=lambda value: value if isinstance(value, list) else [value],
        )
        service.default_shaping = {}
        service.default_image_key = "primary"
        service._load_traj_dir_frames_array = Mock(return_value=np.zeros((1, 2, 2, 3), dtype=np.uint8))
        return service, namespace

    def test_reward_checks_frame_video_and_trajectory_paths_before_materializing(self):
        escaped = self.traj / "escaped.png"
        escaped.symlink_to(self.secret)
        for field, value in [
            ("frame_paths", [str(self.frame), str(self.secret)]),
            ("frame_paths", [str(escaped)]),
            ("video_path", str(self.secret)),
            ("video_path", str(escaped)),
            ("trajectory_dir", str(self.outside)),
            ("trajectory_dir", str(self.traj)),
        ]:
            service, namespace = self.reward_service()
            payload = {"instruction": "test", "frames": [[[0]]], field: value}
            with self.subTest(field=field), self.assertRaises(RolloutPathError):
                service._parse_payload(payload, "test")
            service._load_traj_dir_frames_array.assert_not_called()
            namespace["_inline_frames_to_hwc_uint8_array"].assert_not_called()

    def test_reward_materialization_rejects_directory_symlinks_before_loader(self):
        (self.traj / "primary.npy").symlink_to(self.secret)
        service, _ = self.reward_service()
        with self.assertRaises(RolloutPathError):
            service._materialize_inputs("test", {"trajectory_dir": str(self.traj)})
        service._load_traj_dir_frames_array.assert_not_called()

    def test_reward_valid_inputs_preserve_frame_order_and_inline_inputs_need_no_roots(self):
        service, namespace = self.reward_service()
        frame10 = self.traj / "frame10.png"
        frame10.write_bytes(b"test")
        frame2 = self.traj / "frame2.png"
        frame2.write_bytes(b"test")
        req = service._parse_payload(
            {"instruction": "test", "frame_paths": [str(frame10), str(frame2), str(self.frame)]}, "test",
        )
        self.assertEqual(req.frame_paths, list(map(str, [self.frame, frame2, frame10])))
        req = service._parse_payload({"instruction": "test", "video_path": str(self.frame)}, "test")
        self.assertEqual(req.video_path, str(self.frame))
        req = service._parse_payload({"instruction": "test", "trajectory_dir": str(self.traj)}, "test")
        self.assertEqual(req.trajectory_dir, str(self.traj))
        with patch.dict(os.environ, {"ROLLOUT_READ_ROOTS": ""}):
            req = service._parse_payload({"instruction": "test", "frames": [[[0]]]}, "test")
        self.assertEqual(req.frames_array.shape, (1, 2, 2, 3))


if __name__ == "__main__":
    unittest.main()
