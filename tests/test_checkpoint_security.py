from __future__ import annotations

import ast
from contextlib import nullcontext
import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from flask import Flask, Response, request

from src.tool.checkpoint_security import (
    checkpoint_authorization_error,
    checkpoint_request_headers,
    inference_actor_payload,
    local_checkpoint_path,
    redact_download_output,
    validate_checkpoint_url,
)
from src.tool.rollout_security import RolloutPathError, rollout_path_error_response


ROOT = Path(__file__).resolve().parents[1]


def inference_harness():
    # Execute the production HTTP methods without constructing a GPU model.
    module = ast.parse((ROOT / "src/tool/inference_server.py").read_text())
    cls = next(node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "InferenceServer")
    names = {
        "_maybe_redirect_checkpoint_path", "_is_remote_uri", "_checkpoint_name_from_path",
        "_append_sas_if_needed", "handle_load_checkpoint", "handle_load_dsrl_actor_checkpoint",
        "_azcopy_copy", "_redact_url_query",
    }
    cls.body = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in names]
    import hashlib
    from urllib.parse import ParseResult, unquote, urlparse, urlunparse

    namespace = dict(
        os=os, Path=Path, hashlib=hashlib, urlparse=urlparse, unquote=unquote,
        ParseResult=ParseResult, urlunparse=urlunparse, Response=Response,
        request=request, json=json, logger=Mock(), open_dict=lambda cfg: nullcontext(cfg),
        subprocess=subprocess, InferenceServer=None,
        checkpoint_authorization_error=checkpoint_authorization_error,
        validate_checkpoint_url=validate_checkpoint_url,
        local_checkpoint_path=local_checkpoint_path,
    )
    exec(compile(ast.Module(body=[cls], type_ignores=[]), "<inference-security-methods>", "exec"), namespace)
    namespace["InferenceServer"] = namespace[cls.name]
    return namespace["InferenceServer"](), namespace["logger"]


class CheckpointSecurityTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_reload_disabled_without_token(self):
        self.assertEqual(checkpoint_authorization_error(""), (503, "Checkpoint reload is disabled: INFERENCE_ADMIN_TOKEN is not configured"))
        with self.assertRaises(RuntimeError):
            checkpoint_request_headers()

    def test_bearer_token_required_and_shared_by_clients(self):
        os.environ["INFERENCE_ADMIN_TOKEN"] = "unit-test-token"
        for value in ["", "Bearer wrong", "unit-test-token", "Bearer non-ascii-\u00e9"]:
            self.assertEqual(checkpoint_authorization_error(value)[0], 401)
        headers = checkpoint_request_headers()
        self.assertIsNone(checkpoint_authorization_error(headers["Authorization"]))

    def test_remote_url_requires_explicit_directory_allowlist(self):
        url = "https://example.blob.core.windows.net/models/run/actor.pt"
        with self.assertRaises(ValueError):
            validate_checkpoint_url(url)
        os.environ["INFERENCE_CHECKPOINT_URL_PREFIXES"] = "https://example.blob.core.windows.net/models/run"
        validate_checkpoint_url(url + "?sig=unit-test-signature")
        for bad in [
            "http://example.blob.core.windows.net/models/run/actor.pt",
            "https://attacker.invalid/models/run/actor.pt",
            "https://example.blob.core.windows.net/models/run-other/actor.pt",
            "https://example.blob.core.windows.net/models/run/../private/actor.pt",
            "https://example.blob.core.windows.net/models/run/%252e%252e/private/actor.pt",
            "https://user@example.blob.core.windows.net/models/run/actor.pt",
            "https://example.blob.core.windows.net:444/models/run/actor.pt",
        ]:
            with self.subTest(url=bad), self.assertRaises(ValueError):
                validate_checkpoint_url(bad)

    def test_transfer_output_redacts_signed_urls_and_bare_signatures(self):
        text = "failed https://example.invalid/x?sv=test&sig=unit-test-signature and sig=other-signature"
        redacted = redact_download_output(text)
        self.assertNotIn("unit-test-signature", redacted)
        self.assertNotIn("other-signature", redacted)

    def test_actor_export_excludes_training_only_objects(self):
        state = dict(
            cfg={}, state_dim=7, noise_action_dim=32, pixel_shape=[8, 8, 6, 1],
            actor={}, update_step=1, algorithm="nsl_sac", actor_distribution="scaled_tanh_gaussian",
            replay_buffer=object(), critic=object(), actor_opt=object(),
        )
        exported = inference_actor_payload(state)
        self.assertEqual(len(exported), 8)
        self.assertNotIn("replay_buffer", exported)
        self.assertEqual(exported["algorithm"], "nsl_sac")
        state["policy_id"] = "ppo-test-policy"
        self.assertEqual(inference_actor_payload(state)["policy_id"], "ppo-test-policy")

    def test_training_reload_clients_send_auth_header(self):
        os.environ["INFERENCE_ADMIN_TOKEN"] = "unit-test-token"
        for relative in ["src/tool/awr_train_server.py", "src/tool/dsrl_train_server.py"]:
            module = ast.parse((ROOT / relative).read_text())
            method = next(
                node for node in ast.walk(module)
                if isinstance(node, ast.FunctionDef) and node.name == "_notify_infer_reload"
            )
            http = Mock()
            http.post.return_value.status_code = 200
            namespace = {"requests": http}
            exec(compile(ast.Module(body=[method], type_ignores=[]), "<training-reload-client>", "exec"), namespace)
            instance = SimpleNamespace(server_cfg=SimpleNamespace(infer_server_url="http://127.0.0.1:8000"))
            namespace["_notify_infer_reload"](instance, "actor.pt")
            self.assertEqual(http.post.call_args.kwargs["headers"], checkpoint_request_headers())
            with patch.dict(os.environ, {"INFERENCE_ADMIN_TOKEN": ""}):
                with self.assertRaises(RuntimeError):
                    namespace["_notify_infer_reload"](instance, "actor.pt")

    def test_handlers_reject_before_loading_and_hide_failure_details(self):
        server, logger = inference_harness()
        server.cfg = SimpleNamespace()
        server.agent = Mock()
        server._load_dsrl_actor_checkpoint = Mock()
        server.dsrl_actor = Mock()
        app = Flask(__name__)
        app.add_url_rule("/load_checkpoint", view_func=server.handle_load_checkpoint, methods=["POST"])
        app.add_url_rule("/load_dsrl_actor_checkpoint", view_func=server.handle_load_dsrl_actor_checkpoint, methods=["POST"])
        client = app.test_client()
        for endpoint in ["/load_checkpoint", "/load_dsrl_actor_checkpoint"]:
            self.assertEqual(client.post(endpoint, json={"checkpoint": "local.pt"}).status_code, 503)
        os.environ["INFERENCE_ADMIN_TOKEN"] = "unit-test-token"
        for endpoint in ["/load_checkpoint", "/load_dsrl_actor_checkpoint"]:
            self.assertEqual(client.post(endpoint, json={"checkpoint": "local.pt"}).status_code, 401)
        server.agent.load_checkpoint.assert_not_called()
        server._load_dsrl_actor_checkpoint.assert_not_called()
        headers = checkpoint_request_headers()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "local.pt"
            path.touch()
            os.environ["CHECKPOINT_READ_ROOTS"] = directory
            payload = {"checkpoint": str(path)}
            self.assertEqual(client.post("/load_checkpoint", json=payload, headers=headers).status_code, 200)
            server.agent.load_checkpoint.assert_called_once_with(str(path))
            server.agent.load_checkpoint.side_effect = RuntimeError("https://example.invalid/x?sig=never-return-this")
            server._load_dsrl_actor_checkpoint.side_effect = RuntimeError("sig=never-return-this")
            for endpoint in ["/load_checkpoint", "/load_dsrl_actor_checkpoint"]:
                response = client.post(endpoint, json=payload, headers=headers)
                self.assertEqual(response.status_code, 500)
                self.assertNotIn("never-return-this", response.get_data(as_text=True))
        self.assertNotIn("never-return-this", str(logger.mock_calls))

    def test_remote_failure_does_not_expose_appended_environment_sas(self):
        server, _ = inference_harness()
        with tempfile.TemporaryDirectory() as cache:
            os.environ.update(
                INFERENCE_CACHE_DIR=cache,
                INFER_SAS_TOKEN="sv=test&sig=never-return-this",
                INFERENCE_CHECKPOINT_URL_PREFIXES="https://example.blob.core.windows.net/models",
            )
            server._azcopy_copy = Mock(return_value=False)
            with self.assertRaises(RuntimeError) as error:
                server._maybe_redirect_checkpoint_path("https://example.blob.core.windows.net/models/a.pt")
            self.assertNotIn("never-return-this", str(error.exception))
            self.assertIn("sig=never-return-this", server._azcopy_copy.call_args.args[0])

    def test_azcopy_preserves_url_as_one_argument_without_a_shell(self):
        server, _ = inference_harness()
        source = "https://example.blob.core.windows.net/models/a.pt?x=$(whoami);echo test"
        process = Mock(stdout=[], wait=Mock(return_value=0))
        with patch("subprocess.Popen", return_value=process) as popen:
            self.assertTrue(server._azcopy_copy(source, "/tmp/checkpoint.pt"))
        args, kwargs = popen.call_args
        self.assertEqual(args[0][:4], ["azcopy", "copy", source, "/tmp/checkpoint.pt"])
        self.assertFalse(kwargs.get("shell", False))

    def test_http_handlers_hide_internal_exception_details(self):
        import __future__

        cases = [
            ("dsrl_train_server.py", "DSRLTrainServerApp",
             ("handle_add_transition", "handle_add_episode", "handle_train_step")),
            ("hil_serl_train_server.py", "HilSerlTrainServerApp", ("handle_train_step",)),
            ("awr_train_server.py", "AWRTrainServerApp", ("handle_train_step",)),
            ("reward_server.py", "RewardServerApp", ("handle_submit", "handle_score_sync")),
            ("train_server.py", "TrainControlServer", ("handle_request_rollout",)),
            ("inference_server.py", "InferenceServer", ("handle_register_rollout",)),
            ("hil_serl_inference_server.py", "HilSerlInferenceServer", ("handle_register_rollout",)),
        ]
        app = Flask(__name__)
        sentinel = "internal-private-path-and-access-token"
        for filename, class_name, names in cases:
            tree = ast.parse((ROOT / "src/tool" / filename).read_text())
            cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
            cls.body = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in names]
            logger = Mock()
            namespace = dict(
                request=request, Response=Response, json=json, logger=logger,
                RolloutPathError=RolloutPathError,
                rollout_path_error_response=rollout_path_error_response,
                _json_response=lambda payload, status=200: Response(
                    json.dumps(payload), status=status, mimetype="application/json"
                ),
            )
            exec(compile(ast.Module(body=[cls], type_ignores=[]), filename, "exec",
                         flags=__future__.annotations.compiler_flag), namespace)
            for name in names:
                with self.subTest(server=class_name, handler=name):
                    runtime = namespace[class_name]()
                    runtime.service = Mock()
                    runtime.service._parse_request_payload.side_effect = RuntimeError(sentinel)
                    runtime.service._run_updates.side_effect = RuntimeError(sentinel)
                    runtime.service.train_steps.side_effect = RuntimeError(sentinel)
                    runtime._parse_request_payload = Mock(side_effect=RuntimeError(sentinel))
                    runtime.infer_server_url = "https://example.invalid"
                    with app.test_request_context(json={"request_id": "test", "actor_updates": 1}):
                        with patch.object(request, "get_json", side_effect=RuntimeError(sentinel)):
                            response = getattr(runtime, name)()
                    self.assertGreaterEqual(response.status_code, 400)
                    self.assertNotIn(sentinel, response.get_data(as_text=True))
                    self.assertTrue(logger.mock_calls)


if __name__ == "__main__":
    unittest.main()
