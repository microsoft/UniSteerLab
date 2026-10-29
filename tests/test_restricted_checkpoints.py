from __future__ import annotations

import ast
from pathlib import Path
import pickle
import tempfile
from typing import Any
import unittest
from unittest.mock import Mock

import torch

from src.tool.checkpoint_security import inference_actor_payload


ROOT = Path(__file__).resolve().parents[1]


class _ForbiddenCheckpoint:
    def __reduce__(self):
        return (eval, ("1 + 1",))


class RestrictedCheckpointTests(unittest.TestCase):
    def test_base_policy_loader_preserves_tensor_checkpoint_compatibility(self):
        source = ast.parse((ROOT / "src/model/OpenPi/openpi_common.py").read_text())
        loader = next(node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == "_load_training_checkpoint")
        namespace = {"torch": torch, "Any": Any}
        exec(compile(ast.Module(body=[loader], type_ignores=[]), "<base-policy-loader>", "exec"), namespace)
        policy = torch.nn.Linear(2, 1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "policy.pt"
            original = {key: value.clone() for key, value in policy.state_dict().items()}
            torch.save({"model": original, "cnt_update": 12}, path)
            payload = namespace["_load_training_checkpoint"](policy, str(path), device="cpu", family_name="test")
            self.assertEqual(payload["cnt_update"], 12)
            for key, value in policy.state_dict().items():
                torch.testing.assert_close(value, original[key])
            torch.save(_ForbiddenCheckpoint(), path)
            with self.assertRaises(pickle.UnpicklingError):
                namespace["_load_training_checkpoint"](policy, str(path), device="cpu", family_name="test")

    def test_inference_loaders_use_restricted_torch_loading(self):
        for relative in ["src/agent/dsrl_actor_agent.py", "src/model/OpenPi/openpi_common.py"]:
            tree = ast.parse((ROOT / relative).read_text())
            calls = [
                node for node in ast.walk(tree)
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name) and node.func.value.id == "torch"
                and node.func.attr == "load"
            ]
            self.assertTrue(calls)
            for call in calls:
                self.assertTrue(any(
                    keyword.arg == "weights_only"
                    and isinstance(keyword.value, ast.Constant)
                    and keyword.value.value is True
                    for keyword in call.keywords
                ))

    def test_actor_payload_round_trips_without_replay(self):
        state = dict(
            cfg={"actor_lr": 0.0003}, state_dim=7, noise_action_dim=32,
            pixel_shape=[8, 8, 6, 1], actor={"weight": torch.ones(2, 2)},
            update_step=5, algorithm="nsl_sac", actor_distribution="scaled_tanh_gaussian",
            replay_buffer=_ForbiddenCheckpoint(),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "actor.pt"
            torch.save(inference_actor_payload(state), path)
            loaded = torch.load(path, weights_only=True, map_location="cpu")
            torch.testing.assert_close(loaded["actor"]["weight"], state["actor"]["weight"])
            self.assertEqual(loaded["cfg"], state["cfg"])

    def test_production_actor_loader_rejects_pickle_before_building_model(self):
        source = ast.parse((ROOT / "src/agent/dsrl_actor_agent.py").read_text())
        cls = next(node for node in source.body if isinstance(node, ast.ClassDef) and node.name == "DSRLActorAgent")
        method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "load_checkpoint")
        cls.body = [method]
        namespace = dict(
            Path=Path, torch=torch, TANH_GAUSSIAN_DISTRIBUTION="tanh_gaussian",
            Optional=__import__("typing").Optional,
        )
        exec(compile(ast.Module(body=[cls], type_ignores=[]), "<actor-checkpoint-loader>", "exec"), namespace)
        runtime = namespace["DSRLActorAgent"]()
        runtime._build_actor = Mock()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "malicious.pt"
            torch.save(_ForbiddenCheckpoint(), path)
            with self.assertRaises(pickle.UnpicklingError) as caught:
                runtime.load_checkpoint(path)
            self.assertIn("Weights only load failed", str(caught.exception))
        runtime._build_actor.assert_not_called()


if __name__ == "__main__":
    unittest.main()
