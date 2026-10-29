"""CPU smoke: simulator SAC parity, fractional budgets, resume and existing servers."""
from __future__ import annotations

import ast
import copy
import json
import math
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import msgpack
import numpy as np
import torch
import torch.nn.functional as F
from flask import Flask
from omegaconf import OmegaConf

from src.agent.dsrl_actor_agent import DSRLActorAgent
from src.tool.dsrl_train_server import DSRLServerConfig, DSRLTrainService
from src.tool.inference_server import InferenceServer
from src.trainer.DSRLTrainer import DSRLTrainer
from src.trainer.SACTrainer import SACTrainer, build_noise_rl_trainer, sac_critic_loss
from src.debug.smoke_unisteer_pipeline import _make_inference_shell, _write_synthetic_rollout


def config():
    return OmegaConf.create({
        "seed": 42, "device": "cpu", "horizon_steps": 50,
        "dsrl": {
            "trainer": "nsl_sac", "device": "cpu", "state_dim": 5, "noise_action_dim": 2,
            "pixel_height": 64, "pixel_width": 64, "pixel_channels": 3,
            "actor_hidden_dims": [16, 16], "critic_hidden_dims": [16, 16],
            "cnn_features": [4, 4, 4, 4], "latent_dim": 8,
            "augmentation_padding": 0, "color_jitter": False, "aug_next": False,
            "batch_size": 4, "critic_update_ratio": 3.0, "actor_update_interval": 2,
            "success_replay_capacity": 32, "failure_replay_capacity": 32,
        },
        "dsrl_server": {"reward_backend": "binary_success", "discount_horizon_steps": 1,
                        "use_first_episode_grad_steps": False, "num_initial_traj_collect": 0,
                        "image_key": "primary", "rl_plot_metrics": True, "rl_log_freq": 10},
    })


def observation(seed):
    rng = np.random.default_rng(seed)
    return {"state": rng.normal(size=(5, 1)).astype(np.float32),
            "pixels": rng.integers(0, 256, size=(64, 64, 3, 1), dtype=np.uint8)}


def episode(success, n):
    obs = [observation(i) for i in range(n + 1)]
    return [dict(observation=obs[i], next_observation=obs[i + 1], noise_action=[3.0, -4.0],
                 reward=float(success and i == n - 1), mask=float(i < n - 1), discount=0.99)
            for i in range(n)]


def simulator_math():
    # Execute the actual pure functions, without importing Ray or simulation environments.
    path = Path("/path/to/ebai/eai-sim-rl-lerobot061/src/runners/dsrl_sac.py")
    tree = ast.parse(path.read_text())
    names = {"sample_scaled_tanh_gaussian", "_compute_sac_target", "_compute_sac_actor_loss",
             "_compute_sac_critic_loss", "_compute_sac_alpha_loss"}
    funcs = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in names:
            node.decorator_list = []
            funcs.append(node)
    assert len(funcs) == len(names)
    scope = {"torch": torch, "math": math, "F": F}
    exec(compile(ast.Module(body=funcs, type_ignores=[]), str(path), "exec"), scope)
    return SimpleNamespace(**{name: scope[name] for name in names})


def check_math(trainer, sim):
    q1 = torch.tensor([[0.2], [0.4]], requires_grad=True)
    q2 = torch.tensor([[0.3], [0.1]], requires_grad=True)
    target, returns = torch.tensor([[0.0], [0.8]]), torch.tensor([[0.0], [0.99]])
    loss, td, mc = sac_critic_loss(q1, q2, target, returns, 0.5)
    expected, ref_td, ref_mc, _ = sim._compute_sac_critic_loss(
        q1, q2, target, returns, torch.ones(2, dtype=torch.bool), 0.5,
    )
    for left, right in zip((loss, td, mc), (expected, ref_td, ref_mc)):
        torch.testing.assert_close(left, right)
    torch.testing.assert_close(torch.autograd.grad(loss, (q1, q2), retain_graph=True),
                               torch.autograd.grad(expected, (q1, q2)))
    obs = trainer._sample_batch()["observation"]
    mean, logstd = trainer.actor(obs)
    torch.testing.assert_close(mean, torch.zeros_like(mean))
    torch.testing.assert_close(logstd, torch.zeros_like(logstd))
    for limit in (1.0, 2.5):
        trainer.actor.action_limit = limit
        torch.manual_seed(7)
        actual, logp, _ = trainer.actor.sample(obs)
        torch.manual_seed(7)
        expected, ref_logp = sim.sample_scaled_tanh_gaussian(mean, logstd, action_limit=limit, deterministic=False)
        torch.testing.assert_close(actual, expected[:, 0])
        torch.testing.assert_close(logp[:, 0], ref_logp)
        assert bool((actual.abs() <= limit).all())
    trainer.actor.action_limit = trainer.cfg.noise_action_limit

    batch = trainer._sample_batch()
    # Match the actual target and actor/temperature math of a training step.
    torch.manual_seed(11)
    with torch.no_grad():
        nz, _, _ = trainer.actor.sample(batch["next_observation"])
        tq1, tq2 = trainer.target_critic(batch["next_observation"], nz)
        target = sim._compute_sac_target(batch["reward"], 1 - batch["mask"], tq1, tq2,
                                        torch.full_like(tq1, 99.0), 0.99, 0.006, False)
        bq1, bq2 = trainer.critic(batch["observation"], batch["noise_action"])
        expected_loss, _, _, _ = sim._compute_sac_critic_loss(
            bq1, bq2, target, batch["returns"], torch.ones(4, dtype=torch.bool), 0.5,
        )
    outputs = []
    original_sample = trainer.actor.sample

    def capture_sample(*args, **kwargs):
        result = original_sample(*args, **kwargs)
        result[1].retain_grad() if result[1].requires_grad else None
        outputs.append(result)
        return result

    torch.manual_seed(11)
    with patch.object(trainer, "_sample_batch", return_value=batch), patch.object(trainer.actor, "sample", side_effect=capture_sample):
        metrics = trainer.update(1)
    np.testing.assert_allclose(metrics["critic_loss"], expected_loss.item(), rtol=1e-6)
    np.testing.assert_allclose(metrics["target_q_mean"], target.mean().item(), rtol=1e-6)
    # Actor dL/dlogp uses mean per dimension and mean over batch, alpha detached.
    torch.testing.assert_close(outputs[-1][1].grad, torch.full((4, 1), 0.006 / 4))
    np.testing.assert_allclose(metrics["alpha_loss"], 0.006 * (metrics["actor_entropy"] - 0.5), rtol=1e-5)
    assert metrics["actor_updates"] == 1 and metrics["critic_updates"] == 1


def write_episode(root, success, reset=False):
    path = root / f"trajectory_{success}_{reset}"
    path.mkdir()
    (path / "meta.json").write_text(json.dumps({"success": success, "is_reset": reset}))
    steps = [{"step_index": i, "state": observation(i)["state"].reshape(-1).tolist(),
              "noise_action": [3.0, -4.0]} for i in (0, 10)]
    (path / "dsrl_episode.msgpack").write_bytes(msgpack.packb({"steps": steps}, use_bin_type=True))
    return path


def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    cfg = config()
    trainer = build_noise_rl_trainer(cfg)
    trainer.add_episode(episode(True, 3), success=True)
    assert not trainer.ready() and trainer.update_budget == 2.25
    trainer.add_episode(episode(False, 2), success=False)
    assert trainer.pending_updates == 3
    np.testing.assert_allclose([t["returns"] for t in trainer.replay_buffer.episodes[True][0]], [0.99**2, 0.99, 1])
    assert trainer.replay_buffer.episodes[False][0][0]["returns"] == 0
    np.testing.assert_equal(trainer.replay_buffer.episodes[True][0][0]["noise_action"], [3, -4])
    with tempfile.TemporaryDirectory(prefix="nsl_sac_smoke_") as directory:
        root = Path(directory)
        init = root / "init.pt"
        trainer.save_checkpoint(init)
        agent = DSRLActorAgent(device="cpu")
        agent.load_checkpoint(init)
        server = object.__new__(InferenceServer)
        server.dsrl_actor = agent
        assert server._should_initial_rollout_bypass_actor()
        torch.manual_seed(0)
        gaussian, _ = agent.sample_standard_gaussian_noise_action()
        assert np.abs(gaussian).max() > 1.0
        check_math(trainer, simulator_math())
        saved = root / "resume.pt"
        trainer.save_checkpoint(saved)
        reference = trainer.update(2)
        expected = copy.deepcopy(trainer.state_dict())
        resumed = SACTrainer(cfg)
        resumed.load_checkpoint(saved)
        actual = resumed.update(2)
        torch.testing.assert_close(actual, reference)
        for key in ("actor", "critic", "target_critic", "actor_opt", "critic_opt", "base_alpha", "alpha_opt"):
            torch.testing.assert_close(resumed.state_dict()[key], expected[key])
        assert resumed.critic_update_step == 3 and resumed.update_step == 2 and resumed.update_budget == 0.75
        resumed.add_episode(episode(False, 1), success=False)
        assert resumed.pending_updates == 1
        assert resumed.update(1)["actor_updates"] == 0  # No restart of the interval at a round boundary.
        resumed.save_checkpoint(saved)
        agent.load_checkpoint(saved)
        assert not server._should_initial_rollout_bypass_actor()
        noise, info = agent.sample_noise_action(observation(3), temperature=0.7)
        assert np.abs(noise).max() <= 1 and info["update_step"] == 2
        wrong_cfg = config()
        wrong_cfg.dsrl.noise_action_limit = 2.5
        try:
            SACTrainer(wrong_cfg).load_checkpoint(saved)
        except ValueError as exc:
            assert "configuration mismatch" in str(exc)
        else:
            raise AssertionError("SAC resumed with the wrong limit")
        try:
            DSRLTrainer(cfg).load_checkpoint(saved)
        except ValueError as exc:
            assert "nsl_sac" in str(exc)
        else:
            raise AssertionError("Legacy DSRL loaded an NSL-SAC training state")

        # Existing service: no reward sidecar, model segments, reset failure, callbacks.
        svc_cfg = DSRLServerConfig.from_cfg(cfg, checkpoint_dir=str(root / "service"))
        service = DSRLTrainService(cfg, server_cfg=svc_cfg, inference_agent=object())
        service._load_traj_proprio_series = lambda _: np.zeros((20, 7), dtype=np.float32)
        service._load_traj_task_instruction = lambda _: "synthetic task"
        service._load_traj_raw_observation = lambda *args, **kwargs: observation(kwargs["step_index"])
        service._build_observation_from_raw = lambda raw: raw
        service._build_observation_from_explicit_state = lambda *, state, raw_observation: {
            "state": np.asarray(state, dtype=np.float32).reshape(5, 1), "pixels": raw_observation["pixels"]}
        success_dir = write_episode(root, True)
        failure_dir = write_episode(root, False)
        reset_dir = write_episode(root, True, reset=True)
        reset = service._build_episode_payload_from_rollout_dir(str(reset_dir))
        assert reset["trajectory_success"] is False
        assert [t["reward"] for t in reset["transitions"]] == [0, 0]
        assert [t["mask"] for t in reset["transitions"]] == [1, 0]
        assert all(t["discount"] == 0.99 for t in reset["transitions"])
        first = service.train_mixed_rollout(model_traj_dirs=[str(failure_dir)], human_traj_dirs=[], request_id="failure_only")
        assert first["checkpoint"] and service.trainer.update_step == 0
        # Restore before any success: replay and unspent budget must survive.
        service.load_checkpoint(first["checkpoint"]["local"])
        assert service.trainer.update_budget == 1.5
        second = service.train_mixed_rollout(model_traj_dirs=[str(success_dir)], human_traj_dirs=[], request_id="with_success")
        metrics = second["train_metrics"]
        assert metrics["critic_updates"] == 3 and metrics["actor_updates"] == 2
        assert service.trainer.pending_updates == 0
        agent.load_checkpoint(second["checkpoint"]["local"])
        assert agent.update_step == 2
        assert Path(metrics["rl_metrics_csv"]).exists()
        # Exercise the infer-side model/human partition and existing callback format.
        pipeline_cfg = OmegaConf.load("config/debug_unisteer_pipeline_smoke.yaml")
        pipeline_cfg.output_dir = str(root / "mixed")
        pipeline_cfg.rollout_success = True
        pipeline_cfg.dsrl_server.reward_backend = "binary_success"
        rollout = _write_synthetic_rollout(pipeline_cfg)
        infer = _make_inference_shell(cfg=pipeline_cfg, reward_server_url=None, unisteer_train_server_url="unused")
        callbacks = []
        infer.set_rollout_callback(lambda **payload: callbacks.append(payload))
        infer._write_dsrl_reward_sidecar = lambda **_: (_ for _ in ()).throw(AssertionError("Unexpected reward service"))
        with Flask("nsl_smoke").test_request_context("/rollout_complete", method="POST", json={
            "request_id": "nsl_mixed", "trajectory_dir": str(rollout), "success": True, "num_trajectories": 1,
        }):
            response = infer.handle_rollout_complete()
        assert response.status_code == 200, response.get_data(as_text=True)
        assert len(callbacks) == 1
        meta = callbacks[0]["meta"]["meta"]
        assert meta["dsrl_training"] and not meta["awr_training"]
        assert len(meta["dsrl_model_trajectory_dirs"]) == 2 and len(meta["dsrl_human_trajectory_dirs"]) == 1
        assert not list(rollout.rglob("dsrl_reward_result.json"))
    print("NSL-SAC smoke passed: simulator math/sampling, replay, budgets, resume, binary episodes, inference")


if __name__ == "__main__":
    main()
