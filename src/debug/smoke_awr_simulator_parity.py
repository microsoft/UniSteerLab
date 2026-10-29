"""CPU smoke test for simulator-aligned AWR math and checkpoint behavior."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import msgpack
import torch
from src.utils.checkpoint import load_checkpoint_state, save_checkpoint_state

from src.agent.dsrl_actor_agent import DSRLActorAgent
from src.tool.awr_train_server import AWRServerConfig, AWRTrainService
from src.trainer.AWRTrainer import (
    AWR_LOSS_MODES,
    AWRConfig,
    AWRTrainer,
    DistributionalValueNet,
    SuccessFailureReplayBuffer,
    compute_awr_actor_loss,
    compute_awr_weights,
)
from src.trainer.DSRLTrainer import (
    DSRLConfig,
    UnsquashedGaussianActor,
    batch_dsrl_observations_to_torch,
)


def _load_simulator_value_module(simulator_root: Path):
    path = simulator_root / "src" / "runners" / "dsrl_value.py"
    spec = importlib.util.spec_from_file_location("eai_sim_dsrl_value", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load simulator value module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_actor_checkpoint(path: Path) -> None:
    cfg = DSRLConfig(
        device="cpu",
        state_dim=5,
        noise_action_dim=2,
        pixel_height=64,
        pixel_width=64,
        pixel_channels=3,
        actor_hidden_dims=(16, 16),
        cnn_features=(4, 4, 4, 4),
        cnn_strides=(3, 2, 2, 2),
        latent_dim=8,
        noise_action_limit=2.5,
    )
    actor = UnsquashedGaussianActor(
        pixel_height=64,
        pixel_width=64,
        pixel_channels=3,
        state_dim=5,
        action_dim=2,
        hidden_dims=cfg.actor_hidden_dims,
        log_std_min=cfg.log_std_min,
        log_std_max=cfg.log_std_max,
        cnn_features=cfg.cnn_features,
        cnn_strides=cfg.cnn_strides,
        cnn_padding=cfg.cnn_padding,
        latent_dim=cfg.latent_dim,
        dropout_rate=cfg.dropout_rate,
        use_bottleneck=cfg.use_bottleneck,
        encoder_type=cfg.encoder_type,
        init_log_std=0.0,
    )
    torch.save(
        {
            "algorithm": "awr_actor",
            "actor_distribution": "gaussian",
            "cfg": asdict(cfg),
            "state_dim": 5,
            "noise_action_dim": 2,
            "pixel_shape": [64, 64, 3, 1],
            "actor": actor.state_dict(),
            "update_step": 0,
        },
        path,
    )


def _observation(seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "pixels": rng.integers(0, 256, size=(64, 64, 3, 1), dtype=np.uint8),
        "state": rng.normal(size=(5, 1)).astype(np.float32),
    }


def _write_model_episode(root: Path, *, success: bool, seed: int) -> Path:
    trajectory_dir = root / ("success_traj" if success else "failure_traj")
    trajectory_dir.mkdir(parents=True)
    (trajectory_dir / "meta.json").write_text(
        json.dumps({"success": success, "is_reset": False}),
        encoding="utf-8",
    )
    steps = []
    for step_index in (0, 10):
        observation = _observation(seed + step_index)
        steps.append(
            {
                "step_index": step_index,
                "state": observation["state"].reshape(-1).tolist(),
                "noise_action": [0.2, -0.1],
            }
        )
    payload = {"request_id": trajectory_dir.name, "steps": steps}
    (trajectory_dir / "dsrl_episode.msgpack").write_bytes(
        msgpack.packb(payload, use_bin_type=True)
    )
    return trajectory_dir


def _assert_value_parity(simulator_root: Path) -> None:
    simulator = _load_simulator_value_module(simulator_root)
    torch.manual_seed(7)
    ours = DistributionalValueNet(
        state_dim=5,
        hidden_dim=16,
        num_layers=2,
        v_min=0.0,
        v_max=1.0,
        n_bins=16,
    )
    simulator_net = simulator.DSRLDistributionalValueNet(
        state_dim=5,
        hidden_dim=16,
        num_layers=2,
        v_min=0.0,
        v_max=1.0,
        n_bins=16,
    )
    simulator_net.load_state_dict(ours.state_dict())
    states = torch.randn(6, 5)
    targets = torch.tensor([0.0, 0.03, 0.31, 0.5, 0.94, 1.0])
    ours_logits = ours(states)
    simulator_logits = simulator_net(states)
    torch.testing.assert_close(ours_logits, simulator_logits)
    torch.testing.assert_close(
        ours.predict_from_logits(ours_logits),
        simulator.predict_values(simulator_net, states),
    )
    torch.testing.assert_close(
        ours.compute_loss_from_logits(ours_logits, targets),
        simulator.compute_value_loss(simulator_net, states, targets),
    )


def _assert_actor_loss_parity(simulator_root: Path) -> None:
    spec = importlib.util.spec_from_file_location(
        "eai_sim_dsrl_awr_loss", simulator_root / "src/runners/dsrl_awr_loss.py"
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load simulator AWR loss module")
    simulator = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = simulator
    spec.loader.exec_module(simulator)
    # Includes a successful chunk with negative advantage and a failed one with positive advantage.
    advantage = torch.tensor([-0.4, 0.2, 0.3, -0.1])
    success_mask = torch.tensor([True, False, True, False])
    weights = torch.exp(advantage / 0.5).requires_grad_()
    for mode in AWR_LOSS_MODES:
        for entropy_coef in (0.0, 0.05):
            logprob = torch.tensor([-1.2, -0.6, -0.9, -0.8], requires_grad=True)
            entropy = torch.tensor([0.2, 0.8, 0.5, 0.4], requires_grad=True)
            loss, active_mask = compute_awr_actor_loss(
                logprob=logprob, weights=weights, entropy=entropy,
                entropy_coef=entropy_coef, success_mask=success_mask, loss_mode=mode,
            )
            expected, _, _ = simulator.compute_awr_actor_loss(
                logprob=logprob, weights=weights, entropy=entropy,
                entropy_coef=entropy_coef, success_mask=success_mask,
                raw_advantages=advantage, loss_mode=mode,
            )
            torch.testing.assert_close(loss, expected)
            loss.backward()
            denominator = int(active_mask.sum())
            torch.testing.assert_close(
                logprob.grad, -weights.detach() * active_mask / denominator
            )
            torch.testing.assert_close(
                entropy.grad, -entropy_coef * active_mask.float() / denominator
            )
            assert weights.grad is None, "Actor loss must not backpropagate through AWR weights"
            if mode == "standard":
                legacy_loss = -(weights.detach() * logprob).mean() - entropy_coef * entropy.mean()
                torch.testing.assert_close(loss, legacy_loss)
            else:
                assert torch.equal(active_mask, success_mask)

    try:
        compute_awr_actor_loss(
            logprob=logprob, weights=weights, entropy=entropy, entropy_coef=0.0,
            success_mask=torch.zeros_like(success_mask), loss_mode="success_label_active_mean",
        )
    except ValueError as exc:
        assert "no active samples" in str(exc)
    else:
        raise AssertionError("An empty success actor batch must fail")
    assert AWRConfig.from_cfg({}).awr_loss_mode == "standard"
    try:
        AWRConfig.from_cfg({"awr": {"awr_loss_mode": "typo"}})
    except ValueError:
        pass
    else:
        raise AssertionError("Unknown AWR loss mode was accepted")


def _assert_replay_labels() -> None:
    replay = SuccessFailureReplayBuffer(
        success_capacity=32, failure_capacity=32, success_sample_ratio=0.5, seed=3
    )
    # gamma=0 makes a successful nonterminal return zero. Labels must still be correct.
    for success, source in ((True, "model"), (True, "human"), (False, "model")):
        replay.add_episode(
            observations=[_observation(1), _observation(2)],
            noise_actions=[np.zeros(2), np.zeros(2)], success=success, gamma=0.0, source=source,
        )
    success_ids = {id(item) for episode in replay.success_buffer.episodes for item in episode}
    batch, mask = replay.sample(64)
    assert mask.dtype == np.bool_ and mask.sum() == 32
    assert [id(item) in success_ids for item in batch] == mask.tolist()
    assert any(label and item.returns == 0.0 for item, label in zip(batch, mask))
    assert any(label and item.source == "human" for item, label in zip(batch, mask))


def _assert_update_semantics(trainer: AWRTrainer) -> dict[str, float]:
    # Freeze a batch to check the active training path, including both value updates.
    batch = trainer._sample_batch()
    _, _, returns, _, success_mask = batch
    outputs = []
    logits_list = []
    evaluate_actions = trainer.actor.evaluate_actions
    value_forward = trainer.value_net.forward

    def record_actor(*args, **kwargs):
        logprob, entropy = evaluate_actions(*args, **kwargs)
        logprob.retain_grad()
        entropy.retain_grad()
        outputs.append((logprob, entropy))
        return logprob, entropy

    def record_value(*args, **kwargs):
        logits = value_forward(*args, **kwargs)
        logits.retain_grad()
        logits_list.append(logits)
        return logits

    with (
        patch.object(trainer, "_sample_batch", return_value=batch),
        patch.object(trainer.actor, "evaluate_actions", side_effect=record_actor),
        patch.object(trainer.value_net, "forward", side_effect=record_value),
    ):
        metrics = trainer.update(actor_updates=1, additional_value_updates=1)

    # Both the additional and joint value steps must fit all success/failure targets.
    assert len(logits_list) == 2 and len(outputs) == 1
    target_bins = trainer.value_net.target_bin_indices(returns)
    for logits in logits_list:
        expected_grad = logits.detach().softmax(-1)
        expected_grad[torch.arange(len(returns)), target_bins] -= 1.0
        torch.testing.assert_close(logits.grad, expected_grad / len(returns))
        assert bool(logits.grad[~success_mask].abs().sum() > 0)

    pred = trainer.value_net.predict_from_logits(logits_list[-1].detach())
    weights = compute_awr_weights(
        returns - pred, beta=trainer.cfg.beta, weight_clip_min=trainer.cfg.weight_clip_min,
        weight_clip_max=trainer.cfg.weight_clip_max, max_weight=trainer.cfg.max_weight,
    )
    active = success_mask if trainer.cfg.awr_loss_mode == "success_label_active_mean" else torch.ones_like(success_mask)
    logprob, entropy = outputs[0]
    torch.testing.assert_close(logprob.grad, -weights * active / active.sum())
    expected_loss = -(weights[active] * logprob.detach()[active]).mean()
    expected_loss -= trainer.cfg.entropy_coef * entropy.detach()[active].mean()
    np.testing.assert_allclose(metrics["actor_loss"], expected_loss.item(), rtol=1e-6)
    assert metrics["actor_active_fraction"] == float(active.float().mean())
    assert metrics["success_actor_active_fraction"] == 1.0
    assert metrics["failure_actor_active_fraction"] == float(trainer.cfg.awr_loss_mode == "standard")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulator-root", default="/path/to/ebai/eai-sim-rl-lerobot061")
    parser.add_argument("--loss-mode", choices=AWR_LOSS_MODES, default="standard")
    args = parser.parse_args()
    simulator_root = Path(args.simulator_root).expanduser().resolve()
    _assert_value_parity(simulator_root)
    _assert_actor_loss_parity(simulator_root)
    _assert_replay_labels()

    advantages = torch.tensor([-2.0, -0.2, 0.0, 0.4, 20.0])
    actual_weights = compute_awr_weights(
        advantages,
        beta=0.5,
        weight_clip_min=-20.0,
        weight_clip_max=20.0,
        max_weight=20.0,
    )
    expected_weights = torch.clamp(torch.exp(torch.clamp(advantages / 0.5, -20.0, 20.0)), max=20.0)
    torch.testing.assert_close(actual_weights, expected_weights)

    with tempfile.TemporaryDirectory(prefix="awr_smoke_") as temporary_directory:
        root = Path(temporary_directory)
        actor_checkpoint = root / "actor_init.pt"
        _make_actor_checkpoint(actor_checkpoint)
        cfg = {
            "device": "cpu",
            "awr": {
                "awr_loss_mode": args.loss_mode,
                "device": "cpu",
                "actor_distribution": "gaussian",
                "init_actor_log_std": 0.0,
                "gamma": 0.99,
                "batch_size": 4,
                "actor_lr": 1e-5,
                "value_lr": 2e-5,
                "actor_update_ratio": 1.0,
                "additional_value_update_ratio": 1.0,
                "success_sample_ratio": 0.5,
                "success_replay_capacity": 16,
                "failure_replay_capacity": 16,
                "value_hidden_dim": 16,
                "value_num_layers": 2,
                "value_v_min": 0.0,
                "value_v_max": 1.0,
                "value_n_bins": 16,
                "save_replay_in_checkpoint": True,
            },
        }
        trainer = AWRTrainer(cfg, actor_checkpoint_path=actor_checkpoint, seed=3)
        replay_logprob_observation = _observation(0)
        replay_logprob_batch = batch_dsrl_observations_to_torch(
            {
                "pixels": replay_logprob_observation["pixels"][None, ...],
                "state": replay_logprob_observation["state"][None, ...],
            },
            torch.device("cpu"),
        )
        torch.manual_seed(11)
        initial_mean, initial_log_std = trainer.actor.forward(replay_logprob_batch)
        torch.testing.assert_close(initial_mean, torch.zeros_like(initial_mean))
        torch.testing.assert_close(initial_log_std, torch.zeros_like(initial_log_std))
        sampled_action, sampled_logprob, _ = trainer.actor.sample(replay_logprob_batch)
        replay_logprob, _ = trainer.actor.evaluate_actions(
            replay_logprob_batch,
            sampled_action,
            average_entropy=True,
        )
        torch.testing.assert_close(
            replay_logprob,
            sampled_logprob.squeeze(-1),
            rtol=1e-5,
            atol=1e-5,
        )
        model_success_obs = [_observation(1), _observation(2)]
        human_success_obs = [_observation(3), _observation(4)]
        failure_obs = [_observation(5), _observation(6)]
        actions = [np.array([0.2, -0.1], dtype=np.float32)] * 2
        trainer.add_episode(
            observations=model_success_obs,
            noise_actions=actions,
            success=True,
            source="model",
        )
        trainer.add_episode(
            observations=human_success_obs,
            noise_actions=[
                np.array([3.0, -0.1], dtype=np.float32),
                np.array([0.2, -4.0], dtype=np.float32),
            ],
            success=True,
            source="human",
        )
        trainer.add_episode(
            observations=failure_obs,
            noise_actions=actions,
            success=False,
            source="model",
        )

        first_success = trainer.replay_buffer.success_buffer.episodes[0]
        np.testing.assert_allclose([item.reward for item in first_success], [0.0, 1.0])
        np.testing.assert_allclose([item.returns for item in first_success], [0.99, 1.0])
        first_failure = trainer.replay_buffer.failure_buffer.episodes[0]
        np.testing.assert_allclose([item.reward for item in first_failure], [0.0, 0.0])
        np.testing.assert_allclose([item.returns for item in first_failure], [0.0, 0.0])
        human_success = trainer.replay_buffer.success_buffer.episodes[1]
        np.testing.assert_allclose(human_success[0].noise_action, [3.0, -0.1])
        np.testing.assert_allclose(human_success[1].noise_action, [0.2, -4.0])
        trainer.add_episode(
            observations=model_success_obs[:1],
            noise_actions=[np.array([3.0, 0.0], dtype=np.float32)],
            success=False,
            source="model",
        )

        initial_log_std_head = trainer.actor.policy.log_std_head.weight.detach().clone()
        metrics = _assert_update_semantics(trainer)
        if not all(np.isfinite(value) for value in metrics.values()):
            raise AssertionError(f"AWR update produced non-finite metrics: {metrics}")
        if torch.equal(initial_log_std_head, trainer.actor.policy.log_std_head.weight):
            raise AssertionError("AWR update did not train the Gaussian log-std head")

        awr_checkpoint = root / "awr_state_step1.pt"
        actor_checkpoint = root / "awr_actor_step1.pt"
        trainer.save_checkpoint(awr_checkpoint)
        trainer.save_actor_checkpoint(actor_checkpoint)
        actor_agent = DSRLActorAgent(device="cpu")
        actor_agent.load_checkpoint(actor_checkpoint, expected_distribution="gaussian")
        if actor_agent.update_step != 1:
            raise AssertionError(f"Infer actor update_step mismatch: {actor_agent.update_step}")
        if actor_agent.runtime is None or actor_agent.runtime.actor_distribution != "gaussian":
            raise AssertionError("Infer actor did not preserve Gaussian distribution metadata")

        resumed = AWRTrainer(cfg, actor_checkpoint_path=actor_checkpoint, seed=99)
        resumed.load_checkpoint(awr_checkpoint)
        if resumed.replay_buffer.size != trainer.replay_buffer.size:
            raise AssertionError("AWR replay was not restored")
        saved = load_checkpoint_state(awr_checkpoint)
        assert saved["awr_cfg"]["awr_loss_mode"] == args.loss_mode
        original_batch = trainer._sample_batch()
        resumed_batch = resumed._sample_batch()
        assert original_batch[3] == resumed_batch[3]
        for index in (0, 1, 2, 4):
            torch.testing.assert_close(original_batch[index], resumed_batch[index])
        # Continuing from checkpoint must preserve actor/value, optimizers and replay RNG.
        original_metrics = trainer.update(actor_updates=1, additional_value_updates=1)
        resumed_metrics = resumed.update(actor_updates=1, additional_value_updates=1)
        torch.testing.assert_close(original_metrics, resumed_metrics)
        for key in ("actor", "value", "actor_opt", "value_opt", "update_step"):
            torch.testing.assert_close(trainer.state_dict()[key], resumed.state_dict()[key])

        # Checkpoints predating the mode field mean standard, just like existing configs.
        saved["awr_cfg"].pop("awr_loss_mode")
        legacy_checkpoint = root / "legacy_standard.pt"
        save_checkpoint_state(saved, legacy_checkpoint)
        if args.loss_mode == "standard":
            resumed.load_checkpoint(legacy_checkpoint)
            saved["awr_cfg"]["awr_loss_mode"] = "success_label_active_mean"
            torch.save(saved, legacy_checkpoint)
        try:
            resumed.load_checkpoint(legacy_checkpoint)
        except ValueError as exc:
            assert "loss mode mismatch" in str(exc)
        else:
            raise AssertionError("Resuming with a different actor loss must be explicit")

        service_trainer = AWRTrainer(cfg, actor_checkpoint_path=actor_checkpoint, seed=5)
        server_cfg = AWRServerConfig(
            auto_train=True,
            checkpoint_dir=str(root / "server_checkpoints"),
            keep_last_n_checkpoints=0,
            save_checkpoint_after_round=False,
            infer_server_url=None,
            wrist_key=None,
        )
        service = AWRTrainService(
            cfg,
            server_cfg=server_cfg,
            actor_checkpoint_path=str(actor_checkpoint),
            inference_agent=object(),
            trainer=service_trainer,
        )
        service._build_pixels = lambda trajectory_dir, step_index: _observation(
            100 + int(step_index)
        )["pixels"]
        success_dir = _write_model_episode(root, success=True, seed=10)
        failure_dir = _write_model_episode(root, success=False, seed=20)
        server_result = service.train_mixed_rollout(
            model_traj_dirs=[str(success_dir), str(failure_dir)],
            human_traj_dirs=[],
            request_id="server_smoke",
        )
        if server_result["num_new_transitions"] != 4:
            raise AssertionError(f"Unexpected AWR server result: {server_result}")
        if "train_metrics" not in server_result:
            raise AssertionError("AWR server did not train after both replay sides became ready")
        metrics_path = Path(server_cfg.checkpoint_dir) / "metrics.jsonl"
        metric_records = [
            json.loads(line)
            for line in metrics_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(metric_records) != 1:
            raise AssertionError(f"Expected one persisted AWR round, got {metric_records}")
        metric_record = metric_records[0]
        if metric_record["request_id"] != "server_smoke":
            raise AssertionError(f"Unexpected persisted request_id: {metric_record}")
        if metric_record["num_new_transitions"] != 4:
            raise AssertionError(f"Unexpected persisted transition count: {metric_record}")
        for key, value in server_result["train_metrics"].items():
            if metric_record[key] != value:
                raise AssertionError(
                    f"Persisted AWR metric mismatch for {key}: "
                    f"record={metric_record[key]} result={value}"
                )

        human_dir = root / "human_success_traj"
        human_dir.mkdir()
        (human_dir / "meta.json").write_text(
            json.dumps({"success": True, "is_reset": False}),
            encoding="utf-8",
        )
        human_observation = _observation(300)
        human_target_result = {
            "target_entries": [
                {
                    "traj_dir": str(human_dir),
                    "step_index": 0,
                    "is_augmented": False,
                    "pixels": human_observation["pixels"],
                    "state": human_observation["state"],
                    "noise_target": np.array([0.1, -0.2], dtype=np.float32),
                }
            ],
            "num_human_samples": 1,
            "num_target_views": 1,
        }
        with patch(
            "src.tool.awr_train_server.build_actor_targets_in_memory",
            return_value=human_target_result,
        ):
            human_episodes, _ = service.build_human_episodes([human_dir])
        if len(human_episodes) != 1 or human_episodes[0]["source"] != "human":
            raise AssertionError(f"Unexpected AWR human episode: {human_episodes}")
        service.ingest_episode(human_episodes[0])
        if len(service_trainer.replay_buffer.success_buffer) != 3:
            raise AssertionError("AWR human success was not added to success replay")

        checkpoints = service.save_checkpoint("server_smoke")
        for checkpoint_path in checkpoints.values():
            if not Path(checkpoint_path).is_file():
                raise AssertionError(f"Missing AWR server checkpoint: {checkpoint_path}")
        server_actor = DSRLActorAgent(device="cpu")
        server_actor.load_checkpoint(checkpoints["actor_local"])

        print(
            "AWR smoke passed: "
            f"loss_mode={args.loss_mode} "
            f"value_loss={metrics['value_loss']:.6f} "
            f"actor_loss={metrics['actor_loss']:.6f} "
            f"success_replay={len(trainer.replay_buffer.success_buffer)} "
            f"failure_replay={len(trainer.replay_buffer.failure_buffer)} "
            f"server_step={service_trainer.update_step}"
        )


if __name__ == "__main__":
    main()
