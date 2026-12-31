"""Offline round, checkpoint and collection contracts. No model download or hardware."""

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from nsl_robot.config import load_learner_config
from nsl_robot.rl.distributions import gaussian_statistics
from nsl_robot.trainer.PPOTrainer import PPOConfig
from nsl_robot.trainer.SACTrainer import SACConfig
from nsl_robot.rounds import (
    collect_decision,
    load_episode,
    make_trainer,
    save_episode,
    update_round,
)


def small_config(name, model=None):
    cfg = load_learner_config(name, model=model, device="cpu")
    cfg.dsrl.update(
        dict(
            state_dim=5,
            pixel_height=64,
            pixel_width=64,
            actor_hidden_dims=[16, 16],
            critic_hidden_dims=[16, 16],
            cnn_features=[4, 4, 4, 4],
            latent_dim=8,
        )
    )
    section = cfg.awr if name == "awr" else cfg.dsrl
    section.device = "cpu"
    section.batch_size = 4
    if name == "sac":
        section.critic_update_ratio = 2
    else:
        section.value_hidden_dim = 16
        section.value_num_layers = 2
        if name == "awr":
            section.actor_update_ratio = 1
            section.additional_value_update_ratio = 1
    return cfg


def episode(trainer, path, success):
    decisions = []
    for i in range(4):
        obs = dict(
            state=np.arange(5, dtype=np.float32) + i,
            pixels=np.full((64, 64, 6), i + 1, dtype=np.uint8),
        )
        decisions.append(collect_decision(trainer, obs))
    save_episode(path, decisions, success=success)
    return load_episode(path)


@pytest.mark.parametrize("name", ["awr", "sac", "ppo"])
def test_online_round(name, tmp_path):
    torch.set_num_threads(2)
    cfg = small_config(name)
    trainer = make_trainer(cfg)
    episodes = [episode(trainer, tmp_path / f"{i}.npz", bool(i)) for i in range(2)]
    old = [p.detach().clone() for p in trainer.actor.parameters()]
    result = update_round(trainer, "first", episodes)
    assert trainer.update_step > 0
    assert any(not torch.equal(x, y) for x, y in zip(old, trainer.actor.parameters()))
    assert result
    path = tmp_path / "updated.pt"
    trainer.save_checkpoint(path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    assert payload["update_step"] == trainer.update_step
    restored = make_trainer(cfg, path)
    assert restored.update_step == trainer.update_step
    for a, b in zip(restored.actor.parameters(), trainer.actor.parameters()):
        torch.testing.assert_close(a, b)
    if name == "ppo":
        assert update_round(restored, "first", episodes)["duplicate_round"]
        with pytest.raises(ValueError):
            update_round(restored, "second", episodes)
    else:
        assert restored.replay_buffer.size == trainer.replay_buffer.size
        update_round(restored, "second", episodes)
        assert restored.update_step > trainer.update_step


def test_ppo_accepts_earlier_joint_configs_and_rejects_mean():
    cfg = small_config("ppo")
    assert cfg.dsrl.ppo_logprob_reduction == "joint"
    del cfg.dsrl.ppo_logprob_reduction
    assert PPOConfig.from_cfg(cfg).ppo_logprob_reduction == "joint"
    cfg.dsrl.ppo_logprob_reduction = "mean"
    with pytest.raises(ValueError, match="joint"):
        PPOConfig.from_cfg(cfg)


def test_ppo_uses_joint_density_for_collection_and_update():
    trainer = make_trainer(small_config("ppo"))
    obs = dict(state=np.zeros(5), pixels=np.zeros((64, 64, 6), dtype=np.uint8))
    record = collect_decision(trainer, obs)
    action = torch.as_tensor(record["noise_action"])[None]
    mean, logstd = trainer.actor(trainer._observations([record]))
    expected = torch.distributions.Normal(mean, logstd.exp()).log_prob(action).sum(-1)
    assert record["ppo"]["old_logprob"] == pytest.approx(expected.item(), abs=1e-4)
    zeros = torch.zeros_like(action)
    before = gaussian_statistics(zeros, zeros, zeros)[0]
    after = gaussian_statistics(zeros + 0.25, zeros, zeros)[0]
    torch.testing.assert_close(after - before, -torch.ones_like(before))


def test_missing_behavior_receipt(tmp_path):
    trainer = make_trainer(small_config("ppo"))
    sampled = episode(trainer, tmp_path / "rollout.npz", True)
    sampled["steps"][0].pop("ppo")
    with pytest.raises(ValueError):
        update_round(trainer, "invalid", [sampled])
    assert trainer.update_step == 0


@pytest.mark.parametrize("model", ["pi0", "pi05", "smolvla"])
def test_sac_robot_noise_limit(model):
    cfg = load_learner_config("sac", model=model, device="cpu")
    assert make_trainer(cfg).actor.action_limit == 5.0
    del cfg.dsrl.noise_action_limit
    assert SACConfig.from_cfg(cfg).noise_action_limit == 5.0
    cfg.dsrl.noise_action_limit = 1.0
    assert SACConfig.from_cfg(cfg).noise_action_limit == 1.0


def test_sac_initial_gaussian_bypasses_actor(monkeypatch):
    trainer = make_trainer(small_config("sac"))
    obs = dict(state=np.zeros(5), pixels=np.zeros((64, 64, 6), dtype=np.uint8))

    def unexpected_call(*args):
        pytest.fail("Initial SAC collection must bypass the squashed actor")

    monkeypatch.setattr(trainer.actor, "sample", unexpected_call)
    assert collect_decision(trainer, obs)["noise_action"].shape == (32,)


def test_controller_episode(tmp_path):
    import json

    import msgpack

    (tmp_path / "meta.json").write_text(json.dumps(dict(success=True, is_reset=True)))
    for key, value in [("primary", 12), ("wrist", 234)]:
        np.save(
            tmp_path / (key + ".npy"), np.full((2, 3, 64, 64), value, dtype=np.uint8)
        )
    steps = [dict(state=[1, 2, 3, 4, 5], noise_action=[0.25] * 32, step_index=1)]
    (tmp_path / "dsrl_episode.msgpack").write_bytes(msgpack.packb({"steps": steps}))
    episode = load_episode(tmp_path)
    assert episode["success"] is False
    pixels = episode["steps"][0]["observation"]["pixels"]
    assert list(pixels[0, 0]) == [12, 12, 12, 234, 234, 234]


def test_cli_train_and_protect_previous_checkpoint(tmp_path, capsys):
    import json

    from train import main

    cfg = small_config("ppo")
    config = tmp_path / "config.yaml"
    OmegaConf.save(cfg, config)
    initial = tmp_path / "round0.pt"
    trained = tmp_path / "round1.pt"
    args = ["ppo", "--config", str(config), "--device", "cpu"]
    main([*args, "--init", "--output", str(initial)])
    assert json.loads(capsys.readouterr().out)["step"] == 0
    agent = make_trainer(cfg, initial)
    rollouts = [tmp_path / f"{i}.npz" for i in range(2)]
    for i, path in enumerate(rollouts):
        episode(agent, path, bool(i))
    main(
        [
            *args,
            "--resume",
            str(initial),
            "--round-id",
            "first",
            "--episodes",
            *map(str, rollouts),
            "--output",
            str(trained),
        ]
    )
    step = json.loads(capsys.readouterr().out)["step"]
    assert step > 0
    assert make_trainer(cfg, trained).update_step == step
    with pytest.raises(SystemExit) as exc:
        main([*args, "--init", "--output", str(trained)])
    assert exc.value.code == 2
    assert make_trainer(cfg, trained).update_step == step


@pytest.mark.parametrize("algorithm", ["ppo", "sac", "awr"])
def test_pi0_learner_identity(algorithm, tmp_path):
    cfg = small_config(algorithm, model="pi0")
    path = tmp_path / "learner.pt"
    make_trainer(cfg).save_checkpoint(path)
    make_trainer(cfg, path)
    with pytest.raises(ValueError, match="policy type"):
        make_trainer(small_config(algorithm, model="pi05"), path)
