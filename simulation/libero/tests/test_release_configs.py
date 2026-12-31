from argparse import Namespace
from pathlib import Path

import pytest
from train import config
from src.runners.dsrl_multitask_actor_learner import configure_multitask_epoch_runtime
from src.utils.dsrl_checkpoint import build_dsrl_config_identity


@pytest.mark.parametrize("algorithm", ["ppo", "sac", "awr"])
@pytest.mark.parametrize("model", ["pi0", "pi05", "smolvla"])
def test_schedule(model, algorithm):
    cfg = config(
        Namespace(
            model=model,
            algorithm=algorithm,
            checkpoint=Path("base"),
            output=Path("tmp"),
            resume=None,
        )
    )
    sched = configure_multitask_epoch_runtime(cfg)
    assert not {"wandb", "cluster", "rollout", "reward", "critic"}.intersection(cfg)
    assert "fsdp_config" not in cfg.actor
    assert not {"failure_tail_fraction", "awr_failure_loss_coef"}.intersection(cfg.algorithm)
    assert sched.rollout_batches_per_epoch == 8
    assert cfg.runner.max_iters == 480
    assert cfg.actor.model.dsrl_model_variant == model + "_pooled_proprio"
    assert (
        cfg.runner.multitask_actor_learner.data_pipeline
        == "mixed_task_task_aware_split"
    )
    assert cfg.runner.num_execute_steps == 10
    assert cfg.runner.train_envs_per_device == 8
    assert cfg.actor.model.dsrl_single_noise_dim == 32
    a = cfg.algorithm
    if algorithm == "ppo":
        assert (
            a.ppo_logprob_reduction == "joint" and a.ppo_training_mode == "split_replay"
        )
        assert a.actor_update_ratio == a.additional_value_update_ratio == 20
        joint = build_dsrl_config_identity(cfg, algorithm="dsrl_ppo")
        assert joint["algorithm_config"]["ppo_logprob_reduction"] == "joint"
        del a.ppo_logprob_reduction
        assert build_dsrl_config_identity(cfg, algorithm="dsrl_ppo") == joint
    if algorithm == "awr":
        assert (
            a.awr_loss_mode == "success_label_active_mean"
            and a.actor_update_ratio == 10
        )
    if algorithm == "sac":
        assert a.dsrl_sac_noise_action_limit == 1 and a.dsrl_sac_initial_rollout_bypass
        assert a.dsrl_sac_utd_ratio == 80 and a.dsrl_sac_actor_update_interval == 2


def test_cli_backbones():
    from src.config import SupportedModel

    assert {model.value for model in SupportedModel} == {"smolvla", "pi0", "pi05"}


def test_awr_success_loss_and_gradients():
    import torch
    from src.runners.dsrl_awr_loss import compute_awr_actor_loss

    logprob = torch.tensor([-1.0, -3.0, -2.0], requires_grad=True)
    weights = torch.tensor([2.0, 9.0, 1.0], requires_grad=True)
    loss, positive, fraction = compute_awr_actor_loss(
        logprob=logprob,
        weights=weights,
        entropy=torch.tensor([1.0, 20.0, 3.0]),
        entropy_coef=0.25,
        raw_advantages=torch.tensor([-1.0, 0.0, 1.0]),
        success_mask=torch.tensor([True, False, True]),
        loss_mode="success_label_active_mean",
    )
    loss.backward()
    assert loss.item() == 1.5 and positive.item() == 2.0
    assert fraction.item() == pytest.approx(2 / 3)
    torch.testing.assert_close(logprob.grad, torch.tensor([-1.0, 0.0, -0.5]))
    assert weights.grad is None


def test_legacy_pi0_statistics():
    import torch
    from src.models.embodiment.pi_flow_policy import pop_pi0_stats

    weights = {"model.state_proj.weight": torch.ones(1)}
    assert pop_pi0_stats(weights) is None
    for name in ("normalize_targets.buffer_action", "unnormalize_outputs.buffer_action",
                 "normalize_inputs.buffer_observation_state"):
        weights[name + ".mean"] = torch.ones(1)
        weights[name + ".std"] = torch.ones(1) * 2
    stats = pop_pi0_stats(weights)
    assert stats["observation.state"]["std"].item() == 2
    assert stats["action"]["mean"].item() == 1
    assert list(weights) == ["model.state_proj.weight"]
