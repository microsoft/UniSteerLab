from argparse import Namespace
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
from train import TASKS, config
from src.utils.dsrl_checkpoint import (
    build_dsrl_config_identity,
    config_identities_semantically_equal,
)
from src.runners.dsrl_robotwin_multitask import (
    RobotwinDSRLMultitaskAWRTrainer,
    RobotwinDSRLMultitaskPPOTrainer,
    RobotwinDSRLMultitaskSACTrainer,
)


@pytest.mark.parametrize(
    "trainer",
    [
        RobotwinDSRLMultitaskAWRTrainer,
        RobotwinDSRLMultitaskPPOTrainer,
        RobotwinDSRLMultitaskSACTrainer,
    ],
)
@pytest.mark.parametrize("difficulty", ["easy", "hard"])
@pytest.mark.parametrize("model", ["smolvla", "pi0"])
def test_single_task_manifest_pairs(trainer, difficulty, model):
    assert len(TASKS) == 8
    for task in TASKS:
        args = Namespace(
            algorithm=trainer.multitask_algorithm,
            model=model,
            difficulty=difficulty,
            task=task,
            checkpoint=Path("base"),
            output=Path("out"),
            resume=None,
            robotwin=Path("robotwin"),
        )
        cfg = config(args)
        assert not {"wandb", "cluster", "rollout", "reward", "critic"}.intersection(cfg)
        assert "fsdp_config" not in cfg.actor
        assert not {"failure_tail_fraction", "awr_failure_loss_coef"}.intersection(cfg.algorithm)
        assert cfg.actor.model.dsrl_model_variant == f"{model}_pooled_proprio"
        assert cfg.runner.robotwin_multitask.epochs == 30
        assert cfg.runner.robotwin_multitask.rollouts_per_scenario == 8
        assert cfg.env.train.task_name == cfg.env.eval.task_name == task
        assert cfg.runner.robotwin_multitask.replay_mode == "task_aware"
        if args.algorithm == "ppo":
            assert cfg.algorithm.ppo_logprob_reduction == "joint"


def test_ppo_checkpoint_distinguishes_legacy_mean_replay():
    cfg = config(Namespace(
        algorithm="ppo", difficulty="easy", task=TASKS[0], checkpoint=Path("base"),
        output=Path("out"), resume=None, robotwin=Path("robotwin"),
    ))
    current = build_dsrl_config_identity(cfg, algorithm="dsrl_ppo")
    del cfg.algorithm.ppo_logprob_reduction
    assert build_dsrl_config_identity(cfg, algorithm="dsrl_ppo") == current
    legacy = deepcopy(current)
    legacy["algorithm_config"].pop("ppo_logprob_reduction", None)
    assert not config_identities_semantically_equal(legacy, current)
    legacy["algorithm_config"]["ppo_logprob_reduction"] = "mean"
    assert not config_identities_semantically_equal(legacy, current)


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


def test_awr_rollout_diagnostics_normalize_by_task():
    import torch
    from src.utils.noise_distribution_logging import _awr_diagnostic_scalar_metrics

    trainer = object.__new__(RobotwinDSRLMultitaskAWRTrainer)
    trainer.rank = 0
    trainer.device = "cpu"
    trainer.value_net = torch.nn.Flatten(0)
    trainer.noise_analysis_actor_batch_size = 2
    trainer.advantage_normalization_mode = "per_task"
    trainer.do_adv_norm = True
    trainer.adv_norm_eps = 1e-8
    trainer.advantage_clip = 10.0
    trainer.awr_loss_mode = "success_label_active_mean"
    trainer.awr_beta = 0.5
    trainer.awr_weight_clip_min = -20.0
    trainer.awr_weight_clip_max = 20.0
    trainer.awr_max_weight = 20.0
    episodes = [
        SimpleNamespace(
            task_id=task,
            transitions=[
                SimpleNamespace(state=torch.tensor([baseline]), returns=float(ok), success=ok)
            ],
        )
        for task, baseline in enumerate([0.0, 0.5])
        for ok in (False, True)
    ]
    arrays = trainer._compute_awr_rollout_diagnostics(episodes)
    assert arrays["diagnostic_awr_advantage_normalized"].tolist() == pytest.approx(
        [-1.0, 1.0, -1.0, 1.0]
    )
    arrays["success"] = torch.tensor([False, True, False, True]).numpy()
    metrics = _awr_diagnostic_scalar_metrics(arrays, prefix="awr")
    assert metrics["awr/success_active_fraction"] == 1.0
    assert metrics["awr/failure_active_fraction"] == 0.0
