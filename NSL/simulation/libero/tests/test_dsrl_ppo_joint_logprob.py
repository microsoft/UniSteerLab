"""Joint PPO ratios, split replay, regularization and update budgets."""

import pytest
import torch
from omegaconf import OmegaConf

from src.models.embodiment.modules.gaussian_policy import GaussianPolicy
from src.runners.dsrl_ppo import (
    LiberoDSRLPPOTrainer,
    compute_initial_gaussian_reference_kl,
)


def test_ppo_rejects_mean_reduction():
    trainer = object.__new__(LiberoDSRLPPOTrainer)
    cfg = OmegaConf.create({"algorithm": {"ppo_logprob_reduction": "mean"}})
    with pytest.raises(ValueError, match="joint"):
        trainer._initialize_ppo_training_state(cfg)


def test_joint_ratio_matches_32d_gaussian_and_keeps_regularizers():
    torch.manual_seed(42)
    runner = object.__new__(LiberoDSRLPPOTrainer)
    runner.uses_actor_pixels = False
    runner.ppo_training_mode = "split_replay"
    runner.actor = GaussianPolicy(3, 32, hidden_dims=(16,), log_std_init=-0.4)
    states = torch.randn(64, 3)
    torch.manual_seed(7)
    with torch.no_grad():
        actions, old_joint, sample_entropy, old_mean, old_logstd = (
            runner._sample_noise_policy(states, False)
        )
        evaluated, _, _, _ = runner._evaluate_actions_ddp(states, actions, True)
    torch.testing.assert_close(evaluated, old_joint, atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(
        (evaluated - old_joint).exp(), torch.ones_like(old_joint), atol=2e-5, rtol=1e-5
    )

    old_normal = torch.distributions.Normal(old_mean, old_logstd.exp())
    torch.testing.assert_close(sample_entropy, old_normal.entropy().mean(-1))

    with torch.no_grad():
        runner.actor.mean_layer.bias.add_(0.03)
        runner.actor.log_std_layer.bias.sub_(0.02)
    new_joint, entropy, mean, logstd = runner._evaluate_actions_ddp(states, actions, True)
    normal = torch.distributions.Normal(mean, logstd.exp())
    latent = actions.atanh()
    expected_log_ratio = (normal.log_prob(latent) - old_normal.log_prob(latent)).sum(-1)
    torch.testing.assert_close(
        new_joint - old_joint, expected_log_ratio, atol=3e-5, rtol=2e-4
    )
    torch.testing.assert_close(entropy, normal.entropy().mean(-1))
    kl = compute_initial_gaussian_reference_kl(mean, logstd, reference_logstd=0.0)[0]
    prior = torch.distributions.Normal(torch.zeros_like(mean), torch.ones_like(mean))
    torch.testing.assert_close(kl, torch.distributions.kl_divergence(normal, prior).mean())
    joint_ratio = (new_joint - old_joint).exp()
    mean_ratio = (expected_log_ratio / actions.shape[-1]).exp()
    assert ((joint_ratio - 1).abs() > 0.2).sum() > ((mean_ratio - 1).abs() > 0.2).sum()


def test_split_replay_joint_update_budget_and_buffer_consumption():
    from tests.test_dsrl_component_ablations import tiny_runner
    from src.runners.dsrl_multitask_actor_learner import (
        CollectedEpisode,
        MIXED_TASK_TASK_AWARE_SPLIT,
    )
    from src.runners.dsrl_replay import Transition

    runner = tiny_runner("ppo", MIXED_TASK_TASK_AWARE_SPLIT)
    runner.actor = GaussianPolicy(3, 32, hidden_dims=(8,), log_std_init=0.0)
    runner.actor_optimizer = torch.optim.AdamW(runner.actor.parameters(), lr=1e-5)
    runner.actor_update_ratio = runner.additional_value_update_ratio = 20.0
    episodes = []
    for task in (0, 1):
        for success in (True, False):
            transitions = []
            for step in range(3):
                state = torch.tensor([float(task), step / 10, 1.0])
                with torch.no_grad():
                    action, logprob, _, _, _ = runner._sample_noise_policy(
                        state[None], False
                    )
                transitions.append(
                    Transition(
                        state=state,
                        next_state=state + 0.1,
                        action=action[0],
                        old_logprob=logprob[0],
                        reward=torch.tensor(float(success and step == 2)),
                        done=torch.tensor(step == 2),
                        success=success and step == 2,
                        task_id=task,
                    )
                )
            episodes.append(
                CollectedEpisode(
                    task_id=task,
                    reset_state_id=0,
                    rollout_index=int(success),
                    transitions=tuple(transitions),
                )
            )
    count = runner._ingest_global_episodes(episodes)
    metrics = runner._run_centralized_update(count)
    expected_updates = round(20 * count / runner.global_minibatch_size)
    assert metrics["actor_updates"] == expected_updates
    assert metrics["value_updates"] == 2 * expected_updates
    assert metrics["ratio_update0"] == pytest.approx(1.0, abs=1e-4)
    assert metrics["ppo_joint_logprob"] == 1.0
    runner._finalize_replay_update(metrics)
    assert len(runner.replay_buffer) == 0
