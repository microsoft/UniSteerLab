"""Replay-distribution and real optimizer-loop checks, without VLA/env loading."""

import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.models.embodiment.modules.gaussian_policy_unsquashed import GaussianPolicy
from src.models.embodiment.modules.entropy_tunning import EntropyTemperature
from src.runners.dsrl_multitask_actor_learner import (
    CollectedEpisode,
    LiberoDSRLMultitaskAWRTrainer,
    LiberoDSRLMultitaskPPOTrainer,
    LiberoDSRLMultitaskSACTrainer,
    MIXED_TASK_TASK_AWARE_EMPIRICAL,
    TASK_BLOCKED_GLOBAL_SPLIT,
    TASK_BLOCKED_GLOBAL_UNIFORM,
)
from src.runners.dsrl_replay import (
    TaskAwareSuccessFailureReplayBuffer,
    TaskAwareSuccessFailureSACReplayBuffer,
    Transition,
    UniformCompletedReplayBuffer,
)
from src.runners.dsrl_sac import DSRLSACTwinQCritic
from src.runners.dsrl_value import DSRLDistributionalValueNet, DSRLScalarValueNet


def episode(task=0, success=True, length=3, offset=0):
    return [
        Transition(
            state=torch.tensor([float(task), i / 10, 1.0]),
            next_state=torch.tensor([float(task), (i + 1) / 10, 1.0]),
            action=torch.tensor([0.2, -0.1]),
            old_logprob=torch.tensor(-1.0),
            reward=torch.tensor(float(success and i == length - 1)),
            done=torch.tensor(i == length - 1),
            success=success and i == length - 1,
            task_id=task,
            executed_steps=offset + i,
        )
        for i in range(length)
    ]


def task_buffer(cls, mode="empirical"):
    return cls(
        task_ids=(0, 1),
        success_capacity=200,
        failure_capacity=200,
        num_envs=1,
        verbose=False,
        success_sample_ratio=0.5,
        recent_success_window=100,
        outcome_sampling=mode,
    )


@pytest.mark.parametrize(
    "cls", [TaskAwareSuccessFailureReplayBuffer, TaskAwareSuccessFailureSACReplayBuffer]
)
def test_empirical_draws_keep_tasks_equal_and_use_resident_chunk_proportions(cls):
    buffer = task_buffer(cls)
    # Task 0 is 10% success; task 1 has no successes at all.
    for task, successes in [(0, 1), (1, 0)]:
        for i in range(10):
            buffer.add_completed_trajectory(
                episode(task, i < successes, length=1), task_id=task, gamma=0.99
            )
    np.random.seed(123)
    draws = buffer.sample(20000)
    assert sum(t.task_id == 0 for t in draws) == 10000
    assert sum(t.task_id == 1 for t in draws) == 10000
    fraction = sum(t.success for t in draws if t.task_id == 0) / 10000
    assert 0.08 < fraction < 0.12
    assert not any(t.success for t in draws if t.task_id == 1)
    restored = task_buffer(cls)
    restored.load_state_dict(copy.deepcopy(buffer.state_dict()))
    rng = np.random.get_state()
    expected = [(t.task_id, t.success) for t in buffer.sample(128)]
    np.random.set_state(rng)
    assert [(t.task_id, t.success) for t in restored.sample(128)] == expected
    with pytest.raises(ValueError, match="sampling mode mismatch"):
        task_buffer(cls, "balanced").load_state_dict(buffer.state_dict())


@pytest.mark.parametrize(
    "cls", [TaskAwareSuccessFailureReplayBuffer, TaskAwareSuccessFailureSACReplayBuffer]
)
def test_empirical_ready_with_only_failures(cls):
    buffer = task_buffer(cls)
    for task in (0, 1):
        buffer.add_completed_trajectory(episode(task, False), task_id=task, gamma=0.99)
    assert buffer.ready(64)
    assert len(buffer.sample(64)) == 64
    assert not task_buffer(cls, "balanced").ready(64)


def test_uniform_fifo_labels_returns_and_resume(tmp_path):
    buffer = UniformCompletedReplayBuffer(capacity=4, num_envs=1, verbose=False)
    first = episode(success=True, length=3)
    buffer.add_completed_trajectory(first, gamma=0.9, env_id=0)
    assert [buffer._outcome(t) for t in first] == [True] * 3
    assert [t.success for t in first] == [False, False, True]
    assert [t.returns for t in first] == pytest.approx([0.81, 0.9, 1.0])
    buffer.add_completed_trajectory(
        episode(1, False, length=3, offset=3), gamma=0.9, env_id=0
    )
    assert [t.executed_steps for t in buffer.data] == [2, 3, 4, 5]
    assert buffer.success_size() == 1 and buffer.failure_size() == 3
    path = tmp_path / "replay.pt"
    torch.save(buffer.state_dict(), path)
    restored = UniformCompletedReplayBuffer(capacity=4, num_envs=1, verbose=False)
    restored.load_state_dict(torch.load(path, weights_only=False))
    np.random.seed(7)
    draws = restored.sample_with_outcomes(10000)
    assert 0.23 < sum(label for _, label in draws) / len(draws) < 0.27
    assert all(t.mc_return_valid for t, _ in draws)
    # Single-class data uses all capacity instead of leaving half reserved.
    restored.add_completed_trajectory(episode(1, False, length=4), gamma=0.9, env_id=0)
    assert restored.ready(64) and restored.failure_size() == 4
    assert len(restored._episode_outcomes) == len(restored)
    restored.add_completed_trajectory(episode(0, True, length=9), gamma=0.9, env_id=0)
    assert len(restored._episode_outcomes) == len(restored) == 4
    assert restored.success_size() == 4


def tiny_runner(algorithm, pipeline, *, device="cpu"):
    cls = {
        "awr": LiberoDSRLMultitaskAWRTrainer,
        "ppo": LiberoDSRLMultitaskPPOTrainer,
        "sac": LiberoDSRLMultitaskSACTrainer,
    }[algorithm]
    runner = object.__new__(cls)
    runner.__dict__.update(
        rank=0,
        world_size=1,
        device=torch.device(device),
        uses_actor_pixels=False,
        dsrl_model_variant="smolvla_pooled_proprio",
        train_envs_per_device=1,
        scenario_scheduler=SimpleNamespace(task_ids=(0, 1)),
        multitask_data_pipeline=pipeline,
        _global_episode_counter=0,
        ppo_clear_replay_after_cycle=True,
        ppo_training_mode="split_replay",
        ppo_update_epochs=1,
        local_minibatch_size=32,
        global_minibatch_size=32,
        actor_updates_per_iter=2,
        additional_value_updates_per_iter=2,
        chunk_gamma=0.99,
        gae_lambda=0.95,
        do_adv_norm=True,
        adv_norm_eps=1e-8,
        advantage_clip=3.0,
        max_log_ratio=20.0,
        grad_clip=1.0,
        ppo_clip=0.2,
        entropy_coef=0.01 if algorithm == "ppo" else 0.0,
        reference_kl_coef=0.005,
        reference_actor_logstd=0.0,
        dsrl_value_head_type="scalar",
        dsrl_value_v_min=0.0,
        dsrl_value_v_max=1.0,
        _ref_value_count=0,
        _ref_value_running_mean=0.0,
        gpu_training_time_attempt_cumulative_sec=0.0,
        gpu_training_time_cumulative_sec=0.0,
        awr_loss_mode="success_label_active_mean",
        awr_beta=0.5,
        awr_weight_clip_min=-20.0,
        awr_weight_clip_max=20.0,
        awr_max_weight=20.0,
        awr_split_replay_enabled=pipeline != TASK_BLOCKED_GLOBAL_UNIFORM,
        sac_split_replay_enabled=pipeline != TASK_BLOCKED_GLOBAL_UNIFORM,
        sac_noise_action_limit_active=False,
        sac_noise_action_limit=None,
        sac_initial_rollout_bypass=False,
        total_sac_actor_updates=0,
        streaming_critic_update_index=0,
        sac_actor_update_interval=2,
        sac_td_mc_aux_enabled=True,
        sac_td_mc_aux_loss_weight=0.5,
        sac_value_no_entropy_backup=True,
        sac_target_tau=0.005,
        sac_alpha=0.006,
        entropy_temp=None,
        alpha_optimizer=None,
        _stream_iter_gpu_training_timings=[],
    )
    runner.actor = GaussianPolicy(3, 2, hidden_dims=(8,)).to(device)
    runner.actor_optimizer = torch.optim.AdamW(runner.actor.parameters(), lr=1e-3)
    if algorithm == "sac":
        runner.critic = DSRLSACTwinQCritic(3, 2, 8, 1, True).to(device)
        runner.target_critic = copy.deepcopy(runner.critic)
        runner.critic_optimizer = torch.optim.AdamW(runner.critic.parameters(), lr=1e-3)
        runner.replay_buffer = runner._create_sac_split_replay_buffer(
            success_capacity=100,
            failure_capacity=100,
            success_sample_ratio=0.5,
            recent_success_window=100,
        )
    else:
        runner.value_net = DSRLScalarValueNet(3, hidden_dim=8, num_layers=1).to(device)
        runner.value_optimizer = torch.optim.AdamW(
            runner.value_net.parameters(), lr=1e-3
        )
        runner.replay_buffer = runner._create_split_replay_buffer(
            success_capacity=100, failure_capacity=100, success_sample_ratio=0.5
        )
    return runner


def ingest(runner, outcomes=(True, False)):
    episodes = [
        CollectedEpisode(
            task_id=task,
            reset_state_id=0,
            rollout_index=i,
            transitions=tuple(episode(task, outcome)),
        )
        for task in (0, 1)
        for i, outcome in enumerate(outcomes)
    ]
    return runner._ingest_global_episodes(episodes)


def update(runner):
    if runner.multitask_algorithm == "sac":
        return runner._run_sac_updates(4)
    if runner.multitask_algorithm == "awr":
        return runner._run_awr_epoch()
    return runner._run_ppo_epoch()


@pytest.mark.parametrize("algorithm", ["sac", "ppo", "awr"])
@pytest.mark.parametrize(
    "pipeline",
    [
        MIXED_TASK_TASK_AWARE_EMPIRICAL,
        TASK_BLOCKED_GLOBAL_UNIFORM,
        TASK_BLOCKED_GLOBAL_SPLIT,
    ],
)
def test_actual_optimizer_loop_with_new_sampling(algorithm, pipeline):
    torch.manual_seed(42)
    runner = tiny_runner(algorithm, pipeline)
    assert ingest(runner) == 12
    before = copy.deepcopy(runner.actor.state_dict())
    metrics = update(runner)
    assert metrics["actor_updates"] == 2
    assert all(np.isfinite(value) for value in metrics.values())
    assert any(
        not torch.equal(value, before[key])
        for key, value in runner.actor.state_dict().items()
    )
    runner._finalize_replay_update(metrics)
    assert len(runner.replay_buffer) == (0 if algorithm == "ppo" else 12)


@pytest.mark.parametrize(
    "pipeline", [MIXED_TASK_TASK_AWARE_EMPIRICAL, TASK_BLOCKED_GLOBAL_UNIFORM]
)
def test_failure_only_draws_update_value_not_actor_even_with_adam_momentum(pipeline):
    runner = tiny_runner("awr", pipeline)
    ingest(runner)  # Establish nonzero Adam momentum before an all-failure cycle.
    update(runner)
    runner.replay_buffer.clear()
    ingest(runner, (False,))
    actor_before = copy.deepcopy(runner.actor.state_dict())
    actor_steps = [
        state["step"].item() for state in runner.actor_optimizer.state.values()
    ]
    value_before = copy.deepcopy(runner.value_net.state_dict())
    metrics = update(runner)
    assert metrics["actor_updates"] == 0
    assert metrics["actor_updates_skipped_no_success"] == 2
    assert metrics["value_updates"] == 4
    for key, value in runner.actor.state_dict().items():
        assert torch.equal(value, actor_before[key])
    assert actor_steps == [
        state["step"].item() for state in runner.actor_optimizer.state.values()
    ]
    assert any(
        not torch.equal(value, value_before[key])
        for key, value in runner.value_net.state_dict().items()
    )


@pytest.mark.parametrize("algorithm", ["ppo", "sac"])
@pytest.mark.parametrize(
    "pipeline", [MIXED_TASK_TASK_AWARE_EMPIRICAL, TASK_BLOCKED_GLOBAL_UNIFORM]
)
def test_ppo_and_sac_update_without_successes(algorithm, pipeline):
    runner = tiny_runner(algorithm, pipeline)
    ingest(runner, (False,))
    assert update(runner)["actor_updates"] == 2


def test_ppo_global_split_cycle_clears_skipped_batch():
    runner = tiny_runner("ppo", TASK_BLOCKED_GLOBAL_SPLIT)
    ingest(runner, (False,))
    metrics = update(runner)
    assert metrics == {}
    runner._finalize_replay_update(metrics)
    assert len(runner.replay_buffer) == 0
    assert metrics["ppo_consumed_replay_size"] == 0
    assert metrics["ppo_discarded_replay_size"] == 6


@pytest.mark.parametrize("algorithm", ["awr", "sac"])
def test_uniform_off_policy_replay_accepts_multiple_cycles(algorithm):
    runner = tiny_runner(algorithm, TASK_BLOCKED_GLOBAL_UNIFORM)
    ingest(runner)
    update(runner)
    assert ingest(runner) == 12
    assert len(runner.replay_buffer) == 24


def test_legacy_global_ppo_clearing_is_opt_in():
    runner = tiny_runner("ppo", TASK_BLOCKED_GLOBAL_SPLIT)
    runner.ppo_clear_replay_after_cycle = False
    ingest(runner)
    runner._finalize_replay_update({"actor_updates": 2.0})
    assert len(runner.replay_buffer) == 12


@pytest.mark.parametrize("algorithm", ["awr", "ppo", "sac"])
@pytest.mark.parametrize(
    "pipeline", [MIXED_TASK_TASK_AWARE_EMPIRICAL, TASK_BLOCKED_GLOBAL_UNIFORM]
)
def test_optimizer_and_replay_resume_reproduce_next_update(
    algorithm, pipeline, tmp_path
):
    runner = tiny_runner(algorithm, pipeline)
    ingest(runner)
    metrics = update(runner)
    runner._finalize_replay_update(metrics)
    module_names = ["actor", "actor_optimizer"] + (
        ["critic", "target_critic", "critic_optimizer"]
        if algorithm == "sac"
        else ["value_net", "value_optimizer"]
    )
    counters = [
        "_global_episode_counter",
        "_ref_value_count",
        "_ref_value_running_mean",
        "streaming_critic_update_index",
        "total_sac_actor_updates",
    ]
    payload = {
        "modules": {key: getattr(runner, key).state_dict() for key in module_names},
        "counters": {key: getattr(runner, key) for key in counters},
        "replay": runner.replay_buffer.state_dict(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
    }
    path = tmp_path / "rank_0.pt"
    torch.save(payload, path)
    restored = tiny_runner(algorithm, pipeline)
    payload = torch.load(path, weights_only=False)
    for key in module_names:
        getattr(restored, key).load_state_dict(payload["modules"][key])
    restored.__dict__.update(payload["counters"])
    restored.replay_buffer.load_state_dict(payload["replay"])
    for branch in [runner, restored]:
        np.random.set_state(payload["numpy_rng"])
        torch.set_rng_state(payload["torch_rng"])
        ingest(branch)
        update(branch)
    for module_name in module_names:
        if "optimizer" in module_name:
            continue
        expected = getattr(runner, module_name).state_dict()
        for key, value in getattr(restored, module_name).state_dict().items():
            assert torch.equal(value, expected[key]), (module_name, key)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA learner smoke")
@pytest.mark.parametrize("algorithm", ["awr", "ppo", "sac"])
@pytest.mark.parametrize(
    "pipeline",
    [
        MIXED_TASK_TASK_AWARE_EMPIRICAL,
        TASK_BLOCKED_GLOBAL_UNIFORM,
        TASK_BLOCKED_GLOBAL_SPLIT,
    ],
)
def test_cuda_learner_smoke(algorithm, pipeline):
    runner = tiny_runner(algorithm, pipeline, device="cuda")
    if algorithm == "sac":
        runner.sac_noise_action_limit_active = pipeline != TASK_BLOCKED_GLOBAL_UNIFORM
        runner.sac_noise_action_limit = (
            1.0 if runner.sac_noise_action_limit_active else None
        )
        runner.sac_initial_rollout_bypass = runner.sac_noise_action_limit_active
        runner.entropy_temp = EntropyTemperature(0.006, device=runner.device)
        runner.alpha_optimizer = torch.optim.Adam(
            runner.entropy_temp.parameters(), lr=3e-4
        )
        runner.sac_target_entropy = 0.5
        runner.sac_alpha_clip_grad = 1.0
        runner.target_critic.requires_grad_(False)
    else:
        runner.value_net = DSRLDistributionalValueNet(
            3, hidden_dim=8, num_layers=1
        ).cuda()
        runner.value_optimizer = torch.optim.AdamW(
            runner.value_net.parameters(), lr=1e-3
        )
        runner.dsrl_value_head_type = "distributional"
    ingest(runner)
    metrics = update(runner)
    torch.cuda.synchronize()
    assert metrics["actor_updates"] == 2
    assert all(np.isfinite(value) for value in metrics.values())
    if algorithm == "sac":
        assert metrics["critic_updates"] == 4
        assert metrics["alpha_updates"] == 2
        assert metrics["mc_return_valid_frac"] == 1
    runner._finalize_replay_update(metrics)
