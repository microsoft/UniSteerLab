"""Checks for actor sampling, update budgets and replay in single-task runs."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from src.envs.robotwin.smolvla_io import ENV_CAMERA_KEYS, RoboTwinSmolVLAIOAdapter
from src.models.embodiment.smolvla.robotwin_native import RoboTwinNativeSmolVLAGenerator
from src.models.embodiment.modules.gaussian_policy import GaussianPolicy as SquashedGaussianPolicy
from src.models.embodiment.modules.gaussian_policy_unsquashed import (
    GaussianPolicy as UnsquashedGaussianPolicy,
)
from src.runners.dsrl_awr import DSRLAWRTrainer
from src.runners.dsrl_ppo import DSRLPPOTrainer
from src.runners.dsrl_sac import DSRLSACTrainer
from src.runners.dsrl_robotwin_multitask import (
    GLOBAL_REPLAY_MODE,
    TASK_AWARE_REPLAY_MODE,
    RobotwinMultitaskActorLearnerMixin,
)


def test_ppo_rejects_mean_reduction():
    trainer = object.__new__(DSRLPPOTrainer)
    cfg = OmegaConf.create({"algorithm": {"ppo_logprob_reduction": "mean"}})
    with pytest.raises(ValueError, match="joint"):
        trainer._initialize_ppo_training_state(cfg)


def test_ppo_joint_logprob_during_rollout_replay_and_policy_change():
    trainer = object.__new__(DSRLPPOTrainer)
    trainer.uses_actor_pixels = False
    trainer.actor = SquashedGaussianPolicy(3, 32, hidden_dims=(8,))
    states = torch.zeros(4, 3)
    with torch.no_grad():
        actions, old, entropy, _, _ = trainer._sample_noise_policy(states, False)
        replay, replay_entropy, _, _ = trainer._evaluate_actions_ddp(
            states, actions[:, None, :], True
        )
        torch.testing.assert_close(old, trainer.actor(states).log_prob(actions))
        torch.testing.assert_close(old, replay)
        torch.testing.assert_close(entropy, replay_entropy)
        torch.testing.assert_close(entropy, torch.full_like(entropy, 1.41893853))

        zeros = torch.zeros_like(actions)
        before = trainer._evaluate_actions_ddp(states, zeros, True)[0]
        trainer.actor.mean_layer.bias.fill_(0.25)
        after = trainer._evaluate_actions_ddp(states, zeros, True)[0]
        # At zero the log ratio is -32 * 0.25**2 / 2. The tanh Jacobians cancel.
        torch.testing.assert_close(after - before, -torch.ones_like(before))


def test_actor_receives_pooled_hidden_state_and_unnormalized_proprio():
    generator = RoboTwinNativeSmolVLAGenerator.__new__(RoboTwinNativeSmolVLAGenerator)
    torch.nn.Module.__init__(generator)
    generator._dsrl_state_dim = 1934
    generator.model_io_adapter = RoboTwinSmolVLAIOAdapter.__new__(RoboTwinSmolVLAIOAdapter)
    hidden = torch.arange(2 * 3 * 960).reshape(2, 3, 960).to(torch.bfloat16)
    mask = torch.ones(2, 3, dtype=torch.bool)
    raw = torch.arange(28, dtype=torch.float32).reshape(2, 14) / 7

    def preprocess(batch):
        batch["observation.state"].add_(100)
        batch["observation.language.tokens"] = mask.long()
        batch["observation.language.attention_mask"] = mask
        return batch

    def embed_prefix(*args, state):
        torch.testing.assert_close(state, raw + 100)
        return hidden, mask, mask

    generator.preprocessor = preprocess
    generator.make_att_2d_masks = lambda *args: None
    generator.policy = SimpleNamespace(
        config=SimpleNamespace(use_cache=True),
        _prepare_batch=lambda batch: batch,
        prepare_images=lambda batch: ([], []),
        prepare_state=lambda batch: batch["observation.state"],
        model=SimpleNamespace(
            embed_prefix=embed_prefix,
            vlm_with_expert=SimpleNamespace(forward=lambda **kwargs: ([hidden], None)),
        ),
    )
    prefix = generator.obs_to_prefix(
        {
            "states": raw.clone(),
            "task_descriptions": ["pick", "place"],
            "pixels": {key: torch.zeros(2, 4, 4, 3, dtype=torch.uint8) for key in ENV_CAMERA_KEYS},
        }
    )
    state = generator.prefix_to_dsrl_state(prefix)
    torch.testing.assert_close(state[:, :960], hidden[:, -1].float())
    torch.testing.assert_close(state[:, 960:1920], hidden.mean(1).float())
    torch.testing.assert_close(state[:, 1920:], raw)


@pytest.mark.parametrize(
    ("trainer_cls", "actor_factory"),
    [
        (
            DSRLAWRTrainer,
            lambda: UnsquashedGaussianPolicy(
                input_dim=3, output_dim=2, hidden_dims=(4,), action_horizon=1
            ),
        ),
        (
            DSRLPPOTrainer,
            lambda: SquashedGaussianPolicy(
                input_dim=3, output_dim=2, hidden_dims=(4,), action_horizon=1
            ),
        ),
        (
            DSRLSACTrainer,
            lambda: UnsquashedGaussianPolicy(
                input_dim=3, output_dim=2, hidden_dims=(4,), action_horizon=1
            ),
        ),
    ],
)
def test_centralized_actor_sampling_does_not_require_ddp_module(
    trainer_cls: type, actor_factory
) -> None:
    trainer = object.__new__(trainer_cls)
    trainer.actor = actor_factory()
    trainer.device = torch.device("cpu")
    if trainer_cls is DSRLSACTrainer:
        trainer.sac_initial_rollout_bypass = False
        trainer.sac_noise_action_limit_active = False
        trainer.sac_noise_action_limit = None
        trainer.total_sac_actor_updates = 0
    noise, logprob, entropy, mean, logstd = trainer_cls._sample_noise_policy(
        trainer, torch.zeros(2, 3), deterministic=True
    )
    assert noise.shape == (2, 2)
    assert logprob.shape == (2,)
    assert entropy.shape == (2,)
    assert mean.shape == (2, 2)
    assert logstd.shape == (2, 2)


@pytest.mark.parametrize(
    "actor_factory",
    [
        lambda: UnsquashedGaussianPolicy(
            input_dim=3, output_dim=2, hidden_dims=(4,), log_std_init=0.0, action_horizon=1
        ),
        lambda: SquashedGaussianPolicy(
            input_dim=3, output_dim=2, hidden_dims=(4,), log_std_init=0.0, action_horizon=1
        ),
    ],
)
def test_gaussian_actor_starts_as_standard_normal(actor_factory) -> None:
    actor = actor_factory()
    distribution = actor(torch.randn(5, 3))

    torch.testing.assert_close(distribution.mean, torch.zeros(5, 2))
    torch.testing.assert_close(distribution.stddev, torch.ones(5, 2))


@pytest.mark.parametrize(
    "actor_factory",
    [
        lambda: UnsquashedGaussianPolicy(
            input_dim=3, output_dim=2, hidden_dims=(4,), log_std_init=-0.4, action_horizon=1
        ),
        lambda: SquashedGaussianPolicy(
            input_dim=3, output_dim=2, hidden_dims=(4,), log_std_init=-0.4, action_horizon=1
        ),
    ],
)
def test_robotwin_actor_profile_keeps_zero_heads_with_smaller_std(actor_factory) -> None:
    actor = actor_factory()
    distribution = actor(torch.randn(5, 3))

    torch.testing.assert_close(distribution.mean, torch.zeros(5, 2))
    torch.testing.assert_close(distribution.stddev, torch.full((5, 2), float(np.exp(-0.4))))
    torch.testing.assert_close(actor.mean_layer.weight, torch.zeros_like(actor.mean_layer.weight))
    torch.testing.assert_close(
        actor.log_std_layer.weight, torch.zeros_like(actor.log_std_layer.weight)
    )


class _ReplayUpdateStub:
    def __init__(self) -> None:
        self.cleared = False

    def consume_sample_metrics(self) -> dict[str, float]:
        return {"sample_metric": 1.0}

    def __len__(self) -> int:
        return 12

    def success_size(self) -> int:
        return 5

    def failure_size(self) -> int:
        return 7

    def clear(self) -> None:
        self.cleared = True


@pytest.mark.parametrize("algorithm", ["awr", "ppo"])
def test_centralized_update_budget_uses_actual_new_transitions(algorithm: str) -> None:
    trainer = object.__new__(RobotwinMultitaskActorLearnerMixin)
    trainer.rank = 0
    trainer.multitask_algorithm = algorithm
    trainer.multitask_replay_mode = GLOBAL_REPLAY_MODE
    trainer.actor_update_ratio = 10.0
    trainer.additional_value_update_ratio = 5.0
    trainer.global_minibatch_size = 100
    trainer.replay_buffer = _ReplayUpdateStub()
    trainer._gpu_training_time_metrics = lambda _: {"gpu_training_time_sec": 0.0}
    trainer._run_awr_epoch = lambda: {"update_path": 1.0}
    trainer._run_ppo_epoch = lambda: {"update_path": 2.0}

    metrics = RobotwinMultitaskActorLearnerMixin._run_centralized_update(
        trainer, new_transition_count=250
    )

    assert trainer.actor_updates_per_iter == 25
    assert trainer.additional_value_updates_per_iter == 13
    assert metrics["update_path"] == (2.0 if algorithm == "ppo" else 1.0)
    assert metrics["sample_metric"] == 1.0


def test_task_aware_ppo_clears_consumed_replay_after_update() -> None:
    trainer = object.__new__(RobotwinMultitaskActorLearnerMixin)
    trainer.rank = 0
    trainer.multitask_algorithm = "ppo"
    trainer.multitask_replay_mode = TASK_AWARE_REPLAY_MODE
    trainer.actor_update_ratio = 1.0
    trainer.additional_value_update_ratio = 0.0
    trainer.global_minibatch_size = 8
    trainer.replay_buffer = _ReplayUpdateStub()
    trainer._gpu_training_time_metrics = lambda _: {"gpu_training_time_sec": 0.0}
    trainer._run_ppo_epoch = lambda: {"actor_updates": 2.0}

    metrics = RobotwinMultitaskActorLearnerMixin._run_centralized_update(
        trainer, new_transition_count=8
    )

    assert trainer.replay_buffer.cleared is True
    assert metrics["ppo_replay_cleared"] == 1.0
    assert metrics["ppo_consumed_replay_size"] == 12.0
    assert metrics["ppo_consumed_success_replay_size"] == 5.0
    assert metrics["ppo_consumed_failure_replay_size"] == 7.0


def test_sac_fractional_update_budget_matches_streaming_semantics() -> None:
    trainer = object.__new__(RobotwinMultitaskActorLearnerMixin)
    trainer.rank = 0
    trainer.multitask_algorithm = "sac"
    trainer.multitask_replay_mode = GLOBAL_REPLAY_MODE
    trainer.sac_utd_ratio = 2.0
    trainer.global_minibatch_size = 100
    trainer.streaming_critic_update_budget = 0.25
    trainer.replay_buffer = _ReplayUpdateStub()

    def reset_stream_metrics() -> None:
        trainer._stream_iter_update_events = 0.0
        trainer._stream_iter_not_ready_events = 0.0

    trainer._reset_stream_iter_accumulators = reset_stream_metrics
    trainer._global_sac_replay_ready = lambda: True
    recorded_metrics: dict[str, float] = {}
    trainer._record_stream_sac_metrics = recorded_metrics.update
    trainer._finalize_stream_sac_metrics = lambda: {
        "critic_updates": recorded_metrics.get("critic_updates", 0.0)
    }

    first = RobotwinMultitaskActorLearnerMixin._run_centralized_update(
        trainer, new_transition_count=30
    )
    assert first["critic_updates"] == 0.0
    assert trainer.streaming_critic_update_budget == pytest.approx(0.85)

    trainer._run_sac_updates = lambda planned: {"critic_updates": float(planned)}
    second = RobotwinMultitaskActorLearnerMixin._run_centralized_update(
        trainer, new_transition_count=10
    )
    assert second["critic_updates"] == 1.0
    assert trainer.streaming_critic_update_budget == pytest.approx(0.05)


def test_ray_gpu_selection(monkeypatch):
    from src.envs.robotwin.robotwin_env_ray import RoboTwinEnvRayParallel

    env = RoboTwinEnvRayParallel._actor_runtime_env
    cfg = SimpleNamespace(local_rank=0)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert env(cfg)["CUDA_VISIBLE_DEVICES"] == "0"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,1")
    assert env(cfg)["CUDA_VISIBLE_DEVICES"] == "3"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with pytest.raises(ValueError):
        env(cfg)


@pytest.mark.parametrize("shape", [(3, 480, 640), (3, 256, 256)])
def test_three_camera_checkpoint(shape):
    from src.envs.robotwin.smolvla_io import OFFICIAL_IMAGE_FEATURES

    inputs = {key: SimpleNamespace(shape=shape) for key in OFFICIAL_IMAGE_FEATURES}
    inputs["observation.state"] = SimpleNamespace(shape=(14,))
    cfg = SimpleNamespace(
        input_features=inputs, output_features={"action": SimpleNamespace(shape=(14,))}
    )
    adapter = RoboTwinSmolVLAIOAdapter(cfg)
    assert tuple(adapter.schema["preprocessor_rename_map"].values()) == OFFICIAL_IMAGE_FEATURES


def test_ray_uses_simulator_python_only_for_env_actors(monkeypatch):
    from src.envs.robotwin import robotwin_env_ray as module

    def options(*, runtime_env):
        return SimpleNamespace(remote=lambda: runtime_env)

    monkeypatch.setattr(module, "_RoboTwinEnvRayActor", SimpleNamespace(options=options))
    env = object.__new__(module.RoboTwinEnvRayParallel)
    env._actor_factory = None
    env._actor_runtime_env_vars = {"CUDA_VISIBLE_DEVICES": "3"}
    env._actor_args = ()
    monkeypatch.delenv("ROBOTWIN_PYTHON", raising=False)
    assert env._create_actor(0) == {"env_vars": env._actor_runtime_env_vars}
    monkeypatch.setenv("ROBOTWIN_PYTHON", "sim/bin/python")
    assert env._create_actor(0)["py_executable"] == "sim/bin/python"


@pytest.mark.parametrize("reset", [True, False])
def test_ray_actions_are_numpy_version_independent(reset):
    from src.envs.robotwin.robotwin_env_ray import RoboTwinEnvRayParallel

    env = object.__new__(RoboTwinEnvRayParallel)
    env._uses_ray = True
    env.actors = [
        SimpleNamespace(chunk_step=SimpleNamespace(remote=lambda actions, *args: actions))
    ]
    actions = np.arange(28, dtype=np.float32).reshape(2, 14)
    payload = env._call_chunk_step(
        env_index=0,
        actions=actions,
        autoreset_entry={"seed": 1, "instruction": "move"},
        autoreset=reset,
    )
    assert type(payload) is list
    np.testing.assert_array_equal(payload, actions)
