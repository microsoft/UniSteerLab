"""Backbone and dataset selection without importing or loading a VLA."""

import pytest

from nsl_robot.config import load_learner_config
from nsl_robot.model.policy_config import (
    has_explicit_policy_type,
    resolve_actor_state_dim,
    resolve_policy_type,
    resolve_prefix_dim,
)


def test_custom_paths_preserve_learner_and_model_defaults(tmp_path):
    path = tmp_path / "local.yaml"
    path.write_text("policy_type: smolvla\ninference_checkpoint_path: assets/frozen\n")
    cfg = load_learner_config("sac", config=path)
    assert cfg.dsrl.trainer == "nsl_sac"
    assert cfg.inference_checkpoint_path == "assets/frozen"
    assert cfg.dsrl.state_dim == resolve_actor_state_dim(cfg) == 967
    assert resolve_policy_type(cfg) == "smolvla"
    assert has_explicit_policy_type(cfg)
    with pytest.raises(ValueError, match="conflict"):
        load_learner_config("sac", config=path, model="pi05")


def test_legacy_pi_selector_and_conflicts():
    legacy = {"openpi_policy_type": "pi05"}
    assert has_explicit_policy_type(legacy)
    assert resolve_actor_state_dim(legacy) == 2055
    assert resolve_policy_type(legacy) == "pi05"
    assert resolve_policy_type(dict(legacy, policy_type="pi0.5")) == "pi05"
    with pytest.raises(ValueError, match="conflict"):
        resolve_policy_type(dict(legacy, policy_type="smolvla"))
    with pytest.raises(ValueError, match="Unsupported"):
        resolve_policy_type({"policy_type": "invalid"})


def test_feature_width_and_incompatible_actor():
    cfg = {"policy_type": "smolvla"}
    assert resolve_prefix_dim(cfg) == 960
    assert resolve_actor_state_dim(cfg) == 967
    with pytest.raises(ValueError, match="state_dim"):
        resolve_actor_state_dim(dict(cfg, dsrl={"state_dim": 2055}))
    cfg["mixture"] = {"vlm": {"hidden_size": 1}}
    assert resolve_actor_state_dim(cfg) == 8
    cfg["mixture"]["vlm"]["hidden_size"] = 0
    with pytest.raises(ValueError, match="hidden_size"):
        resolve_prefix_dim(cfg)


def test_smolvla_preset_keeps_algorithm_and_checkpoint_paths_separate(tmp_path):
    path = tmp_path / "stats.yaml"
    path.write_text("data:\n  finetune:\n    stats_data_path: assets/custom_stats\n")
    cfg = load_learner_config("awr", model="smolvla", config=path, device="cpu")
    assert cfg.inference_checkpoint_path == "assets/smolvla"
    assert cfg.data.finetune.stats_data_path == "assets/custom_stats"
    assert cfg.awr.device == cfg.dsrl.device == cfg.device == "cpu"
    path.write_text("dsrl:\n  trainer: nsl_ppo\n")
    with pytest.raises(ValueError, match="Algorithm"):
        load_learner_config("awr", model="smolvla", config=path)


@pytest.mark.parametrize("algorithm", ["ppo", "sac", "awr"])
def test_pi0_policy_and_paths(algorithm, tmp_path):
    cfg = load_learner_config(algorithm, model="pi0", device="cpu")
    assert resolve_policy_type(cfg) == "pi0" and resolve_actor_state_dim(cfg) == 2055
    assert cfg.inference_checkpoint_path == "assets/pi0"
    path = tmp_path / "pi0.yaml"
    path.write_text("policy_type: pi0\ninference_checkpoint_path: /models/local\n")
    assert load_learner_config(algorithm, config=path).inference_checkpoint_path == "/models/local"
    with pytest.raises(ValueError, match="conflict"):
        load_learner_config(algorithm, config=path, model="pi05")
