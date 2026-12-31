"""Check the documented frozen backbones and checkpoint requirements."""

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from nsl_robot.model.OpenPi import openpi_loading
from nsl_robot.model.policy_config import resolve_policy_type


def test_release_backbones():
    assert resolve_policy_type({}) == "pi05"
    assert resolve_policy_type({"policy_type": "smolvla"}) == "smolvla"
    assert resolve_policy_type({"policy_type": "pi0"}) == "pi0"


@pytest.mark.parametrize("family", ["pi0", "pi05"])
def test_openpi_requires_complete_pretrained_weights(family, tmp_path, monkeypatch):
    class TinyPolicy(torch.nn.Module):
        def __init__(self, config):
            super().__init__()
            self.config = config
            self.model = torch.nn.Linear(2, 1)

        def _fix_pytorch_state_dict_keys(self, state, config):
            return state

    monkeypatch.setattr(
        openpi_loading.PreTrainedConfig,
        "from_pretrained",
        lambda **kwargs: SimpleNamespace(type=family),
    )

    def load(weights):
        save_file(weights, tmp_path / "model.safetensors")
        policy, _ = openpi_loading._load_pretrained_directory_checkpoint(
            str(tmp_path), device="cpu", policy_type=TinyPolicy, config_type=SimpleNamespace
        )
        return policy

    weights = {"weight": torch.ones(1, 2), "model.bias": torch.zeros(1)}
    policy = load(weights)
    assert not policy.training
    torch.testing.assert_close(policy.model.weight, weights["weight"])
    with pytest.raises(RuntimeError, match="model.bias"):
        load({"weight": weights["weight"]})
    with pytest.raises(RuntimeError, match="model.extra"):
        load({**weights, "extra": torch.ones(1)})

    legacy = {**weights, "normalize_inputs.buffer_observation_state.mean": torch.ones(2)}
    if family == "pi0":
        load(legacy)
    else:
        with pytest.raises(RuntimeError, match="buffer_observation_state"):
            load(legacy)
