"""Run demonstration inversion through a small frozen conditional flow."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from omegaconf import OmegaConf
import torch

from nsl_robot.model.noise import DsrlNoiseLayout
from nsl_robot.trainer.AWRTrainer import AWRTrainer
from nsl_robot.rounds import human_episode


class ConditionedFlow:
    """Nonlinear, channel-coupled flow: image/state conditioning affects inverse labels."""

    def __init__(self, cfg=None, *, parameterization="repeat", predicted_steps=1):
        self.device = torch.device("cpu")
        self.cfg = SimpleNamespace(action_dim=2, horizon_steps=3)
        self.dsrl_noise_layout = DsrlNoiseLayout(
            horizon_steps=3,
            predicted_noise_steps=predicted_steps,
            per_step_noise_dim=4,
            parameterization=parameterization,
            projection_steps=2,
        )
        self.policy = torch.nn.Identity()

    def get_model_dtype(self):
        return torch.float32

    def get_num_inference_steps(self):
        return 3

    def pad_action_chunk_to_internal_noise_dim(self, action):
        return torch.nn.functional.pad(action, (0, 2))

    def build_decode_inputs(self, *, image, image_wrist, proprio, task_description):
        condition = image.float().mean((1, 2, 3)) / 255 + proprio.flatten(1).mean(1)
        if image_wrist is not None:
            condition = condition + image_wrist.float().mean((1, 2, 3)) / 510
        return {
            "condition": condition[:, None],
            "tasks": task_description,
            "constant": 3,
        }

    def build_decode_context_from_prebuilt_inputs(self, *, inputs, is_pretrain):
        return {
            "batch_size": len(inputs["condition"]),
            "condition": inputs["condition"],
        }

    def denoise_step_from_prebuilt_context(self, *, context, action, timestep):
        return (
            0.19 * action
            + 0.07 * torch.tanh(action.roll(1, dims=-1))
            + 0.04 * action.mean(dim=1, keepdim=True)
            + 0.1 * timestep[:, None, None]
            + 0.08 * context["condition"][:, :, None]
        )

    def decode_action_norm_from_prebuilt_context(
        self, *, context, noise_action, is_pretrain
    ):
        x = noise_action
        for step in range(3):
            time = torch.full((len(x),), 1.0 - step / 3)
            x = (
                x
                - self.denoise_step_from_prebuilt_context(
                    context=context, action=x, timestep=time
                )
                / 3
            )
        return x[:, :, :2]

    def build_dsrl_observation(self, *, image, image_wrist, proprio, task_description):
        pixels = (
            image if image_wrist is None else torch.cat((image, image_wrist), dim=1)
        )
        return {"pixels": pixels, "state": proprio.flatten(1)}


def make_inverse_data(root):
    root = Path(root)
    rng = np.random.default_rng(891)
    for idx in range(2):
        traj = root / f"traj_{idx}"
        traj.mkdir(parents=True, exist_ok=True)
        for camera in ("primary", "wrist"):
            np.save(
                traj / f"{camera}.npy",
                rng.integers(0, 256, (4, 3, 224, 224), dtype=np.uint8),
            )
        np.save(traj / "proprio.npy", rng.normal(size=(4, 2)).astype(np.float32))
        np.save(traj / "action.npy", rng.normal(size=(4, 2)).astype(np.float32))
        (traj / "meta.json").write_text(
            json.dumps({"human_collect": True, "success": True})
        )
        (traj / "task_instruction.txt").write_text("move to target")
    stats = {
        key: {"q01": [-2.0, -3.0], "q99": [2.0, 3.0]} for key in ("action", "proprio")
    }
    stats["length"] = {}
    (root / "dataset_statistics_train.json").write_text(json.dumps(stats))
    return OmegaConf.create(
        {
            "seed": 71,
            "control_replan_interval": 2,
            "device": "cpu",
            "horizon_steps": 3,
            "data": {
                "finetune": {
                    "stats_data_path": str(root),
                    "image_key": "primary",
                    "wrist_key": "wrist",
                    "action_future_size": 3,
                    "decision_stride": 2,
                    "min_valid_action": 1,
                    "min_valid_state": 1,
                    "use_gripper_master": False,
                    "overwrite_stats": None,
                }
            },
            "dsrl_inverse_sft": {
                "fixed_point_iters": 2,
                "sample_batch_size": 3,
            },
        }
    )


def test_unreleased_refinement_cannot_silently_change_targets():
    from nsl_robot.inverse.config import resolve_target_build_settings

    with pytest.raises(ValueError, match="fixed-point"):
        resolve_target_build_settings({"dsrl_inverse_sft": {"refine": {"enabled": True}}})


def test_human_target_inversion(tmp_path):
    cfg = make_inverse_data(tmp_path)
    trainer = object.__new__(AWRTrainer)
    trainer.device = torch.device("cpu")
    trainer.noise_action_dim = 4
    ep = human_episode(cfg, ConditionedFlow(), trainer, tmp_path / "traj_0")
    assert ep["source"] == "human" and ep["success"]
    assert len(ep["steps"]) == 2
    for step in ep["steps"]:
        assert step["observation"]["pixels"].shape == (224, 224, 6, 1)
        assert step["noise_action"].shape == (4,)
        assert np.isfinite(step["noise_action"]).all()


def test_human_trajectory_must_have_matching_camera_lengths(tmp_path):
    import pytest

    cfg = make_inverse_data(tmp_path)
    directory = tmp_path / "traj_0"
    np.save(directory / "wrist.npy", np.zeros((3, 3, 224, 224), dtype=np.uint8))
    trainer = object.__new__(AWRTrainer)
    trainer.device = torch.device("cpu")
    trainer.noise_action_dim = 4
    with pytest.raises(ValueError, match="length mismatch"):
        human_episode(cfg, ConditionedFlow(), trainer, directory)
