from __future__ import annotations

from types import SimpleNamespace
import unittest

import torch

from src.tool.dsrl_actor_supervision import _infer_noise_target_batch_fixed_point_core


class _LinearFlowAgent:
    """CPU flow with known, invertible negative-time Euler dynamics."""

    def __init__(self, *, num_steps: int) -> None:
        self.device = torch.device("cpu")
        self.num_steps = num_steps
        self.cfg = SimpleNamespace(action_dim=1)

    def get_model_dtype(self) -> torch.dtype:
        return torch.float32

    def get_num_inference_steps(self) -> int:
        return self.num_steps

    def pad_action_chunk_to_internal_noise_dim(self, action: torch.Tensor) -> torch.Tensor:
        return action

    def build_decode_context_from_prebuilt_inputs(self, *, inputs, is_pretrain: bool):
        return {"batch_size": int(inputs["dummy"].shape[0])}

    def denoise_step_from_prebuilt_context(self, *, context, action, timestep):
        assert action.shape[0] == context["batch_size"]
        return 0.2 * action + timestep[:, None, None]

    def decode_action_norm_from_prebuilt_context(
        self, *, context, noise_action, is_pretrain: bool,
    ) -> torch.Tensor:
        x = noise_action
        step_size = 1.0 / self.num_steps
        for step in range(self.num_steps):
            timestep = torch.full(
                (context["batch_size"],), 1.0 - step * step_size, dtype=x.dtype,
            )
            velocity = self.denoise_step_from_prebuilt_context(
                context=context, action=x, timestep=timestep,
            )
            x = x - step_size * velocity
        return x


def _invert(agent, target, *, fixed_point_iters):
    return _infer_noise_target_batch_fixed_point_core(
        agent=agent,
        decode_inputs_list=[{"dummy": torch.zeros((1, 1))} for _ in range(len(target))],
        demo_action_t=target,
        fixed_point_iters=fixed_point_iters,
        lambda_actor_prior=0.0,
        lambda_norm=0.0,
        emit_logs=False,
    )


class FixedPointInverseTests(unittest.TestCase):
    def test_openpi_policies_construct_with_locked_lerobot(self) -> None:
        from omegaconf import OmegaConf

        from src.model.OpenPi.pi0_original import build_pi0_config, PI0Policy
        from src.model.OpenPi.pi05_original import build_pi05_config, PI05Policy

        for builder, policy_cls in (
            (build_pi0_config, PI0Policy),
            (build_pi05_config, PI05Policy),
        ):
            with self.subTest(policy=policy_cls.__name__):
                cfg = OmegaConf.create({"horizon_steps": 4, "use_bf16": True})
                config = builder(cfg, device="cpu")
                config.device = "meta"
                with torch.device("meta"):
                    policy = policy_cls(config)
                self.assertEqual(next(policy.parameters()).dtype, torch.float32)

    def _check_round_trip(self, *, num_steps: int, fixed_point_iters: int) -> None:
        agent = _LinearFlowAgent(num_steps=num_steps)
        noise = torch.tensor([[[0.4]], [[-0.3]]], dtype=torch.float32)
        context = {"batch_size": len(noise)}
        target = agent.decode_action_norm_from_prebuilt_context(
            context=context, noise_action=noise, is_pretrain=False,
        )
        recovered, stats = _invert(agent, target, fixed_point_iters=fixed_point_iters)
        recovered = recovered.reshape_as(noise)
        torch.testing.assert_close(recovered, noise, atol=1e-6, rtol=1e-6)
        reconstructed = agent.decode_action_norm_from_prebuilt_context(
            context=context, noise_action=recovered, is_pretrain=False,
        )
        torch.testing.assert_close(reconstructed, target, atol=1e-6, rtol=1e-6)
        self.assertLess(max(item["action_loss"] for item in stats), 1e-10)
        self.assertLess(max(item["inverse_step_residual_rmse_max"] for item in stats), 1e-6)

    def test_single_step_inverse_recovers_original_noise(self) -> None:
        self._check_round_trip(num_steps=1, fixed_point_iters=16)

    def test_multistep_inverse_recovers_original_noise(self) -> None:
        self._check_round_trip(num_steps=10, fixed_point_iters=8)

    def test_single_step_residual_matches_actual_forward_error(self) -> None:
        # Deliberately stop before convergence: the reported inverse residual
        # must measure the real forward equation, not a different signed one.
        agent = _LinearFlowAgent(num_steps=1)
        noise = torch.tensor([[[0.4]], [[-0.3]]], dtype=torch.float32)
        target = agent.decode_action_norm_from_prebuilt_context(
            context={"batch_size": len(noise)}, noise_action=noise, is_pretrain=False,
        )
        _, stats = _invert(agent, target, fixed_point_iters=1)
        for item in stats:
            self.assertGreater(item["action_loss"], 1e-4)
            self.assertAlmostEqual(
                item["inverse_step_residual_rmse_max"], item["action_loss"] ** 0.5,
                delta=1e-6,
            )


if __name__ == "__main__":
    unittest.main()
