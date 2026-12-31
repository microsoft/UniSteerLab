"""Continuous state conditioning for the frozen LIBERO π0 generator."""

from src.models.embodiment.modules.dsrl_actor import PI0_POOLED, PI0_POOLED_PROPRIO
from src.models.embodiment.pi_flow_policy import PiFlowPolicyForDSRLActionPrediction, load_pi_policy


def get_model(cfg, torch_dtype):
    from lerobot.policies.pi0.modeling_pi0 import PI0Policy

    policy = load_pi_policy(
        cfg=cfg, torch_dtype=torch_dtype, policy_class=PI0Policy, model_name="Pi0"
    )
    return PI0ForDSRLActionPrediction(cfg=cfg, policy=policy)


class PI0ForDSRLActionPrediction(PiFlowPolicyForDSRLActionPrediction):
    model_name = "Pi0"
    pooled_variant = PI0_POOLED
    pooled_proprio_variant = PI0_POOLED_PROPRIO

    def _build_context_from_batch(self, batch_obs):
        context = super()._build_context_from_batch(batch_obs)
        context["state"] = self.policy.prepare_state(batch_obs)
        return context

    def _denoise_step(self, context, x_t, timestep):
        return self.policy.model.denoise_step(
            state=context["state"],
            prefix_pad_masks=context["prefix_pad_masks"],
            past_key_values=context["past_key_values"],
            x_t=x_t,
            timestep=timestep,
        )
