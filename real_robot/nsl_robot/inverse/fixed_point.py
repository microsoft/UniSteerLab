from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Sequence, Tuple

from loguru import logger
import torch
from torch.nn import functional as F

from nsl_robot.inverse.observations import concat_decode_inputs

if TYPE_CHECKING:
    from nsl_robot.agent.inference_agent import InferenceAgent


@torch.no_grad()
def invert_euler_steps(action, *, velocity, num_steps, fixed_point_iters):
    """Undo x[t-h] = x[t] - h*v(x[t], t), from t=h through t=1.

    Inputs are already padded and converted to the model dtype by the adapter.
    Returns the full noise and per-sample, per-step equation residual RMSE.
    """
    num_steps = max(1, int(num_steps))
    fixed_point_iters = max(1, int(fixed_point_iters))
    delta_t = 1.0 / float(num_steps)
    num_samples = int(action.shape[0])
    x_next = action
    residuals = []
    for step_idx in range(1, num_steps + 1):
        t = torch.full(
            (num_samples,),
            float(step_idx) / float(num_steps),
            device=action.device,
            dtype=action.dtype,
        )
        x = x_next.clone()
        for _ in range(fixed_point_iters):
            v_t = velocity(action=x, timestep=t)
            x = x_next + delta_t * v_t
        v_final = velocity(action=x, timestep=t)
        step_residual = x - delta_t * v_final - x_next
        residuals.append(step_residual.reshape(num_samples, -1).float().pow(2).mean(dim=1).sqrt())
        x_next = x
    return x_next, torch.stack(residuals, dim=1)


def infer_noise_target_batch_fixed_point_core(
    *,
    agent: InferenceAgent,
    decode_inputs_list: Sequence[Mapping[str, Any]],
    demo_action_t: torch.Tensor,
    fixed_point_iters: int,
    lambda_actor_prior: float,
    lambda_norm: float,
    emit_logs: bool = True,
) -> Tuple[torch.Tensor, List[Dict[str, float]]]:
    if demo_action_t.ndim != 3:
        raise ValueError(
            f"demo_action_t must have shape [B, H, A], got {list(demo_action_t.shape)}"
        )
    num_samples = int(demo_action_t.shape[0])
    if num_samples <= 0:
        raise ValueError("demo_action_t must not be empty")
    if len(decode_inputs_list) != num_samples:
        raise ValueError("decode_inputs_list and demo_action_t must have the same batch size")

    batched_decode_inputs = concat_decode_inputs(list(decode_inputs_list))
    decode_context = agent.build_decode_context_from_prebuilt_inputs(
        inputs=batched_decode_inputs, is_pretrain=False
    )

    demo_action_t = demo_action_t.to(device=agent.device, dtype=torch.float32)
    model_dtype = agent.get_model_dtype()
    demo_action_full = agent.pad_action_chunk_to_internal_noise_dim(demo_action_t)
    x_next = demo_action_full.to(device=agent.device, dtype=model_dtype)
    reverse_steps = max(1, int(agent.get_num_inference_steps()))
    fixed_point_iters = max(1, int(fixed_point_iters))
    x_next, residual_stack = invert_euler_steps(
        x_next,
        velocity=partial(agent.denoise_step_from_prebuilt_context, context=decode_context),
        num_steps=reverse_steps,
        fixed_point_iters=fixed_point_iters,
    )
    with torch.no_grad():
        pred_final = agent.decode_action_norm_from_prebuilt_context(
            context=decode_context, noise_action=x_next, is_pretrain=False
        ).float()

    z_final = x_next.detach().to(device=agent.device, dtype=torch.float32)
    z_final_flat = z_final.reshape(num_samples, -1)

    final_action_loss_vec = (
        F.mse_loss(pred_final, demo_action_t, reduction="none").reshape(num_samples, -1).mean(dim=1)
    )
    final_prior_loss_vec = torch.zeros_like(final_action_loss_vec)
    final_norm_loss_vec = F.mse_loss(
        z_final_flat, torch.zeros_like(z_final_flat), reduction="none"
    ).mean(dim=1)
    final_loss_vec = (
        final_action_loss_vec
        + float(lambda_actor_prior) * final_prior_loss_vec
        + float(lambda_norm) * final_norm_loss_vec
    )

    if emit_logs:
        logger.info(
            "[invert_fixed_point] exact forward-Euler inverse approximation uses "
            f"model.num_inference_steps={reverse_steps}, fixed_point_iters={fixed_point_iters}"
        )

    stats_list: List[Dict[str, float]] = []
    for sample_idx in range(num_samples):
        if emit_logs:
            logger.info(
                f"[invert_fixed_point] sample {sample_idx + 1}/{num_samples} "
                f"action_loss={float(final_action_loss_vec[sample_idx].item()):.6f} "
                f"prior_loss={float(final_prior_loss_vec[sample_idx].item()):.6f} "
                f"norm_loss={float(final_norm_loss_vec[sample_idx].item()):.6f} "
                f"step_residual_mean={float(residual_stack[sample_idx].mean().item()):.6f} "
                f"step_residual_max={float(residual_stack[sample_idx].max().item()):.6f}"
            )
        stats_list.append(
            {
                "loss": float(final_loss_vec[sample_idx].item()),
                "action_loss": float(final_action_loss_vec[sample_idx].item()),
                "actor_prior_loss": float(final_prior_loss_vec[sample_idx].item()),
                "latent_norm_loss": float(final_norm_loss_vec[sample_idx].item()),
                "restart_index": 0.0,
                "inverse_step_residual_rmse_mean": float(residual_stack[sample_idx].mean().item()),
                "inverse_step_residual_rmse_max": float(residual_stack[sample_idx].max().item()),
            }
        )
    return z_final_flat, stats_list
