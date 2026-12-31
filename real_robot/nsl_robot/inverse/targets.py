from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Sequence

import numpy as np
import torch

from nsl_robot.inverse.fixed_point import infer_noise_target_batch_fixed_point_core
from nsl_robot.inverse.observations import build_dsrl_batch_tensors_and_inputs
from nsl_robot.model.noise import project_full_noise_to_actor_torch

if TYPE_CHECKING:
    from nsl_robot.agent.inference_agent import InferenceAgent
    from nsl_robot.trainer.AWRTrainer import AWRTrainer


def infer_actor_target_batch_from_tensor_views(
    *,
    agent: InferenceAgent,
    trainer: AWRTrainer,
    tensor_views: Sequence[Mapping[str, Any]],
    settings: Mapping[str, Any],
) -> Dict[str, Any]:
    if not tensor_views:
        raise ValueError("tensor_views must not be empty")

    observations_t, decode_inputs_list = build_dsrl_batch_tensors_and_inputs(
        agent, tensor_views, device=trainer.device
    )
    demo_action_t = torch.stack(
        [
            torch.as_tensor(
                item["action_norm"], device=agent.device, dtype=torch.float32
            )
            for item in tensor_views
        ],
        dim=0,
    )

    target_noise_full_t, _ = infer_noise_target_batch_fixed_point_core(
        agent=agent,
        decode_inputs_list=decode_inputs_list,
        demo_action_t=demo_action_t,
        fixed_point_iters=int(settings["fixed_point_iters"]),
        lambda_actor_prior=1e-2,
        lambda_norm=1e-4,
    )
    target_noise_t = project_full_noise_to_actor_torch(
        target_noise_full_t,
        layout=agent.dsrl_noise_layout,
        device=agent.device,
        dtype=torch.float32,
    )
    if int(target_noise_t.shape[1]) != int(trainer.noise_action_dim):
        raise ValueError(
            f"Projected noise target dim mismatch: got {int(target_noise_t.shape[1])}, "
            f"expected trainer.noise_action_dim={int(trainer.noise_action_dim)}"
        )

    return {
        "observations": observations_t,
        "target_noise_actions": target_noise_t,
    }


def infer_actor_target_entries_from_tensor_views(
    *,
    agent: InferenceAgent,
    trainer: AWRTrainer,
    tensor_views: Sequence[Mapping[str, Any]],
    settings: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    batch_payload = infer_actor_target_batch_from_tensor_views(
        agent=agent, trainer=trainer, tensor_views=tensor_views, settings=settings
    )
    observations_t = batch_payload["observations"]
    target_noise_t = batch_payload["target_noise_actions"]
    pixels = (
        observations_t["pixels"]
        .detach()
        .cpu()
        .permute(0, 2, 3, 1)
        .unsqueeze(-1)
        .numpy()
    )
    state = observations_t["state"].detach().cpu().unsqueeze(-1).numpy()
    noise_target = target_noise_t.detach().cpu().numpy()

    return [
        {
            "observation": {
                "pixels": np.ascontiguousarray(p, dtype=np.uint8),
                "state": np.ascontiguousarray(s, dtype=np.float32),
            },
            "noise_action": np.ascontiguousarray(z, dtype=np.float32).reshape(-1),
        }
        for p, s, z in zip(pixels, state, noise_target, strict=True)
    ]
