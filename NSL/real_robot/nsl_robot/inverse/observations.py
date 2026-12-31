from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Sequence, Tuple

import torch

from nsl_robot.rl.observations import batch_dsrl_observations_to_torch

if TYPE_CHECKING:
    from nsl_robot.agent.inference_agent import InferenceAgent


def split_decode_inputs(inputs: Mapping[str, Any]) -> List[Dict[str, Any]]:
    tensor_value = next(
        (value for value in inputs.values() if isinstance(value, torch.Tensor)), None
    )
    if tensor_value is None:
        raise ValueError("decode inputs do not contain any batched tensor")
    batch_size = int(tensor_value.shape[0])
    split: List[Dict[str, Any]] = []
    for batch_idx in range(batch_size):
        item: Dict[str, Any] = {}
        for key, value in inputs.items():
            if isinstance(value, torch.Tensor):
                item[key] = value[batch_idx : batch_idx + 1]
            elif isinstance(value, list):
                item[key] = [value[batch_idx]]
            else:
                item[key] = value
        split.append(item)
    return split


def build_dsrl_batch_tensors_and_inputs(
    agent: InferenceAgent, tensor_views: Sequence[Mapping[str, Any]], *, device: torch.device | str
) -> Tuple[Dict[str, torch.Tensor], List[Dict[str, Any]]]:
    if not tensor_views:
        raise ValueError("tensor_views must not be empty")

    image_t = torch.cat([view["image_t"] for view in tensor_views], dim=0)
    proprio_t = torch.cat([view["proprio_t"] for view in tensor_views], dim=0)
    task = sum((list(view["task"]) for view in tensor_views), [])

    wrist_values = [view.get("wrist_t") for view in tensor_views]
    has_wrist = [value is not None for value in wrist_values]
    if any(has_wrist) and not all(has_wrist):
        raise ValueError("Mixed wrist/no-wrist tensor views in one target batch are not supported")
    wrist_t = (
        torch.cat([value for value in wrist_values if value is not None], dim=0)
        if all(has_wrist)
        else None
    )

    with torch.no_grad():
        observation = agent.build_dsrl_observation(
            image=image_t, image_wrist=wrist_t, proprio=proprio_t, task_description=task
        )
        decode_inputs = agent.build_decode_inputs(
            image=image_t, image_wrist=wrist_t, proprio=proprio_t, task_description=task
        )

    observation_t = batch_dsrl_observations_to_torch(
        {"pixels": observation["pixels"], "state": observation["state"]}, torch.device(device)
    )
    if observation_t["pixels"].shape[0] != len(tensor_views) or observation_t["state"].shape[
        0
    ] != len(tensor_views):
        raise ValueError(
            f"Batched DSRL observation size mismatch: pixels={list(observation_t['pixels'].shape)}, "
            f"state={list(observation_t['state'].shape)}, views={len(tensor_views)}"
        )
    return observation_t, split_decode_inputs(decode_inputs)


def concat_decode_inputs(input_list: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    if not input_list:
        raise ValueError("input_list must not be empty")

    merged: Dict[str, Any] = {}
    keys = list(input_list[0].keys())
    for key in keys:
        values = [item[key] for item in input_list]
        first = values[0]
        if isinstance(first, torch.Tensor):
            merged[key] = torch.cat(values, dim=0)
        elif isinstance(first, list):
            merged[key] = sum((list(v) for v in values), [])
        else:
            merged[key] = first
    return merged
