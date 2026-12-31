from __future__ import annotations

from typing import Any

import numpy as np
import torch


def resolve_libero_camera_name_mapping(policy_config: Any) -> dict[str, str]:
    image_prefix = "observation.images."
    input_features = getattr(policy_config, "input_features", None)
    if input_features is None:
        raise ValueError("Policy config must define input_features")

    real_camera_names = {
        key.removeprefix(image_prefix)
        for key in input_features
        if key.startswith(image_prefix)
        and not key.startswith(f"{image_prefix}empty_camera_")
    }
    if real_camera_names == {"image", "wrist_image"}:
        wrist_camera_name = "wrist_image"
    elif real_camera_names == {"image", "image2"}:
        wrist_camera_name = "image2"
    else:
        raise ValueError(
            "LIBERO requires policy cameras image+wrist_image or "
            f"image+image2, got {sorted(real_camera_names)}"
        )
    return {
        "agentview_image": "image",
        "robot0_eye_in_hand_image": wrist_camera_name,
    }


def _to_numpy(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    if isinstance(value, dict):
        return {key: _to_numpy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_numpy(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_numpy(item) for item in value)
    return value


def _state_to_robot_state(states: np.ndarray) -> dict[str, Any]:
    states = np.asarray(states)
    eef_pos = states[:, :3]
    axis_angle = states[:, 3:6]
    gripper = states[:, 6:8]

    angles = np.linalg.norm(axis_angle, axis=1, keepdims=True)
    axis = np.divide(axis_angle, np.maximum(angles, 1e-10))
    half = angles / 2.0
    quat_xyz = axis * np.sin(half)
    quat_w = np.cos(half)
    eef_quat = np.concatenate([quat_xyz, quat_w], axis=1)

    zeros_gripper = np.zeros_like(gripper)
    zeros_joint = np.zeros((states.shape[0], 7), dtype=states.dtype)
    identity_mat = np.tile(
        np.eye(3, dtype=states.dtype)[None, :, :],
        (states.shape[0], 1, 1),
    )

    return {
        "eef": {"pos": eef_pos, "quat": eef_quat, "mat": identity_mat},
        "gripper": {"qpos": gripper, "qvel": zeros_gripper},
        "joints": {"pos": zeros_joint, "vel": zeros_joint},
    }


class LiberoVLAIOAdapter:
    def __init__(self, policy_config: Any) -> None:
        camera_name_mapping = resolve_libero_camera_name_mapping(policy_config)
        self.wrist_camera_name = camera_name_mapping["robot0_eye_in_hand_image"]

    def _canonicalize_pixels(self, pixels: dict[str, Any]) -> dict[str, Any]:
        if "image" not in pixels:
            raise ValueError("LIBERO observation is missing the primary image")
        wrist_sources = [
            key for key in ("image2", "wrist_image") if key in pixels
        ]
        if len(wrist_sources) != 1:
            raise ValueError(
                "LIBERO observation must contain exactly one wrist image named "
                f"image2 or wrist_image, got {wrist_sources}"
            )
        return {
            "image": pixels["image"],
            self.wrist_camera_name: pixels[wrist_sources[0]],
        }

    def _build_raw_observation(self, env_obs: dict[str, Any]) -> dict[str, Any]:
        if "pixels" in env_obs and "robot_state" in env_obs:
            observation = {
                "pixels": self._canonicalize_pixels(env_obs["pixels"]),
                "robot_state": _to_numpy(env_obs["robot_state"]),
            }
        else:
            wrist_images = env_obs.get("wrist_images")
            if wrist_images is None:
                raise ValueError("LIBERO observation is missing wrist_images")
            pixels = {
                "image": env_obs["main_images"],
                self.wrist_camera_name: wrist_images,
            }
            observation = {
                "pixels": pixels,
                "robot_state": _state_to_robot_state(_to_numpy(env_obs["states"])),
            }

        observation["task"] = list(env_obs.get("task_descriptions", []))
        return observation

    def preprocess_observation(self, env_obs: dict[str, Any]) -> dict[str, Any]:
        raw_observation = self._build_raw_observation(env_obs)
        task_descriptions = list(raw_observation.get("task", []))

        observation: dict[str, Any] = {
            "action": None,
            "next.reward": 0.0,
            "next.done": False,
            "next.truncated": False,
            "info": {},
        }
        for key, image in raw_observation["pixels"].items():
            image_tensor = torch.as_tensor(image)
            if image_tensor.ndim == 3:
                image_tensor = image_tensor.unsqueeze(0)
            if image_tensor.ndim != 4:
                raise ValueError(f"Expected batched HWC image, got {image_tensor.shape}")
            if image_tensor.dtype != torch.uint8:
                raise TypeError(f"Expected uint8 image, got {image_tensor.dtype}")
            image_tensor = image_tensor.permute(0, 3, 1, 2).contiguous().float()
            image_tensor /= 255
            observation[f"observation.images.{key}"] = torch.flip(
                image_tensor,
                dims=[2, 3],
            )

        robot_state = raw_observation["robot_state"]
        eef_pos = torch.from_numpy(np.asarray(robot_state["eef"]["pos"]))
        eef_quat = torch.from_numpy(np.asarray(robot_state["eef"]["quat"])).float()
        gripper_qpos = torch.from_numpy(
            np.asarray(robot_state["gripper"]["qpos"])
        )
        if eef_quat.ndim != 2 or eef_quat.shape[1] != 4:
            raise ValueError(f"Expected batched quaternion, got {eef_quat.shape}")
        quaternion_w = eef_quat[:, 3].clamp(-1.0, 1.0)
        denominator = torch.sqrt(torch.clamp(1.0 - quaternion_w * quaternion_w, min=0.0))
        axis_angle = torch.zeros((eef_quat.shape[0], 3), device=eef_quat.device)
        mask = denominator > 1e-10
        if mask.any():
            angle = 2.0 * torch.acos(quaternion_w[mask])
            axis = eef_quat[mask, :3] / denominator[mask].unsqueeze(1)
            axis_angle[mask] = axis * angle.unsqueeze(1)
        state = torch.cat((eef_pos, axis_angle, gripper_qpos), dim=-1).float()
        if state.dim() == 1:
            state = state.unsqueeze(0)
        observation["observation.state"] = state

        if not task_descriptions:
            batch_size = 0
            if "states" in env_obs and hasattr(env_obs["states"], "shape"):
                batch_size = int(env_obs["states"].shape[0])
            elif "main_images" in env_obs and hasattr(env_obs["main_images"], "shape"):
                batch_size = int(env_obs["main_images"].shape[0])
            task_descriptions = [""] * batch_size
        observation["task"] = task_descriptions
        return observation

    def postprocess_action(self, action: torch.Tensor) -> torch.Tensor:
        return action
