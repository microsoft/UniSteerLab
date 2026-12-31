from __future__ import annotations

from typing import Any

import numpy as np
import torch

ENV_CAMERA_KEYS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
NATIVE_IMAGE_FEATURES = (
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
)
OFFICIAL_IMAGE_FEATURES = (
    "observation.images.camera1",
    "observation.images.camera2",
    "observation.images.camera3",
)
OFFICIAL_CAMERA_RENAME_MAP = dict(zip(NATIVE_IMAGE_FEATURES, OFFICIAL_IMAGE_FEATURES, strict=True))


def _repair_state_feature(input_features):
    state_feature = input_features.get("observation.state")
    if state_feature is None:
        raise ValueError("RoboTwin SmolVLA checkpoint has no observation.state")
    declared_state_shape = tuple(state_feature.shape)
    if declared_state_shape not in {(6,), (14,)}:
        raise ValueError(f"Unexpected RoboTwin state shape: {declared_state_shape}")
    if declared_state_shape == (6,):
        input_features["observation.state"] = type(state_feature)(
            type=state_feature.type, shape=(14,)
        )
    return declared_state_shape


def repair_robotwin_smolvla_schema(policy_config: Any) -> dict[str, Any]:
    input_features = policy_config.input_features
    declared_state_shape = _repair_state_feature(input_features)
    image_shapes = {
        key: tuple(feature.shape)
        for key, feature in input_features.items()
        if key.startswith("observation.images.")
    }
    native_shapes = dict.fromkeys(NATIVE_IMAGE_FEATURES, (480, 640, 3))
    if image_shapes == native_shapes:
        schema_name = "robotwin_native_three_camera"
        image_features = NATIVE_IMAGE_FEATURES
        rename_map: dict[str, str] = {}
    elif image_shapes in (
        dict.fromkeys(OFFICIAL_IMAGE_FEATURES, (3, 256, 256)),
        dict.fromkeys(OFFICIAL_IMAGE_FEATURES, (3, 480, 640)),
    ):
        schema_name = "robotwin_official_three_camera"
        image_features = OFFICIAL_IMAGE_FEATURES
        rename_map = dict(OFFICIAL_CAMERA_RENAME_MAP)
    else:
        raise ValueError(f"Unexpected RoboTwin SmolVLA image features: {image_shapes!r}")

    action_feature = policy_config.output_features.get("action")
    action_shape = None if action_feature is None else tuple(action_feature.shape)
    if action_shape != (14,):
        raise ValueError(f"Expected 14-D RoboTwin SmolVLA action, got {action_shape}")
    return {
        "name": schema_name,
        "declared_state_shape": declared_state_shape,
        "effective_state_shape": (14,),
        "image_features": image_features,
        "preprocessor_rename_map": rename_map,
    }


class RoboTwinIOAdapter:
    camera_rename_map: dict[str, str] = {}

    @staticmethod
    def _image_to_policy_tensor(image: Any, *, key: str) -> torch.Tensor:
        if isinstance(image, torch.Tensor):
            image_tensor = image.detach().cpu()
        else:
            image_tensor = torch.from_numpy(np.asarray(image))
        if image_tensor.ndim == 3:
            image_tensor = image_tensor.unsqueeze(0)
        if image_tensor.ndim != 4 or image_tensor.shape[-1] != 3:
            raise ValueError(f"Expected batched HWC image for {key}, got {image_tensor.shape}")
        if image_tensor.dtype != torch.uint8:
            raise TypeError(f"Expected uint8 image for {key}, got {image_tensor.dtype}")
        return image_tensor.permute(0, 3, 1, 2).contiguous().float().div_(255)

    @staticmethod
    def _state_tensor(states: Any) -> torch.Tensor:
        if isinstance(states, torch.Tensor):
            state_tensor = states.detach().cpu().float()
        else:
            state_tensor = torch.from_numpy(np.asarray(states, dtype=np.float32))
        if state_tensor.ndim == 1:
            state_tensor = state_tensor.unsqueeze(0)
        if state_tensor.ndim != 2 or state_tensor.shape[1] != 14:
            raise ValueError(f"Expected batched 14-D RoboTwin state, got {state_tensor.shape}")
        if not torch.isfinite(state_tensor).all():
            raise ValueError("RoboTwin state contains non-finite values")
        return state_tensor

    def preprocess_observation(self, env_obs: dict[str, Any]) -> dict[str, Any]:
        pixels = env_obs.get("pixels")
        if not isinstance(pixels, dict):
            raise TypeError("RoboTwin observation must contain a pixels mapping")
        expected_camera_keys = set(ENV_CAMERA_KEYS)
        if set(pixels) != expected_camera_keys:
            raise ValueError(f"Unexpected RoboTwin camera keys: {sorted(pixels)}")

        state_tensor = self._state_tensor(env_obs.get("states"))
        task_descriptions = env_obs.get("task_descriptions")
        if not isinstance(task_descriptions, list) or not all(
            isinstance(task, str) for task in task_descriptions
        ):
            raise TypeError("RoboTwin task_descriptions must be a list of strings")
        if len(task_descriptions) != state_tensor.shape[0]:
            raise ValueError("RoboTwin task description count must match state batch size")

        observation: dict[str, Any] = {
            "action": None,
            "next.reward": 0.0,
            "next.done": False,
            "next.truncated": False,
            "info": {},
            "observation.state": state_tensor,
            "task": list(task_descriptions),
        }
        for camera_key in sorted(expected_camera_keys):
            image_tensor = self._image_to_policy_tensor(pixels[camera_key], key=camera_key)
            if image_tensor.shape[0] != state_tensor.shape[0]:
                raise ValueError(
                    f"RoboTwin camera batch mismatch for {camera_key}: "
                    f"{image_tensor.shape[0]} != {state_tensor.shape[0]}"
                )
            key = f"observation.images.{camera_key}"
            observation[self.camera_rename_map.get(key, key)] = image_tensor
        return observation

    def postprocess_action(self, action: torch.Tensor) -> torch.Tensor:
        if action.shape[-1] != 14:
            raise ValueError(f"Expected 14-D absolute-qpos action, got {tuple(action.shape)}")
        if not torch.isfinite(action).all():
            raise ValueError("RoboTwin action contains non-finite values")
        return action


class RoboTwinSmolVLAIOAdapter(RoboTwinIOAdapter):
    def __init__(self, policy_config: Any) -> None:
        self.schema = repair_robotwin_smolvla_schema(policy_config)


class RoboTwinPi0IOAdapter(RoboTwinIOAdapter):
    def __init__(self, policy_config: Any) -> None:
        inputs = policy_config.input_features
        if tuple(inputs["observation.state"].shape) != (14,) or tuple(
            policy_config.output_features["action"].shape
        ) != (14,):
            raise ValueError("RoboTwin Pi0 requires 14-D state and action features")
        cameras = set(policy_config.image_features)
        if cameras == set(OFFICIAL_IMAGE_FEATURES):
            self.camera_rename_map = OFFICIAL_CAMERA_RENAME_MAP
        elif cameras != set(NATIVE_IMAGE_FEATURES):
            raise ValueError("RoboTwin Pi0 requires three head and wrist camera features")
