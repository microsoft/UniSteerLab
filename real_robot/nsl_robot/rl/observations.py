"""Convert noise observations to Torch, preserving NumPy and Tensor wire layouts."""

from typing import Any, Dict, Mapping

import numpy as np
import torch

from nsl_robot.contracts import to_numpy


def _channel_axis(shape):
    if int(shape[0]) <= 16 and int(shape[1]) > 16 and int(shape[2]) > 16:
        return 0
    if int(shape[-1]) <= 16 and int(shape[0]) > 16 and int(shape[1]) > 16:
        return 2
    return None


def _torch_pixels(pixels, device):
    if pixels.ndim == 3:
        axis = _channel_axis(pixels.shape)
        if axis is None:
            raise ValueError(f"Batched DSRL pixels must be CHW or HWC, got {list(pixels.shape)}")
        pixels = pixels.unsqueeze(0)
    else:
        suffix = ""
        if pixels.ndim == 5 and int(pixels.shape[-1]) == 1:
            pixels = pixels.squeeze(-1)
            suffix = " after squeeze"
        elif pixels.ndim != 4:
            raise ValueError(f"Batched DSRL pixels must have rank 4 or 5, got {list(pixels.shape)}")
        axis = _channel_axis(pixels.shape[1:])
        if axis is None:
            raise ValueError(
                f"Batched DSRL pixels must be NCHW or NHWC{suffix}, got {list(pixels.shape)}"
            )
    if axis == 2:
        pixels = pixels.permute(0, 3, 1, 2)
    return pixels.to(device=device, dtype=torch.uint8).contiguous()


def _numpy_pixels(pixels, device):
    pixels = to_numpy(pixels, dtype=np.uint8)
    if pixels.ndim == 4:
        pixels = pixels[None, ...]
    elif pixels.ndim != 5:
        raise ValueError(f"Batched DSRL pixels must have rank 4 or 5, got {list(pixels.shape)}")
    pixels = np.ascontiguousarray(pixels.squeeze(-1))
    return torch.from_numpy(np.transpose(pixels, (0, 3, 1, 2))).to(device=device)


def _torch_state(state, device):
    if state.ndim == 1:
        state = state.unsqueeze(0)
    elif state.ndim == 2:
        pass
    elif state.ndim == 3 and int(state.shape[-1]) == 1:
        state = state.squeeze(-1)
    else:
        raise ValueError(f"Batched DSRL state must have rank 2 or 3, got {list(state.shape)}")
    return state.to(device=device, dtype=torch.float32).contiguous()


def _numpy_state(state, device):
    state = to_numpy(state, dtype=np.float32)
    if state.ndim == 2:
        state = state[None, ...]
    elif state.ndim != 3:
        raise ValueError(f"Batched DSRL state must have rank 2 or 3, got {list(state.shape)}")
    return torch.from_numpy(np.ascontiguousarray(state.squeeze(-1))).to(
        device=device, dtype=torch.float32
    )


def batch_dsrl_observations_to_torch(
    observation: Mapping[str, Any], device: torch.device
) -> Dict[str, torch.Tensor]:
    """NumPy uses [B,H,W,C,1]/[B,F,1]; Tensor pixels also accept CHW/HWC layouts."""
    pixels = observation["pixels"]
    pixels_t = (
        _torch_pixels(pixels, device)
        if isinstance(pixels, torch.Tensor)
        else _numpy_pixels(pixels, device)
    )
    state = observation["state"]
    state_t = (
        _torch_state(state, device)
        if isinstance(state, torch.Tensor)
        else _numpy_state(state, device)
    )
    return {"pixels": pixels_t, "state": state_t}
