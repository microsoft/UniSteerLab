from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Optional

from omegaconf import OmegaConf
import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as VF

from nsl_robot.utils.lerobot_lighting import (
    BatchedGammaCorrection,
    BatchedGaussianPatchBrightness,
    BatchedPlanckianJitter,
    BatchedRandomShadow,
)

SFT_AUG_OUTPUT_SIZE = (224, 224)
SFT_AUG_SCALE = (0.8, 1.0)
SFT_AUG_RATIO = (0.9, 1.1)
SFT_AUG_BRIGHTNESS = (0.7, 1.3)
SFT_AUG_CONTRAST = (0.6, 1.4)
SFT_AUG_SATURATION = (0.5, 1.5)
SFT_AUG_HUE = (-0.05, 0.05)

_LIGHTING_TRANSFORMS = {
    "GaussianPatchBrightness": BatchedGaussianPatchBrightness,
    "RandomShadow": BatchedRandomShadow,
    "GammaCorrection": BatchedGammaCorrection,
    "PlanckianJitter": BatchedPlanckianJitter,
}


class SFTLightingAug(torch.nn.Module):
    """Apply every enabled lighting operation, once, in configured order."""

    def __init__(self, transforms: list[torch.nn.Module]) -> None:
        super().__init__()
        self.transforms = torch.nn.ModuleList(transforms)

    def forward(
        self, frames: torch.Tensor, generator: Optional[torch.Generator] = None
    ) -> torch.Tensor:
        for transform in self.transforms:
            frames = transform(frames, generator=generator)
        return frames


def build_sft_lighting_aug(config: Mapping | None) -> SFTLightingAug | None:
    """Build explicitly enabled operations under data.finetune.lighting_aug.tfs.

    The stage and each entry have an enable switch (default false). Every enabled
    entry runs on every call, with LeRobot's randomly sampled parameters.
    """
    if config is None:
        return None
    if OmegaConf.is_config(config):
        config = OmegaConf.to_container(config, resolve=True)
    if not isinstance(config, Mapping):
        raise TypeError("lighting_aug must be a mapping")
    unknown = set(config) - {"enable", "tfs"}
    if unknown:
        raise ValueError(f"Unknown lighting_aug options: {sorted(unknown)}")
    stage_enabled = config.get("enable", False)
    if not isinstance(stage_enabled, bool):
        raise TypeError("lighting_aug.enable must be a boolean")
    entries = config.get("tfs", {})
    if not isinstance(entries, Mapping):
        raise TypeError("lighting_aug.tfs must be a mapping")
    transforms = []
    for name, entry in entries.items():
        if not isinstance(entry, Mapping):
            raise TypeError(f"lighting_aug.tfs.{name} must be a mapping")
        unknown = set(entry) - {"enable", "type", "kwargs"}
        if unknown:
            raise ValueError(f"Unknown lighting_aug.tfs.{name} options: {sorted(unknown)}")
        enabled = entry.get("enable", False)
        if not isinstance(enabled, bool):
            raise TypeError(f"lighting_aug.tfs.{name}.enable must be a boolean")
        if not stage_enabled or not enabled:
            continue
        kind = entry.get("type")
        if kind not in _LIGHTING_TRANSFORMS:
            raise ValueError(
                f"Unsupported lighting transform {kind!r}; choose from {list(_LIGHTING_TRANSFORMS)}"
            )
        transforms.append(_LIGHTING_TRANSFORMS[kind](**entry.get("kwargs", {})))
    if not transforms:
        return None
    return SFTLightingAug(transforms)


def _resolve_generator(
    *, seed: Optional[int], generator: Optional[torch.Generator]
) -> Optional[torch.Generator]:
    if seed is not None and generator is not None:
        raise ValueError("Pass either seed or generator, not both")
    if generator is not None:
        return generator
    if seed is None:
        return None
    resolved = torch.Generator()
    resolved.manual_seed(int(seed))
    return resolved


def _rand_uniform(low: float, high: float, *, generator: Optional[torch.Generator]) -> float:
    return float(
        torch.empty((), dtype=torch.float32).uniform_(low, high, generator=generator).item()
    )


def _randint_inclusive(low: int, high: int, *, generator: Optional[torch.Generator]) -> int:
    if low > high:
        raise ValueError(f"Expected low <= high, got low={low}, high={high}")
    if low == high:
        return int(low)
    return int(torch.randint(low, high + 1, (), generator=generator).item())


def _as_batched_nchw(images: torch.Tensor) -> tuple[torch.Tensor, bool]:
    if images.ndim == 3:
        return images.unsqueeze(0), True
    if images.ndim == 4:
        return images, False
    raise ValueError(f"Expected image tensor rank 3 or 4, got shape={list(images.shape)}")


def _sample_random_resized_crop_params(
    *, height: int, width: int, generator: Optional[torch.Generator]
) -> tuple[int, int, int, int]:
    area = float(height * width)
    log_ratio = (math.log(float(SFT_AUG_RATIO[0])), math.log(float(SFT_AUG_RATIO[1])))
    for _ in range(10):
        target_area = area * _rand_uniform(
            float(SFT_AUG_SCALE[0]), float(SFT_AUG_SCALE[1]), generator=generator
        )
        aspect_ratio = math.exp(_rand_uniform(log_ratio[0], log_ratio[1], generator=generator))
        crop_w = int(round(math.sqrt(target_area * aspect_ratio)))
        crop_h = int(round(math.sqrt(target_area / aspect_ratio)))
        if 0 < crop_w <= width and 0 < crop_h <= height:
            top = _randint_inclusive(0, height - crop_h, generator=generator)
            left = _randint_inclusive(0, width - crop_w, generator=generator)
            return top, left, crop_h, crop_w

    in_ratio = float(width) / float(height)
    if in_ratio < min(SFT_AUG_RATIO):
        crop_w = width
        crop_h = int(round(crop_w / min(SFT_AUG_RATIO)))
    elif in_ratio > max(SFT_AUG_RATIO):
        crop_h = height
        crop_w = int(round(crop_h * max(SFT_AUG_RATIO)))
    else:
        crop_w = width
        crop_h = height
    top = (height - crop_h) // 2
    left = (width - crop_w) // 2
    return top, left, crop_h, crop_w


def _sample_color_jitter_ops(*, generator: Optional[torch.Generator]) -> list[tuple[str, float]]:
    ops = [
        (
            "brightness",
            _rand_uniform(
                float(SFT_AUG_BRIGHTNESS[0]), float(SFT_AUG_BRIGHTNESS[1]), generator=generator
            ),
        ),
        (
            "contrast",
            _rand_uniform(
                float(SFT_AUG_CONTRAST[0]), float(SFT_AUG_CONTRAST[1]), generator=generator
            ),
        ),
        (
            "saturation",
            _rand_uniform(
                float(SFT_AUG_SATURATION[0]), float(SFT_AUG_SATURATION[1]), generator=generator
            ),
        ),
        ("hue", _rand_uniform(float(SFT_AUG_HUE[0]), float(SFT_AUG_HUE[1]), generator=generator)),
    ]
    order = torch.randperm(len(ops), generator=generator).tolist()
    return [ops[idx] for idx in order]


def apply_sft_image_aug(
    images: torch.Tensor,
    *,
    seed: Optional[int] = None,
    generator: Optional[torch.Generator] = None,
    lighting_aug: Optional[SFTLightingAug] = None,
) -> torch.Tensor:
    resolved_generator = _resolve_generator(seed=seed, generator=generator)
    batch, squeeze_output = _as_batched_nchw(images)
    if batch.ndim != 4 or int(batch.shape[1]) != 3:
        raise ValueError(f"Expected NCHW images with channel dim=3, got shape={list(batch.shape)}")

    top, left, crop_h, crop_w = _sample_random_resized_crop_params(
        height=int(batch.shape[-2]), width=int(batch.shape[-1]), generator=resolved_generator
    )
    out = VF.resized_crop(
        batch,
        top=top,
        left=left,
        height=crop_h,
        width=crop_w,
        size=list(SFT_AUG_OUTPUT_SIZE),
        interpolation=InterpolationMode.BILINEAR,
        antialias=True,
    )
    for op_name, factor in _sample_color_jitter_ops(generator=resolved_generator):
        if op_name == "brightness":
            out = VF.adjust_brightness(out, factor)
        elif op_name == "contrast":
            out = VF.adjust_contrast(out, factor)
        elif op_name == "saturation":
            out = VF.adjust_saturation(out, factor)
        elif op_name == "hue":
            out = VF.adjust_hue(out, factor)
        else:
            raise ValueError(f"Unsupported augmentation op: {op_name}")
    if lighting_aug is not None:
        # N is the history of ONE sample/camera, not an independent minibatch.
        # Match LeRobot's float32 math and single final uint8 rounding step.
        dtype = out.dtype
        if dtype == torch.uint8:
            frames = out.to(torch.float32) / 255.0
        elif out.is_floating_point():
            frames = out.to(torch.float32)
        else:
            raise TypeError(f"Expected uint8 or floating point images, got {dtype}")
        out = lighting_aug(frames.unsqueeze(0), generator=resolved_generator).squeeze(0)
        if dtype == torch.uint8:
            out = (out * 255.0).round_().clamp_(0, 255).to(dtype)
        else:
            out = out.to(dtype)
    return out[0] if squeeze_output else out
