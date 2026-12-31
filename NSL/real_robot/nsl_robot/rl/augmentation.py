"""Shared DSRL/SAC image augmentation with per-sample, shared-camera parameters."""

from typing import Dict, Mapping, Tuple

import torch
from torch.nn import functional as F


def _batched_random_crop(pixels: torch.Tensor, padding: int) -> torch.Tensor:
    if padding <= 0:
        return pixels
    if pixels.ndim != 4:
        raise ValueError(f"Expected NCHW pixels for random crop, got shape {list(pixels.shape)}")

    batch, _, height, width = pixels.shape
    padded = F.pad(pixels, (padding, padding, padding, padding), mode="replicate")
    y0 = torch.randint(0, 2 * padding + 1, (batch,), device=pixels.device)
    x0 = torch.randint(0, 2 * padding + 1, (batch,), device=pixels.device)
    y_idx = y0[:, None] + torch.arange(height, device=pixels.device)[None, :]
    x_idx = x0[:, None] + torch.arange(width, device=pixels.device)[None, :]
    batch_idx = torch.arange(batch, device=pixels.device)[:, None, None]
    padded_nhwc = padded.permute(0, 2, 3, 1)
    cropped = padded_nhwc[batch_idx, y_idx[:, :, None], x_idx[:, None, :], :]
    return cropped.permute(0, 3, 1, 2).contiguous()


def _sample_batched_color_transform_params(
    batch_size: int,
    device: torch.device,
    *,
    brightness: float = 0.2,
    contrast: float = 0.1,
    saturation: float = 0.1,
    hue: float = 0.03,
    color_jitter_prob: float = 0.8,
    to_grayscale_prob: float = 0.0,
    apply_prob: float = 1.0,
) -> Dict[str, torch.Tensor]:
    return {
        "should_apply": torch.rand(batch_size, device=device) <= apply_prob,
        "should_apply_color": torch.rand(batch_size, device=device) <= color_jitter_prob,
        "should_apply_grayscale": torch.rand(batch_size, device=device) <= to_grayscale_prob,
        "order": torch.argsort(torch.rand(batch_size, 4, device=device), dim=-1),
        "brightness_delta": torch.empty(batch_size, device=device).uniform_(
            -brightness, brightness
        ),
        "contrast_factor": torch.empty(batch_size, device=device).uniform_(
            1.0 - contrast, 1.0 + contrast
        ),
        "saturation_factor": torch.empty(batch_size, device=device).uniform_(
            1.0 - saturation, 1.0 + saturation
        ),
        "hue_delta": torch.empty(batch_size, device=device).uniform_(-hue, hue),
    }


def _rgb_to_hsv_image(image: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r = image.select(dim=-3, index=0)
    g = image.select(dim=-3, index=1)
    b = image.select(dim=-3, index=2)
    vv = torch.maximum(torch.maximum(r, g), b)
    min_rgb = torch.minimum(torch.minimum(r, g), b)
    range_ = vv - min_rgb
    sat = torch.where(vv > 0, range_ / vv, torch.zeros_like(vv))
    norm = torch.where(range_ != 0, 1.0 / (6.0 * range_), torch.full_like(range_, 1e9))

    hr = norm * (g - b)
    hg = norm * (b - r) + (2.0 / 6.0)
    hb = norm * (r - g) + (4.0 / 6.0)

    hue = torch.where(r == vv, hr, torch.where(g == vv, hg, hb))
    hue = hue * (range_ > 0).to(dtype=image.dtype)
    hue = hue + (hue < 0).to(dtype=image.dtype)
    return hue, sat, vv


def _hsv_to_rgb_image(h: torch.Tensor, s: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    c = s * v
    m = v - c
    dh = torch.remainder(h, 1.0) * 6.0
    fmodu = torch.remainder(dh, 2.0)
    x = c * (1.0 - torch.abs(fmodu - 1.0))
    hcat = torch.floor(dh).to(dtype=torch.int64)

    rr = (
        torch.where(
            (hcat == 0) | (hcat == 5),
            c,
            torch.where((hcat == 1) | (hcat == 4), x, torch.zeros_like(c)),
        )
        + m
    )
    gg = (
        torch.where(
            (hcat == 1) | (hcat == 2),
            c,
            torch.where((hcat == 0) | (hcat == 3), x, torch.zeros_like(c)),
        )
        + m
    )
    bb = (
        torch.where(
            (hcat == 3) | (hcat == 4),
            c,
            torch.where((hcat == 2) | (hcat == 5), x, torch.zeros_like(c)),
        )
        + m
    )
    return torch.stack([rr, gg, bb], dim=-3)


def _adjust_saturation_image(image: torch.Tensor, factor: torch.Tensor | float) -> torch.Tensor:
    h, s, v = _rgb_to_hsv_image(image)
    s = torch.clamp(s * factor, 0.0, 1.0)
    return _hsv_to_rgb_image(h, s, v)


def _adjust_hue_image(image: torch.Tensor, delta: torch.Tensor | float) -> torch.Tensor:
    h, s, v = _rgb_to_hsv_image(image)
    h = torch.remainder(h + delta, 1.0)
    return _hsv_to_rgb_image(h, s, v)


def _to_grayscale_image(image: torch.Tensor) -> torch.Tensor:
    weights = torch.tensor([0.2989, 0.5870, 0.1140], device=image.device, dtype=image.dtype)
    view_shape = [1] * image.ndim
    view_shape[-3] = 3
    weights = weights.view(*view_shape)
    grayscale = (image * weights).sum(dim=-3, keepdim=True)
    repeat_shape = [1] * image.ndim
    repeat_shape[-3] = 3
    return grayscale.repeat(*repeat_shape)


def _apply_grouped_color_ops(
    images: torch.Tensor,
    batch_indices: torch.Tensor,
    params: Mapping[str, torch.Tensor],
    order: torch.Tensor,
) -> torch.Tensor:
    transformed = images
    for op in order.tolist():
        if op == 0:
            delta = params["brightness_delta"][batch_indices].view(-1, 1, 1, 1, 1)
            transformed = torch.clamp(transformed + delta, 0.0, 1.0)
        elif op == 1:
            mean = transformed.mean(dim=(-2, -1), keepdim=True)
            factor = params["contrast_factor"][batch_indices].view(-1, 1, 1, 1, 1)
            transformed = torch.clamp(factor * (transformed - mean) + mean, 0.0, 1.0)
        elif op == 2:
            factor = params["saturation_factor"][batch_indices].view(-1, 1, 1, 1)
            transformed = torch.clamp(_adjust_saturation_image(transformed, factor), 0.0, 1.0)
        elif op == 3:
            delta = params["hue_delta"][batch_indices].view(-1, 1, 1, 1)
            transformed = torch.clamp(_adjust_hue_image(transformed, delta), 0.0, 1.0)
        else:
            raise ValueError(f"Unsupported color transform op={op}")
    return transformed


def _batched_color_transform(
    pixels: torch.Tensor, *, num_cameras: int, enabled: bool
) -> torch.Tensor:
    if not enabled:
        return pixels
    if pixels.ndim != 4:
        raise ValueError(
            f"Expected NCHW pixels for color transform, got shape {list(pixels.shape)}"
        )

    batch, channels, height, width = pixels.shape
    if channels != 3 * num_cameras:
        raise ValueError(
            f"Expected channels == 3 * num_cameras, got channels={channels} num_cameras={num_cameras}"
        )

    out = pixels.clone()
    if out.dtype == torch.uint8:
        work = out.to(dtype=torch.float32) / 255.0
    else:
        work = out.to(dtype=torch.float32)
        if work.max().item() > 1.0:
            work = work / 255.0

    work = work.view(batch, num_cameras, 3, height, width)
    params = _sample_batched_color_transform_params(batch, out.device)

    should_apply = params["should_apply"]
    should_apply_color = should_apply & params["should_apply_color"]
    if bool(should_apply_color.any().item()):
        batch_indices = torch.nonzero(should_apply_color, as_tuple=False).flatten()
        orders = params["order"][batch_indices]
        unique_orders, inverse = torch.unique(orders, dim=0, return_inverse=True)
        for group_idx in range(unique_orders.shape[0]):
            group_batch_indices = batch_indices[inverse == group_idx]
            work[group_batch_indices] = _apply_grouped_color_ops(
                work[group_batch_indices], group_batch_indices, params, unique_orders[group_idx]
            )

    should_apply_grayscale = should_apply & params["should_apply_grayscale"]
    if bool(should_apply_grayscale.any().item()):
        batch_indices = torch.nonzero(should_apply_grayscale, as_tuple=False).flatten()
        work[batch_indices] = _to_grayscale_image(work[batch_indices])

    quantized = torch.clamp(torch.round(work * 255.0), 0.0, 255.0)
    return quantized.view(batch, channels, height, width).to(dtype=out.dtype)
