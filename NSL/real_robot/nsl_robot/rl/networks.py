"""Noise actors, pixel encoders and value networks shared by training and inference."""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from nsl_robot.rl.distributions import (
    evaluate_gaussian,
    sample_gaussian,
    sample_scaled_tanh_gaussian,
)


def _init_orthogonal(linear: nn.Linear | nn.Conv2d, gain: float = np.sqrt(2.0)) -> None:
    nn.init.orthogonal_(linear.weight, gain=gain)
    if linear.bias is not None:
        nn.init.zeros_(linear.bias)


def _init_xavier_linear(linear: nn.Linear) -> None:
    nn.init.xavier_normal_(linear.weight)
    if linear.bias is not None:
        nn.init.zeros_(linear.bias)


class FeedForwardMLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int],
        *,
        activate_final: bool = False,
        dropout_rate: Optional[float] = None,
        use_layer_norm: bool = False,
    ):
        super().__init__()
        dims = [int(input_dim), *[int(v) for v in hidden_dims]]
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.dropout_rate = None if not dropout_rate or dropout_rate <= 0 else float(dropout_rate)
        self.use_layer_norm = bool(use_layer_norm)
        self.activate_final = bool(activate_final)

        for idx, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            linear = nn.Linear(in_dim, out_dim)
            _init_orthogonal(linear)
            self.layers.append(linear)
            if idx + 1 < len(dims) - 1 or self.activate_final:
                self.norms.append(nn.LayerNorm(out_dim) if self.use_layer_norm else nn.Identity())

    def forward(self, x: torch.Tensor, *, training: bool = False) -> torch.Tensor:
        norm_idx = 0
        for idx, linear in enumerate(self.layers):
            x = linear(x)
            if idx + 1 < len(self.layers) or self.activate_final:
                if self.dropout_rate is not None:
                    x = F.dropout(x, p=self.dropout_rate, training=training)
                x = self.norms[norm_idx](x)
                norm_idx += 1
                x = F.relu(x, inplace=False)
        return x


class SmallEncoder(nn.Module):
    def __init__(
        self,
        *,
        pixel_height: int,
        pixel_width: int,
        pixel_channels: int,
        cnn_features: Sequence[int],
        cnn_strides: Sequence[int],
        cnn_padding: str,
    ):
        super().__init__()
        if str(cnn_padding).upper() != "VALID":
            raise ValueError(
                f"Only official small encoder padding='VALID' is supported, got {cnn_padding}"
            )

        in_channels = int(pixel_channels)
        convs = []
        for out_channels, stride in zip(cnn_features, cnn_strides):
            conv = nn.Conv2d(
                in_channels, int(out_channels), kernel_size=3, stride=int(stride), padding=0
            )
            _init_orthogonal(conv)
            convs.extend([conv, nn.ReLU(inplace=True)])
            in_channels = int(out_channels)
        self.conv = nn.Sequential(*convs)

        with torch.no_grad():
            dummy = torch.zeros(
                1, int(pixel_channels), int(pixel_height), int(pixel_width), dtype=torch.float32
            )
            self.output_dim = int(self.conv(dummy).flatten(start_dim=1).shape[1])

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        x = pixels.to(dtype=torch.float32)
        if x.max().item() > 1.0:
            x = x / 255.0
        x = self.conv(x)
        return x.flatten(start_dim=1)


class PixelMultiplexer(nn.Module):
    def __init__(
        self, *, encoder: SmallEncoder, state_dim: int, latent_dim: int, use_bottleneck: bool
    ):
        super().__init__()
        self.encoder = encoder
        self.state_dim = int(state_dim)
        self.use_bottleneck = bool(use_bottleneck)
        if self.use_bottleneck:
            self.bottleneck = nn.Linear(self.encoder.output_dim, int(latent_dim))
            _init_xavier_linear(self.bottleneck)
            self.bottleneck_norm = nn.LayerNorm(int(latent_dim))
            self.pixel_latent_dim = int(latent_dim)
        else:
            self.bottleneck = None
            self.bottleneck_norm = None
            self.pixel_latent_dim = int(self.encoder.output_dim)

    @property
    def observation_dim(self) -> int:
        return int(self.pixel_latent_dim + self.state_dim)

    def encode_observation(
        self, observation: Mapping[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        pixel_latent = self.encoder(observation["pixels"])
        if self.use_bottleneck:
            assert self.bottleneck is not None and self.bottleneck_norm is not None
            pixel_latent = torch.tanh(self.bottleneck_norm(self.bottleneck(pixel_latent)))
        state = observation["state"].reshape(observation["state"].shape[0], -1)
        return {"pixels": pixel_latent, "state": state}

    def flatten_observation(self, observation: Mapping[str, torch.Tensor]) -> torch.Tensor:
        encoded = self.encode_observation(observation)
        return torch.cat([encoded["pixels"], encoded["state"]], dim=-1)


class LearnedStdNormalPolicy(nn.Module):
    def __init__(
        self,
        *,
        input_dim: int,
        hidden_dims: Sequence[int],
        action_dim: int,
        dropout_rate: Optional[float],
        log_std_min: float,
        log_std_max: float,
        action_limit: float,
    ):
        super().__init__()
        self.backbone = FeedForwardMLP(
            int(input_dim),
            tuple(int(v) for v in hidden_dims),
            activate_final=True,
            dropout_rate=dropout_rate,
            use_layer_norm=False,
        )
        last_dim = int(hidden_dims[-1])
        self.mean_head = nn.Linear(last_dim, int(action_dim))
        self.log_std_head = nn.Linear(last_dim, int(action_dim))
        _init_orthogonal(self.mean_head, gain=1e-2)
        _init_orthogonal(self.log_std_head, gain=1e-2)
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)
        self.action_limit = float(action_limit)

    def forward(self, flat_observation: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self.backbone(flat_observation, training=self.training)
        mean = self.mean_head(features)
        log_std = torch.clamp(self.log_std_head(features), self.log_std_min, self.log_std_max)
        return mean, log_std


class UnsquashedGaussianPolicy(nn.Module):
    """MLP head for an unbounded diagonal Gaussian."""

    def __init__(
        self,
        *,
        input_dim: int,
        hidden_dims: Sequence[int],
        action_dim: int,
        log_std_min: float,
        log_std_max: float,
        init_log_std: float,
    ):
        super().__init__()
        if not hidden_dims:
            raise ValueError("UnsquashedGaussianPolicy requires at least one hidden layer")
        layers: list[nn.Module] = []
        in_dim = int(input_dim)
        for hidden_dim in hidden_dims:
            layers.extend(
                [nn.Linear(in_dim, int(hidden_dim)), nn.LayerNorm(int(hidden_dim)), nn.ReLU()]
            )
            in_dim = int(hidden_dim)
        self.backbone = nn.Sequential(*layers)
        self.mean_head = nn.Linear(in_dim, int(action_dim))
        self.log_std_head = nn.Linear(in_dim, int(action_dim))
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)

        # Zero output heads initialize the noise distribution to N(0, I).
        nn.init.zeros_(self.mean_head.weight)
        nn.init.zeros_(self.mean_head.bias)
        nn.init.zeros_(self.log_std_head.weight)
        nn.init.constant_(self.log_std_head.bias, float(init_log_std))

    def forward(self, flat_observation: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self.backbone(flat_observation)
        mean = self.mean_head(features)
        log_std = torch.clamp(self.log_std_head(features), self.log_std_min, self.log_std_max)
        return mean, log_std


def _make_multiplexer(
    *,
    pixel_height,
    pixel_width,
    pixel_channels,
    cnn_features,
    cnn_strides,
    cnn_padding,
    state_dim,
    latent_dim,
    use_bottleneck,
):
    encoder = SmallEncoder(
        pixel_height=int(pixel_height),
        pixel_width=int(pixel_width),
        pixel_channels=int(pixel_channels),
        cnn_features=cnn_features,
        cnn_strides=cnn_strides,
        cnn_padding=cnn_padding,
    )
    return PixelMultiplexer(
        encoder=encoder,
        state_dim=int(state_dim),
        latent_dim=int(latent_dim),
        use_bottleneck=bool(use_bottleneck),
    )


class _PixelActor(nn.Module):
    def forward(self, observation: Mapping[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        flat_observation = self.multiplexer.flatten_observation(observation)
        return self.policy(flat_observation)

    def _evaluation_parameters(self, observation, actions):
        if actions.ndim != 2:
            raise ValueError(f"actions must have shape [B, A], got {list(actions.shape)}")
        mean, log_std = self.forward(observation)
        if actions.shape != mean.shape:
            raise ValueError(
                f"action shape mismatch: actions={list(actions.shape)} policy={list(mean.shape)}"
            )
        return mean, log_std


class TanhGaussianActor(_PixelActor):
    def __init__(
        self,
        *,
        pixel_height: int,
        pixel_width: int,
        pixel_channels: int,
        state_dim: int,
        action_dim: int,
        hidden_dims: Sequence[int],
        action_limit: float,
        log_std_min: float,
        log_std_max: float,
        cnn_features: Sequence[int],
        cnn_strides: Sequence[int],
        cnn_padding: str,
        latent_dim: int,
        dropout_rate: Optional[float],
        use_bottleneck: bool,
        encoder_type: str,
    ):
        super().__init__()
        if str(encoder_type) != "small":
            raise ValueError(
                f"Only official real-world encoder_type='small' is supported, got {encoder_type}"
            )
        self.multiplexer = _make_multiplexer(
            pixel_height=pixel_height,
            pixel_width=pixel_width,
            pixel_channels=pixel_channels,
            cnn_features=cnn_features,
            cnn_strides=cnn_strides,
            cnn_padding=cnn_padding,
            state_dim=state_dim,
            latent_dim=latent_dim,
            use_bottleneck=use_bottleneck,
        )
        self.policy = LearnedStdNormalPolicy(
            input_dim=self.multiplexer.observation_dim,
            hidden_dims=hidden_dims,
            action_dim=int(action_dim),
            dropout_rate=dropout_rate,
            log_std_min=log_std_min,
            log_std_max=log_std_max,
            action_limit=action_limit,
        )
        self.action_limit = float(action_limit)

class UnsquashedGaussianActor(_PixelActor):
    """Diagonal Gaussian actor over unbounded generator-noise coordinates."""

    def __init__(
        self,
        *,
        pixel_height: int,
        pixel_width: int,
        pixel_channels: int,
        state_dim: int,
        action_dim: int,
        hidden_dims: Sequence[int],
        log_std_min: float,
        log_std_max: float,
        cnn_features: Sequence[int],
        cnn_strides: Sequence[int],
        cnn_padding: str,
        latent_dim: int,
        dropout_rate: Optional[float],
        use_bottleneck: bool,
        encoder_type: str,
        init_log_std: float = 0.0,
    ):
        super().__init__()
        if str(encoder_type) != "small":
            raise ValueError(
                f"Only official real-world encoder_type='small' is supported, got {encoder_type}"
            )
        if not float(log_std_min) <= float(init_log_std) <= float(log_std_max):
            raise ValueError(
                "init_log_std must be inside the configured log-std range: "
                f"{log_std_min} <= {init_log_std} <= {log_std_max}"
            )
        self.multiplexer = _make_multiplexer(
            pixel_height=pixel_height,
            pixel_width=pixel_width,
            pixel_channels=pixel_channels,
            cnn_features=cnn_features,
            cnn_strides=cnn_strides,
            cnn_padding=cnn_padding,
            state_dim=state_dim,
            latent_dim=latent_dim,
            use_bottleneck=use_bottleneck,
        )
        if dropout_rate not in (None, 0, 0.0):
            raise ValueError(
                "Unsquashed Gaussian AWR matches the simulator and does not support actor dropout"
            )
        self.policy = UnsquashedGaussianPolicy(
            input_dim=self.multiplexer.observation_dim,
            hidden_dims=hidden_dims,
            action_dim=int(action_dim),
            log_std_min=log_std_min,
            log_std_max=log_std_max,
            init_log_std=init_log_std,
        )

    def sample(
        self,
        observation: Mapping[str, torch.Tensor],
        deterministic: bool = False,
        temperature: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        temperature = float(temperature)
        if temperature < 0.0:
            raise ValueError(f"temperature must be non-negative, got {temperature}")
        mean, log_std = self.forward(observation)
        return sample_gaussian(mean, log_std, deterministic=deterministic, temperature=temperature)

    def evaluate_actions(
        self,
        observation: Mapping[str, torch.Tensor],
        actions: torch.Tensor,
        *,
        average_entropy: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = self._evaluation_parameters(observation, actions)
        return evaluate_gaussian(mean, log_std, actions, average_entropy=average_entropy)


class StateActionValue(nn.Module):
    def __init__(self, *, observation_dim: int, action_dim: int, hidden_dims: Sequence[int]):
        super().__init__()
        self.net = FeedForwardMLP(
            int(observation_dim + action_dim),
            tuple(int(v) for v in (*hidden_dims, 1)),
            activate_final=False,
            dropout_rate=None,
            use_layer_norm=True,
        )

    def forward(self, flat_observation: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        x = torch.cat([action, flat_observation], dim=-1)
        return self.net(x, training=self.training).squeeze(-1)


class TwinCritic(nn.Module):
    def __init__(
        self,
        *,
        pixel_height: int,
        pixel_width: int,
        pixel_channels: int,
        state_dim: int,
        action_dim: int,
        hidden_dims: Sequence[int],
        cnn_features: Sequence[int],
        cnn_strides: Sequence[int],
        cnn_padding: str,
        latent_dim: int,
        use_bottleneck: bool,
        encoder_type: str,
    ):
        super().__init__()
        if str(encoder_type) != "small":
            raise ValueError(
                f"Only official real-world encoder_type='small' is supported, got {encoder_type}"
            )
        self.multiplexer = _make_multiplexer(
            pixel_height=pixel_height,
            pixel_width=pixel_width,
            pixel_channels=pixel_channels,
            cnn_features=cnn_features,
            cnn_strides=cnn_strides,
            cnn_padding=cnn_padding,
            state_dim=state_dim,
            latent_dim=latent_dim,
            use_bottleneck=use_bottleneck,
        )
        obs_dim = self.multiplexer.observation_dim
        self.q1 = StateActionValue(
            observation_dim=obs_dim, action_dim=int(action_dim), hidden_dims=hidden_dims
        )
        self.q2 = StateActionValue(
            observation_dim=obs_dim, action_dim=int(action_dim), hidden_dims=hidden_dims
        )

    def forward(
        self, observation: Mapping[str, torch.Tensor], action: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        flat_observation = self.multiplexer.flatten_observation(observation)
        return self.q1(flat_observation, action).unsqueeze(-1), self.q2(
            flat_observation, action
        ).unsqueeze(-1)


class DistributionalValueNet(nn.Module):
    def __init__(
        self,
        *,
        state_dim: int,
        hidden_dim: int,
        num_layers: int,
        v_min: float,
        v_max: float,
        n_bins: int,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        input_dim = int(state_dim)
        for _ in range(int(num_layers)):
            layers.extend([nn.Linear(input_dim, int(hidden_dim)), nn.ReLU()])
            input_dim = int(hidden_dim)
        layers.append(nn.Linear(input_dim, int(n_bins)))
        self.net = nn.Sequential(*layers)
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.n_bins = int(n_bins)
        self.register_buffer(
            "bin_centers",
            torch.linspace(self.v_min, self.v_max, self.n_bins, dtype=torch.float32),
            persistent=False,
        )

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.net(states)

    def predict_from_logits(self, logits: torch.Tensor) -> torch.Tensor:
        probabilities = torch.softmax(logits.float(), dim=-1)
        return torch.sum(probabilities * self.bin_centers.unsqueeze(0), dim=-1)

    def target_bin_indices(self, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.float().clamp(min=self.v_min, max=self.v_max)
        distances = torch.abs(targets.unsqueeze(-1) - self.bin_centers.unsqueeze(0))
        return torch.argmin(distances, dim=-1)

    def compute_loss_from_logits(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits.float(), self.target_bin_indices(targets))


class SACActor(TanhGaussianActor):
    """Compute normalized log density with the action scale correction."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for head in (self.policy.mean_head, self.policy.log_std_head):
            torch.nn.init.zeros_(head.weight)
            torch.nn.init.zeros_(head.bias)

    def sample(self, observation, deterministic=False, *, temperature=1.0):
        mean, log_std = self(observation)
        return sample_scaled_tanh_gaussian(
            mean, log_std, self.action_limit, deterministic=deterministic, temperature=temperature
        )
