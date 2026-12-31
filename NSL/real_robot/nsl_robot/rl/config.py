"""Shared noise-network configuration, retaining the DSRL checkpoint schema."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Optional, Tuple

from nsl_robot.config import cfg_get, require_finite
from nsl_robot.model.noise import resolve_dsrl_noise_layout
from nsl_robot.model.policy_config import has_explicit_policy_type, resolve_actor_state_dim


@dataclass
class DSRLConfig:
    device: str = "cuda"
    state_dim: Optional[int] = None
    noise_action_dim: Optional[int] = None
    pixel_height: Optional[int] = None
    pixel_width: Optional[int] = None
    pixel_channels: Optional[int] = None

    actor_hidden_dims: Tuple[int, ...] = (1024, 1024, 1024)
    critic_hidden_dims: Tuple[int, ...] = (1024, 1024, 1024)
    cnn_features: Tuple[int, ...] = (32, 32, 32, 32)
    cnn_strides: Tuple[int, ...] = (3, 2, 2, 2)
    cnn_padding: str = "VALID"
    latent_dim: int = 50
    critic_reduction: str = "min"
    dropout_rate: float = 0.0
    use_bottleneck: bool = True
    encoder_type: str = "small"
    color_jitter: bool = True
    aug_next: bool = True
    augmentation_padding: int = 4

    actor_lr: float = 1e-4
    critic_lr: float = 3e-4
    alpha_lr: float = 3e-4

    discount: float = 0.99
    tau: float = 0.005
    batch_size: int = 256
    replay_capacity: int = 50_000
    updates_per_step: int = 1

    target_entropy: Optional[float] = None
    learnable_temperature: bool = True
    init_temperature: float = 1.0

    noise_action_limit: float = 2.5
    log_std_min: float = -20.0
    log_std_max: float = 2.0
    actor_grad_clip_norm: Optional[float] = None
    critic_grad_clip_norm: Optional[float] = None

    save_buffer_in_checkpoint: bool = False

    @classmethod
    def from_cfg(cls, cfg: Any) -> "DSRLConfig":
        if isinstance(cfg, cls):
            cfg.validate()
            return cfg
        dsrl = cfg_get(cfg, "dsrl", cfg)
        state_dim, noise_action_dim, image_size, pixel_channels = _resolve_dimensions(cfg, dsrl)

        actor_hidden = tuple(int(v) for v in cfg_get(dsrl, "actor_hidden_dims", (1024, 1024, 1024)))
        critic_hidden = tuple(
            int(v) for v in cfg_get(dsrl, "critic_hidden_dims", (1024, 1024, 1024))
        )
        cnn_features = tuple(int(v) for v in cfg_get(dsrl, "cnn_features", (32, 32, 32, 32)))
        cnn_strides = tuple(int(v) for v in cfg_get(dsrl, "cnn_strides", (3, 2, 2, 2)))

        target_entropy = cfg_get(dsrl, "target_entropy", None)
        if target_entropy is not None:
            target_entropy = float(target_entropy)

        result = cls(
            device=str(cfg_get(dsrl, "device", cfg_get(cfg, "device", "cuda"))),
            state_dim=int(state_dim) if state_dim is not None else None,
            noise_action_dim=int(noise_action_dim) if noise_action_dim is not None else None,
            pixel_height=int(image_size) if image_size is not None else None,
            pixel_width=int(cfg_get(dsrl, "pixel_width", image_size))
            if image_size is not None
            else None,
            pixel_channels=int(pixel_channels) if pixel_channels is not None else None,
            actor_hidden_dims=actor_hidden,
            critic_hidden_dims=critic_hidden,
            cnn_features=cnn_features,
            cnn_strides=cnn_strides,
            cnn_padding=str(cfg_get(dsrl, "cnn_padding", "VALID")),
            latent_dim=int(cfg_get(dsrl, "latent_dim", 50)),
            critic_reduction=str(cfg_get(dsrl, "critic_reduction", "min")),
            dropout_rate=float(cfg_get(dsrl, "dropout_rate", 0.0)),
            use_bottleneck=bool(cfg_get(dsrl, "use_bottleneck", True)),
            encoder_type=str(cfg_get(dsrl, "encoder_type", "small")),
            color_jitter=bool(cfg_get(dsrl, "color_jitter", True)),
            aug_next=bool(cfg_get(dsrl, "aug_next", True)),
            augmentation_padding=int(cfg_get(dsrl, "augmentation_padding", 4)),
            actor_lr=float(cfg_get(dsrl, "actor_lr", 1e-4)),
            critic_lr=float(cfg_get(dsrl, "critic_lr", 3e-4)),
            alpha_lr=float(cfg_get(dsrl, "alpha_lr", 3e-4)),
            discount=float(cfg_get(dsrl, "discount", 0.99)),
            tau=float(cfg_get(dsrl, "tau", 0.005)),
            batch_size=int(cfg_get(dsrl, "batch_size", 256)),
            replay_capacity=int(cfg_get(dsrl, "replay_capacity", 50_000)),
            updates_per_step=int(cfg_get(dsrl, "updates_per_step", 1)),
            target_entropy=target_entropy,
            learnable_temperature=bool(cfg_get(dsrl, "learnable_temperature", True)),
            init_temperature=float(cfg_get(dsrl, "init_temperature", 1.0)),
            noise_action_limit=float(cfg_get(dsrl, "noise_action_limit", 2.5)),
            log_std_min=float(cfg_get(dsrl, "log_std_min", -20.0)),
            log_std_max=float(cfg_get(dsrl, "log_std_max", 2.0)),
            actor_grad_clip_norm=cfg_get(dsrl, "actor_grad_clip_norm", None),
            critic_grad_clip_norm=cfg_get(dsrl, "critic_grad_clip_norm", None),
            save_buffer_in_checkpoint=bool(cfg_get(dsrl, "save_buffer_in_checkpoint", False)),
        )
        result.validate()
        return result

    def validate(self) -> None:
        self._validate_layout()
        for name, value in asdict(self).items():
            if isinstance(value, float):
                require_finite(f"dsrl.{name}", value)
        for name in (
            "actor_lr",
            "critic_lr",
            "alpha_lr",
            "init_temperature",
            "noise_action_limit",
            "batch_size",
            "replay_capacity",
        ):
            require_finite(f"dsrl.{name}", getattr(self, name), minimum=0, exclusive_min=True)
        for name in ("augmentation_padding", "updates_per_step"):
            require_finite(f"dsrl.{name}", getattr(self, name), minimum=0)
        for name in ("discount", "tau", "dropout_rate"):
            require_finite(f"dsrl.{name}", getattr(self, name), minimum=0, maximum=1)
        self._validate_distribution()

    def _validate_distribution(self) -> None:
        for name in (
            "log_std_min",
            "log_std_max",
            "target_entropy",
            "actor_grad_clip_norm",
            "critic_grad_clip_norm",
        ):
            value = getattr(self, name)
            if value is not None:
                require_finite(f"dsrl.{name}", value)
        if self.log_std_min > self.log_std_max:
            raise ValueError("dsrl.log_std_min must be <= log_std_max")
        if self.critic_reduction not in {"min", "mean"}:
            raise ValueError("dsrl.critic_reduction must be min or mean")

    def require_dimensions(self) -> None:
        if None in (
            self.state_dim,
            self.noise_action_dim,
            self.pixel_height,
            self.pixel_width,
            self.pixel_channels,
        ):
            raise ValueError("NSL requires explicit state/noise/pixel dimensions")

    def _validate_layout(self) -> None:
        for name in (
            "state_dim",
            "noise_action_dim",
            "pixel_height",
            "pixel_width",
            "pixel_channels",
        ):
            value = getattr(self, name)
            if value is not None and value < 1:
                raise ValueError(f"dsrl.{name} must be positive")
        for name in ("actor_hidden_dims", "critic_hidden_dims", "cnn_features", "cnn_strides"):
            values = getattr(self, name)
            if not values or any(value < 1 for value in values):
                raise ValueError(f"dsrl.{name} must contain positive sizes")
        self._validate_encoder()

    def _validate_encoder(self) -> None:
        if len(self.cnn_features) != len(self.cnn_strides):
            raise ValueError("dsrl.cnn_features and cnn_strides must have equal lengths")
        if self.latent_dim < 1:
            raise ValueError("dsrl.latent_dim must be positive")
        if self.encoder_type != "small" or self.cnn_padding.upper() != "VALID":
            raise ValueError("dsrl.encoder_type=small and cnn_padding=VALID are required")
        for name in ("pixel_height", "pixel_width"):
            size = getattr(self, name)
            if size is not None:
                for stride in self.cnn_strides:
                    size = (size - 3) // stride + 1
                if size < 1:
                    raise ValueError(f"dsrl.{name} is too small for cnn_strides")


def _resolve_dimensions(cfg, dsrl):
    vision_cfg = cfg_get(cfg_get(cfg, "vision", None), "config", None)
    image_size = cfg_get(dsrl, "pixel_height", None)
    if image_size is None:
        image_size = cfg_get(vision_cfg, "image_size", None)

    state_dim = resolve_actor_state_dim(cfg)

    noise_action_dim = cfg_get(dsrl, "noise_action_dim", None)
    if has_explicit_policy_type(cfg):
        noise_action_dim = resolve_dsrl_noise_layout(cfg).actor_noise_dim
    elif noise_action_dim is None:
        noise_action_dim = int(cfg_get(cfg, "horizon_steps", 16)) * int(
            cfg_get(cfg, "action_dim", 7)
        )

    pixel_channels = cfg_get(dsrl, "pixel_channels", None)
    if pixel_channels is None:
        num_cameras = 2 if bool(cfg_get(cfg, "use_wrist", False)) else 1
        pixel_channels = 3 * num_cameras
    return state_dim, noise_action_dim, image_size, pixel_channels
