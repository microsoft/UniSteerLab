from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import torch

try:
    from omegaconf import OmegaConf
except Exception as exc:  # pragma: no cover
    raise ImportError("omegaconf is required to bootstrap an AWR actor") from exc

from src.tool.dsrl_train_server import _register_omegaconf_resolvers
from src.trainer.AWRTrainer import AWRConfig
from src.trainer.DSRLTrainer import DSRLConfig, UnsquashedGaussianActor


def main() -> None:
    _register_omegaconf_resolvers()
    parser = argparse.ArgumentParser(description="Bootstrap an unsquashed Gaussian AWR actor")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    cfg = OmegaConf.load(str(Path(args.config).expanduser().resolve()))
    awr_cfg = AWRConfig.from_cfg(cfg)
    actor_cfg = DSRLConfig.from_cfg(cfg)
    torch.manual_seed(int(getattr(cfg, "seed", 42)))
    required_dimensions = {
        "state_dim": actor_cfg.state_dim,
        "noise_action_dim": actor_cfg.noise_action_dim,
        "pixel_height": actor_cfg.pixel_height,
        "pixel_width": actor_cfg.pixel_width,
        "pixel_channels": actor_cfg.pixel_channels,
    }
    missing = [name for name, value in required_dimensions.items() if value is None]
    if missing:
        raise ValueError(f"AWR actor dimensions must be explicit in config: missing={missing}")

    actor = UnsquashedGaussianActor(
        pixel_height=int(actor_cfg.pixel_height),
        pixel_width=int(actor_cfg.pixel_width),
        pixel_channels=int(actor_cfg.pixel_channels),
        state_dim=int(actor_cfg.state_dim),
        action_dim=int(actor_cfg.noise_action_dim),
        hidden_dims=actor_cfg.actor_hidden_dims,
        log_std_min=actor_cfg.log_std_min,
        log_std_max=actor_cfg.log_std_max,
        cnn_features=actor_cfg.cnn_features,
        cnn_strides=actor_cfg.cnn_strides,
        cnn_padding=actor_cfg.cnn_padding,
        latent_dim=actor_cfg.latent_dim,
        dropout_rate=actor_cfg.dropout_rate,
        use_bottleneck=actor_cfg.use_bottleneck,
        encoder_type=actor_cfg.encoder_type,
        init_log_std=awr_cfg.init_actor_log_std,
    )
    if torch.count_nonzero(actor.policy.mean_head.weight).item() != 0:
        raise AssertionError("AWR Gaussian actor mean head is not zero-initialized")
    if torch.count_nonzero(actor.policy.mean_head.bias).item() != 0:
        raise AssertionError("AWR Gaussian actor mean bias is not zero-initialized")
    if torch.count_nonzero(actor.policy.log_std_head.weight).item() != 0:
        raise AssertionError("AWR Gaussian actor log-std head is not zero-initialized")
    expected_log_std = torch.full_like(
        actor.policy.log_std_head.bias,
        float(awr_cfg.init_actor_log_std),
    )
    torch.testing.assert_close(actor.policy.log_std_head.bias, expected_log_std)

    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "algorithm": "awr_actor",
            "actor_distribution": awr_cfg.actor_distribution,
            "cfg": asdict(actor_cfg),
            "state_dim": int(actor_cfg.state_dim),
            "noise_action_dim": int(actor_cfg.noise_action_dim),
            "pixel_shape": [
                int(actor_cfg.pixel_height),
                int(actor_cfg.pixel_width),
                int(actor_cfg.pixel_channels),
                1,
            ],
            "actor": actor.state_dict(),
            "update_step": 0,
        },
        output,
    )
    print(output)


if __name__ == "__main__":
    main()
