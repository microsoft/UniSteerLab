from __future__ import annotations

import argparse

from omegaconf import OmegaConf

from src.tool.noise_sft import _bootstrap_dsrl_actor_checkpoint
from src.tool.noise_target_root import build_noise_target_root


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke test the active build_noise_target_root path.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--data_root", action="append", required=True)
    parser.add_argument("--base_checkpoint", type=str, required=True)
    parser.add_argument("--bootstrap_output", type=str, required=True)
    parser.add_argument("--target_root", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--sample_limit", type=int, default=8)
    parser.add_argument("--sample_seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    cfg = OmegaConf.load(args.config)
    _bootstrap_dsrl_actor_checkpoint(cfg, output=args.bootstrap_output, device="cpu")
    metrics = build_noise_target_root(
        cfg=cfg,
        data_roots=list(args.data_root),
        dsrl_checkpoint=args.bootstrap_output,
        base_checkpoint=args.base_checkpoint,
        target_root=args.target_root,
        worker_devices=[args.device],
        sample_limit=int(args.sample_limit),
        sample_seed=int(args.sample_seed),
    )
    print(metrics)


if __name__ == "__main__":
    main()
