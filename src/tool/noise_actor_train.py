from __future__ import annotations

import argparse
from pathlib import Path

import torch.distributed as dist
from loguru import logger
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel as DDP

from src.tool.dsrl_actor_supervision import (
    _maybe_destroy_distributed,
    _maybe_init_distributed_for_actor_sft,
    _move_actor_runtime_to_device,
    _prepare_runtime_cfg,
)
from src.trainer import DSRLTrainer, NoiseSFTTrainer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a noise actor from prebuilt target-root shards.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--target_root", type=str, required=True)
    parser.add_argument("--dsrl_checkpoint", type=str, required=True)
    parser.add_argument("--base_checkpoint", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--num_updates", type=int, required=True)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--log_every", type=int, default=20)
    parser.add_argument("--output", type=str, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    dist_ctx = _maybe_init_distributed_for_actor_sft(args.device)
    try:
        cfg = OmegaConf.load(args.config)
        runtime_cfg = _prepare_runtime_cfg(cfg, dist_ctx["device"], base_checkpoint=args.base_checkpoint)
        trainer = DSRLTrainer(runtime_cfg)
        trainer.load_checkpoint(args.dsrl_checkpoint)
        _move_actor_runtime_to_device(trainer, dist_ctx["device"])
        if dist_ctx["distributed"]:
            if trainer.actor is None:
                raise RuntimeError("Distributed noise actor SFT requires trainer.actor to be initialized")
            trainer.actor = DDP(
                trainer.actor,
                device_ids=[int(dist_ctx["local_rank"])],
                output_device=int(dist_ctx["local_rank"]),
                broadcast_buffers=False,
                find_unused_parameters=True,
            )

        noise_trainer = NoiseSFTTrainer(
            runtime_cfg,
            trainer=trainer,
            distributed=bool(dist_ctx["distributed"]),
            world_size=int(dist_ctx["world_size"]),
            rank=int(dist_ctx["rank"]),
        )
        metrics = noise_trainer.fit_from_target_root(
            target_root=args.target_root,
            num_updates=args.num_updates,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            log_every=args.log_every,
        )

        output = args.output
        if output is None:
            stem = Path(args.dsrl_checkpoint).expanduser().resolve().stem
            output = str(Path(args.dsrl_checkpoint).expanduser().resolve().with_name(f"{stem}_noise_actor_sft.pt"))
        if dist_ctx["distributed"]:
            dist.barrier()
        if dist_ctx["main_rank"]:
            if isinstance(trainer.actor, DDP):
                trainer.actor = trainer.actor.module
            trainer.save_checkpoint(output)
            logger.info(f"Noise actor checkpoint saved to {output}")
            logger.info(f"[noise_actor_train] final_train_metrics={metrics}")
        if dist_ctx["distributed"]:
            dist.barrier()
    finally:
        _maybe_destroy_distributed()


if __name__ == "__main__":
    main()
