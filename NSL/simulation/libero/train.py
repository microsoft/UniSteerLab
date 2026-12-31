"""LIBERO-10 NSL. Run with torchrun or use --check on CPU."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parent


def config(args):
    cfg = OmegaConf.load(ROOT / "configs" / f"{args.algorithm}.yaml")
    cfg.actor.model.model_type = args.model
    cfg.actor.model.dsrl_model_variant = args.model + "_pooled_proprio"
    if getattr(args, "tokenizer", None):
        if args.model == "smolvla":
            raise ValueError("--tokenizer is for OpenPI checkpoints")
        cfg.actor.model.tokenizer_path = str(args.tokenizer.resolve())
    cfg.actor.model.model_path = str(args.checkpoint.resolve())
    cfg.runner.logger.log_path = str(args.output.resolve())
    if args.resume:
        cfg.runner.resume_dir = str(args.resume.resolve())
    group = cfg.runner.multitask_actor_learner
    if group.algorithm != args.algorithm:
        raise ValueError("Algorithm and YAML disagree")
    OmegaConf.resolve(cfg)
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("algorithm", choices=["ppo", "sac", "awr"])
    parser.add_argument("--model", choices=["pi0", "pi05", "smolvla"], required=True)
    parser.add_argument("--tokenizer", type=Path, help="Local OpenPI tokenizer directory")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--check", action="store_true", help="Check schedule and imports only"
    )
    args = parser.parse_args()
    cfg = config(args)
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    os.environ["ROBOT_PLATFORM"] = "LIBERO"
    if not args.check:
        if not args.checkpoint.is_dir():
            parser.error("Expected a local LeRobot checkpoint directory")
        if (
            int(os.environ.get("WORLD_SIZE", 1))
            != cfg.runner.multitask_actor_learner.rollout_ranks
        ):
            parser.error(
                "Use torchrun --standalone --nproc-per-node=8 for the mixed-task schedule"
            )
        runtime = args.output.resolve() / "libero" / os.environ["RANK"]
        os.environ["LIBERO_CONFIG_PATH"] = str(runtime)
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/utilities/ensure_libero_runtime_config.py"),
                "--assets-root",
                str(args.assets),
                "--config-dir",
                str(runtime),
            ],
            check=True,
        )

    import torch.multiprocessing as mp
    from src.runners.dsrl_multitask_actor_learner import (
        LiberoDSRLMultitaskAWRTrainer,
        LiberoDSRLMultitaskPPOTrainer,
        LiberoDSRLMultitaskSACTrainer,
        configure_multitask_epoch_runtime,
    )
    from src.utils.dsrl_seed import seed_fresh_runtime, seed_model_initialization

    trainers = {
        "awr": LiberoDSRLMultitaskAWRTrainer,
        "ppo": LiberoDSRLMultitaskPPOTrainer,
        "sac": LiberoDSRLMultitaskSACTrainer,
    }
    if args.check:
        schedule = configure_multitask_epoch_runtime(cfg)
        print(
            f"{args.algorithm} {args.model} | {schedule.rollout_batches_per_epoch} batches/epoch | "
            f"{cfg.runner.max_iters} batches | {cfg.actor.model.dsrl_model_variant}"
        )
        return
    mp.set_start_method("spawn", force=True)
    seed = cfg.runner.multitask_actor_learner.seed
    seed_model_initialization(seed)
    trainer = trainers[args.algorithm](cfg)
    if trainer.resume_dir is None:
        seed_fresh_runtime(seed, rank=trainer.rank)
    trainer.run()


if __name__ == "__main__":
    main()
