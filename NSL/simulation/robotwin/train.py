"""Single-task RoboTwin NSL. Run one torchrun process per independent training job."""

import argparse
import os
import sys
from pathlib import Path

from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parent
TASKS = sorted(
    p.name.removesuffix("_train.yaml")
    for p in (ROOT / "manifests/easy").glob("*_train.yaml")
)


def config(args):
    from src.envs.robotwin.manifest import RobotwinManifest, validate_manifest_pair

    cfg = OmegaConf.load(ROOT / "configs" / f"{args.algorithm}.yaml")
    model = getattr(args, "model", "smolvla")
    cfg.actor.model.model_type = model
    cfg.actor.model.dsrl_model_variant = f"{model}_pooled_proprio"
    if getattr(args, "tokenizer", None):
        if model != "pi0":
            raise ValueError("--tokenizer is for Pi0 checkpoints")
        cfg.actor.model.tokenizer_path = str(args.tokenizer.resolve())
    cfg.actor.model.model_path = str(args.checkpoint.resolve())
    cfg.runner.logger.log_path = str(args.output.resolve())
    if args.resume:
        cfg.runner.resume_dir = str(args.resume.resolve())
    group = cfg.runner.robotwin_multitask
    if group.algorithm != args.algorithm:
        raise ValueError("Algorithm and YAML disagree")
    manifests = []
    for split in ("train", "eval"):
        path = ROOT / "manifests" / args.difficulty / f"{args.task}_{split}.yaml"
        manifest = RobotwinManifest.load(path)
        if (
            manifest.task_names != (args.task,)
            or manifest.difficulty != args.difficulty
            or len(manifest.episodes) != 50
        ):
            raise ValueError(f"Unexpected manifest {path}")
        manifests.append(manifest)
        group[f"{split}_manifest"] = str(path)
        env = cfg.env[split]
        env.robotwin_root = str(args.robotwin.resolve())
        first = manifest.episodes[0]
        env.task_name = first.task_name
        env.task_config = first.task_config
        env.reset_schedule = [dict(seed=first.seed, instruction=first.instruction)]
    validate_manifest_pair(*manifests)
    OmegaConf.resolve(cfg)
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("algorithm", choices=["ppo", "sac", "awr"])
    parser.add_argument("--difficulty", choices=["easy", "hard"], required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--model", choices=["smolvla", "pi0"], default="smolvla")
    parser.add_argument("--tokenizer", type=Path, help="Local Pi0 tokenizer directory")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--robotwin", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--check", action="store_true", help="Validate configuration and manifests only"
    )
    args = parser.parse_args()
    cfg = config(args)
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    os.environ["ROBOT_PLATFORM"] = "RoboTwin"
    if not args.check:
        if not args.robotwin.is_dir() or not args.checkpoint.is_dir():
            parser.error("RoboTwin and checkpoint directories must exist")
        if int(os.environ.get("WORLD_SIZE", 0)) != 1:
            parser.error(
                "Use torchrun --standalone --nproc-per-node=1 for a single task"
            )
        sys.path.append(str(args.robotwin.resolve()))
        os.environ["PYTHONPATH"] = os.pathsep.join(
            [str(ROOT), str(args.robotwin.resolve()), os.environ.get("PYTHONPATH", "")]
        )
    import torch.multiprocessing as mp
    from src.runners.dsrl_robotwin_multitask import (
        RobotwinDSRLMultitaskAWRTrainer,
        RobotwinDSRLMultitaskPPOTrainer,
        RobotwinDSRLMultitaskSACTrainer,
    )

    trainers = {
        "awr": RobotwinDSRLMultitaskAWRTrainer,
        "ppo": RobotwinDSRLMultitaskPPOTrainer,
        "sac": RobotwinDSRLMultitaskSACTrainer,
    }
    if args.check:
        print(
            f"{args.algorithm} {args.task} {args.difficulty} | 50 train and 50 held-out scenarios"
        )
        return
    mp.set_start_method("spawn", force=True)
    trainer = trainers[args.algorithm](cfg)
    try:
        trainer.run()
    finally:
        trainer.close_environments()


if __name__ == "__main__":
    main()
