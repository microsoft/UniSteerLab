"""Fine-tune the robot action generator on supervised controller trajectories."""

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from nsl_robot.config import _select_model, require_finite
from nsl_robot.trainer.SFTTrainer import SFTTrainer


def training_config(custom, *, model=None):
    root = Path(__file__).resolve().parent / "configs" / "sft"
    family = _select_model(model, custom)
    defaults = OmegaConf.load(root / "base.yaml")
    if family in {"pi0", "pi05"}:
        defaults = OmegaConf.merge(defaults, OmegaConf.load(root / "openpi.yaml"))
    cfg = OmegaConf.merge(defaults, OmegaConf.load(root / f"{family}.yaml"), custom)
    if custom.get("init_ckpt"):
        cfg.inference_checkpoint_path = cfg.init_ckpt
    if "n_updates" in custom and "max_updates_total" not in custom:
        cfg.max_updates_total = cfg.n_updates
    return cfg


def _export(trainer, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        export = Path(tmp) / "policy"
        trainer.base_model.save_pretrained(export)
        shutil.copyfile(
            trainer.ds_train.normalizer.stat_path, export / "dataset_statistics_train.json"
        )
        export.rename(output)


def _train(trainer, worker):
    if trainer.mode_cfg.mode == "offline":
        trainer.train_offline()
        path = trainer.current_checkpoint_path
        return {
            "status": "ok",
            "mode": "offline",
            "checkpoint_path": str(Path(path).resolve()) if path else "",
        }
    if worker is None or not worker.rollout_dir:
        raise ValueError("Online SFT requires --rollout_dir")
    path = trainer.train_on_rollout(
        worker.rollout_dir,
        human_traj_dirs=worker.human_traj_dir,
        model_traj_dirs=worker.model_traj_dir,
        request_id=worker.request_id,
    )
    return {
        "ckpt_local": path,
        "rollout_dir": worker.rollout_dir,
        "human_traj_dirs": worker.human_traj_dir or [],
    }


def run(cfg, output=None, worker=None):
    if output is not None:
        if output.exists():
            raise FileExistsError(output)
        cfg.setdefault("log_dir", str(output.with_name(output.name + "-run")))
    if not (cfg.data.finetune.get("data_path") or cfg.data.finetune.get("manifest")):
        raise ValueError("Provide --demos or data.finetune.data_path")
    for key in ("per_device_batch_size", "global_batch_size"):
        if cfg.get(key) is not None and cfg[key] < 1:
            raise ValueError(f"{key} must be positive")
    require_finite("action_lr", float(cfg.action_lr), minimum=0, exclusive_min=True)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    trainer = SFTTrainer(cfg)
    try:
        result = _train(trainer, worker)
        if trainer.main_rank and worker is not None and worker.result_json:
            worker.result_json.parent.mkdir(parents=True, exist_ok=True)
            worker.result_json.write_text(json.dumps(result), encoding="utf-8")
        if output is not None and trainer.main_rank:
            _export(trainer, output)
        return trainer.last_loss
    finally:
        trainer.close()


def finetune(
    cfg,
    folders=None,
    output=None,
    *,
    steps=None,
    batch_size=None,
    lr=None,
    stride=None,
    model=None,
    worker=None,
):
    custom = cfg
    cfg = training_config(custom, model=model)
    data = cfg.data.finetune
    if folders:
        data.data_path = [str(folder) for folder in folders]
        if (
            data.get("stats_data_path")
            and not (Path(data.stats_data_path) / "dataset_statistics_train.json").is_file()
        ):
            data.stats_data_path = None
    if stride is not None:
        if stride < 1:
            raise ValueError("stride must be positive")
        data.decision_stride = stride
    if steps is not None:
        if steps < 1:
            raise ValueError("steps must be positive")
        cfg.max_updates_total = steps
        cfg.max_epochs = 0
    if batch_size is not None:
        cfg.per_device_batch_size = batch_size
        if "global_batch_size" not in custom:
            cfg.global_batch_size = batch_size
    if lr is not None:
        cfg.action_lr = cfg.vlm_lr = lr
        cfg.policy_train_hparam_source = cfg.openpi_train_hparam_source = "config"
    return run(cfg, output, worker)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["pi0", "pi05", "smolvla"])
    parser.add_argument("--config", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--demos", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--stride", type=int)
    parser.add_argument("--mode", choices=["online", "offline"])
    parser.add_argument("--rollout_dir")
    parser.add_argument("--human_traj_dir", action="append")
    parser.add_argument("--model_traj_dir", action="append", default=[])
    parser.add_argument("--request_id", default="")
    parser.add_argument("--result_json", type=Path)
    args = parser.parse_args()
    custom = OmegaConf.load(args.config) if args.config else OmegaConf.create({})
    if custom.get("multi_gpu") and "LOCAL_RANK" not in os.environ:
        workers = int(custom.get("nproc_per_node", 0))
        if workers <= 0:
            workers = max(torch.cuda.device_count(), 1)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc-per-node",
                str(workers),
                __file__,
                *sys.argv[1:],
            ],
            check=True,
        )
        return
    if args.mode:
        custom.mode = args.mode
    if args.device:
        custom.device = args.device
    finetune(
        custom,
        args.demos,
        args.output,
        model=args.model,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        stride=args.stride,
        worker=args,
    )


if __name__ == "__main__":
    main()
