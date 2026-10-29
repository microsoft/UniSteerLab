import argparse
import json
import math
from datetime import datetime
from pathlib import Path

from loguru import logger
from omegaconf import OmegaConf

from src.trainer.online import build_online_trainer


def main() -> None:
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    OmegaConf.register_new_resolver("round_up", math.ceil, replace=True)
    OmegaConf.register_new_resolver("round_down", math.floor, replace=True)
    OmegaConf.register_new_resolver("now", lambda fmt: datetime.now().strftime(fmt), replace=True)

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--mode", type=str, default="online", choices=["online", "offline"])
    parser.add_argument("--rollout_dir", type=str, default="")
    parser.add_argument("--human_traj_dir", action="append", default=[])
    parser.add_argument("--model_traj_dir", action="append", default=[])
    parser.add_argument("--request_id", default="")
    parser.add_argument("--result_json", type=str, default="")
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    trainer = None
    try:
        trainer = build_online_trainer(cfg)
        if args.mode == "offline":
            trainer.train_offline()
            if trainer.main_rank and args.result_json:
                result_path = Path(args.result_json)
                result_path.parent.mkdir(parents=True, exist_ok=True)
                result = {
                    "status": "ok",
                    "mode": "offline",
                    "checkpoint_path": str(Path(trainer.current_checkpoint_path).expanduser().resolve())
                    if trainer.current_checkpoint_path
                    else "",
                }
                result_path.write_text(json.dumps(result), encoding="utf-8")
                logger.info(f"Wrote worker result to {result_path}")
        else:
            if not args.rollout_dir:
                raise ValueError("--rollout_dir is required in online mode")
            if not args.result_json:
                raise ValueError("--result_json is required in online mode")
            ckpt_local = trainer.train_on_rollout(
                args.rollout_dir,
                human_traj_dirs=list(args.human_traj_dir or []),
                model_traj_dirs=list(args.model_traj_dir or []),
                request_id=args.request_id,
            )
            if trainer.main_rank:
                if not ckpt_local:
                    raise RuntimeError("Main rank got empty ckpt path after train_on_rollout")
                result_path = Path(args.result_json)
                result_path.parent.mkdir(parents=True, exist_ok=True)
                result = {
                    "ckpt_local": ckpt_local,
                    "rollout_dir": args.rollout_dir,
                    "human_traj_dirs": list(args.human_traj_dir or []),
                }
                result_path.write_text(json.dumps(result), encoding="utf-8")
                logger.info(f"Wrote worker result to {result_path}")
    finally:
        if trainer is not None:
            trainer.close()


if __name__ == "__main__":
    main()
