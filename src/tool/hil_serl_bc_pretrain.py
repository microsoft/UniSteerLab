from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict

from loguru import logger
from omegaconf import OmegaConf, open_dict

from src.tool.hil_serl_train_server import HilSerlServerConfig, HilSerlTrainService


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _register_resolvers() -> None:
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    OmegaConf.register_new_resolver("round_up", math.ceil, replace=True)
    OmegaConf.register_new_resolver("round_down", math.floor, replace=True)
    from datetime import datetime
    OmegaConf.register_new_resolver("now", lambda fmt: datetime.now().strftime(fmt), replace=True)


def _load_cfg(path: str) -> Any:
    cfg_path = Path(path).expanduser().resolve()
    return OmegaConf.load(str(cfg_path))


def _bc_section(cfg: Any) -> Any:
    return _cfg_get(cfg, "hil_serl_bc", {}) or {}


def _save_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline BC pretrain for OpenPI-backed HIL-SERL actor")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint_dir", default=None)
    parser.add_argument("--result_json", default=None)
    args = parser.parse_args()

    _register_resolvers()
    cfg = _load_cfg(args.config)
    bc_cfg = _bc_section(cfg)

    checkpoint_dir = args.checkpoint_dir or _cfg_get(bc_cfg, "checkpoint_dir", None)
    server_cfg = HilSerlServerConfig.from_cfg(cfg, checkpoint_dir=checkpoint_dir)
    with open_dict(cfg):
        if _cfg_get(cfg, "mode", "offline") != "offline":
            cfg.mode = "offline"
    service = HilSerlTrainService(cfg, server_cfg=server_cfg)

    demo_size = int(service.demo_buffer.size)
    if demo_size <= 0:
        raise RuntimeError("HIL-SERL BC pretrain requires demo transitions, but demo buffer is empty")

    pretrain_steps = int(_cfg_get(bc_cfg, "pretrain_steps", 20000))
    save_period = int(_cfg_get(bc_cfg, "save_period", 0))
    final_tag = str(_cfg_get(bc_cfg, "final_checkpoint_tag", "bc_final"))

    logger.info(
        "[hil_serl_bc_pretrain] starting offline BC pretrain "
        f"pretrain_steps={pretrain_steps} demo_size={demo_size} checkpoint_dir={service.checkpoint_dir}"
    )

    metrics: Dict[str, Any] = {}
    remaining = int(pretrain_steps)
    while remaining > 0:
        chunk = remaining if save_period <= 0 else min(remaining, save_period)
        metrics = service.trainer.update_behavior_cloning(service.demo_buffer, num_steps=int(chunk))
        remaining -= int(chunk)
        if save_period > 0:
            service.save_checkpoint(tag=f"bc_step{int(service.trainer.update_step)}")

    ckpt_local = service.save_checkpoint(tag=final_tag)
    result = {
        "status": "ok",
        "checkpoint": ckpt_local,
        "checkpoint_dir": str(service.checkpoint_dir),
        "demo_size": int(service.demo_buffer.size),
        "update_step": int(service.trainer.update_step),
        "metrics": metrics,
    }

    if args.result_json:
        _save_json(Path(args.result_json).expanduser().resolve(), result)

    logger.info(
        "[hil_serl_bc_pretrain] done "
        f"checkpoint={ckpt_local} update_step={int(service.trainer.update_step)}"
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
