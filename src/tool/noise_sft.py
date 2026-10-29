from __future__ import annotations

import argparse
import json
import math
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import torch
from loguru import logger
from omegaconf import OmegaConf, open_dict

from src.model.OpenPi.openpi_common import has_explicit_openpi_policy_type
from src.model.OpenPi.openpi_dsrl_noise import resolve_openpi_dsrl_noise_layout
from src.trainer import DSRLTrainer
from src.tool.noise_target_root import build_noise_target_root


RUNTIME_NOISE_SFT_CONFIG_NAME = "noise_actor_runtime_config.yaml"


def _register_omegaconf_resolvers() -> None:
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    OmegaConf.register_new_resolver("round_up", math.ceil, replace=True)
    OmegaConf.register_new_resolver("round_down", math.floor, replace=True)
    OmegaConf.register_new_resolver("now", lambda fmt: datetime.now().strftime(fmt), replace=True)


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _load_cfg(path: str) -> Any:
    return OmegaConf.load(str(Path(path).expanduser().resolve()))


def _resolved_cfg_copy(cfg: Any) -> Any:
    return OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))


def _save_runtime_cfg(cfg: Any, *, path: str) -> str:
    cfg_path = str(Path(path).expanduser().resolve())
    Path(cfg_path).parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config=cfg, f=cfg_path, resolve=True)
    return cfg_path


def _apply_auto_noise_action_limit(
    cfg: Any,
    *,
    build_metrics: Mapping[str, Any],
) -> Optional[Dict[str, float]]:
    auto_cfg = _cfg_get(_cfg_get(cfg, "dsrl_inverse_sft", None), "auto_noise_action_limit", None)
    if not bool(_cfg_get(auto_cfg, "enabled", False)):
        return None
    if "noise_abs_max" not in build_metrics:
        raise KeyError("build_metrics.noise_abs_max is required for auto_noise_action_limit")

    noise_abs_max = float(build_metrics["noise_abs_max"])
    margin = float(_cfg_get(auto_cfg, "margin", 0.2))
    if margin < 0.0:
        raise ValueError(f"auto_noise_action_limit.margin must be >= 0, got {margin}")
    resolved_limit = float(noise_abs_max + margin)

    with open_dict(cfg):
        if _cfg_get(cfg, "dsrl", None) is None:
            cfg.dsrl = {}
        cfg.dsrl.noise_action_limit = float(resolved_limit)

    return {
        "noise_abs_max": float(noise_abs_max),
        "margin": float(margin),
        "resolved_limit": float(resolved_limit),
    }


def _bootstrap_dsrl_actor_checkpoint(cfg: Any, *, output: str, device: str) -> str:
    cfg_local = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
    dsrl_cfg = _cfg_get(cfg_local, "dsrl", None)

    state_dim = _cfg_get(dsrl_cfg, "state_dim", None)
    if state_dim is None:
        state_dim = int(_cfg_get(cfg_local, "proprio_dim", 7)) + int(
            _cfg_get(_cfg_get(_cfg_get(cfg_local, "mixture", None), "vlm", None), "hidden_size", 2048)
        )

    noise_action_dim = None
    if has_explicit_openpi_policy_type(cfg_local):
        noise_action_dim = resolve_openpi_dsrl_noise_layout(cfg_local).actor_noise_dim
    if noise_action_dim is None:
        noise_action_dim = _cfg_get(dsrl_cfg, "noise_action_dim", None)
    if noise_action_dim is None:
        noise_action_dim = int(_cfg_get(cfg_local, "horizon_steps", 16)) * int(_cfg_get(cfg_local, "action_dim", 7))

    pixel_height = _cfg_get(dsrl_cfg, "pixel_height", None)
    if pixel_height is None:
        pixel_height = int(_cfg_get(_cfg_get(_cfg_get(cfg_local, "vision", None), "config", None), "image_size", 224))

    pixel_width = _cfg_get(dsrl_cfg, "pixel_width", None)
    if pixel_width is None:
        pixel_width = int(pixel_height)

    pixel_channels = _cfg_get(dsrl_cfg, "pixel_channels", None)
    if pixel_channels is None:
        pixel_channels = 6 if bool(_cfg_get(cfg_local, "use_wrist", False)) else 3

    with open_dict(cfg_local):
        if _cfg_get(cfg_local, "dsrl", None) is None:
            cfg_local.dsrl = {}
        cfg_local.dsrl.device = str(device)
        cfg_local.dsrl.state_dim = int(state_dim)
        cfg_local.dsrl.noise_action_dim = int(noise_action_dim)
        cfg_local.dsrl.pixel_height = int(pixel_height)
        cfg_local.dsrl.pixel_width = int(pixel_width)
        cfg_local.dsrl.pixel_channels = int(pixel_channels)

    trainer = DSRLTrainer(cfg_local)
    output_path = str(Path(output).expanduser().resolve())
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    trainer.save_checkpoint(output_path)
    return output_path


def _run_subprocess(cmd: Sequence[str], *, cwd: Path) -> None:
    logger.info(f"[noise_sft] launching: {' '.join(cmd)}")
    subprocess.run(list(cmd), check=True, cwd=str(cwd))


def _run_optional_policy_sft(policy_sft_config: str, *, nproc_per_node: int, work_dir: Path) -> str:
    cfg_path = str(Path(policy_sft_config).expanduser().resolve())
    cfg = _load_cfg(cfg_path)
    result_json = work_dir / "policy_sft_result.json"
    result_json.parent.mkdir(parents=True, exist_ok=True)
    if result_json.exists():
        result_json.unlink()

    multi_gpu = bool(_cfg_get(cfg, "multi_gpu", False))
    project_root = Path(__file__).resolve().parents[2]
    if multi_gpu and int(nproc_per_node) > 1:
        cmd = [
            "uv",
            "run",
            "python",
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nnodes=1",
            f"--nproc_per_node={int(nproc_per_node)}",
            "-m",
            "src.tool.train_worker",
            "--config",
            cfg_path,
            "--mode",
            "offline",
            "--result_json",
            str(result_json),
        ]
    else:
        cmd = [
            "uv",
            "run",
            "python",
            "-m",
            "src.tool.train_worker",
            "--config",
            cfg_path,
            "--mode",
            "offline",
            "--result_json",
            str(result_json),
        ]
    _run_subprocess(cmd, cwd=project_root)

    if not result_json.exists():
        raise RuntimeError(f"Policy SFT did not produce worker result json: {result_json}")
    result_payload = json.loads(result_json.read_text(encoding="utf-8"))
    checkpoint_path = str(result_payload.get("checkpoint_path", "")).strip()
    if not checkpoint_path:
        raise RuntimeError(f"Policy SFT result json did not include checkpoint_path: {result_json}")
    checkpoint = Path(checkpoint_path).expanduser().resolve()
    if not checkpoint.exists():
        raise FileNotFoundError(f"Policy SFT checkpoint not found: {checkpoint}")
    return str(checkpoint)


def _run_noise_actor_sft(
    *,
    noise_sft_config: str,
    target_root: str,
    dsrl_checkpoint: str,
    teacher_checkpoint: str,
    device: str,
    nproc_per_node: int,
    num_updates: int,
    batch_size: int,
    num_workers: int,
    log_every: int,
    actor_output: str,
) -> None:
    project_root = Path(__file__).resolve().parents[2]
    cmd = [
        "uv",
        "run",
        "python",
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nnodes=1",
        f"--nproc_per_node={int(nproc_per_node)}",
        "-m",
        "src.tool.noise_actor_train",
        "--config",
        str(Path(noise_sft_config).expanduser().resolve()),
        "--target_root",
        str(Path(target_root).expanduser().resolve()),
        "--dsrl_checkpoint",
        str(Path(dsrl_checkpoint).expanduser().resolve()),
        "--base_checkpoint",
        str(Path(teacher_checkpoint).expanduser().resolve()),
        "--device",
        str(device),
        "--num_updates",
        str(int(num_updates)),
        "--batch_size",
        str(int(batch_size)),
        "--num_workers",
        str(int(num_workers)),
        "--log_every",
        str(int(log_every)),
        "--output",
        str(Path(actor_output).expanduser().resolve()),
    ]
    _run_subprocess(cmd, cwd=project_root)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run optional policy SFT, then dynamic inverse target build, then noise-actor SFT."
    )
    teacher_group = parser.add_mutually_exclusive_group(required=True)
    teacher_group.add_argument(
        "--policy_sft_config",
        type=str,
        default=None,
        help="Optional policy-SFT config. If provided, this pipeline first runs policy SFT and uses its final checkpoint as teacher.",
    )
    teacher_group.add_argument(
        "--teacher_checkpoint",
        type=str,
        default=None,
        help="Existing teacher policy checkpoint to use when skipping policy SFT.",
    )
    parser.add_argument("--noise_sft_config", type=str, required=True)
    parser.add_argument(
        "--data_root",
        action="append",
        required=True,
        help="Human rollout root. Repeat for multiple roots.",
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--bootstrap_device", type=str, default="cpu")
    parser.add_argument("--nproc_per_node", type=int, default=0)
    parser.add_argument("--num_updates", type=int, default=20000)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--log_every", type=int, default=20)
    parser.add_argument(
        "--target_root",
        type=str,
        default=None,
        help="Directory where dynamic inverse target shards are written. Defaults to <noise_log_dir>/targets.",
    )
    parser.add_argument(
        "--bootstrap_dsrl_checkpoint",
        type=str,
        default=None,
        help="Where to save the bootstrap DSRL actor checkpoint. Defaults to <noise_log_dir>/bootstrap_actor.pt",
    )
    parser.add_argument(
        "--actor_output",
        type=str,
        default=None,
        help="Where to save the final trained noise actor checkpoint. Defaults to <noise_log_dir>/actor_sft.pt",
    )
    return parser


def main() -> None:
    _register_omegaconf_resolvers()
    args = build_parser().parse_args()

    noise_cfg = _load_cfg(args.noise_sft_config)
    noise_cfg_resolved = _resolved_cfg_copy(noise_cfg)
    noise_log_dir = str(_cfg_get(noise_cfg_resolved, "log_dir", "")).strip()
    if not noise_log_dir:
        raise ValueError("noise_sft_config.log_dir must be set so pipeline outputs can be resolved")

    available_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if available_gpus > 0:
        nproc_per_node = int(args.nproc_per_node) if int(args.nproc_per_node) > 0 else int(available_gpus)
        nproc_per_node = max(1, min(int(available_gpus), int(nproc_per_node)))
        worker_devices = [f"cuda:{gpu_idx}" for gpu_idx in range(int(nproc_per_node))]
    else:
        nproc_per_node = 1
        worker_devices = [str(args.device)]

    bootstrap_dsrl_checkpoint = str(
        Path(args.bootstrap_dsrl_checkpoint).expanduser().resolve()
        if args.bootstrap_dsrl_checkpoint
        else Path(noise_log_dir).expanduser().resolve() / "bootstrap_actor.pt"
    )
    actor_output = str(
        Path(args.actor_output).expanduser().resolve()
        if args.actor_output
        else Path(noise_log_dir).expanduser().resolve() / "actor_sft.pt"
    )
    target_root = str(
        Path(args.target_root).expanduser().resolve()
        if args.target_root
        else Path(noise_log_dir).expanduser().resolve() / "targets"
    )
    orchestrator_work_dir = Path(noise_log_dir).expanduser().resolve() / "orchestrator"
    orchestrator_work_dir.mkdir(parents=True, exist_ok=True)

    if args.policy_sft_config is not None:
        teacher_checkpoint = _run_optional_policy_sft(
            args.policy_sft_config,
            nproc_per_node=int(nproc_per_node),
            work_dir=orchestrator_work_dir,
        )
    else:
        teacher_checkpoint = str(Path(args.teacher_checkpoint).expanduser().resolve())
        if not Path(teacher_checkpoint).exists():
            raise FileNotFoundError(f"teacher checkpoint not found: {teacher_checkpoint}")

    _bootstrap_dsrl_actor_checkpoint(noise_cfg, output=bootstrap_dsrl_checkpoint, device=args.bootstrap_device)
    logger.info(f"[noise_sft] Bootstrapped DSRL actor checkpoint at {bootstrap_dsrl_checkpoint}")

    build_metrics = build_noise_target_root(
        cfg=noise_cfg,
        data_roots=args.data_root,
        dsrl_checkpoint=bootstrap_dsrl_checkpoint,
        base_checkpoint=teacher_checkpoint,
        target_root=target_root,
        worker_devices=worker_devices,
    )

    runtime_noise_cfg = _resolved_cfg_copy(noise_cfg)
    auto_limit_metrics = _apply_auto_noise_action_limit(runtime_noise_cfg, build_metrics=build_metrics)
    runtime_noise_sft_config = _save_runtime_cfg(
        runtime_noise_cfg,
        path=str(Path(noise_log_dir).expanduser().resolve() / RUNTIME_NOISE_SFT_CONFIG_NAME),
    )
    if auto_limit_metrics is not None:
        logger.info(
            "[noise_sft] auto noise_action_limit resolved "
            f"| noise_abs_max={auto_limit_metrics['noise_abs_max']:.6f} "
            f"| margin={auto_limit_metrics['margin']:.6f} "
            f"| resolved_limit={auto_limit_metrics['resolved_limit']:.6f} "
            f"| runtime_config={runtime_noise_sft_config}"
        )
    else:
        logger.info(
            "[noise_sft] using configured noise_action_limit "
            f"| noise_action_limit={float(_cfg_get(_cfg_get(runtime_noise_cfg, 'dsrl', None), 'noise_action_limit', 0.0)):.6f} "
            f"| runtime_config={runtime_noise_sft_config}"
        )

    _run_noise_actor_sft(
        noise_sft_config=runtime_noise_sft_config,
        target_root=target_root,
        dsrl_checkpoint=bootstrap_dsrl_checkpoint,
        teacher_checkpoint=teacher_checkpoint,
        device=args.device,
        nproc_per_node=int(nproc_per_node),
        num_updates=args.num_updates,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        log_every=args.log_every,
        actor_output=actor_output,
    )

    logger.info(
        "[noise_sft] complete "
        f"| teacher_checkpoint={teacher_checkpoint} "
        f"| bootstrap_dsrl_checkpoint={bootstrap_dsrl_checkpoint} "
        f"| target_root={target_root} "
        f"| runtime_noise_sft_config={runtime_noise_sft_config} "
        f"| actor_output={actor_output} "
        f"| auto_limit_metrics={auto_limit_metrics} "
        f"| build_metrics={build_metrics}"
    )


if __name__ == "__main__":
    main()
