from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import msgpack
import numpy as np
from omegaconf import OmegaConf

from src.tool.noise_sft import _bootstrap_dsrl_actor_checkpoint
from src.tool.noise_target_root import build_noise_target_root


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark the full latest target-root build path.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--data_root", action="append", default=None)
    parser.add_argument("--base_checkpoint", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--worker_device", action="append", default=None)
    parser.add_argument("--sample_limit", type=int, default=16)
    parser.add_argument("--sample_seed", type=int, default=42)
    parser.add_argument("--sample_batch_size", type=int, default=16)
    parser.add_argument("--decision_stride_override", type=int, default=None)
    parser.add_argument("--force_original_only", action="store_true")
    parser.add_argument("--target_root", type=str, required=True)
    parser.add_argument("--bootstrap_output", type=str, default=None)
    parser.add_argument("--shard_flush_entries", type=int, default=1024)
    parser.add_argument("--label", type=str, default="latest")
    parser.add_argument("--cleanup", action="store_true")
    return parser.parse_args()


def _resolve_data_roots(cfg: Any, cli_roots: Sequence[str] | None) -> List[str]:
    if cli_roots:
        return [str(Path(root).expanduser().resolve()) for root in cli_roots]
    finetune_cfg = _cfg_get(_cfg_get(cfg, "data", None), "finetune", None)
    data_path_cfg = _cfg_get(finetune_cfg, "data_path", None)
    if data_path_cfg is None:
        raise ValueError("Could not resolve data roots from config; pass --data_root explicitly.")
    if isinstance(data_path_cfg, (str, Path)):
        return [str(Path(data_path_cfg).expanduser().resolve())]
    return [str(Path(root).expanduser().resolve()) for root in list(data_path_cfg)]


def _resolve_base_checkpoint(cfg: Any, cli_value: str | None) -> str:
    if cli_value:
        return str(Path(cli_value).expanduser().resolve())
    cfg_value = _cfg_get(cfg, "init_ckpt", None)
    if cfg_value:
        return str(Path(cfg_value).expanduser().resolve())
    raise ValueError("Could not resolve base checkpoint from config; pass --base_checkpoint explicitly.")


def _resolve_worker_devices(args: argparse.Namespace) -> List[str]:
    if args.worker_device:
        return [str(device) for device in args.worker_device]
    return [str(args.device)]


def _collect_shard_meta_entries(target_root: Path) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    for meta_path in sorted((target_root / "shards").glob("*/meta.msgpack")):
        payload = msgpack.unpackb(meta_path.read_bytes(), raw=False)
        entries.extend(list(payload.get("entries", [])))
    return entries


def _summarize_target_root(target_root: Path) -> Dict[str, Any]:
    entries = _collect_shard_meta_entries(target_root)
    summary: Dict[str, Any] = {
        "num_entries": int(len(entries)),
        "num_shards": int(len(list((target_root / "shards").glob("*")))),
    }
    if not entries:
        return summary

    numeric_keys = sorted(
        {
            key
            for entry in entries
            for key, value in entry.items()
            if isinstance(value, (int, float))
        }
    )
    for key in numeric_keys:
        values = np.asarray([float(entry[key]) for entry in entries if key in entry], dtype=np.float64)
        if values.size == 0:
            continue
        prefix = f"{key}"
        summary[f"{prefix}_mean"] = float(values.mean())
        summary[f"{prefix}_p50"] = float(np.percentile(values, 50))
        summary[f"{prefix}_p95"] = float(np.percentile(values, 95))
        summary[f"{prefix}_max"] = float(values.max())
    return summary


def main() -> None:
    args = _parse_args()
    cfg = OmegaConf.load(str(Path(args.config).expanduser().resolve()))
    data_roots = _resolve_data_roots(cfg, args.data_root)
    base_checkpoint = _resolve_base_checkpoint(cfg, args.base_checkpoint)
    worker_devices = _resolve_worker_devices(args)

    target_root = Path(args.target_root).expanduser().resolve()
    bootstrap_output = (
        Path(args.bootstrap_output).expanduser().resolve()
        if args.bootstrap_output
        else target_root.parent / f"{target_root.name}_bootstrap_actor.pt"
    )
    target_root.parent.mkdir(parents=True, exist_ok=True)
    bootstrap_output.parent.mkdir(parents=True, exist_ok=True)

    if target_root.exists():
        shutil.rmtree(target_root)
    if bootstrap_output.exists():
        bootstrap_output.unlink()

    t0 = time.perf_counter()
    bootstrap_t0 = time.perf_counter()
    dsrl_checkpoint = _bootstrap_dsrl_actor_checkpoint(cfg, output=str(bootstrap_output), device="cpu")
    bootstrap_t = time.perf_counter() - bootstrap_t0

    build_t0 = time.perf_counter()
    build_metrics = build_noise_target_root(
        cfg=cfg,
        data_roots=data_roots,
        dsrl_checkpoint=dsrl_checkpoint,
        base_checkpoint=base_checkpoint,
        target_root=str(target_root),
        worker_devices=worker_devices,
        inversion_sample_batch_size=int(args.sample_batch_size),
        decision_stride_override=args.decision_stride_override,
        force_original_only=bool(args.force_original_only),
        sample_limit=int(args.sample_limit),
        sample_seed=int(args.sample_seed),
        shard_flush_entries=int(args.shard_flush_entries),
    )
    build_t = time.perf_counter() - build_t0
    total_t = time.perf_counter() - t0

    target_summary = _summarize_target_root(target_root)
    views = int(build_metrics.get("num_target_views", target_summary.get("num_entries", 0)))
    result = {
        "label": str(args.label),
        "repo": "latest",
        "config": str(Path(args.config).expanduser().resolve()),
        "data_roots": data_roots,
        "base_checkpoint": base_checkpoint,
        "worker_devices": list(worker_devices),
        "sample_limit": int(args.sample_limit),
        "sample_seed": int(args.sample_seed),
        "sample_batch_size": int(args.sample_batch_size),
        "bootstrap_t": float(bootstrap_t),
        "build_t": float(build_t),
        "total_t": float(total_t),
        "views_per_sec": float(views / max(build_t, 1e-9)),
        "target_root": str(target_root),
        "bootstrap_output": str(bootstrap_output),
        "build_metrics": build_metrics,
        "target_summary": target_summary,
    }

    print(json.dumps(result, indent=2, sort_keys=True))
    print(f"BENCHMARK_JSON:{json.dumps(result, sort_keys=True)}")

    if args.cleanup:
        if target_root.exists():
            shutil.rmtree(target_root)
        if bootstrap_output.exists():
            bootstrap_output.unlink()


if __name__ == "__main__":
    main()
