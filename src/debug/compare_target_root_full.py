from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List


DEFAULT_STABLE_REPO = Path("/path/to/ebai/unisteer_plus_stable")
DEFAULT_LATEST_REPO = Path("/path/to/ebai/unisteer_plus_latest")
DEFAULT_STABLE_CONFIG = DEFAULT_STABLE_REPO / "config/offline_inverse_sft_openpi_pi05_spoon_step174_lbfgs3_anchor1e2_stride1.yaml"
DEFAULT_LATEST_CONFIG = DEFAULT_LATEST_REPO / "config/offline_inverse_sft_openpi_pi05_spoon_step174_lbfgs3_anchor1e2_stride1.yaml"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare stable vs latest full target-root build benchmarks.")
    parser.add_argument("--stable_repo", type=str, default=str(DEFAULT_STABLE_REPO))
    parser.add_argument("--latest_repo", type=str, default=str(DEFAULT_LATEST_REPO))
    parser.add_argument("--stable_config", type=str, default=str(DEFAULT_STABLE_CONFIG))
    parser.add_argument("--latest_config", type=str, default=str(DEFAULT_LATEST_CONFIG))
    parser.add_argument("--data_root", action="append", default=None)
    parser.add_argument("--stable_data_root", action="append", default=None)
    parser.add_argument("--latest_data_root", action="append", default=None)
    parser.add_argument("--base_checkpoint", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--worker_device", action="append", default=None)
    parser.add_argument("--sample_limit", type=int, default=16)
    parser.add_argument("--sample_seed", type=int, default=42)
    parser.add_argument("--sample_batch_size", type=int, default=16)
    parser.add_argument("--decision_stride_override", type=int, default=None)
    parser.add_argument("--force_original_only", action="store_true")
    parser.add_argument("--shard_flush_entries", type=int, default=1024)
    parser.add_argument("--keep_artifacts", action="store_true")
    return parser.parse_args()


def _extract_benchmark_json(stdout: str) -> Dict[str, Any]:
    for line in reversed(stdout.splitlines()):
        if line.startswith("BENCHMARK_JSON:"):
            return json.loads(line.split(":", 1)[1])
    raise RuntimeError("Could not find BENCHMARK_JSON line in subprocess output.")


def _run_repo_benchmark(
    *,
    repo_root: Path,
    label: str,
    config: Path,
    data_roots: List[str] | None,
    target_root: Path,
    bootstrap_output: Path,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    python_bin = repo_root / ".venv/bin/python"
    if not python_bin.exists():
        raise FileNotFoundError(f"Python interpreter not found: {python_bin}")

    cmd: List[str] = [
        str(python_bin),
        "-u",
        "-m",
        "src.debug.benchmark_target_root_full",
        "--config",
        str(config),
        "--device",
        str(args.device),
        "--sample_limit",
        str(int(args.sample_limit)),
        "--sample_seed",
        str(int(args.sample_seed)),
        "--sample_batch_size",
        str(int(args.sample_batch_size)),
        "--target_root",
        str(target_root),
        "--bootstrap_output",
        str(bootstrap_output),
        "--shard_flush_entries",
        str(int(args.shard_flush_entries)),
        "--label",
        str(label),
    ]
    if data_roots:
        for root in data_roots:
            cmd.extend(["--data_root", str(root)])
    if args.base_checkpoint:
        cmd.extend(["--base_checkpoint", str(args.base_checkpoint)])
    if args.worker_device:
        for device in args.worker_device:
            cmd.extend(["--worker_device", str(device)])
    if args.decision_stride_override is not None:
        cmd.extend(["--decision_stride_override", str(int(args.decision_stride_override))])
    if args.force_original_only:
        cmd.append("--force_original_only")

    proc = subprocess.run(
        cmd,
        cwd=str(repo_root),
        check=True,
        capture_output=True,
        text=True,
    )
    if proc.stdout:
        print(proc.stdout, end="" if proc.stdout.endswith("\n") else "\n")
    if proc.stderr:
        print(proc.stderr, end="" if proc.stderr.endswith("\n") else "\n")
    return _extract_benchmark_json(proc.stdout)


def _safe_div(a: float, b: float) -> float:
    return float(a / b) if b else float("inf")


def main() -> None:
    args = _parse_args()
    stable_repo = Path(args.stable_repo).expanduser().resolve()
    latest_repo = Path(args.latest_repo).expanduser().resolve()
    stable_config = Path(args.stable_config).expanduser().resolve()
    latest_config = Path(args.latest_config).expanduser().resolve()

    stable_data_roots = list(args.stable_data_root or args.data_root or [])
    latest_data_roots = list(args.latest_data_root or args.data_root or [])

    scratch_root = Path(tempfile.mkdtemp(prefix="target_root_compare_", dir="/tmp"))
    try:
        stable_result = _run_repo_benchmark(
            repo_root=stable_repo,
            label="stable",
            config=stable_config,
            data_roots=stable_data_roots,
            target_root=scratch_root / "stable_target_root",
            bootstrap_output=scratch_root / "stable_bootstrap_actor.pt",
            args=args,
        )
        latest_result = _run_repo_benchmark(
            repo_root=latest_repo,
            label="latest",
            config=latest_config,
            data_roots=latest_data_roots,
            target_root=scratch_root / "latest_target_root",
            bootstrap_output=scratch_root / "latest_bootstrap_actor.pt",
            args=args,
        )

        comparison = {
            "stable": stable_result,
            "latest": latest_result,
            "speedup": {
                "bootstrap": _safe_div(float(stable_result["bootstrap_t"]), float(latest_result["bootstrap_t"])),
                "build": _safe_div(float(stable_result["build_t"]), float(latest_result["build_t"])),
                "total": _safe_div(float(stable_result["total_t"]), float(latest_result["total_t"])),
                "views_per_sec": _safe_div(
                    float(latest_result["views_per_sec"]),
                    float(stable_result["views_per_sec"]),
                ),
            },
            "delta": {
                "build_t_sec": float(latest_result["build_t"]) - float(stable_result["build_t"]),
                "total_t_sec": float(latest_result["total_t"]) - float(stable_result["total_t"]),
                "action_loss_mean": float(latest_result["target_summary"].get("action_loss_mean", 0.0))
                - float(stable_result["target_summary"].get("action_loss_mean", 0.0)),
            },
        }
        print(json.dumps(comparison, indent=2, sort_keys=True))
    finally:
        if args.keep_artifacts:
            print(f"Kept benchmark artifacts under {scratch_root}")
        else:
            shutil.rmtree(scratch_root, ignore_errors=True)


if __name__ == "__main__":
    main()
