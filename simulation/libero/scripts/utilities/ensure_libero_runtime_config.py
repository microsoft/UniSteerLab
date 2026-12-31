from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Write a repo-local LIBERO config anchored to this workspace."
    )
    parser.add_argument(
        "--assets-root",
        type=Path,
        required=True,
        help="Pinned lerobot/libero-assets snapshot directory.",
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        required=True,
        help="Directory that should receive config.yaml.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    assets_root = args.assets_root.expanduser().resolve()
    config_dir = args.config_dir.expanduser().resolve()

    libero_spec = importlib.util.find_spec("libero")
    if libero_spec is None or libero_spec.origin is None:
        raise ModuleNotFoundError("hf-libero is not installed")
    benchmark_root = (Path(libero_spec.origin).parent / "libero").resolve()
    if not benchmark_root.is_dir():
        raise FileNotFoundError(f"hf-libero benchmark root not found: {benchmark_root}")
    if not assets_root.is_dir():
        raise FileNotFoundError(f"Pinned LIBERO assets not found: {assets_root}")

    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / "config.yaml"
    datasets_root = (benchmark_root.parent / "datasets").resolve()

    config_path.write_text(
        "\n".join(
            [
                f"assets: {assets_root}",
                f"bddl_files: {benchmark_root / 'bddl_files'}",
                f"benchmark_root: {benchmark_root}",
                f"datasets: {datasets_root}",
                f"init_states: {benchmark_root / 'init_files'}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(
        f"[libero] wrote LIBERO runtime config to {config_path} "
        f"using hf-libero={benchmark_root} assets={assets_root}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
