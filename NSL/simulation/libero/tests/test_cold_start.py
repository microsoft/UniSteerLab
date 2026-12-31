"""The learner and --check must work before the first simulator launch."""

import os
import subprocess
import sys
from pathlib import Path


def test_check_without_libero_setup(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            "train.py",
            "ppo",
            "--model",
            "pi05",
            "--checkpoint",
            "base",
            "--assets",
            "assets",
            "--output",
            "run",
            "--check",
        ],
        cwd=Path(__file__).resolve().parents[1],
        env=dict(
            os.environ, HOME=str(tmp_path), LIBERO_CONFIG_PATH=str(tmp_path / "libero")
        ),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert "480 batches" in result.stdout
    assert not (tmp_path / "libero").exists()


def test_ray_workers_use_rank_config(tmp_path, monkeypatch):
    from src.envs.libero.libero_env_ray import _build_ray_env_vars

    monkeypatch.setenv("LIBERO_CONFIG_PATH", str(tmp_path))
    assert _build_ray_env_vars()["LIBERO_CONFIG_PATH"] == str(tmp_path)


def test_local_assets_override_default_cache(tmp_path):
    assets = tmp_path / "assets"
    assets.mkdir()
    (tmp_path / "config.yaml").write_text(f"assets: {assets}\n")
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from src.envs.libero.libero_env_lerobot_adapter import configure_libero_assets; "
            "from libero import libero; "
            "configure_libero_assets(); "
            "assert libero.get_assets_path() == libero.get_libero_path('assets')",
        ],
        env=dict(os.environ, LIBERO_CONFIG_PATH=str(tmp_path), HOME=str(tmp_path)),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


def test_frozen_smolvla_config(tmp_path):
    import json

    from src.models.embodiment.smolvla import load_frozen_config

    metadata = {"type": "smolvla", "freeze_text_model": False, "load_vlm_weights": True}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(metadata))
    config = load_frozen_config(tmp_path)
    assert config.device == "cpu"
    assert not config.load_vlm_weights
    assert json.loads(path.read_text()) == metadata
