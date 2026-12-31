"""Compare frozen policy inputs independently of host-specific asset paths."""

import hashlib
import json
from pathlib import Path

from omegaconf import OmegaConf

from nsl_robot.dataset.normalization import statistics_path
from nsl_robot.model.OpenPi.openpi_common import resolve_openpi_tokenizer_source
from nsl_robot.model.policy_config import resolve_policy_type


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _file(path):
    if not path.is_file():
        return None
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _tokenizer(source):
    path = Path(source)
    if path.is_file():
        return _file(path)
    if not path.is_dir():
        return _digest(source)
    files = {
        p.name: _file(p)
        for p in sorted(path.iterdir())
        if p.suffix in {".json", ".model", ".txt", ".jinja"} and p.is_file()
    }
    return _digest(files)


def policy_identity(cfg):
    """A model-only learner may omit all frozen assets."""
    if cfg.dsrl.trainer != "nsl_awr":
        return None
    path = Path(cfg.inference_checkpoint_path)
    weights = _file(path / "model.safetensors" if path.is_dir() else path)
    if weights is None:
        return None
    config = json.loads((path / "config.json").read_text()) if path.is_dir() else {}
    config.pop("pretrained_path", None)
    vlm = config.pop("vlm_model_name", "")
    smol = OmegaConf.to_container(cfg.smolvla, resolve=True) if "smolvla" in cfg else {}
    family = resolve_policy_type(cfg)
    tokenizer = (
        smol.pop("vlm_model_name", vlm)
        if family == "smolvla"
        else resolve_openpi_tokenizer_source(cfg, family=family)
    )
    data = cfg.data.finetune
    stats, _ = statistics_path(data)
    options = {
        k: data.get(k)
        for k in (
            "state_normalization_mode",
            "action_normalization_mode",
            "overwrite_stats",
            "use_gripper_master",
            "min_valid_action",
            "min_valid_state",
        )
    }
    if not stats.is_file():
        return None
    return {
        "weights": weights,
        "model": _digest(
            [
                family,
                config,
                smol,
                cfg.horizon_steps,
                cfg.num_inference_steps,
                cfg.control_replan_interval,
                cfg.dsrl.noise_parameterization,
            ]
        ),
        "tokenizer": _tokenizer(tokenizer) if tokenizer else None,
        "statistics": _digest(json.loads(stats.read_text())),
        "normalization": _digest(options),
    }


def check_identity(expected, actual):
    if expected is None:
        return
    if not actual:
        raise ValueError("Missing frozen policy on Train for AWR demonstrations")
    for key, digest in expected.items():
        if actual.get(key) != digest:
            raise ValueError(f"Infer and Train {key} mismatch")
