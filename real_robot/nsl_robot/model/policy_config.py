"""Policy selection and the frozen prefix used by the noise actor."""

from nsl_robot.config import cfg_get


def _canonical(value):
    aliases = {
        "pi0": "pi0",
        "pi05": "pi05",
        "pi0.5": "pi05",
        "pi0_5": "pi05",
        "smolvla": "smolvla",
    }
    name = str(value).strip().lower()
    if name not in aliases:
        raise ValueError(f"Unsupported policy_type={value!r}")
    return aliases[name]


def resolve_policy_type(cfg):
    selected = cfg_get(cfg, "policy_type")
    existing = cfg_get(cfg, "openpi_policy_type")
    if selected and existing and _canonical(selected) != _canonical(existing):
        raise ValueError("policy_type and openpi_policy_type conflict")
    return _canonical(selected or existing or "pi05")


def has_explicit_policy_type(cfg):
    return bool(cfg_get(cfg, "policy_type") or cfg_get(cfg, "openpi_policy_type"))


def resolve_prefix_dim(cfg):
    vlm = cfg_get(cfg_get(cfg, "mixture"), "vlm")
    default = 960 if resolve_policy_type(cfg) == "smolvla" else 2048
    width = int(cfg_get(vlm, "hidden_size", default))
    if width < 1:
        raise ValueError("mixture.vlm.hidden_size must be positive")
    return width


def resolve_actor_state_dim(cfg):
    declared = cfg_get(cfg_get(cfg, "dsrl", cfg), "state_dim")
    expected = int(cfg_get(cfg, "proprio_dim", 7)) + resolve_prefix_dim(cfg)
    if declared is None:
        return expected
    if resolve_policy_type(cfg) == "smolvla" and int(declared) != expected:
        raise ValueError(
            f"dsrl.state_dim={declared} differs from SmolVLA proprio + prefix width={expected}"
        )
    return int(declared)


def check_actor_policy_type(expected, payload):
    saved = payload.get("policy_type")
    # Untagged actor checkpoints predate Pi0 support.
    if saved is None and expected in {"smolvla", "pi05"}:
        return
    if saved != expected:
        raise ValueError(f"Actor policy type mismatch: expected {expected}, got {saved}")
