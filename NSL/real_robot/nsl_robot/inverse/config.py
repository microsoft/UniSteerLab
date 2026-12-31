"""Build noise targets from successful demonstrations using fixed-point inversion."""

from nsl_robot.config import cfg_get


def resolve_target_build_settings(cfg):
    inverse = cfg_get(cfg, "dsrl_inverse_sft")
    method = str(cfg_get(inverse, "inversion_method", "fixed_point")).strip().lower()
    if method not in {"fixed_point", "fixed-point", "fp"}:
        raise ValueError(f"Expected fixed-point inversion, got {method!r}")
    if cfg_get(cfg_get(inverse, "refine"), "enabled", False):
        raise ValueError("NSL-AWR supports fixed-point inversion without refinement")
    return {
        "sample_batch_size": max(1, int(cfg_get(inverse, "sample_batch_size", 1))),
        "fixed_point_iters": int(cfg_get(inverse, "fixed_point_iters", 8)),
    }
