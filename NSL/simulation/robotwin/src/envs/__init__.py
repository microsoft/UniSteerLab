from typing import Any


def build_dsrl_env_backend(
    env_type: str,
    *,
    cfg: Any,
    num_envs: int,
    seed_offset: int,
    total_num_processes: int,
    worker_info: Any,
    backend_kind: str,
):
    env_type = str(env_type).lower()
    backend_kind = str(backend_kind).lower()
    if env_type == "robotwin":
        if backend_kind == "ray":
            from src.envs.robotwin.robotwin_env_ray import RoboTwinEnvRayParallel

            backend_cls = RoboTwinEnvRayParallel
        else:
            raise ValueError(
                "RoboTwin DSRL requires the native Ray backend, "
                f"got backend_kind={backend_kind!r}"
            )
    else:
        raise ValueError(f"Unsupported DSRL environment: {env_type}")
    return backend_cls(
        cfg=cfg,
        num_envs=num_envs,
        seed_offset=seed_offset,
        total_num_processes=total_num_processes,
        worker_info=worker_info,
    )


def build_dsrl_generator(
    env_type: str,
    *,
    model_type: str,
    model_cfg: Any,
    env_backend: Any,
):
    env_type = str(env_type).lower()
    model_type = str(model_type).lower()
    if model_type not in {"smolvla", "pi0"}:
        raise ValueError(f"Unsupported DSRL model: {model_type}")
    if env_type == "robotwin":
        generator_kind = str(getattr(env_backend, "generator_kind", ""))
        if generator_kind != "native":
            raise ValueError(
                "RoboTwin DSRL requires a native generator backend, "
                f"got generator_kind={generator_kind!r}"
            )
        if model_type == "pi0":
            from src.models.embodiment.pi0 import RoboTwinPi0Generator

            return RoboTwinPi0Generator(model_cfg)

        from src.models.embodiment.smolvla.robotwin_native import (
            RoboTwinNativeSmolVLAGenerator,
        )

        return RoboTwinNativeSmolVLAGenerator(model_cfg)
    raise ValueError(f"Unsupported DSRL environment: {env_type}")
