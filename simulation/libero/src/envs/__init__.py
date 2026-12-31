from enum import Enum


class SupportedEnvType(Enum):
    LIBERO = "libero"


def get_env_cls(env_type: str, env_cfg=None):
    env_type = SupportedEnvType(env_type)
    if env_type == SupportedEnvType.LIBERO:
        from src.envs.libero.libero_env_lerobot_adapter import (
            LiberoEnvLerobotSyncParallel,
        )

        return LiberoEnvLerobotSyncParallel
    raise NotImplementedError(f"Environment type {env_type} not implemented")


def get_model_io_adapter(env_type: str, model_type: str, policy_config):
    env_type = SupportedEnvType(env_type)
    if env_type == SupportedEnvType.LIBERO and model_type in {
        "smolvla",
        "pi0",
        "pi05",
    }:
        from src.envs.libero.smolvla_io import LiberoVLAIOAdapter

        return LiberoVLAIOAdapter(policy_config)
    raise NotImplementedError(
        f"Model I/O adapter for env={env_type.value}, model={model_type} is not implemented"
    )
