from __future__ import annotations

import gc
import importlib
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable

import numpy as np
import yaml


def load_robotwin_setup_kwargs(
    task_name: str,
    *,
    task_config: str,
    robotwin_root: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(robotwin_root or os.getcwd()).expanduser().resolve()
    config_root = root / "env_cfg/task_config"
    config_path = config_root / f"{task_config}.yml"
    if not config_path.is_file():
        raise ValueError(f"Invalid RoboTwin task config: {config_path}")
    args = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    embodiment_types = yaml.safe_load(
        (config_root / "_embodiment_config.yml").read_text(encoding="utf-8")
    )
    camera_config = yaml.safe_load(
        (config_root / "_camera_config.yml").read_text(encoding="utf-8")
    )
    embodiment = args.get("embodiment", ["aloha-agilex"])
    if len(embodiment) == 1:
        robot_file = Path(str(embodiment_types[embodiment[0]]["file_path"]))
        if not robot_file.is_absolute():
            robot_file = (root / robot_file).resolve()
        args["left_robot_file"] = str(robot_file)
        args["right_robot_file"] = str(robot_file)
        args["dual_arm_embodied"] = True
    elif len(embodiment) == 3:
        left_file = Path(str(embodiment_types[embodiment[0]]["file_path"]))
        right_file = Path(str(embodiment_types[embodiment[1]]["file_path"]))
        if not left_file.is_absolute():
            left_file = (root / left_file).resolve()
        if not right_file.is_absolute():
            right_file = (root / right_file).resolve()
        args["left_robot_file"] = str(left_file)
        args["right_robot_file"] = str(right_file)
        args["embodiment_dis"] = embodiment[2]
        args["dual_arm_embodied"] = False
    else:
        raise ValueError(f"RoboTwin embodiment must contain 1 or 3 items: {embodiment}")
    args["left_embodiment_config"] = yaml.safe_load(
        (Path(args["left_robot_file"]) / "config.yml").read_text(encoding="utf-8")
    )
    args["right_embodiment_config"] = yaml.safe_load(
        (Path(args["right_robot_file"]) / "config.yml").read_text(encoding="utf-8")
    )
    head_camera_type = args["camera"]["head_camera_type"]
    args["head_camera_h"] = int(camera_config[head_camera_type]["h"])
    args["head_camera_w"] = int(camera_config[head_camera_type]["w"])
    args.update(
        render_freq=0,
        task_name=task_name,
        task_config=task_config,
        collect_data=False,
        save_data=False,
        eval_video_log=False,
    )
    return args


class _QposOnlyPlanner:
    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    @staticmethod
    def plan_grippers(now_val: float, target_val: float) -> dict[str, Any]:
        num_step = 200
        return {
            "num_step": num_step,
            "per_step": (target_val - now_val) / num_step,
            "result": np.linspace(now_val, target_val, num_step),
        }

    @staticmethod
    def _unsupported(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("qpos_mplib_only mode does not support CuRobo path planning")

    plan_path = _unsupported
    plan_batch = _unsupported
    update_point_cloud = _unsupported


class RoboTwinEnv:
    CAMERA_NAMES = ("head_camera", "left_camera", "right_camera")

    def __init__(
        self,
        task_name: str,
        *,
        task_factory: Callable[[], Any] | None = None,
        setup_kwargs_loader: Callable[..., dict[str, Any]] | None = None,
        planner_mode: str = "full",
        task_config: str = "demo_clean",
        runtime_eval_mode: bool = True,
        is_test: bool = True,
        robotwin_root: str | Path | None = None,
        expected_horizon: int | None = None,
    ) -> None:
        task_name = str(task_name).strip()
        task_config = str(task_config).strip()
        if not task_name:
            raise ValueError("RoboTwin task_name must not be empty")
        if not task_config:
            raise ValueError("RoboTwin task_config must not be empty")
        if planner_mode not in ("full", "qpos_mplib_only"):
            raise ValueError(f"Unsupported RoboTwin planner mode: {planner_mode}")
        if task_factory is None:
            task_factory = getattr(importlib.import_module(f"envs.{task_name}"), task_name)
        if setup_kwargs_loader is None:
            setup_kwargs_loader = load_robotwin_setup_kwargs
        self.task_name = task_name
        self.task_config = task_config
        self._task_factory = task_factory
        self._setup_kwargs_loader = setup_kwargs_loader
        self._planner_mode = planner_mode
        self._runtime_eval_mode = bool(runtime_eval_mode)
        self._is_test = bool(is_test)
        self._robotwin_root = (
            None
            if robotwin_root is None
            else Path(robotwin_root).expanduser().resolve()
        )
        self._expected_horizon = (
            None if expected_horizon is None else int(expected_horizon)
        )
        if self._expected_horizon is not None and self._expected_horizon <= 0:
            raise ValueError("expected_horizon must be positive")
        self._task_env: Any | None = None
        self._instruction: str | None = None
        self._seed: int | None = None

    @contextmanager
    def _planner_scope(self):
        if self._planner_mode == "full":
            yield
            return
        import envs.robot.robot as robot_module

        original = robot_module.CuroboPlanner
        robot_module.CuroboPlanner = _QposOnlyPlanner
        try:
            yield
        finally:
            robot_module.CuroboPlanner = original

    def _observation(self) -> dict[str, Any]:
        if self._task_env is None or self._instruction is None:
            raise RuntimeError("RoboTwin environment is not reset")
        raw = self._task_env.get_obs()
        raw_pixels = raw.get("observation")
        if not isinstance(raw_pixels, dict):
            raise RuntimeError("RoboTwin observation is missing camera data")
        pixels: dict[str, np.ndarray] = {}
        for source_name, target_name in zip(
            self.CAMERA_NAMES,
            ("cam_high", "cam_left_wrist", "cam_right_wrist"),
            strict=True,
        ):
            camera = raw_pixels.get(source_name)
            if not isinstance(camera, dict) or "rgb" not in camera:
                raise RuntimeError(f"RoboTwin observation is missing {source_name}")
            image = np.asarray(camera["rgb"], dtype=np.uint8)
            if image.shape != (240, 320, 3):
                raise RuntimeError(
                    f"Unexpected RoboTwin {source_name} image shape: {image.shape}"
                )
            pixels[target_name] = image[None]
        state = np.asarray(raw["joint_action"]["vector"], dtype=np.float32)
        if state.shape != (14,) or not np.isfinite(state).all():
            raise RuntimeError(f"Invalid RoboTwin state: {state.shape}")
        return {
            "pixels": pixels,
            "states": state[None],
            "task_descriptions": [self._instruction],
        }

    def _initialize_task_runtime_state(self) -> None:
        if self._task_env is None:
            raise RuntimeError("RoboTwin environment is not reset")
        if self.task_name == "open_laptop":
            from transforms3d.quaternions import quat2mat

            quaternion = self._task_env.laptop.get_pose().q
            face_prod = float(quat2mat(quaternion)[0, 0])
            self._task_env.arm_tag = "left" if face_prod > 0 else "right"
        elif self.task_name == "place_object_scale":
            object_x = float(self._task_env.object.get_pose().p[0])
            self._task_env.arm_tag = "right" if object_x > 0 else "left"
        elif self.task_name == "put_object_cabinet":
            object_pose = self._task_env.object.get_pose().p
            self._task_env.arm_tag = "right" if float(object_pose[0]) > 0 else "left"
            self._task_env.origin_z = float(object_pose[2])

    def reset(self, seed: int, instruction: str) -> dict[str, Any]:
        seed = int(seed)
        instruction = str(instruction).strip()
        if seed < 0 or not instruction:
            raise ValueError(
                "RoboTwin reset requires a nonnegative seed and instruction"
            )
        self._close_task_env()
        try:
            setup_kwargs = self._setup_kwargs_loader(
                self.task_name,
                task_config=self.task_config,
                robotwin_root=self._robotwin_root,
            )
        except TypeError:
            setup_kwargs = self._setup_kwargs_loader(self.task_name)
        setup_kwargs.update(
            eval_mode=self._runtime_eval_mode,
            is_test=self._is_test,
            now_ep_num=0,
            seed=seed,
        )
        self._task_env = self._task_factory()
        import torch

        try:
            with self._planner_scope(), torch.enable_grad():
                self._task_env.setup_demo(**setup_kwargs)
            self._initialize_task_runtime_state()
            if self._expected_horizon is not None:
                actual_horizon_raw = getattr(self._task_env, "step_lim", None)
                if actual_horizon_raw is None:
                    self._task_env.step_lim = self._expected_horizon
                elif int(actual_horizon_raw) != self._expected_horizon:
                    raise RuntimeError(
                        f"RoboTwin horizon mismatch for {self.task_name}: "
                        f"{actual_horizon_raw} != {self._expected_horizon}"
                    )
            self._task_env.set_instruction(instruction)
            self._instruction = instruction
            self._seed = seed
            return self._observation()
        except BaseException:
            try:
                self._close_task_env()
            except Exception as cleanup_error:
                print(
                    "[robotwin][reset-cleanup-warning] "
                    f"task={self.task_name} seed={seed} "
                    f"error={type(cleanup_error).__name__}: {cleanup_error}",
                    flush=True,
                )
            raise

    def chunk_step(
        self,
        actions: np.ndarray,
        *,
        return_terminal_observation: bool = False,
    ) -> dict[str, Any]:
        if self._task_env is None:
            raise RuntimeError("RoboTwin environment is not reset")
        actions = np.asarray(actions, dtype=np.float32)
        if actions.ndim != 2 or actions.shape[1] != 14 or actions.shape[0] <= 0:
            raise ValueError(f"Expected RoboTwin actions [N, 14], got {actions.shape}")
        import torch

        rewards: list[float] = []
        terminations: list[bool] = []
        truncations: list[bool] = []
        infos: list[dict[str, Any]] = []
        max_steps = int(self._task_env.step_lim)
        for action in actions:
            if not np.isfinite(action).all():
                raise ValueError("RoboTwin action contains non-finite values")
            with torch.enable_grad():
                self._task_env.take_action(action)
            success = bool(
                self._task_env.eval_success or self._task_env.check_success()
            )
            step = int(self._task_env.take_action_cnt)
            truncated = step >= max_steps and not success
            rewards.append(float(success))
            terminations.append(success)
            truncations.append(truncated)
            infos.append({"is_success": success, "step": step})
            if success or truncated:
                break
        ended = bool(terminations[-1] or truncations[-1])
        return {
            "rewards": np.asarray(rewards, dtype=np.float32),
            "terminations": np.asarray(terminations, dtype=bool),
            "truncations": np.asarray(truncations, dtype=bool),
            "infos": infos,
            "observation": (
                self._observation()
                if return_terminal_observation or not ended
                else None
            ),
        }

    def _close_task_env(self) -> None:
        if self._task_env is None:
            return
        task_env, self._task_env = self._task_env, None
        self._instruction = None
        self._seed = None
        close_env = getattr(task_env, "close_env", None)
        if close_env is None:
            task_env.close()
        else:
            close_env(clear_cache=True)
        del task_env
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def close(self) -> None:
        self._close_task_env()
