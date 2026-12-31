"""Training coordinates and read-only statistics loading, independent of Dataset."""

from copy import deepcopy
import json
import tempfile
from pathlib import Path

from loguru import logger
import numpy as np
import torch

from nsl_robot.config import cfg_get

EPS = 1e-6

NORMALIZATION_MODE_TO_METHOD = {
    "MEAN_STD": "meanstd",
    "MIN_MAX": "minmax",
    "QUANTILES": "q01q99",
    "QUANTILE10": "q10q90",
}

METHOD_TO_REQUIRED_STATS = {
    "meanstd": ("mean", "std"),
    "minmax": ("min", "max"),
    "q01q99": ("q01", "q99"),
    "q10q90": ("q10", "q90"),
}


def resolve_normalization_mode(mode: str | None) -> str:
    normalized = str(mode or "QUANTILES").strip().upper()
    if normalized not in NORMALIZATION_MODE_TO_METHOD:
        supported = ", ".join(NORMALIZATION_MODE_TO_METHOD.keys())
        raise ValueError(f"Unsupported normalization mode: {mode}. Expected one of: {supported}")
    return normalized


def normalization_mode_to_method(mode: str | None) -> str:
    return NORMALIZATION_MODE_TO_METHOD[resolve_normalization_mode(mode)]


def statistics_path(config):
    explicit = cfg_get(config, "stats_data_path", None)
    if explicit:
        return Path(explicit) / "dataset_statistics_train.json", "stats_data_path"
    paths = cfg_get(config, "data_path")
    first = paths if isinstance(paths, (str, Path)) else paths[0]
    return Path(first) / "dataset_statistics_train.json", "existing_data_path_stats"


class DatasetNormalizer:
    """Owns dataset-coordinate transforms; adapters own model preprocessing.

    Input statistics are copied: applying a robot override never mutates the
    supplied record or the on-disk statistics. Torch constants are cached per
    device/dtype without moving data between CPU and GPU.
    """

    def __init__(
        self,
        statistics,
        *,
        state_mode="QUANTILES",
        action_mode="QUANTILES",
        overwrite_stats=None,
        stat_path=None,
        stats_source="provided",
    ):
        self.state_normalization_mode = resolve_normalization_mode(state_mode)
        self.action_normalization_mode = resolve_normalization_mode(action_mode)
        self.overwrite_stats = overwrite_stats
        self.stat_path = stat_path
        self.stats_source = stats_source
        self.statistics = self._overwrite_statistics(deepcopy(statistics))
        self._validate_normalization_stats()
        self._torch_stat_cache = {}

    @classmethod
    def from_config(cls, config):
        """Read only the selected JSON file. Never scan trajectories or write caches."""
        path, source = statistics_path(config)
        with path.open(encoding="utf-8") as stream:
            statistics = json.load(stream)
        return cls._from_config_statistics(config, statistics, path, source)

    @classmethod
    def for_training(cls, config, metadata, *, train):
        """Dataset alone may generate statistics from the active training split."""
        path, source = statistics_path(config)
        explicit = source == "stats_data_path"
        regenerate = cfg_get(config, "force_regenerate_meta", False)
        if explicit or (path.is_file() and (not regenerate or not train)):
            return cls.from_config(config)
        assert train
        assert metadata
        statistics = generate_statistics(metadata)
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
            json.dump(statistics, stream, indent=4)
        Path(stream.name).replace(path)
        return cls._from_config_statistics(
            config, statistics, path, "generated_from_active_data_path"
        )

    @classmethod
    def _from_config_statistics(cls, config, statistics, path, source):
        return cls(
            statistics,
            state_mode=cfg_get(config, "state_normalization_mode", "QUANTILES"),
            action_mode=cfg_get(config, "action_normalization_mode", "QUANTILES"),
            overwrite_stats=cfg_get(config, "overwrite_stats", "piper_stack"),
            stat_path=path,
            stats_source=source,
        )

    def _normalization_method_for_key(self, norm_key: str) -> str:
        if norm_key == "proprio":
            return normalization_mode_to_method(self.state_normalization_mode)
        if norm_key == "action":
            return normalization_mode_to_method(self.action_normalization_mode)
        raise ValueError(f"Unsupported normalization key: {norm_key}")

    @staticmethod
    def _validate_stats_for_method(stats: dict, *, method: str, norm_key: str) -> None:
        required = METHOD_TO_REQUIRED_STATS[method]
        missing = [key for key in required if key not in stats]
        if missing:
            missing_text = ", ".join(missing)
            raise ValueError(
                f"{norm_key} normalization method '{method}' requires stats [{missing_text}], "
                "but they are missing from dataset_statistics."
            )

    def _validate_normalization_stats(self) -> None:
        self._validate_stats_for_method(
            self.statistics["proprio"],
            method=self._normalization_method_for_key("proprio"),
            norm_key="proprio",
        )
        self._validate_stats_for_method(
            self.statistics["action"],
            method=self._normalization_method_for_key("action"),
            norm_key="action",
        )

    def _overwrite_statistics(self, stats):
        if self.overwrite_stats in ("piper_stack", "piper_stack_old"):
            _override_action_ranges(stats["action"], self.overwrite_stats)
            _override_proprio_ranges(stats["proprio"])
            logger.warning(f"Overwriting action and proprio statistics with {self.overwrite_stats}")
        for key in ("action", "proprio", "length"):
            for stat in ("mean", "std", "max", "min", "q01", "q99", "q10", "q90"):
                if stat in stats.get(key, {}):
                    stats[key][stat] = np.array(stats[key][stat])
        return stats

    @staticmethod
    def _format_stat_vector(values) -> str:
        arr = np.asarray(values, dtype=np.float32)
        return np.array2string(
            arr, precision=6, separator=", ", suppress_small=False, floatmode="maxprec_equal"
        )

    def normalization_summary_str(self) -> str:
        lines = [
            f"  stats_source={self.stats_source}",
            f"  stat_path={self.stat_path}",
            f"  overwrite_stats={self.overwrite_stats}",
            f"  state_normalization_mode={self.state_normalization_mode}",
            f"  action_normalization_mode={self.action_normalization_mode}",
        ]
        for field in ("action", "proprio"):
            for name in ("q01", "q99", "q10", "q90", "mean", "std"):
                if name in self.statistics[field]:
                    values = self._format_stat_vector(self.statistics[field][name])
                    lines.append(f"  {field} {name}={values}")
        return "\n".join(lines)

    def _torch_stats_block(
        self, norm_key: str, *, device: torch.device, dtype: torch.dtype
    ) -> dict[str, torch.Tensor]:
        cache_key = (norm_key, str(device), dtype)
        cached = self._torch_stat_cache.get(cache_key)
        if cached is not None:
            return cached

        source = self.statistics[norm_key]
        cached = {
            stat_key: torch.as_tensor(
                np.asarray(stat_value, dtype=np.float32), device=device, dtype=dtype
            )
            for stat_key, stat_value in source.items()
            if isinstance(stat_value, np.ndarray)
        }
        self._torch_stat_cache[cache_key] = cached
        return cached

    def _stats_for_input(self, input_vector, *, norm_key: str):
        if isinstance(input_vector, torch.Tensor):
            dtype = input_vector.dtype if torch.is_floating_point(input_vector) else torch.float32
            return self._torch_stats_block(norm_key, device=input_vector.device, dtype=dtype)
        return self.statistics[norm_key]

    def normalize(self, input_vector, norm_key="action", method=None):
        actual_method = method or self._normalization_method_for_key(norm_key)
        return normalize_vector(
            input_vector, self._stats_for_input(input_vector, norm_key=norm_key), actual_method
        )

    def denormalize(self, input_vector, norm_key="action", method=None):
        """V2: Changed parameter name from 'key' to 'norm_key' for clarity."""
        actual_method = method or self._normalization_method_for_key(norm_key)
        return denormalize_vector(
            input_vector, self._stats_for_input(input_vector, norm_key=norm_key), actual_method
        )


def generate_statistics(metadata):
    """Frame-weighted statistics over active trajectories, independent of windows.

    The serialized count fields store the episode count and total frame count, in that order.
    """
    proprios = np.concatenate([item["proprio"] for item in metadata])
    actions = np.concatenate([item["action"] for item in metadata])
    lengths = np.array([item["num_steps"] for item in metadata])
    return {
        "action": _summarize(actions),
        "proprio": _summarize(proprios),
        "length": _summarize(lengths[:, None]),
        "num_transitions": len(metadata),
        "num_trajectories": int(lengths.sum()),
    }


def _copy_vector(input_vector):
    if isinstance(input_vector, (torch.Tensor, np.ndarray)):
        return input_vector
    return np.asarray(input_vector, dtype=np.float32)


def normalize_vector(input_vector, stats, method="q01q99"):
    vector = _copy_vector(input_vector)
    low, high = _normalization_parameters(stats, method)
    if method == "meanstd":
        return (vector - low) / (high + EPS)
    span = high - low
    # Constant channels have no range. Their inverse transform always returns low.
    where = torch.where if isinstance(span, torch.Tensor) else np.where
    vector = (vector - low) / where(span == 0, 1.0, span)
    return (vector - 0.5) * 2


def denormalize_vector(input_vector, stats, method="q01q99"):
    vector = _copy_vector(input_vector)
    low, high = _normalization_parameters(stats, method)
    if method == "meanstd":
        return vector * (high + EPS) + low
    vector = vector / 2 + 0.5
    return vector * (high - low) + low


def _quantile_ranges(block):
    # Read all fallback values before overwriting any key.
    return {
        key: np.asarray(block[key if key in block else fallback], dtype=np.float32).copy()
        for key, fallback in (("q01", "min"), ("q99", "max"), ("q10", "q01"), ("q90", "q99"))
    }


def _override_action_ranges(block, mode):
    if mode == "piper_stack_old":
        high = [0.00993, 0.00765, 0.00763, 0.01989, 0.02801, 0.02468, 0.10]
        low = [-0.00993, -0.00765, -0.00763, -0.01989, -0.02801, -0.02468, 0.00]
        block.update(q01=low, q10=low, q99=high, q90=high)
        return
    ranges = _quantile_ranges(block)
    for low_key, high_key in (("q01", "q99"), ("q10", "q90")):
        low, high = ranges[low_key], ranges[high_key]
        bound = np.maximum(np.abs(low[:6]), np.abs(high[:6]))
        low[:6], high[:6] = -bound, bound
        low[6], high[6] = 0.0, 0.10
    block.update({key: value.tolist() for key, value in ranges.items()})


def _override_proprio_ranges(block):
    ranges = _quantile_ranges(block)
    for key in ("q99", "q90"):
        ranges[key][3:] = [3.15, 3.15, 3.15, 0.10]
    for key in ("q01", "q10"):
        ranges[key][3:] = [-3.15, -3.15, -3.15, 0.00]
    block.update({key: value.tolist() for key, value in ranges.items()})


def _summarize(values):
    stats = {
        "mean": values.mean(0).tolist(),
        "std": values.std(0).tolist(),
        "max": values.max(0).tolist(),
        "min": values.min(0).tolist(),
    }
    for key, quantile in (("q01", 0.01), ("q10", 0.10), ("q90", 0.90), ("q99", 0.99)):
        stats[key] = np.quantile(values, quantile, axis=0).tolist()
    return stats


def _normalization_parameters(stats, method):
    if method not in METHOD_TO_REQUIRED_STATS:
        raise ValueError(f"Unsupported normalization method: {method}")
    low_key, high_key = METHOD_TO_REQUIRED_STATS[method]
    return stats[low_key], stats[high_key]
