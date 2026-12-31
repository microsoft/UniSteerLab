"""Native robot arrays, sampled within explicitly labeled primitive subepisodes."""

from bisect import bisect_right
from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import torch

from nsl_robot.config import cfg_get

PRIMITIVES = {"Grasp", "Move", "Release", "Rotate", "Insert", "Align", "Push", "Press"}


class NativeRobotStatistics:
    """Samples retain physical units; the policy processor performs normalization once."""

    def __init__(self, path):
        self.stat_path = path
        self.statistics = json.loads(path.read_text())

    def denormalize(self, value, *, norm_key):
        return value

    def normalization_summary_str(self):
        return f"Native robot units; policy statistics from {self.stat_path}"


class PrimitiveSegmentDataset(torch.utils.data.Dataset):
    def __init__(self, cfg, *, train):
        self.path = Path(cfg_get(cfg, "manifest"))
        self.root = self.path.parent
        self.manifest = json.loads(self.path.read_text())
        expected = "train" if train else "validation"
        if self.manifest["split"] != expected:
            raise ValueError(f"Expected {expected} manifest split")
        self.horizon = int(cfg_get(cfg, "action_future_size"))
        if self.horizon < 1:
            raise ValueError("Positive action horizon required")
        self.episodes = {e["id"]: e for e in self.manifest["episodes"]}
        if len(self.episodes) != len(self.manifest["episodes"]):
            raise ValueError("Duplicate source episode identity")
        self.segments = self.manifest["segments"]
        self._validate_segments()
        self.offsets = np.cumsum([0] + [s["end"] - s["start"] for s in self.segments]).tolist()
        stats_path = self.root / self.manifest["statistics"]
        self.normalizer = NativeRobotStatistics(stats_path)

    def _validate_segments(self):
        intervals = defaultdict(list)
        for segment in self.segments:
            source = self.episodes[segment["episode"]]
            actions = self._array(source["action"])
            states = self._array(source["state"])
            start, end = segment["start"], segment["end"]
            if not (0 <= start < end <= len(actions)) or len(actions) != len(states):
                raise ValueError("Invalid segment interval or source time axes")
            if segment["primitive"] not in PRIMITIVES or not segment["instruction"].strip():
                raise ValueError("Unrecognized primitive or empty instruction")
            intervals[segment["episode"]].append((start, end))
        if not intervals:
            raise ValueError("No primitive segments")
        for ranges in intervals.values():
            ordered = sorted(ranges)
            if any(a[1] > b[0] for a, b in zip(ordered, ordered[1:])):
                raise ValueError("Primitive segments overlap in one source episode")

    @lru_cache(maxsize=32)
    def _array(self, name):
        return np.load(self.root / name, mmap_mode="r", allow_pickle=False)

    def __len__(self):
        return self.offsets[-1]

    def _supervision(self, episode, segment):
        return segment["instruction"], segment["end"]

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        segment_id = bisect_right(self.offsets, index) - 1
        segment = self.segments[segment_id]
        episode = self.episodes[segment["episode"]]
        instruction, end = self._supervision(episode, segment)
        frame = segment["start"] + index - self.offsets[segment_id]
        indices = frame + np.arange(self.horizon)
        mask = indices < end
        indices = np.minimum(indices, end - 1)
        action = torch.tensor(self._array(episode["action"])[indices], dtype=torch.float32)
        state = torch.tensor(self._array(episode["state"])[frame : frame + 1], dtype=torch.float32)
        sample = dict(
            action=action,
            proprio=state,
            action_mask=torch.from_numpy(mask),
            instruction=instruction,
        )
        for key in ("image_primary", "image_wrist"):
            sample[key] = torch.tensor(self._array(episode[key])[frame : frame + 1])
        return sample

    def sample_weights(self):
        counts = Counter(segment["primitive"] for segment in self.segments)
        weights = []
        for segment in self.segments:
            length = segment["end"] - segment["start"]
            weights.extend([1 / (counts[segment["primitive"]] * length)] * length)
        return torch.as_tensor(weights, dtype=torch.double)

    def data_mix_summary_str(self):
        return str(dict(Counter(segment["primitive"] for segment in self.segments)))


class WholeTaskDataset(PrimitiveSegmentDataset):
    """Use identical frame sampling, task language and uninterrupted action targets.

    Segment metadata calibrates the sampling distribution only. It neither sets
    the instruction nor truncates the whole-task target chunk.
    """

    def __init__(self, cfg, *, train):
        super().__init__(cfg, train=train)
        intervals = defaultdict(list)
        for segment in self.segments:
            intervals[segment["episode"]].append((segment["start"], segment["end"]))
        if set(intervals) != set(self.episodes):
            raise ValueError("Every whole-task episode requires sampled frames")
        for identity, episode in self.episodes.items():
            instruction = episode.get("task_instruction")
            if not isinstance(instruction, str) or not instruction.strip():
                raise ValueError("Whole-task instruction is required")
            ranges = sorted(intervals[identity])
            if (
                episode.get("training_start") != ranges[0][0]
                or episode.get("training_end") != ranges[-1][1]
                or any(a[1] != b[0] for a, b in zip(ranges, ranges[1:]))
            ):
                raise ValueError("Whole-task range must match the contiguous admitted frames")

    def _supervision(self, episode, segment):
        return episode["task_instruction"], episode["training_end"]

    def data_mix_summary_str(self):
        return f"Whole-task supervision; matched sampling: {super().data_mix_summary_str()}"
