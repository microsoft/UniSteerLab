# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified for the NSL release.

from __future__ import annotations

import json
import math
import os
import shutil
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

_GIB = 1024**3


def resolve_current_cgroup_v2_root(
    *,
    cgroup_mount: Path = Path("/sys/fs/cgroup"),
    process_cgroup_path: Path = Path("/proc/self/cgroup"),
) -> Path:
    unified_entries = []
    for line in process_cgroup_path.read_text(encoding="utf-8").splitlines():
        hierarchy_id, controllers, relative_path = line.split(":", maxsplit=2)
        if hierarchy_id == "0" and controllers == "":
            unified_entries.append(relative_path)
    if len(unified_entries) != 1:
        raise RuntimeError(
            "Expected exactly one cgroup v2 entry for the current process, got "
            f"{unified_entries}"
        )
    root = cgroup_mount / unified_entries[0].lstrip("/")
    required_files = ("cpu.max", "cpu.stat", "memory.current", "memory.max")
    missing = [name for name in required_files if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Current cgroup root {root} is missing required files: {missing}"
        )
    return root


def compute_cpu_usage(
    *,
    previous_usage_usec: int,
    current_usage_usec: int,
    elapsed_sec: float,
    cpu_capacity_cores: float,
) -> tuple[float, float]:
    if current_usage_usec < previous_usage_usec:
        raise ValueError("cgroup CPU usage must be monotonic")
    if not math.isfinite(elapsed_sec) or elapsed_sec <= 0:
        raise ValueError(f"elapsed_sec must be finite and > 0, got {elapsed_sec}")
    if not math.isfinite(cpu_capacity_cores) or cpu_capacity_cores <= 0:
        raise ValueError(
            "cpu_capacity_cores must be finite and > 0, got "
            f"{cpu_capacity_cores}"
        )
    cores_used = (current_usage_usec - previous_usage_usec) / (elapsed_sec * 1e6)
    utilization_percent = 100.0 * cores_used / cpu_capacity_cores
    return cores_used, utilization_percent


@dataclass(frozen=True)
class ContainerResourceSample:
    timestamp_utc: str
    cpu_capacity_cores: float
    cpu_cores_used: float
    cpu_utilization_percent: float
    memory_used_gib: float
    memory_limit_gib: float | None
    memory_utilization_percent: float | None
    shm_used_gib: float
    shm_total_gib: float
    shm_utilization_percent: float


class ContainerResourceMonitor:
    """Samples whole-container cgroup CPU/RAM and shared-memory usage."""

    def __init__(
        self,
        *,
        output_path: Path,
        sample_interval_sec: float,
        cgroup_root: Path | None = None,
        shm_path: Path = Path("/dev/shm"),
    ) -> None:
        if not math.isfinite(sample_interval_sec) or sample_interval_sec <= 0:
            raise ValueError(
                "sample_interval_sec must be finite and > 0, got "
                f"{sample_interval_sec}"
            )
        self.output_path = Path(output_path)
        self.sample_interval_sec = float(sample_interval_sec)
        self.cgroup_root = (
            resolve_current_cgroup_v2_root()
            if cgroup_root is None
            else Path(cgroup_root)
        )
        self.shm_path = Path(shm_path)
        self.cpu_capacity_cores = self._read_cpu_capacity_cores()
        self._samples: list[ContainerResourceSample] = []
        self._samples_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._thread_error: BaseException | None = None

    @staticmethod
    def _read_first_line(path: Path) -> str:
        return path.read_text(encoding="utf-8").splitlines()[0].strip()

    def _read_cpu_capacity_cores(self) -> float:
        affinity_cores = float(len(os.sched_getaffinity(0)))
        cpu_max_fields = self._read_first_line(self.cgroup_root / "cpu.max").split()
        if len(cpu_max_fields) != 2:
            raise ValueError(
                f"Expected two fields in cgroup cpu.max, got {cpu_max_fields}"
            )
        quota, period = cpu_max_fields
        if quota == "max":
            return affinity_cores
        quota_cores = float(quota) / float(period)
        return min(affinity_cores, quota_cores)

    def _read_cpu_usage_usec(self) -> int:
        fields = {}
        for line in (self.cgroup_root / "cpu.stat").read_text(
            encoding="utf-8"
        ).splitlines():
            key, value = line.split(maxsplit=1)
            fields[key] = value
        if "usage_usec" not in fields:
            raise KeyError("cgroup cpu.stat does not contain usage_usec")
        return int(fields["usage_usec"])

    def _read_memory_bytes(self) -> tuple[int, int | None]:
        used = int(self._read_first_line(self.cgroup_root / "memory.current"))
        raw_limit = self._read_first_line(self.cgroup_root / "memory.max")
        limit = None if raw_limit == "max" else int(raw_limit)
        return used, limit

    def _build_sample(
        self,
        *,
        previous_usage_usec: int,
        current_usage_usec: int,
        elapsed_sec: float,
    ) -> ContainerResourceSample:
        cpu_cores_used, cpu_utilization_percent = compute_cpu_usage(
            previous_usage_usec=previous_usage_usec,
            current_usage_usec=current_usage_usec,
            elapsed_sec=elapsed_sec,
            cpu_capacity_cores=self.cpu_capacity_cores,
        )
        memory_used, memory_limit = self._read_memory_bytes()
        shm = shutil.disk_usage(self.shm_path)
        memory_utilization_percent = (
            None
            if memory_limit is None
            else 100.0 * float(memory_used) / float(memory_limit)
        )
        return ContainerResourceSample(
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            cpu_capacity_cores=self.cpu_capacity_cores,
            cpu_cores_used=cpu_cores_used,
            cpu_utilization_percent=cpu_utilization_percent,
            memory_used_gib=memory_used / _GIB,
            memory_limit_gib=None if memory_limit is None else memory_limit / _GIB,
            memory_utilization_percent=memory_utilization_percent,
            shm_used_gib=shm.used / _GIB,
            shm_total_gib=shm.total / _GIB,
            shm_utilization_percent=100.0 * float(shm.used) / float(shm.total),
        )

    def _append_sample(self, sample: ContainerResourceSample) -> None:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with self.output_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(asdict(sample), sort_keys=True) + "\n")
        with self._samples_lock:
            self._samples.append(sample)

    def _run(self) -> None:
        try:
            previous_time = time.monotonic()
            previous_usage_usec = self._read_cpu_usage_usec()
            while not self._stop_event.wait(self.sample_interval_sec):
                current_time = time.monotonic()
                current_usage_usec = self._read_cpu_usage_usec()
                self._append_sample(
                    self._build_sample(
                        previous_usage_usec=previous_usage_usec,
                        current_usage_usec=current_usage_usec,
                        elapsed_sec=current_time - previous_time,
                    )
                )
                previous_time = current_time
                previous_usage_usec = current_usage_usec
        except BaseException as exc:
            self._thread_error = exc

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("ContainerResourceMonitor has already been started")
        self._thread = threading.Thread(
            target=self._run,
            name="container-resource-monitor",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        if self._thread is None:
            return
        self._stop_event.set()
        self._thread.join(timeout=self.sample_interval_sec + 5.0)
        if self._thread.is_alive():
            raise RuntimeError("ContainerResourceMonitor thread did not stop")
        self._raise_thread_error()

    def _raise_thread_error(self) -> None:
        if self._thread_error is not None:
            raise RuntimeError("Container resource sampling failed") from self._thread_error

    def summarize_since_last_log(self) -> dict[str, float]:
        self._raise_thread_error()
        with self._samples_lock:
            samples = self._samples
            self._samples = []
        if not samples:
            return {}

        def mean(field: str) -> float:
            return sum(float(getattr(sample, field)) for sample in samples) / len(
                samples
            )

        def maximum(field: str) -> float:
            return max(float(getattr(sample, field)) for sample in samples)

        metrics = {
            "resource/sample_count": float(len(samples)),
            "resource/cpu_capacity_cores": float(self.cpu_capacity_cores),
            "resource/cpu_cores_used_mean": mean("cpu_cores_used"),
            "resource/cpu_cores_used_max": maximum("cpu_cores_used"),
            "resource/cpu_utilization_percent_mean": mean(
                "cpu_utilization_percent"
            ),
            "resource/cpu_utilization_percent_max": maximum(
                "cpu_utilization_percent"
            ),
            "resource/memory_used_gib_mean": mean("memory_used_gib"),
            "resource/memory_used_gib_max": maximum("memory_used_gib"),
            "resource/shm_used_gib_mean": mean("shm_used_gib"),
            "resource/shm_used_gib_max": maximum("shm_used_gib"),
            "resource/shm_total_gib": mean("shm_total_gib"),
            "resource/shm_utilization_percent_mean": mean(
                "shm_utilization_percent"
            ),
            "resource/shm_utilization_percent_max": maximum(
                "shm_utilization_percent"
            ),
        }
        memory_percent_samples = [
            sample.memory_utilization_percent
            for sample in samples
            if sample.memory_utilization_percent is not None
        ]
        if memory_percent_samples:
            metrics["resource/memory_utilization_percent_mean"] = sum(
                memory_percent_samples
            ) / len(memory_percent_samples)
            metrics["resource/memory_utilization_percent_max"] = max(
                memory_percent_samples
            )
        return metrics
