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

import os
import random

import numpy as np
import torch

RUNTIME_SEED_OFFSET = 1_000_003


def _validate_seed(seed: int) -> int:
    seed = int(seed)
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    return seed


def require_python_hash_seed(seed: int) -> None:
    seed = _validate_seed(seed)
    configured_seed = os.environ.get("PYTHONHASHSEED")
    if configured_seed != str(seed):
        raise RuntimeError(
            "PYTHONHASHSEED must be set before Python starts and must match "
            f"multitask_actor_learner.seed; expected {seed}, got {configured_seed!r}"
        )


def seed_global_rngs(seed: int) -> None:
    seed = _validate_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_model_initialization(seed: int) -> None:
    require_python_hash_seed(seed)
    seed_global_rngs(seed)


def seed_fresh_runtime(seed: int, *, rank: int) -> int:
    seed = _validate_seed(seed)
    rank = int(rank)
    if rank < 0:
        raise ValueError(f"rank must be non-negative, got {rank}")
    runtime_seed = seed + RUNTIME_SEED_OFFSET + rank
    seed_global_rngs(runtime_seed)
    return runtime_seed
