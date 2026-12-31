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

"""Diagnostics for each distributed checkpoint restore stage."""

import time
from contextlib import contextmanager



@contextmanager
def checkpoint_restore_stage(rank: int, stage: str):
    started = time.monotonic()
    print(f"[checkpoint-restore] rank={rank} stage={stage} status=start", flush=True)
    try:
        yield
    except Exception:
        print(
            f"[checkpoint-restore] rank={rank} stage={stage} status=failed "
            f"elapsed_sec={time.monotonic() - started:.3f}",
            flush=True,
        )
        raise
    else:
        print(
            f"[checkpoint-restore] rank={rank} stage={stage} status=complete "
            f"elapsed_sec={time.monotonic() - started:.3f}",
            flush=True,
        )
