"""R4 entry point for V56 true batch-size-one execution.

R3 proved that predictions were being computed live, but its instrumentation
atomically rewrote and fsynced the complete runtime snapshot after every
model sub-call.  On the campaign drive that bookkeeping eventually dominated
the actual inference time.  R4 leaves every prediction, fallback, model, and
batch-size-one operation unchanged and only reduces full-snapshot frequency.
The row-level prediction checkpoints remain append-only and fsynced exactly as
in the frozen parent worker.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from . import v48_v56_pragmatics_r3 as r3
from . import v56_batch1_worker as worker


PARENT_RUNTIME_STATS = worker.RuntimeStats
SNAPSHOT_EVERY_OPERATIONS = 64
SNAPSHOT_MAX_INTERVAL_SECONDS = 120.0


class R4RuntimeStats(PARENT_RUNTIME_STATS):
    """Throttle only the expensive full runtime-snapshot rewrite.

    The in-memory counters and per-row latency measurements are still updated
    after every operation by the immutable parent context managers.  A full,
    fsynced snapshot is written at a bounded cadence and once more immediately
    before the final efficiency receipt is constructed.
    """

    def __init__(self, state_path: Path | None = None, timeout_seconds: float | None = None) -> None:
        super().__init__(state_path=state_path, timeout_seconds=timeout_seconds)
        self._r4_operations_since_snapshot = 0
        self._r4_last_snapshot = time.perf_counter()
        self._r4_snapshot_count = 0

    def persist(self, *, force: bool = False) -> None:
        self.sample()
        self._r4_operations_since_snapshot += 1
        due_to_count = self._r4_operations_since_snapshot >= SNAPSHOT_EVERY_OPERATIONS
        due_to_time = time.perf_counter() - self._r4_last_snapshot >= SNAPSHOT_MAX_INTERVAL_SECONDS
        if not force and not due_to_count and not due_to_time:
            return
        PARENT_RUNTIME_STATS.persist(self)
        self._r4_operations_since_snapshot = 0
        self._r4_last_snapshot = time.perf_counter()
        self._r4_snapshot_count += 1

    def receipt(self, torch: Any | None) -> dict[str, Any]:
        self.persist(force=True)
        value = PARENT_RUNTIME_STATS.receipt(self, torch)
        value["runtime_checkpoint_policy"] = {
            "version": "r4_bounded_full_snapshot",
            "full_snapshot_every_operations": SNAPSHOT_EVERY_OPERATIONS,
            "full_snapshot_max_interval_seconds": SNAPSHOT_MAX_INTERVAL_SECONDS,
            "full_snapshots_this_process": self._r4_snapshot_count,
            "prediction_checkpoints_unchanged_append_only_fsync_per_row": True,
            "model_and_prediction_logic_unchanged": True,
        }
        return value


def activate() -> None:
    r3.activate()
    worker.RuntimeStats = R4RuntimeStats
    # The immutable parent receipt hashes the executable entry point through
    # its module __file__; bind it to this additive successor.
    worker.__file__ = str(Path(__file__).resolve())


def main() -> None:
    activate()
    worker.main()


if __name__ == "__main__":
    main()
