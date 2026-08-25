"""R5 entry point for buffered, strict-prefix V56 batch-size-one checkpoints.

R5 keeps the frozen R4 runtime-snapshot cadence and every model call,
candidate action, timeout, fallback, and output-equivalence gate unchanged.
Only row checkpoint durability is changed: at most 16 already-computed rows
are accumulated in memory and appended with one fsync.  Every phase seal
forces a flush.  A crash can therefore recompute at most 15 rows, while the
on-disk partial remains an exact row-id prefix.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from . import v56_batch1_worker as worker
from . import v56_batch1_worker_r4 as r4


PARENT_SEAL_CHECKPOINT = worker._seal_checkpoint
MAX_BUFFERED_ROWS = 16
MAX_BUFFER_INTERVAL_SECONDS = 30.0


class BufferedCheckpointWriter:
    """Append JSONL checkpoints in bounded durable groups."""

    def __init__(self, max_rows: int = MAX_BUFFERED_ROWS, max_seconds: float = MAX_BUFFER_INTERVAL_SECONDS) -> None:
        if max_rows < 1:
            raise ValueError("max_rows must be positive")
        self.max_rows = int(max_rows)
        self.max_seconds = float(max_seconds)
        self._rows: dict[Path, list[dict[str, Any]]] = {}
        self._last_flush: dict[Path, float] = {}
        self.flush_count = 0

    def append(self, path: Path, row: dict[str, Any]) -> None:
        key = Path(path)
        now = time.perf_counter()
        pending = self._rows.setdefault(key, [])
        self._last_flush.setdefault(key, now)
        pending.append(row)
        if len(pending) >= self.max_rows or now - self._last_flush[key] >= self.max_seconds:
            self.flush(key)

    def flush(self, path: Path) -> None:
        key = Path(path)
        pending = self._rows.get(key, [])
        if not pending:
            self._last_flush[key] = time.perf_counter()
            return
        # The immutable helper performs one append, flush, and fsync for the
        # complete group.  Clear only after durable completion.
        r4.r3.parent.append_jsonl_checkpoint(key, pending)
        self._rows[key] = []
        self._last_flush[key] = time.perf_counter()
        self.flush_count += 1

    def pending(self, path: Path) -> int:
        return len(self._rows.get(Path(path), []))


CHECKPOINTS = BufferedCheckpointWriter()


def _append(path: Path, row: dict[str, Any]) -> None:
    CHECKPOINTS.append(path, row)


def _seal_checkpoint(
    partial: Path,
    sealed: Path,
    rows: list[dict[str, Any]],
    identifiers: list[str] | tuple[str, ...] | Any,
) -> str:
    CHECKPOINTS.flush(partial)
    return PARENT_SEAL_CHECKPOINT(partial, sealed, rows, identifiers)


class R5RuntimeStats(r4.R4RuntimeStats):
    """Report the additive R5 checkpoint policy without changing counters."""

    def receipt(self, torch: Any | None) -> dict[str, Any]:
        value = r4.R4RuntimeStats.receipt(self, torch)
        value["runtime_checkpoint_policy"] = {
            "version": "r5_bounded_row_checkpoint_buffer",
            "full_snapshot_every_operations": r4.SNAPSHOT_EVERY_OPERATIONS,
            "full_snapshot_max_interval_seconds": r4.SNAPSHOT_MAX_INTERVAL_SECONDS,
            "full_snapshots_this_process": self._r4_snapshot_count,
            "prediction_checkpoint_max_buffered_rows": MAX_BUFFERED_ROWS,
            "prediction_checkpoint_max_interval_seconds": MAX_BUFFER_INTERVAL_SECONDS,
            "maximum_rows_recomputed_after_crash": MAX_BUFFERED_ROWS - 1,
            "partial_file_is_always_exact_prefix": True,
            "phase_seal_forces_flush": True,
            "checkpoint_group_fsyncs_this_process": CHECKPOINTS.flush_count,
            "model_and_prediction_logic_unchanged": True,
        }
        return value


def activate() -> None:
    r4.activate()
    worker.RuntimeStats = R5RuntimeStats
    worker._append = _append
    worker._seal_checkpoint = _seal_checkpoint
    worker.__file__ = str(Path(__file__).resolve())


def main() -> None:
    activate()
    worker.main()


if __name__ == "__main__":
    main()
