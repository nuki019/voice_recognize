from __future__ import annotations

import tempfile
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import v48_v56_efficiency_r5 as campaign
from src import v48_v56_r5_autorun as autorun
from src import v56_batch1_worker as parent_worker
from src import v56_batch1_worker_r5 as r5_worker


def test_buffer_fsyncs_once_per_bounded_group() -> None:
    with tempfile.TemporaryDirectory() as name:
        path = Path(name) / "rows.partial.jsonl"
        buffer = r5_worker.BufferedCheckpointWriter(max_rows=4, max_seconds=3600.0)
        for index in range(3):
            buffer.append(path, {"row_id": f"r{index}"})
        assert not path.exists()
        buffer.append(path, {"row_id": "r3"})
        assert [row["row_id"] for row in campaign.parent.read_jsonl(path)] == ["r0", "r1", "r2", "r3"]
        assert buffer.flush_count == 1


def test_phase_seal_flushes_trailing_rows() -> None:
    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        partial = root / "rows.partial.jsonl"
        sealed = root / "rows.sealed.jsonl"
        original = r5_worker.CHECKPOINTS
        try:
            r5_worker.CHECKPOINTS = r5_worker.BufferedCheckpointWriter(max_rows=16, max_seconds=3600.0)
            rows = [{"row_id": f"r{index}", "value": index} for index in range(7)]
            for row in rows:
                r5_worker._append(partial, row)
            assert not partial.exists()
            r5_worker._seal_checkpoint(partial, sealed, rows, [row["row_id"] for row in rows])
            assert campaign.parent.read_jsonl(partial) == rows
            assert campaign.parent.read_jsonl(sealed) == rows
        finally:
            r5_worker.CHECKPOINTS = original


def test_crash_loses_at_most_group_tail_and_resumes_exact_prefix() -> None:
    with tempfile.TemporaryDirectory() as name:
        path = Path(name) / "rows.partial.jsonl"
        identifiers = [f"r{index}" for index in range(10)]
        first = r5_worker.BufferedCheckpointWriter(max_rows=4, max_seconds=3600.0)
        for row_id in identifiers[:7]:
            first.append(path, {"row_id": row_id})
        # Simulated crash discards three in-memory rows; the durable file is a
        # valid four-row prefix and the immutable resume validator accepts it.
        durable = parent_worker._resume(path, identifiers, "synthetic R5 crash")
        assert [row["row_id"] for row in durable] == identifiers[:4]
        second = r5_worker.BufferedCheckpointWriter(max_rows=4, max_seconds=3600.0)
        for row_id in identifiers[len(durable) :]:
            second.append(path, {"row_id": row_id})
        second.flush(path)
        assert [row["row_id"] for row in campaign.parent.read_jsonl(path)] == identifiers


def test_worker_activation_changes_only_checkpoint_and_runtime_instrumentation() -> None:
    original_stats = parent_worker.RuntimeStats
    original_append = parent_worker._append
    original_seal = parent_worker._seal_checkpoint
    original_file = parent_worker.__file__
    original_run_worker = parent_worker.run_worker
    try:
        r5_worker.activate()
        assert parent_worker.RuntimeStats is r5_worker.R5RuntimeStats
        assert parent_worker._append is r5_worker._append
        assert parent_worker._seal_checkpoint is r5_worker._seal_checkpoint
        assert parent_worker.run_worker is original_run_worker
        assert Path(parent_worker.__file__).resolve() == Path(r5_worker.__file__).resolve()
    finally:
        parent_worker.RuntimeStats = original_stats
        parent_worker._append = original_append
        parent_worker._seal_checkpoint = original_seal
        parent_worker.__file__ = original_file


def test_runtime_receipt_records_strict_prefix_contract() -> None:
    with tempfile.TemporaryDirectory() as name:
        stats = r5_worker.R5RuntimeStats(Path(name) / "runtime.json")
        with stats.row_call("r0", "unit"):
            pass
        receipt = stats.receipt(None)
        policy = receipt["runtime_checkpoint_policy"]
        assert policy["maximum_rows_recomputed_after_crash"] == 15
        assert policy["partial_file_is_always_exact_prefix"] is True
        assert policy["model_and_prediction_logic_unchanged"] is True


def test_campaign_activation_binds_r5_worker_for_receipt_verification() -> None:
    original = campaign.parent.V56_WORKER_PATH
    parent_names = ("CONFIG_PATH", "RUNNER_PATH", "TEST_PATH", "config", "parse_pragmatic_output", "run_pragmatic_cache")
    originals = {name: getattr(campaign.parent, name) for name in parent_names}
    try:
        campaign.activate()
        assert campaign.parent.V56_WORKER_PATH == campaign.WORKER_PATH
    finally:
        campaign.parent.V56_WORKER_PATH = original
        for name, value in originals.items():
            setattr(campaign.parent, name, value)


def test_r5_controller_preserves_single_join_order() -> None:
    names = [str(row["name"]) for row in autorun.stages()]
    assert names[:4] == ["r5_audit", "r5_freeze", "r5_takeover", "r5_benchmark_fresh_test"]
    assert names.index("r5_benchmark_fresh_test") < names.index("r5_seal_external")
    assert names.index("r5_seal_external") < names.index("r5_evaluate_external")
    assert names.index("r5_benchmark_a") < names.index("r5_seal_a")
    assert names[-1] == "r5_evaluate_a"


def test_frozen_addendum_audit() -> None:
    value = campaign.audit()
    assert value["dataset_a_label_access"] == 0
    assert value["fresh_external_test_role_key_joins"] == 0
    assert value["status"] == "R5_ADDITIVE_ROW_CHECKPOINT_REPAIR_AUDIT_PASS"


def main() -> None:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_") and callable(value)]
    for test in tests:
        test()
    print(f"PASS {len(tests)} tests")


if __name__ == "__main__":
    main()
