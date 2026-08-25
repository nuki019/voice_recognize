from __future__ import annotations

import tempfile
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import v48_v56_efficiency_r4 as campaign
from src import v48_v56_r4_autorun as autorun
from src import v56_batch1_worker as parent_worker
from src import v56_batch1_worker_r4 as r4_worker


def test_runtime_snapshot_is_not_rewritten_per_operation() -> None:
    with tempfile.TemporaryDirectory() as name:
        path = Path(name) / "runtime.json"
        stats = r4_worker.R4RuntimeStats(path)
        for index in range(r4_worker.SNAPSHOT_EVERY_OPERATIONS - 1):
            with stats.row_call(f"r{index}", "unit"):
                pass
        assert not path.exists()
        with stats.row_call("last", "unit"):
            pass
        assert path.is_file()


def test_final_receipt_forces_complete_snapshot_and_resumes() -> None:
    with tempfile.TemporaryDirectory() as name:
        path = Path(name) / "runtime.json"
        first = r4_worker.R4RuntimeStats(path)
        with first.row_call("r0", "separator"):
            pass
        receipt = first.receipt(None)
        assert path.is_file()
        assert receipt["actual_call_counts"]["separator"] == 1
        assert receipt["runtime_checkpoint_policy"]["model_and_prediction_logic_unchanged"] is True
        second = r4_worker.R4RuntimeStats(path)
        assert second.calls["separator"] == 1
        assert "r0" in second.row_latency_ms


def test_timeout_semantics_are_unchanged() -> None:
    stats = r4_worker.R4RuntimeStats(timeout_seconds=0.0)
    try:
        with stats.row_call("r0", "slow"):
            pass
    except TimeoutError:
        pass
    else:
        raise AssertionError("R4 must preserve row timeout behavior")


def test_worker_activation_changes_only_runtime_stats_and_entrypoint() -> None:
    original_stats = parent_worker.RuntimeStats
    original_file = parent_worker.__file__
    original_run_worker = parent_worker.run_worker
    parent_names = (
        "CONFIG_PATH",
        "RUNNER_PATH",
        "TEST_PATH",
        "V56_WORKER_PATH",
        "config",
        "parse_pragmatic_output",
        "run_pragmatic_cache",
    )
    originals = {name: getattr(campaign.parent, name) for name in parent_names}
    try:
        r4_worker.activate()
        assert parent_worker.RuntimeStats is r4_worker.R4RuntimeStats
        assert Path(parent_worker.__file__).resolve() == r4_worker.Path(r4_worker.__file__).resolve()
        assert parent_worker.run_worker is original_run_worker
    finally:
        parent_worker.RuntimeStats = original_stats
        parent_worker.__file__ = original_file
        for name, value in originals.items():
            setattr(campaign.parent, name, value)


def test_campaign_activation_binds_r4_worker_for_receipt_verification() -> None:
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


def test_r4_controller_preserves_single_join_order() -> None:
    names = [str(row["name"]) for row in autorun.stages()]
    assert names[:4] == ["r4_audit", "r4_freeze", "r4_takeover", "r4_benchmark_fresh_test"]
    assert names.index("r4_benchmark_fresh_test") < names.index("r4_seal_external")
    assert names.index("r4_seal_external") < names.index("r4_evaluate_external")
    assert names.index("r4_benchmark_a") < names.index("r4_seal_a")
    assert names[-1] == "r4_evaluate_a"


def test_frozen_addendum_audit() -> None:
    value = campaign.audit()
    assert value["dataset_a_label_access"] == 0
    assert value["fresh_external_test_role_key_joins"] == 0
    assert value["status"] == "R4_ADDITIVE_INSTRUMENTATION_REPAIR_AUDIT_PASS"


def main() -> None:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_") and callable(value)]
    for test in tests:
        test()
    print(f"PASS {len(tests)} tests")


if __name__ == "__main__":
    main()
