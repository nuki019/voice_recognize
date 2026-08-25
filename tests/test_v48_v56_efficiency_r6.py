from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import v48_v56_efficiency_r6 as campaign
from src import v48_v56_r6_autorun as autorun
from src import v56_batch1_worker as parent_worker
from src import v56_batch1_worker_r6 as r6_worker


def test_live_r5_v56a_replays_exactly_in_same_domain() -> None:
    r6_worker.activate()
    value = r6_worker.replay_live_rule(
        r6_worker.r3.config(),
        "fresh_test",
        "V56a_skip_equal_qwen",
        campaign.SOURCE_V56A,
    )
    assert value["rows"] == 3600
    assert value["live_rule_mismatch_count"] == 0
    assert value["live_trace_mismatch_count"] == 0
    assert value["legacy_cache_mismatch_count"] == 145


def test_consumer_allows_only_the_frozen_legacy_mismatch_signature() -> None:
    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        prediction = root / "predictions.jsonl"
        trace = root / "trace.jsonl"
        campaign.parent.write_jsonl_new(prediction, [{"row_id": "r0", "content": "live"}])
        campaign.parent.write_jsonl_new(
            trace,
            [{"row_id": "r0", "execution_path": "full_live_batch1", "fallback": False}],
        )
        receipt = {
            "prediction": {"path": str(prediction)},
            "decision_trace": {"path": str(trace)},
            "legacy_cache_comparison": {"mismatch_count": 1},
        }
        original = campaign.efficiency_receipts
        try:
            campaign.efficiency_receipts = lambda _cfg, _split: {"V56a_skip_equal_qwen": receipt}
            predictions = {"V56a_skip_equal_qwen": [{"row_id": "r0", "content": "cache"}]}
            traces = {"V56a_skip_equal_qwen": [{"row_id": "r0"}]}
            campaign.consume_actual_v56(
                {"forbidden_prediction_fields": ["split", "reference", "label", "cer", "pos", "neg"]},
                "fresh_test",
                ["r0"],
                predictions,
                traces,
            )
            assert predictions["V56a_skip_equal_qwen"][0]["content"] == "live"
            assert traces["V56a_skip_equal_qwen"][0]["execution_path"] == "full_live_batch1"
        finally:
            campaign.efficiency_receipts = original


def test_consumer_rejects_unregistered_mismatch_count() -> None:
    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        prediction = root / "predictions.jsonl"
        trace = root / "trace.jsonl"
        campaign.parent.write_jsonl_new(prediction, [{"row_id": "r0", "content": "live"}])
        campaign.parent.write_jsonl_new(trace, [{"row_id": "r0", "execution_path": "full_live_batch1"}])
        receipt = {
            "prediction": {"path": str(prediction)},
            "decision_trace": {"path": str(trace)},
            "legacy_cache_comparison": {"mismatch_count": 0},
        }
        original = campaign.efficiency_receipts
        try:
            campaign.efficiency_receipts = lambda _cfg, _split: {"V56a_skip_equal_qwen": receipt}
            predictions = {"V56a_skip_equal_qwen": [{"row_id": "r0", "content": "cache"}]}
            traces = {"V56a_skip_equal_qwen": [{"row_id": "r0"}]}
            try:
                campaign.consume_actual_v56(
                    {"forbidden_prediction_fields": []},
                    "fresh_test",
                    ["r0"],
                    predictions,
                    traces,
                )
            except campaign.R6Failure:
                pass
            else:
                raise AssertionError("an unregistered mismatch signature must fail closed")
        finally:
            campaign.efficiency_receipts = original


def test_worker_activation_preserves_model_and_candidate_runner() -> None:
    original_run = parent_worker.run_worker
    r6_worker.activate()
    assert parent_worker.run_worker is original_run
    assert parent_worker.RuntimeStats.__name__ == "R5RuntimeStats"
    assert Path(parent_worker.__file__).resolve() == r6_worker.WORKER_PATH.resolve()


def test_campaign_activation_redirects_only_efficiency_consumption() -> None:
    campaign.activate()
    assert campaign.parent.V56_WORKER_PATH == campaign.WORKER_PATH
    assert campaign.parent._efficiency_root is campaign.efficiency_root
    assert campaign.parent._efficiency_receipts is campaign.efficiency_receipts
    assert campaign.parent._consume_actual_v56 is campaign.consume_actual_v56


def test_r6_controller_preserves_single_join_order() -> None:
    names = [str(row["name"]) for row in autorun.stages()]
    assert names[:4] == ["r6_audit", "r6_freeze", "r6_takeover", "r6_benchmark_fresh_test"]
    assert names.index("r6_benchmark_fresh_test") < names.index("r6_seal_external")
    assert names.index("r6_seal_external") < names.index("r6_evaluate_external")
    assert names.index("r6_benchmark_a") < names.index("r6_seal_a")
    assert names[-1] == "r6_evaluate_a"


def test_frozen_addendum_audit() -> None:
    value = campaign.audit()
    assert value["status"] == "R6_CROSS_DOMAIN_COMPARATOR_REPAIR_AUDIT_PASS"
    assert value["legacy_cache_mismatch_rows"] == 145
    assert value["dataset_a_label_access"] == 0
    assert value["fresh_external_test_role_key_joins"] == 0


def main() -> None:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_") and callable(value)]
    for test in tests:
        test()
    print(f"PASS {len(tests)} tests")


if __name__ == "__main__":
    main()
