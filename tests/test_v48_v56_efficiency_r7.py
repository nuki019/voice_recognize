from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import v48_v56_efficiency_r7 as campaign
from src import v48_v56_r7_autorun as autorun


def test_current_candidate_validation_does_not_require_future_receipts() -> None:
    campaign.activate()
    cfg = campaign.r3.config()
    value = campaign.one_receipt(cfg, "fresh_test", "V56a_skip_equal_qwen")
    assert value["candidate"] == "V56a_skip_equal_qwen"
    assert value["live_rule_comparison"]["mismatch_count"] == 0
    assert value["legacy_cache_comparison"]["mismatch_count"] == 145


def test_current_validator_is_distinct_from_all_candidate_validator() -> None:
    assert campaign.one_receipt is not campaign.r6.efficiency_receipts


def test_r7_uses_the_frozen_r6_worker() -> None:
    assert campaign.WORKER_PATH == campaign.r6.WORKER_PATH
    assert campaign.parent.sha256_file(campaign.WORKER_PATH) == campaign.addendum()["parent_r6"]["worker"]["sha256"]


def test_r7_controller_preserves_single_join_order() -> None:
    names = [str(row["name"]) for row in autorun.stages()]
    assert names[:3] == ["r7_audit", "r7_freeze", "r7_benchmark_fresh_test"]
    assert names.index("r7_benchmark_fresh_test") < names.index("r7_seal_external")
    assert names.index("r7_seal_external") < names.index("r7_evaluate_external")
    assert names.index("r7_benchmark_a") < names.index("r7_seal_a")
    assert names[-1] == "r7_evaluate_a"


def test_frozen_addendum_audit() -> None:
    value = campaign.audit()
    assert value["status"] == "R7_PER_CANDIDATE_ORCHESTRATION_REPAIR_AUDIT_PASS"
    assert value["v56a_live_rule_mismatches"] == 0
    assert value["dataset_a_label_access"] == 0
    assert value["fresh_external_test_role_key_joins"] == 0


def main() -> None:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_") and callable(value)]
    for test in tests:
        test()
    print(f"PASS {len(tests)} tests")


if __name__ == "__main__":
    main()
