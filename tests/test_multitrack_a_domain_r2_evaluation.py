from __future__ import annotations

import unittest
from pathlib import Path

from src.multitrack_a_domain_r2_evaluation import (
    CANDIDATES,
    GATES,
    _attribution,
    _load_spec,
    _mcnemar,
    _subset_snapshot,
    _synthetic_metrics,
)


ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = ROOT / "configs" / "multitrack_a_domain_r2_evaluation.json"


def _hypothesis(*, accepted: bool, representatives: list[dict] | None = None) -> dict:
    reps = representatives or []
    pool = {"representatives": reps}
    gate = {"acoustic_accepted": accepted, "pools": {"track": pool, "full": pool}}
    return {"gates": {name: gate for name in GATES}}


class TestADomainR2Evaluation(unittest.TestCase):
    def setUp(self) -> None:
        self.spec, _, _ = _load_spec(SPEC_PATH)

    def test_protocol_freezes_twelve_candidate_family(self) -> None:
        self.assertEqual(tuple(self.spec["candidates"]), CANDIDATES)
        self.assertEqual(len(CANDIDATES), 12)
        self.assertEqual(self.spec["evaluation"]["primary_partition"], "holdout")

    def test_protocol_reuses_snapshot_without_original_keys(self) -> None:
        self.assertNotIn("control_keys", self.spec)
        self.assertEqual(self.spec["scope"]["original_dataset_a_key_rereads"], 0)
        self.assertEqual(
            self.spec["evaluation"]["snapshot_policy"],
            "reuse_immutable_r1_snapshot_after_started_receipt_no_original_key_read",
        )

    def test_synthetic_metric_accounting(self) -> None:
        checks = _synthetic_metrics()
        self.assertTrue(all(value is True or isinstance(value, list) for value in checks.values()))

    def test_subset_snapshot_keeps_partition_and_class_mapping(self) -> None:
        rows = [
            {"row_id": "r0", "partition": "dev", "class": "positive", "reference_text": "开灯"},
            {"row_id": "r1", "partition": "holdout", "class": "negative", "reference_text": ""},
        ]
        self.assertEqual(_subset_snapshot(rows, "dev"), [{"row_id": "r0", "split": "pos", "reference_text": "开灯"}])
        self.assertEqual([row["split"] for row in _subset_snapshot(rows, "all")], ["pos", "neg"])

    def test_mcnemar_counts_direction(self) -> None:
        baseline = {"r0": {"exact_correct": True}, "r1": {"exact_correct": False}}
        candidate = {"r0": {"exact_correct": False}, "r1": {"exact_correct": True}}
        value = _mcnemar(baseline, candidate)
        self.assertEqual(value["baseline_only_correct"], 1)
        self.assertEqual(value["candidate_only_correct"], 1)
        self.assertEqual(value["p"], 1.0)

    def test_positive_acoustic_reject_attribution(self) -> None:
        snapshot = {"class": "positive", "reference_text": "把灯打开"}
        value = _attribution(
            self.spec, "R2G1_full_fixed", snapshot, "", 4, 0,
            _hypothesis(accepted=False), {"candidates": {}},
        )
        self.assertEqual(value[0], "acoustic_gate_reject")
        self.assertTrue(value[2])

    def test_semantic_zero_keep_and_oracle_regret_attribution(self) -> None:
        snapshot = {"class": "positive", "reference_text": "把灯打开"}
        reps = [{"candidate_id": "cand_A", "text": "把灯打开"}, {"candidate_id": "cand_B", "text": "把灯关闭"}]
        hypothesis = _hypothesis(accepted=True, representatives=reps)
        trace = {"candidates": {"R2G1_full_scaffold": {"fallback_reason": "zero_keep_reject"}}}
        empty = _attribution(self.spec, "R2G1_full_scaffold", snapshot, "", 4, 0, hypothesis, trace)
        wrong = _attribution(self.spec, "R2G1_full_scaffold", snapshot, "把灯关闭", 1, 0, hypothesis, trace)
        self.assertEqual(empty[0], "semantic_zero_keep")
        self.assertEqual(wrong[0], "oracle_available_but_selection_wrong")

    def test_negative_false_accept_distinguishes_fixed_and_semantic(self) -> None:
        snapshot = {"class": "negative", "reference_text": ""}
        hypothesis = _hypothesis(accepted=True)
        fixed = _attribution(self.spec, "R2G1_full_fixed", snapshot, "开灯", 0, 0, hypothesis, {"candidates": {}})
        semantic = _attribution(self.spec, "R2G1_full_scaffold", snapshot, "开灯", 0, 0, hypothesis, {"candidates": {}})
        self.assertEqual(fixed[0], "negative_acoustic_false_accept")
        self.assertEqual(semantic[0], "negative_semantic_false_keep")


if __name__ == "__main__":
    unittest.main()
