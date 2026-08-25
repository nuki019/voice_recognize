from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from src.multitrack_a_domain_r1_evaluation import (
    _attribution,
    _load_spec,
    _mcnemar,
    _pair_sample_id,
    _read_key_once,
    _subset_snapshot,
    _synthetic_metrics,
)


ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = ROOT / "configs" / "multitrack_a_domain_r1_evaluation.json"


def _hypothesis(*, accepted: bool, representatives: list[dict] | None = None) -> dict:
    reps = representatives or []
    pool = {"representatives": reps}
    mode = {"acoustic_accepted": accepted, "pools": {"track": pool, "full": pool}}
    return {"modes": {"carrier_only": mode, "carrier_minus_other": mode}}


class TestADomainEvaluation(unittest.TestCase):
    def setUp(self) -> None:
        self.spec, _, _ = _load_spec(SPEC_PATH)

    def test_protocol_freezes_eight_candidate_family(self) -> None:
        self.assertEqual(len(self.spec["candidates"]), 8)
        self.assertEqual(self.spec["evaluation"]["primary_partition"], "holdout")
        self.assertTrue(self.spec["evaluation"]["no_candidate_or_threshold_changes_after_join"])

    def test_pair_sample_id_matches_registered_derivation(self) -> None:
        row = {"wake_sha256": "A" * 64, "command_sha256": "B" * 64}
        digest = hashlib.sha256((("A" * 64) + "\x1f" + ("B" * 64)).encode()).hexdigest().upper()
        self.assertEqual(_pair_sample_id(row), "a1_" + digest[:24])

    def test_synthetic_metric_accounting(self) -> None:
        checks = _synthetic_metrics()
        self.assertTrue(all(value is True or isinstance(value, list) for value in checks.values()))

    def test_subset_snapshot_keeps_partition_and_class_mapping(self) -> None:
        rows = [
            {"row_id": "r0", "partition": "dev", "class": "positive", "reference_text": "开灯"},
            {"row_id": "r1", "partition": "holdout", "class": "negative", "reference_text": ""},
        ]
        dev = _subset_snapshot(rows, "dev")
        all_rows = _subset_snapshot(rows, "all")
        self.assertEqual(dev, [{"row_id": "r0", "split": "pos", "reference_text": "开灯"}])
        self.assertEqual([row["split"] for row in all_rows], ["pos", "neg"])

    def test_mcnemar_counts_direction(self) -> None:
        baseline = {"r0": {"exact_correct": True}, "r1": {"exact_correct": False}}
        candidate = {"r0": {"exact_correct": False}, "r1": {"exact_correct": True}}
        value = _mcnemar(baseline, candidate)
        self.assertEqual(value["baseline_only_correct"], 1)
        self.assertEqual(value["candidate_only_correct"], 1)
        self.assertEqual(value["p"], 1.0)

    def test_control_key_reader_hashes_the_same_single_payload(self) -> None:
        row = {
            "sample_id": "a1_demo", "original_id": "x", "class": "positive", "reference_text": "开灯",
            "wake_text": "小天同学", "wake_audio_sha256": "A" * 64, "command_audio_sha256": "B" * 64,
            "pair_key": "C" * 64, "source_row_hash": "D" * 64,
        }
        payload = (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic_key.jsonl"
            path.write_bytes(payload)
            info = {"path": str(path), "sha256": hashlib.sha256(payload).hexdigest().upper(), "rows": 1}
            self.assertEqual(_read_key_once(info, "synthetic"), [row])

    def test_positive_acoustic_reject_attribution(self) -> None:
        snapshot = {"class": "positive", "reference_text": "把灯打开"}
        attribution = _attribution(
            self.spec, "C1_carrier_only_full_fixed", snapshot, "", 4, 0,
            _hypothesis(accepted=False), {"candidates": {}},
        )
        self.assertEqual(attribution[0], "acoustic_gate_reject")
        self.assertTrue(attribution[2])

    def test_semantic_zero_keep_and_oracle_regret_attribution(self) -> None:
        snapshot = {"class": "positive", "reference_text": "把灯打开"}
        reps = [{"candidate_id": "cand_A", "text": "把灯打开"}, {"candidate_id": "cand_B", "text": "把灯关闭"}]
        hypothesis = _hypothesis(accepted=True, representatives=reps)
        trace = {"candidates": {"Q0_carrier_only_full_direct": {"fallback_reason": "zero_keep_reject"}}}
        empty = _attribution(self.spec, "Q0_carrier_only_full_direct", snapshot, "", 4, 0, hypothesis, trace)
        wrong = _attribution(self.spec, "Q0_carrier_only_full_direct", snapshot, "把灯关闭", 1, 0, hypothesis, trace)
        self.assertEqual(empty[0], "semantic_zero_keep")
        self.assertEqual(wrong[0], "oracle_available_but_selection_wrong")

    def test_negative_false_accept_distinguishes_fixed_and_semantic(self) -> None:
        snapshot = {"class": "negative", "reference_text": ""}
        hypothesis = _hypothesis(accepted=True, representatives=[])
        fixed = _attribution(self.spec, "C1_carrier_only_full_fixed", snapshot, "开灯", 0, 0, hypothesis, {"candidates": {}})
        semantic = _attribution(self.spec, "Q0_carrier_only_full_direct", snapshot, "开灯", 0, 0, hypothesis, {"candidates": {}})
        self.assertEqual(fixed[0], "negative_acoustic_false_accept")
        self.assertEqual(semantic[0], "negative_semantic_false_keep")


if __name__ == "__main__":
    unittest.main()
