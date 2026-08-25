from __future__ import annotations

import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import v43_v56_evaluation_correction as subject


class EvaluationCorrectionTests(unittest.TestCase):
    def test_protocol_changes_no_algorithm_candidate_or_prediction(self) -> None:
        spec = subject.protocol()
        identity = spec["algorithm_candidate_identity"]
        self.assertFalse(identity["rename_candidates"])
        self.assertFalse(identity["add_algorithm_version"])
        self.assertFalse(identity["change_prediction_bytes"])
        self.assertFalse(identity["change_candidate_parameters"])
        self.assertFalse(identity["select_from_dataset_a"])
        self.assertEqual(identity["formal_default_profile_unchanged"], "v5_post_block")
        self.assertFalse(spec["corrected_scoring_contract"]["read_original_evaluation_key_again"])

    def test_exact_metric_does_not_apply_candidate_repetition_guard(self) -> None:
        text = "开开开开开"
        keys = [{"row_id": "p0", "split": "pos", "reference_text": text}]
        exact = subject.metric_rows_exact(keys, {"p0": text})
        guarded = subject.parent.metric_rows(keys, {"p0": text})
        self.assertEqual(exact["p0"]["text"], text)
        self.assertEqual(exact["p0"]["errors"], 0)
        self.assertGreater(guarded["p0"]["errors"], exact["p0"]["errors"])

    def test_exact_metric_fails_closed_on_row_id_mismatch(self) -> None:
        keys = [{"row_id": "p0", "split": "pos", "reference_text": "开灯"}]
        with self.assertRaisesRegex(subject.EvaluationCorrectionFailure, "row-id contract"):
            subject.metric_rows_exact(keys, {"different": "开灯"})

    def test_frozen_v5_identity_reproduces_formal_baseline_from_snapshot(self) -> None:
        spec = subject.protocol()
        rows, receipt = subject._snapshot(spec)
        identifiers = [str(row["row_id"]) for row in rows]
        texts, _ = subject._formal_v5_texts(spec, identifiers)
        _, metrics, _, _ = subject._baseline_summary(rows, texts)
        subject._assert_v5_invariant(spec, metrics)
        self.assertEqual(metrics["error_characters"], 3748)
        self.assertEqual(metrics["negative_false_accepts"], 33)
        self.assertEqual(receipt["dataset_a_label_join_count"], 1)

    def test_full_audit_accounts_for_all_seals_and_known_evaluator_mutations(self) -> None:
        value = subject.audit()
        self.assertEqual(value["status"], "EVALUATION_CORRECTION_AUDIT_PASS")
        self.assertEqual(value["sealed_candidates"], 47)
        self.assertEqual(len(value["blocked_candidates"]), 3)
        self.assertEqual(value["dataset_a_label_join_count"], 1)
        self.assertEqual(value["original_evaluation_key_rereads"], 0)
        self.assertEqual(
            set(value["sealed_predictions_mutated_by_invalid_evaluator"]),
            {"V43c_vote_text", "V44a_nonempty_winner", "V46a_raw_vote_plus_v43", "V47_history"},
        )


if __name__ == "__main__":
    unittest.main()
