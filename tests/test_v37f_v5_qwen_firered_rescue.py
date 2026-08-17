from __future__ import annotations

import unittest

from src.v37f_v5_qwen_firered_rescue import (
    SEALED_FIELDS,
    _features_from_raw,
    compose_prediction,
    fixed_starts,
)


class V37fProtocolTests(unittest.TestCase):
    def test_fixed_starts_covers_last_window(self) -> None:
        self.assertEqual(fixed_starts(100, 80, 40), [0, 20])
        self.assertEqual(fixed_starts(80, 80, 40), [0])
        self.assertEqual(fixed_starts(20, 80, 40), [0])

    def test_accepted_branch_uses_exact_v36_text(self) -> None:
        row = compose_prediction(
            rejected=False,
            v5_text="V5",
            v36_text="V36",
            firered_text="FireRed",
            log_odds=None,
            threshold=2.125,
        )
        self.assertEqual(row["selected_text"], "V36")
        self.assertEqual(row["branch"], "v36_qwen3_5_accepted")
        self.assertFalse(row["rescue_gate"])

    def test_rejected_branch_is_fail_closed_below_threshold(self) -> None:
        row = compose_prediction(
            rejected=True,
            v5_text="",
            v36_text="",
            firered_text="打开客厅灯",
            log_odds=2.1249,
            threshold=2.125,
        )
        self.assertEqual(row["selected_text"], "")
        self.assertEqual(row["branch"], "v5_reject_preserved")
        self.assertFalse(row["rescue_gate"])

    def test_rejected_branch_rescues_guarded_firered_at_threshold(self) -> None:
        row = compose_prediction(
            rejected=True,
            v5_text="",
            v36_text="",
            firered_text="打开客厅灯",
            log_odds=2.125,
            threshold=2.125,
        )
        self.assertEqual(row["selected_text"], "打开客厅灯")
        self.assertEqual(row["branch"], "qwen_likelihood_firered_rescue")
        self.assertTrue(row["rescue_gate"])
        self.assertEqual(row["guard_reasons"], [])

    def test_rejected_branch_blocks_intrinsic_repetition(self) -> None:
        row = compose_prediction(
            rejected=True,
            v5_text="",
            v36_text="",
            firered_text="哈哈哈哈",
            log_odds=9.0,
            threshold=2.125,
        )
        self.assertEqual(row["selected_text"], "")
        self.assertEqual(row["branch"], "guarded_rescue_fallback_v5_reject")
        self.assertIn("repeated", row["guard_reasons"])

    def test_feature_builder_preserves_canonical_cases(self) -> None:
        rows = []
        for case_id in ("case_0000", "case_0001"):
            for index, raw in enumerate((0.1, 0.4)):
                rows.append({
                    "case_id": case_id,
                    "correct_asnorm": raw * 10,
                    "correct_raw": raw,
                    "schema_version": 1,
                    "window_index": index,
                    "window_peak": 0.5,
                    "window_rms": 0.1,
                })
        features = _features_from_raw(rows, ["case_0000", "case_0001"])
        self.assertEqual([row["case_id"] for row in features], ["case_0000", "case_0001"])
        self.assertEqual(features[0]["n"], 2)
        self.assertEqual(features[0]["raw_max"], 0.4)

    def test_feature_builder_accepts_sealed_non_contiguous_case_ids(self) -> None:
        rows = [
            {
                "case_id": case_id,
                "correct_asnorm": 1.0,
                "correct_raw": 0.2,
                "schema_version": 1,
                "window_index": 0,
                "window_peak": 0.5,
                "window_rms": 0.1,
            }
            for case_id in ("case_0000", "case_0003")
        ]
        features = _features_from_raw(rows, ["case_0000", "case_0003"])
        self.assertEqual([row["case_id"] for row in features], ["case_0000", "case_0003"])

    def test_sealed_schema_has_no_label_fields(self) -> None:
        forbidden = {"split", "reference", "reference_text", "label", "cer", "pos", "neg", "original_id", "v5_rejected"}
        self.assertFalse(SEALED_FIELDS & forbidden)


if __name__ == "__main__":
    unittest.main()
