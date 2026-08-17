from __future__ import annotations

import unittest

from src.v37e_fresh_speaker_interference import CONDITIONS, NON_TARGET, TARGET_PRESENT, fresh_presence_metrics


class V37eProtocolTests(unittest.TestCase):
    def test_condition_partition(self) -> None:
        self.assertEqual(set(CONDITIONS), {"target_only", "non_target_only", "target_plus_non_target"})
        self.assertEqual(TARGET_PRESENT, {"target_only", "target_plus_non_target"})
        self.assertEqual(NON_TARGET, {"non_target_only", "target_plus_non_target"})

    def test_only_absent_condition_is_non_target_only(self) -> None:
        absent = set(CONDITIONS) - TARGET_PRESENT
        self.assertEqual(absent, {"non_target_only"})

    def test_metrics_accept_the_frozen_three_condition_family(self) -> None:
        recipes = [
            {"condition": "target_only", "target_present": True},
            {"condition": "non_target_only", "target_present": False},
            {"condition": "target_plus_non_target", "target_present": True},
        ]
        predictions = [
            {"case_id": "case_0000", "presence": 1},
            {"case_id": "case_0001", "presence": 0},
            {"case_id": "case_0002", "presence": 1},
        ]
        metrics = fresh_presence_metrics(predictions, recipes)
        self.assertEqual(metrics["false_accepts"], 0)
        self.assertEqual(metrics["target_only_recall"], 1.0)
        self.assertEqual(metrics["complex_target_present_recall"], 1.0)
        self.assertEqual(set(metrics["conditions"]), set(CONDITIONS))


if __name__ == "__main__":
    unittest.main()
