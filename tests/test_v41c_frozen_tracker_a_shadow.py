from __future__ import annotations

import unittest

from src.v41c_frozen_tracker_a_shadow import FORBIDDEN_NEUTRAL_FIELDS, _metrics, select_output


class OutputPolicyTests(unittest.TestCase):
    def test_v5_accepted_uses_guarded_firered(self) -> None:
        text, source, reasons = select_output(
            v5_rejected=False,
            v5_text="打开灯",
            firered_text="请打开客厅灯",
            firered_status="ok",
            gate=False,
        )
        self.assertEqual(text, "请打开客厅灯")
        self.assertEqual(source, "firered_guarded_v5_accepted")
        self.assertEqual(reasons, [])

    def test_v5_accepted_falls_back_on_intrinsic_guard_failure(self) -> None:
        text, source, reasons = select_output(
            v5_rejected=False,
            v5_text="打开灯",
            firered_text="啊啊啊啊啊啊",
            firered_status="ok",
            gate=False,
        )
        self.assertEqual(text, "打开灯")
        self.assertEqual(source, "v5_fallback_guard_failure")
        self.assertIn("single_character_run", reasons)

    def test_v5_reject_requires_frozen_gate(self) -> None:
        rejected, source, _ = select_output(
            v5_rejected=True,
            v5_text="",
            firered_text="打开空调",
            firered_status="ok",
            gate=False,
        )
        accepted, accepted_source, _ = select_output(
            v5_rejected=True,
            v5_text="",
            firered_text="打开空调",
            firered_status="ok",
            gate=True,
        )
        self.assertEqual(rejected, "")
        self.assertEqual(source, "v5_reject_preserved")
        self.assertEqual(accepted, "打开空调")
        self.assertEqual(accepted_source, "v41b_presence_rescue_firered_guarded")

    def test_neutral_contract_forbids_labels(self) -> None:
        self.assertTrue({"split", "reference_text", "label", "cer"}.issubset(FORBIDDEN_NEUTRAL_FIELDS))


class MetricTests(unittest.TestCase):
    def test_metric_denominators_and_false_accepts(self) -> None:
        baseline = {
            "p": {"text": "甲", "errors": 1, "characters": 2},
            "n": {"text": "", "errors": 0, "characters": 0},
        }
        candidate = {
            "p": {"text": "甲乙", "errors": 0, "characters": 2},
            "n": {"text": "误放", "errors": 0, "characters": 0},
        }
        metrics = _metrics(baseline, candidate, ["p"], ["n"])
        self.assertEqual(metrics["cer"], 0.0)
        self.assertEqual(metrics["baseline_cer"], 0.5)
        self.assertEqual(metrics["rr"], 0.0)
        self.assertEqual(metrics["baseline_rr"], 1.0)


if __name__ == "__main__":
    unittest.main()
