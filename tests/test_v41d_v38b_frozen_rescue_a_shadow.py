import unittest

import numpy as np

from src.v41d_v38b_frozen_rescue_a_shadow import frozen_decide, max_run, select_output, window_starts


RULE = {
    "campp_raw_threshold": 0.45,
    "campp_asnorm_threshold": 3.0,
    "eres_raw_threshold": 0.45,
    "minimum_consecutive_windows": 2,
    "maximum_peak_index_distance": 1,
    "minimum_active_window_rms": 0.003,
    "qwen_log_odds_threshold": 2.1250000000000004,
}


class V41dFrozenRescueTest(unittest.TestCase):
    def test_window_starts_includes_tail(self) -> None:
        self.assertEqual(window_starts(20, 8, 4), [0, 4, 8, 12])
        self.assertEqual(window_starts(21, 8, 4), [0, 4, 8, 12, 13])
        self.assertEqual(window_starts(4, 8, 4), [0])

    def test_max_run(self) -> None:
        self.assertEqual(max_run(np.asarray([0, 1, 1, 0, 1])), 2)

    def test_frozen_decision_requires_all_evidence(self) -> None:
        campp = {"raw": [0.2, 0.5, 0.6], "asnorm": [0.0, 3.2, 3.5]}
        eres = {"raw": [0.1, 0.48, 0.7]}
        self.assertTrue(frozen_decide(RULE, campp, eres, 2.2, [0.01, 0.01, 0.01]))
        self.assertFalse(frozen_decide(RULE, campp, eres, 2.0, [0.01, 0.01, 0.01]))
        self.assertFalse(frozen_decide(RULE, campp, {"raw": [0.1, 0.48, 0.2]}, 2.2, [0.01, 0.01, 0.01]))

    def test_v5_accepted_branch_is_byte_preserved(self) -> None:
        text, source, reasons = select_output(
            v5_rejected=False,
            v5_text="原始 V5 文本",
            firered_text="不同文本",
            firered_status="ok",
            gate=True,
        )
        self.assertEqual(text, "原始 V5 文本")
        self.assertEqual(source, "v5_accepted_preserved")
        self.assertEqual(reasons, [])

    def test_rejected_branch_needs_gate(self) -> None:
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
        self.assertEqual(accepted_source, "v38b_frozen_rescue_firered_guarded")


if __name__ == "__main__":
    unittest.main()
