from __future__ import annotations

import math
import unittest

from src.v30_waketrack_p0_trackability import (
    aggregate_scores,
    calibration_threshold,
    case_partition,
    top2_mean,
    window_bounds,
    window_consistency,
)


class V30WindowTests(unittest.TestCase):
    def test_window_bounds_are_deterministic_and_keep_tail(self) -> None:
        self.assertEqual(window_bounds(24000, 16000, 1.0, 0.5, 0.5), [(0, 16000), (8000, 24000)])
        self.assertEqual(window_bounds(16000, 16000, 1.0, 0.5, 0.5), [(0, 16000)])
        self.assertEqual(window_bounds(4000, 16000, 1.0, 0.5, 0.5), [])

    def test_case_partition_is_frozen(self) -> None:
        self.assertEqual(case_partition("case_01"), "calibration")
        self.assertEqual(case_partition("case_16"), "calibration")
        self.assertEqual(case_partition("case_17"), "evaluation")
        self.assertEqual(case_partition("case_32"), "evaluation")


class V30AggregationTests(unittest.TestCase):
    def test_top2_mean_and_threshold(self) -> None:
        self.assertEqual(top2_mean([0.1, 0.8, 0.6]), 0.7)
        threshold = calibration_threshold([0.2, 0.4, 0.3])
        self.assertGreater(threshold, 0.4)
        self.assertEqual(math.nextafter(0.4, math.inf), threshold)

    def test_aggregate_and_window_consistency(self) -> None:
        rows = []
        for window, pair in enumerate(((0.8, 0.2), (0.7, 0.3), (0.1, 0.9))):
            for track, score in zip(("t0", "t1"), pair):
                rows.append(
                    {
                        "case_id": "case_17",
                        "enrollment_id": "e0",
                        "track_id": track,
                        "window_index": window,
                        "score": score,
                    }
                )
        aggregates = aggregate_scores(rows)
        self.assertGreater(aggregates[("case_17", "e0", "t0")], aggregates[("case_17", "e0", "t1")])
        self.assertAlmostEqual(window_consistency(rows, "case_17", "e0", "t0"), 2 / 3)


if __name__ == "__main__":
    unittest.main()
