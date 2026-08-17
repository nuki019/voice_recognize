from __future__ import annotations

import math
import unittest

from src.v37c_qwen_acoustic_likelihood import threshold_for_max_false_accepts


class V37cLikelihoodTests(unittest.TestCase):
    def test_threshold_allows_exactly_one_false_accept(self) -> None:
        values = [3.0, 2.0, 1.0, 0.0]
        threshold = threshold_for_max_false_accepts(values, 1)
        self.assertEqual(sum(value >= threshold for value in values), 1)
        self.assertGreater(threshold, 2.0)
        self.assertLess(threshold, 3.0)

    def test_zero_false_accept_threshold_is_above_max(self) -> None:
        values = [1.0, 0.5]
        threshold = threshold_for_max_false_accepts(values, 0)
        self.assertEqual(sum(value >= threshold for value in values), 0)
        self.assertEqual(threshold, math.nextafter(1.0, math.inf))


if __name__ == "__main__":
    unittest.main()
