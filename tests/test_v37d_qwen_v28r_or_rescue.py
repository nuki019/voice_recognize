from __future__ import annotations

import unittest

from src.v37d_qwen_v28r_or_rescue import combine_presence, qwen_presence


class V37dOrRescueTests(unittest.TestCase):
    def test_qwen_threshold_is_inclusive(self) -> None:
        self.assertFalse(qwen_presence(2.1249, 2.125))
        self.assertTrue(qwen_presence(2.125, 2.125))

    def test_or_rescue_never_removes_v28r_accept(self) -> None:
        self.assertTrue(combine_presence(True, False))
        self.assertTrue(combine_presence(True, True))
        self.assertTrue(combine_presence(False, True))
        self.assertFalse(combine_presence(False, False))


if __name__ == "__main__":
    unittest.main()
