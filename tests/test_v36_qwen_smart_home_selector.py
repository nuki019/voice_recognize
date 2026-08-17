from __future__ import annotations

import unittest

from src.v36_qwen_smart_home_selector import parse_choice, smart_home_messages


class V36SmartHomeSelectorTests(unittest.TestCase):
    def test_contract_is_closed_set_with_firered_position_default(self) -> None:
        text = smart_home_messages("打开客厅灯", "背景媒体内容")[0]["content"]
        self.assertIn("若无法判断，返回 1", text)
        self.assertIn('"index":0', text)
        self.assertIn('"index":1', text)
        self.assertNotIn("FireRed", text)
        self.assertNotIn("V5", text)

    def test_only_exact_json_choice_is_accepted(self) -> None:
        self.assertEqual(parse_choice('{"choice":0}'), (0, None))
        self.assertEqual(parse_choice('{"choice":1}'), (1, None))
        self.assertEqual(parse_choice('{"choice":2}'), (None, "choice_out_of_range"))
        self.assertEqual(parse_choice('选 1'), (None, "non_json_output"))


if __name__ == "__main__":
    unittest.main()
