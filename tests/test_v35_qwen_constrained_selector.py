from __future__ import annotations

import unittest

from src.v35_qwen_constrained_selector import deduplicate_candidates, parse_choice, selector_messages


class V35ConstrainedSelectorTests(unittest.TestCase):
    def test_deduplication_keeps_declared_priority(self) -> None:
        choices = deduplicate_candidates([
            ("v5", "打开 空调。"),
            ("firered", "打开空调"),
            ("paraformer", "关闭空调"),
        ])
        self.assertEqual(choices, [("v5", "打开 空调。"), ("paraformer", "关闭空调")])

    def test_parser_accepts_only_single_integer_choice(self) -> None:
        self.assertEqual(parse_choice('{"choice":1}', 2), (1, None))
        self.assertEqual(parse_choice('{"choice":2}', 2), (None, "choice_out_of_range"))
        self.assertEqual(parse_choice('{"choice":"1"}', 2), (None, "schema_violation"))
        self.assertEqual(parse_choice('选择 {"choice":1}', 2), (None, "non_json_output"))

    def test_prompt_has_text_data_but_no_source_names(self) -> None:
        content = selector_messages([("v5", "打开空调"), ("firered_clean", "关闭空调")])[0]["content"]
        self.assertIn('"index":0', content)
        self.assertIn('"text":"打开空调"', content)
        self.assertNotIn("firered_clean", content)


if __name__ == "__main__":
    unittest.main()
