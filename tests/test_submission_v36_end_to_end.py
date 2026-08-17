from __future__ import annotations

import unittest

from src.submission_v36_end_to_end import (
    build_neutral_rows,
    guard_text,
    parse_choice,
    selector_messages,
)


class SubmissionV36EndToEndTests(unittest.TestCase):
    def test_neutral_manifest_removes_labels_and_class_fields(self) -> None:
        rows = [
            {
                "id": 7,
                "唤醒音频": "dir1/kws.wav",
                "唤醒文本": "你好科慕",
                "识别音频": "dir2/cmd.wav",
                "识别文本": "不应进入推理清单",
                "split": "pos",
            }
        ]
        neutral, ids = build_neutral_rows(rows)
        self.assertEqual(ids, ["7"])
        self.assertEqual(set(neutral[0]), {"id", "唤醒音频", "唤醒文本", "识别音频"})
        self.assertNotIn("不应进入推理清单", str(neutral))

    def test_prompt_keeps_experts_anonymous_and_closed_set(self) -> None:
        prompt = selector_messages("打开客厅灯", "客厅灯打开")[0]["content"]
        self.assertNotIn("V5", prompt)
        self.assertNotIn("FireRed", prompt)
        self.assertIn("若无法判断，返回 1", prompt)
        self.assertIn('"index":0', prompt)
        self.assertIn('"index":1', prompt)

    def test_choice_and_guard_are_strict(self) -> None:
        self.assertEqual(parse_choice('{"choice":0}'), (0, None))
        self.assertEqual(parse_choice('{"choice":1}'), (1, None))
        self.assertEqual(parse_choice("选 1"), (None, "non_json_output"))
        self.assertIn("repeated", guard_text("哈哈哈哈哈哈")[1])


if __name__ == "__main__":
    unittest.main()
