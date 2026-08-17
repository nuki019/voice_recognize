from __future__ import annotations

import json
import unittest

from src.v37_qwen_acoustic_presence import acoustic_features, build_messages, parse_presence


def windows(values: list[tuple[float, float]]) -> list[dict[str, float | int]]:
    return [
        {
            "correct_raw": raw,
            "correct_asnorm": z,
            "window_index": index,
            "window_rms": 0.02 + index * 0.001,
            "window_peak": 0.2 + index * 0.01,
        }
        for index, (raw, z) in enumerate(values)
    ]


class V37AcousticPresenceTests(unittest.TestCase):
    def test_acoustic_features_preserve_time_and_ignore_wrong_enrollment(self) -> None:
        rows = windows([(0.1, 1.0), (0.5, 4.0), (0.4, 3.0)])
        for row in rows:
            row["wrong_raw"] = 0.99
            row["wrong_asnorm"] = 9.9
        result = acoustic_features("case_0000", rows)
        self.assertEqual(result["raw"], [0.1, 0.5, 0.4])
        self.assertEqual(result["z"], [1.0, 4.0, 3.0])
        self.assertEqual(result["z_top2"], 3.5)
        self.assertEqual(result["z_adjacent"], 3.0)
        self.assertNotIn("wrong_raw", result)
        self.assertNotIn("wrong_asnorm", result)

    def test_parse_presence_is_fail_closed(self) -> None:
        cases = [
            ('{"presence":1}', 1, None),
            ('{"presence":0}', 0, None),
            ('{"presence":true}', None, "schema_violation"),
            ('{"presence":2}', None, "schema_violation"),
            ("presence=1", None, "non_json_output"),
        ]
        for text, expected, reason in cases:
            with self.subTest(text=text):
                self.assertEqual(parse_presence(text), (expected, reason))

    def test_prompt_excludes_case_identity_and_labels(self) -> None:
        feature = acoustic_features("case_0007", windows([(0.2, 1.0), (0.4, 3.0)]))
        example = dict(feature)
        example["presence"] = 1
        messages = build_messages([example], feature)
        payload = messages[0]["content"]
        self.assertNotIn("case_0007", payload)
        self.assertNotIn("target_present", payload)
        self.assertNotIn("condition", payload)
        query = json.loads(payload.split("QUERY=", 1)[1])
        self.assertEqual(query["z_top2"], 2.0)
        self.assertNotIn("z", query)
        self.assertNotIn("raw", query)


if __name__ == "__main__":
    unittest.main()
