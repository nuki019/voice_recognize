from __future__ import annotations

import unittest

from src.v30_waketrack_p0b_recipes import build_recipe


PROTOCOL = {
    "seed": "test",
    "mixing": {
        "sample_rate_hz": 16000,
        "sir_db_choices": [-5.0, 0.0, 5.0],
        "partial_overlap_fraction_range": [0.3, 0.6],
        "strong_overlap_fraction_range": [0.8, 1.0],
        "sequential_gap_seconds_range": [0.1, 0.5],
        "loudness_normalization": "active_rms_before_sir",
        "peak_limit": 0.98,
    },
}
MEMBERS = {
    "1": ["1-a.flac", "1-b.flac"],
    "2": ["2-a.flac", "2-b.flac"],
    "3": ["3-a.flac", "3-b.flac"],
    "4": ["4-a.flac", "4-b.flac"],
}


class V30P0BRecipeTests(unittest.TestCase):
    def test_clean_uses_distinct_enrollment_and_target(self) -> None:
        row = build_recipe(PROTOCOL, "train", "clean_target_present", 0, MEMBERS)
        self.assertTrue(row["enrolled_speaker_present"])
        self.assertNotEqual(row["enrollment_archive_member"], row["target_archive_member"])

    def test_target_absent_has_no_enrolled_speaker_in_command(self) -> None:
        row = build_recipe(PROTOCOL, "dev", "target_absent", 1, MEMBERS)
        self.assertFalse(row["enrolled_speaker_present"])
        self.assertNotIn(row["enrolled_speaker_id"], row["command_speaker_ids"])

    def test_wrong_enrollment_has_three_distinct_roles(self) -> None:
        row = build_recipe(PROTOCOL, "evaluation", "wrong_enrollment", 2, MEMBERS)
        self.assertFalse(row["enrolled_speaker_present"])
        self.assertIn(row["intended_target_speaker_id"], row["command_speaker_ids"])
        self.assertEqual(
            len(set(row["command_speaker_ids"] + [row["enrolled_speaker_id"]])), 3
        )


if __name__ == "__main__":
    unittest.main()
