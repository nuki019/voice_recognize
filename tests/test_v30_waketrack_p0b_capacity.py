from __future__ import annotations

import unittest

from src.v30_waketrack_p0b_capacity import (
    allocate_speakers,
    parse_audio_member,
    rank_speakers,
)


class V30P0BCapacityTests(unittest.TestCase):
    def test_parse_audio_member(self) -> None:
        row = parse_audio_member(
            "LibriSpeech/train-clean-100/19/198/19-198-0000.flac", 123
        )
        self.assertIsNotNone(row)
        assert row is not None
        self.assertEqual(row["speaker_id"], "19")
        self.assertEqual(row["chapter_id"], "198")
        self.assertEqual(row["member_bytes"], 123)
        self.assertIsNone(parse_audio_member("LibriSpeech/README.TXT", 1))

    def test_rank_is_deterministic(self) -> None:
        values = [str(value) for value in range(1, 20)]
        self.assertEqual(rank_speakers(values, "seed"), rank_speakers(reversed(values), "seed"))

    def test_allocation_is_disjoint_and_ordered(self) -> None:
        values = [str(value) for value in range(1, 11)]
        splits = allocate_speakers(
            values,
            "seed",
            {"evaluation": 3, "dev": 3, "train": 4},
            ["evaluation", "dev", "train"],
        )
        self.assertEqual({name: len(rows) for name, rows in splits.items()}, {"evaluation": 3, "dev": 3, "train": 4})
        self.assertFalse(set(splits["evaluation"]) & set(splits["dev"]))
        self.assertFalse(set(splits["evaluation"]) & set(splits["train"]))
        self.assertFalse(set(splits["dev"]) & set(splits["train"]))
        self.assertEqual(
            allocate_speakers(["1"], "seed", {"evaluation": 2}, ["evaluation"]),
            {},
        )


if __name__ == "__main__":
    unittest.main()
