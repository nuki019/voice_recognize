from __future__ import annotations

import unittest

from src.v30_waketrack_p0b_recipes_v2 import speaker_roles, stable_order


class V30P0BRecipesV2Tests(unittest.TestCase):
    def test_stable_order_is_deterministic(self) -> None:
        speakers = [str(value) for value in range(1, 20)]
        self.assertEqual(stable_order(speakers, "seed", "train", "clean"), stable_order(speakers, "seed", "train", "clean"))

    def test_round_robin_covers_all_primary_speakers(self) -> None:
        order = [str(value) for value in range(1, 11)]
        intended = {speaker_roles(order, index, "strong_overlap")[1] for index in range(10)}
        self.assertEqual(intended, set(order))

    def test_wrong_enrollment_roles_are_distinct(self) -> None:
        order = [str(value) for value in range(1, 61)]
        for index in range(600):
            enrolled, intended, third = speaker_roles(order, index, "wrong_enrollment")
            self.assertEqual(len({enrolled, intended, third}), 3)


if __name__ == "__main__":
    unittest.main()
