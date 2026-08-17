from __future__ import annotations

import unittest

import torch

from src.v30_waketrack_p0e_hard_negative import hard_negative_indices


class V30P0EHardNegativeTests(unittest.TestCase):
    def test_nearest_different_speaker(self) -> None:
        embedding = torch.tensor([[1.0, 0.0], [0.99, 0.01], [0.0, 1.0]])
        embedding = torch.nn.functional.normalize(embedding, dim=1)
        indices = hard_negative_indices(embedding, ["a", "b", "c"])
        self.assertEqual(indices.tolist()[:2], [1, 0])

    def test_same_speaker_is_masked(self) -> None:
        embedding = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        indices = hard_negative_indices(embedding, ["a", "a", "b"])
        self.assertEqual(indices.tolist()[0], 2)
        self.assertEqual(indices.tolist()[1], 2)


if __name__ == "__main__":
    unittest.main()
