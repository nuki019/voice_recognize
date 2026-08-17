from __future__ import annotations

import unittest

import numpy as np
import torch

from src.v30_waketrack_p0c_campp_temporal import (
    CAMPPTemporalHead,
    cp_upper,
    ranking_loss,
    select_threshold,
    window_arrays,
)


class V30P0CCAMPPTemporalTests(unittest.TestCase):
    def test_model_shapes(self) -> None:
        model = CAMPPTemporalHead(8, 16, 12, 2, 0.1)
        output = model(torch.randn(3, 8, 8), torch.randn(3, 8), torch.randn(3, 8))
        self.assertEqual(output["activity_logits"].shape, (3, 8))
        self.assertEqual(output["presence_logits"].shape, (3,))

    def test_threshold_respects_cp(self) -> None:
        scores = np.asarray([0.01] * 1200 + [0.9] * 2400)
        labels = np.asarray([0] * 1200 + [1] * 2400)
        threshold, metrics = select_threshold(scores, labels, 0.01)
        self.assertGreater(threshold, 0.01)
        self.assertEqual(metrics["recall"], 1.0)
        self.assertLessEqual(metrics["cp_upper_95"], 0.01)
        self.assertLess(cp_upper(1, 1200), 0.01)

    def test_ranking_loss_direction(self) -> None:
        dominance = torch.tensor([[1, 1, -1, -1]])
        good = ranking_loss(torch.tensor([[2.0, 1.0, -1.0, -2.0]]), dominance, 0.35)
        bad = ranking_loss(torch.tensor([[-1.0, -2.0, 2.0, 1.0]]), dominance, 0.35)
        self.assertLess(float(good), float(bad))

    def test_window_labels(self) -> None:
        mixture = np.zeros(72000, dtype=np.float32)
        target = np.zeros_like(mixture)
        other = np.zeros_like(mixture)
        target[8000:40000] = 0.1
        other[32000:64000] = 0.1
        mixture[:] = target + other
        windows, energy, target_rms, other_rms, dominance = window_arrays(mixture, target, other, 16000, 1.0, 0.5)
        self.assertEqual(len(windows), 8)
        self.assertEqual(energy.shape, (8,))
        self.assertTrue(np.any(target_rms > other_rms))
        self.assertTrue(np.any(dominance == 1))


if __name__ == "__main__":
    unittest.main()
