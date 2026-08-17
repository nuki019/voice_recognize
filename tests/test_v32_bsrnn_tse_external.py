from __future__ import annotations

import unittest

import numpy as np
import torch

from src.v32_bsrnn_tse_external import CleanRoomBandSplitTSE, deterministic_subset, loss_terms


class V32BSRNNTSETests(unittest.TestCase):
    def config(self) -> dict:
        return {
            "speaker_embedding_dimension": 8,
            "n_fft": 32,
            "win_length": 32,
            "hop_length": 16,
            "band_edges": [0, 4, 9, 17],
            "feature_dimension": 12,
            "rnn_hidden_dimension": 6,
            "bsrnn_blocks": 1,
            "dropout": 0.0,
            "complex_mask_limit": 1.5,
        }

    def test_forward_shapes_and_finite_values(self) -> None:
        model = CleanRoomBandSplitTSE(self.config())
        output = model(torch.randn(3, 320), torch.randn(3, 8))
        self.assertEqual(output["enhanced"].shape, (3, 320))
        self.assertEqual(output["presence_logits"].shape, (3,))
        self.assertEqual(output["complex_mask"].shape[1], 17)
        self.assertTrue(torch.isfinite(output["enhanced"]).all())

    def test_loss_backpropagates_for_present_and_absent(self) -> None:
        model = CleanRoomBandSplitTSE(self.config())
        mixture = torch.randn(4, 320)
        target = mixture.clone()
        target[2:] = 0.0
        batch = {
            "target": target,
            "embedding": torch.randn(4, 8),
            "presence": torch.tensor([1.0, 1.0, 0.0, 0.0]),
        }
        output = model(mixture, batch["embedding"])
        weights = {
            "complex_stft_l1": 1.0, "waveform_l1": 0.5,
            "negative_output_energy": 2.0, "si_sdr": 0.1,
            "presence_bce": 0.5, "speaker_cosine": 0.1,
        }
        terms = loss_terms(model, output, batch, weights)
        terms["total"].backward()
        self.assertTrue(np.isfinite(float(terms["total"].item())))
        self.assertTrue(any(parameter.grad is not None for parameter in model.parameters()))

    def test_deterministic_subset_never_uses_evaluation(self) -> None:
        rows = []
        for split in ("train", "dev", "evaluation"):
            for index in range(5):
                rows.append({"split": split, "condition": "strong_overlap", "recipe_id": f"{split}_{index}"})
        first = deterministic_subset(rows, "train", ["strong_overlap"], 3, "p")
        second = deterministic_subset(rows, "train", ["strong_overlap"], 3, "p")
        self.assertEqual(first, second)
        self.assertTrue(all(row["split"] == "train" for row in first))


if __name__ == "__main__":
    unittest.main()
