from __future__ import annotations

import unittest

import torch

from src.v32b_bsrnn_tse_capacity_recovery import GatedBandSplitTSE, normalized_loss_terms


class V32BCapacityRecoveryTests(unittest.TestCase):
    def config(self) -> dict:
        return {"speaker_embedding_dimension": 8, "n_fft": 32, "win_length": 32, "hop_length": 16, "band_edges": [0, 4, 9, 17], "feature_dimension": 12, "rnn_hidden_dimension": 6, "bsrnn_blocks": 1, "dropout": 0.0, "complex_mask_limit": 1.5}

    def test_presence_gate_scales_waveform(self) -> None:
        model = GatedBandSplitTSE(self.config())
        output = model(torch.randn(2, 320), torch.randn(2, 8))
        expected = output["ungated_enhanced"] * output["presence_probability"][:, None]
        self.assertTrue(torch.allclose(output["enhanced"], expected))

    def test_normalized_loss_is_finite_and_backpropagates(self) -> None:
        model = GatedBandSplitTSE(self.config())
        mixture = torch.randn(4, 320); target = mixture.clone(); target[2:] = 0.0
        batch = {"mixture": mixture, "target": target, "embedding": torch.randn(4, 8), "presence": torch.tensor([1.0, 1.0, 0.0, 0.0])}
        output = model(mixture, batch["embedding"])
        weights = {"normalized_complex_mse": 1.0, "normalized_waveform_mse": 0.5, "negative_output_energy_ratio": 2.0, "bounded_si_sdr": 0.2, "presence_bce": 2.0, "speaker_cosine": 0.05}
        terms = normalized_loss_terms(model, output, batch, weights); terms["total"].backward()
        self.assertTrue(torch.isfinite(terms["total"]))
        self.assertTrue(any(parameter.grad is not None for parameter in model.parameters()))


if __name__ == "__main__": unittest.main()
