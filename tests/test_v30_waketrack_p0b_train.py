from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from src.v30_waketrack_p0b_train import WakeTrackTSE, build_lazy_mixture, select_presence_threshold


class V30P0BTrainTests(unittest.TestCase):
    def test_model_shapes(self) -> None:
        config = {
            "n_fft": 64,
            "win_length": 64,
            "hop_length": 32,
            "feature_dimension": 16,
            "hidden_dimension": 8,
            "speaker_embedding_dimension": 4,
            "recurrent_layers": 2,
            "bidirectional": True,
            "dropout": 0.1,
        }
        model = WakeTrackTSE(config)
        output = model(torch.randn(2, 320), torch.randn(2, 4))
        self.assertEqual(output["enhanced"].shape, (2, 320))
        self.assertEqual(output["presence_logits"].shape, (2,))

    def test_presence_threshold_respects_cp_limit(self) -> None:
        scores = np.asarray([0.1] * 600 + [0.9] * 600)
        labels = np.asarray([0] * 600 + [1] * 600)
        threshold, metrics = select_presence_threshold(scores, labels, 0.01)
        self.assertGreater(threshold, 0.1)
        self.assertEqual(metrics["recall"], 1.0)
        self.assertLessEqual(metrics["cp_upper_95"], 0.01)

    def test_wrong_enrollment_target_is_zero(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = {}
            for name, frequency in (("e", 200), ("t", 300), ("i", 400)):
                path = root / f"{name}.wav"
                time_axis = np.arange(16000, dtype=np.float32) / 16000
                sf.write(path, 0.1 * np.sin(2 * np.pi * frequency * time_axis), 16000)
                paths[name] = path
            row = {
                "recipe_id": "x",
                "condition": "wrong_enrollment",
                "target_archive_member": "t",
                "interferer_archive_member": "i",
                "enrolled_speaker_present": False,
                "sir_db": 0.0,
                "overlap_fraction": 0.5,
                "sequential_gap_seconds": 0.0,
                "peak_limit": 0.98,
            }
            mixture, target, other, present = build_lazy_mixture(row, paths, 16000, 0.5, 1.5)
            self.assertEqual(present, 0.0)
            self.assertTrue(np.allclose(target, 0.0))
            self.assertTrue(np.allclose(mixture, other))


if __name__ == "__main__":
    unittest.main()
