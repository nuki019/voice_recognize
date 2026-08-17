from __future__ import annotations

import unittest

import numpy as np

from src.v41_enrollment_anchored_tracker import (
    STATE_OFF,
    STATE_T0,
    STATE_T1,
    decode_tracker,
    overlap_continuity,
    presence_features,
)


CFG = {
    "eres_weight": 0.6,
    "campp_weight": 0.4,
    "eres_center": 0.35,
    "campp_center": 0.25,
    "eres_scale": 0.2,
    "campp_scale": 0.15,
    "dual_backbone_agreement_bonus": 0.15,
    "overlap_continuity_weight": 0.8,
    "target_to_off_penalty": 0.15,
    "off_to_target_penalty": 0.2,
    "unknown_transition_penalty": 0.05,
    "off_emission": 0.0,
    "unknown_emission_bias": -0.15,
    "unknown_ambiguity_scale": 0.35,
    "beam_width": 16,
    "top2_margin_abstain_below": 0.05,
}


class PresenceFeatureTests(unittest.TestCase):
    def test_features_are_track_permutation_invariant(self) -> None:
        rng = np.random.default_rng(4)
        eres = rng.normal(size=(5, 3, 2)).astype(np.float32)
        campp = rng.normal(size=(5, 3, 2)).astype(np.float32)
        original = presence_features(eres, campp)
        swapped = presence_features(eres[:, :, ::-1], campp[:, :, ::-1])
        np.testing.assert_allclose(original, swapped, atol=0.0, rtol=0.0)


class TrackerTests(unittest.TestCase):
    def test_stationary_target(self) -> None:
        eres = np.asarray([[[0.85, 0.10], [0.82, 0.12], [0.80, 0.11]]]).reshape(3, 2)
        campp = np.asarray([[[0.70, 0.05], [0.68, 0.08], [0.66, 0.07]]]).reshape(3, 2)
        result = decode_tracker(eres, campp, CFG)
        self.assertEqual(result.path, (STATE_T0, STATE_T0, STATE_T0))
        self.assertFalse(result.abstain)

    def test_track_swap_is_followed(self) -> None:
        eres = np.asarray([[0.82, 0.10], [0.12, 0.80], [0.79, 0.11]])
        campp = np.asarray([[0.70, 0.04], [0.06, 0.69], [0.68, 0.05]])
        result = decode_tracker(eres, campp, CFG)
        self.assertEqual(result.path, (STATE_T0, STATE_T1, STATE_T0))

    def test_target_gap_uses_off_and_reenters(self) -> None:
        eres = np.asarray([[0.82, 0.10], [0.04, 0.03], [0.12, 0.80]])
        campp = np.asarray([[0.70, 0.04], [0.03, 0.02], [0.06, 0.69]])
        result = decode_tracker(eres, campp, CFG)
        self.assertEqual(result.path, (STATE_T0, STATE_OFF, STATE_T1))

    def test_all_absent_uses_off(self) -> None:
        scores = np.full((3, 2), 0.03, dtype=np.float32)
        result = decode_tracker(scores, scores, CFG)
        self.assertEqual(result.path, (STATE_OFF, STATE_OFF, STATE_OFF))

    def test_equal_paths_abstain(self) -> None:
        scores = np.full((3, 2), 0.62, dtype=np.float32)
        result = decode_tracker(scores, scores, CFG)
        self.assertTrue(result.abstain)
        self.assertLess(result.top2_margin, CFG["top2_margin_abstain_below"])

    def test_overlap_continuity_follows_physical_speaker_not_track_number(self) -> None:
        rng = np.random.default_rng(7)
        source_a = rng.normal(size=52).astype(np.float32)
        source_b = rng.normal(size=52).astype(np.float32)
        tracks = np.zeros((2, 2, 32), dtype=np.float32)
        tracks[0, 0] = source_a[:32]
        tracks[0, 1] = source_b[:32]
        tracks[1, 0] = source_b[20:52]
        tracks[1, 1] = source_a[20:52]
        matrix = overlap_continuity(tracks, [0, 20])
        self.assertGreater(matrix[0, 0, 1], 0.99)
        self.assertGreater(matrix[0, 1, 0], 0.99)
        self.assertLess(matrix[0, 0, 0], 0.8)

    def test_global_track_permutation_preserves_physical_path(self) -> None:
        eres = np.asarray([[0.82, 0.10], [0.12, 0.80], [0.79, 0.11]])
        campp = np.asarray([[0.70, 0.04], [0.06, 0.69], [0.68, 0.05]])
        original = decode_tracker(eres, campp, CFG)
        swapped = decode_tracker(eres[:, ::-1], campp[:, ::-1], CFG)
        mapped = tuple(1 - state if state < 2 else state for state in swapped.path)
        self.assertEqual(original.path, mapped)
        self.assertAlmostEqual(original.score, swapped.score)


if __name__ == "__main__":
    unittest.main()
