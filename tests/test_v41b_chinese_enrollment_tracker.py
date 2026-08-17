from __future__ import annotations

import unittest

import numpy as np

from src.v41b_chinese_enrollment_tracker import (
    _select_threshold,
    continuity_orders,
    overlap_add_physical_tracks,
    v41b_feature_row,
)


class WakeReconstructionTests(unittest.TestCase):
    def physical_tracks(self) -> tuple[np.ndarray, list[int], np.ndarray, np.ndarray]:
        rng = np.random.default_rng(20260818)
        starts = [0, 20000, 40000]
        total = 72000
        first = rng.normal(0.0, 0.1, total).astype(np.float32)
        second = rng.normal(0.0, 0.1, total).astype(np.float32)
        tracks = np.empty((3, 2, 32000), dtype=np.float32)
        for window, start in enumerate(starts):
            pair = np.stack([first[start : start + 32000], second[start : start + 32000]])
            tracks[window] = pair if window % 2 == 0 else pair[::-1]
        return tracks, starts, first, second

    def test_continuity_follows_alternating_track_numbers(self) -> None:
        tracks, starts, _, _ = self.physical_tracks()
        orders, _ = continuity_orders(tracks, starts)
        self.assertEqual(orders.tolist(), [[0, 1], [1, 0], [0, 1]])

    def test_overlap_add_recovers_both_physical_signals(self) -> None:
        tracks, starts, first, second = self.physical_tracks()
        output, _, _ = overlap_add_physical_tracks(tracks, starts, 72000, 0.95)
        self.assertGreater(float(np.corrcoef(output[0], first)[0, 1]), 0.999)
        self.assertGreater(float(np.corrcoef(output[1], second)[0, 1]), 0.999)

    def test_global_anonymous_swap_only_swaps_output_order(self) -> None:
        tracks, starts, _, _ = self.physical_tracks()
        normal, _, _ = overlap_add_physical_tracks(tracks, starts, 72000, 0.95)
        swapped, _, _ = overlap_add_physical_tracks(tracks[:, ::-1], starts, 72000, 0.95)
        self.assertTrue(np.allclose(normal[0], swapped[1], atol=1e-6))
        self.assertTrue(np.allclose(normal[1], swapped[0], atol=1e-6))


class FeaturePermutationTests(unittest.TestCase):
    def protocol(self) -> dict:
        return {
            "wake_track": {"retain_two_hypotheses_if_margin_below": 0.12},
            "tracker": {
                "eres_weight": 0.6,
                "campp_weight": 0.4,
                "negative_prototype_penalty": 0.25,
                "overlap_continuity_weight": 0.3,
                "target_to_off_penalty": 0.1,
                "off_to_target_penalty": 0.15,
                "unknown_transition_penalty": 0.05,
                "beam_width": 16,
                "top2_margin_abstain_below": 0.03,
            },
        }

    def rows(self) -> tuple[dict, dict]:
        rng = np.random.default_rng(7)
        common = {
            "raw_to_raw": np.asarray(0.4, dtype=np.float32),
            "raw_to_wake_tracks": np.asarray([0.7, 0.2], dtype=np.float32),
            "wake_content_similarity": np.asarray([0.9, 0.1], dtype=np.float32),
            "wake_content_selected_track": np.asarray(0, dtype=np.int8),
            "wake_content_margin": np.asarray(0.8, dtype=np.float32),
            "activity": np.full((3, 2), 0.02, dtype=np.float32),
            "continuity": np.asarray(
                [[[0.9, 0.1], [0.1, 0.9]], [[0.1, 0.9], [0.9, 0.1]]], dtype=np.float32
            ),
        }
        rows = []
        for offset in (0.0, 0.02):
            row = {key: np.array(value, copy=True) for key, value in common.items()}
            row["tracks_to_raw"] = rng.uniform(0.2, 0.8, (3, 2)).astype(np.float32) + offset
            row["tracks_to_wake_tracks"] = rng.uniform(0.1, 0.9, (3, 2, 2)).astype(np.float32) + offset
            rows.append(row)
        return rows[0], rows[1]

    def test_global_command_track_swap_preserves_features(self) -> None:
        eres, campp = self.rows()
        baseline, _ = v41b_feature_row(eres, campp, self.protocol())
        swapped_rows = []
        for row in (eres, campp):
            value = {key: np.array(item, copy=True) for key, item in row.items()}
            value["tracks_to_raw"] = value["tracks_to_raw"][:, ::-1]
            value["tracks_to_wake_tracks"] = value["tracks_to_wake_tracks"][:, ::-1, :]
            value["activity"] = value["activity"][:, ::-1]
            value["continuity"] = value["continuity"][:, ::-1, ::-1]
            swapped_rows.append(value)
        swapped, _ = v41b_feature_row(swapped_rows[0], swapped_rows[1], self.protocol())
        for key in baseline:
            self.assertAlmostEqual(baseline[key], swapped[key], places=6, msg=key)

    def test_wake_track_swap_preserves_features(self) -> None:
        eres, campp = self.rows()
        baseline, _ = v41b_feature_row(eres, campp, self.protocol())
        swapped_rows = []
        for row in (eres, campp):
            value = {key: np.array(item, copy=True) for key, item in row.items()}
            value["raw_to_wake_tracks"] = value["raw_to_wake_tracks"][::-1]
            value["tracks_to_wake_tracks"] = value["tracks_to_wake_tracks"][..., ::-1]
            value["wake_content_similarity"] = value["wake_content_similarity"][::-1]
            value["wake_content_selected_track"] = np.asarray(1, dtype=np.int8)
            swapped_rows.append(value)
        swapped, _ = v41b_feature_row(swapped_rows[0], swapped_rows[1], self.protocol())
        for key in baseline:
            self.assertAlmostEqual(baseline[key], swapped[key], places=6, msg=key)


class ThresholdTests(unittest.TestCase):
    def test_oof_threshold_respects_relaxed_fpr_cap(self) -> None:
        probabilities = np.asarray([0.95, 0.9, 0.8, 0.7, 0.6, 0.55, 0.5, 0.4], dtype=np.float64)
        labels = np.asarray([1, 1, 1, 1, 0, 0, 0, 0], dtype=np.int8)
        selected, _ = _select_threshold(probabilities, labels, 0.25, ["p"] * 4 + ["n"] * 4)
        self.assertLessEqual(selected["fpr"], 0.25)
        self.assertGreaterEqual(selected["target_recall"], 0.75)

if __name__ == "__main__":
    unittest.main()
