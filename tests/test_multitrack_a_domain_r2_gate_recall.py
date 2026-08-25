from __future__ import annotations

import math
import unittest

import numpy as np

from src.multitrack_a_domain_r2_gate_recall import (
    _forbidden_hits,
    _fusion,
    _load_spec,
    _thresholds,
    choose_model,
    score_recipe,
    select_wake_candidates,
)


def _wake(uid: str, coverage: float, energy: float, *, membership: str = "other", vector: np.ndarray | None = None) -> dict:
    value = np.asarray(vector if vector is not None else [1.0, 0.0], dtype=np.float32)
    return {
        "global_track_uid": uid,
        "campp": value,
        "eres": value,
        "bank_membership": membership,
        "asr_status": "ok",
        "asr_text": "你好天天" if coverage else "天气不错",
        "wake_phrase_coverage": coverage,
        "node_count": 1,
        "active_seconds": 0.5,
        "stability": None,
        "energy_mean": energy,
    }


def _command(uid: str, vector: np.ndarray) -> dict:
    return {
        "global_track_uid": uid,
        "association_track_id": uid,
        "campp": np.asarray(vector, dtype=np.float32),
        "eres": np.asarray(vector, dtype=np.float32),
        "support_ok": True,
        "wav_path": f"{uid}.wav",
        "wav_sha256": "A" * 64,
        "node_count": 2,
        "window_coverage": 1.0,
        "longest_adjacent_windows": 2,
        "switch_count": 0,
        "path_integrity": True,
    }


class R2GateRecallTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.spec, _, _ = _load_spec()

    def test_protocol_grid_and_candidate_family_are_frozen(self) -> None:
        values = _thresholds(self.spec)
        self.assertEqual(len(values), 61)
        self.assertEqual(values[0], 0.10)
        self.assertEqual(values[-1], 0.70)
        self.assertEqual(set(self.spec["dev_selection"]["candidate_policies"]), {
            "G0_r1_fixed_control", "G1_high_recall", "G2_fpr20", "G3_utility40", "G4_balanced",
        })

    def test_relaxed_coverage_recovers_non_r1_carrier(self) -> None:
        rows = [_wake("w0", 0.5, 0.8), _wake("w1", 0.0, 0.2)]
        self.assertEqual(select_wake_candidates("r1_carrier", rows, self.spec), [])
        relaxed = select_wake_candidates("coverage_040", rows, self.spec)
        self.assertEqual([row["global_track_uid"] for row in relaxed], ["w0"])

    def test_content_and_energy_policies_are_not_conflated(self) -> None:
        rows = [_wake("content", 0.8, 0.1), _wake("energy", 0.0, 0.9)]
        self.assertEqual(select_wake_candidates("coverage_top1", rows, self.spec)[0]["global_track_uid"], "content")
        self.assertEqual(select_wake_candidates("energy_top1", rows, self.spec)[0]["global_track_uid"], "energy")

    def test_score_recipe_selects_best_distinct_command_track(self) -> None:
        rows = [_wake("w0", 1.0, 1.0, membership="carrier")]
        commands = [_command("c0", np.array([1.0, 0.0])), _command("c1", np.array([0.0, 1.0]))]
        result = score_recipe(rows, commands, self.spec["feature_recipes"]["strict_carrier_min"], self.spec)
        self.assertTrue(math.isclose(result["score"], 1.0, abs_tol=1e-9))
        self.assertEqual([row["command_track_uid"] for row in result["top_paths"]], ["c0", "c1"])

    def test_dual_backbone_fusion(self) -> None:
        self.assertEqual(_fusion(0.2, 0.8, "minimum"), 0.2)
        self.assertEqual(_fusion(0.2, 0.8, "mean"), 0.5)

    def test_high_recall_policy_has_deterministic_fallback(self) -> None:
        points = [
            {"recipe": "a", "threshold": 0.3, "recall": 0.90, "fpr": 0.20, "balanced_accuracy": 0.85, "false_reject_characters": 100, "fp": 10},
            {"recipe": "b", "threshold": 0.4, "recall": 0.92, "fpr": 0.30, "balanced_accuracy": 0.81, "false_reject_characters": 90, "fp": 15},
        ]
        selected = choose_model({"kind": "minimum_fpr_at_recall", "minimum_recall": 0.95}, points, self.spec)
        self.assertEqual(selected["recipe"], "b")
        self.assertFalse(selected["constraint_met"])

    def test_fpr_constrained_policy_prefers_recall(self) -> None:
        points = [
            {"recipe": "a", "threshold": 0.3, "recall": 0.90, "fpr": 0.19, "balanced_accuracy": 0.855, "false_reject_characters": 100, "fp": 10},
            {"recipe": "b", "threshold": 0.4, "recall": 0.91, "fpr": 0.21, "balanced_accuracy": 0.85, "false_reject_characters": 90, "fp": 11},
        ]
        selected = choose_model({"kind": "maximum_recall_at_fpr", "maximum_fpr": 0.20}, points, self.spec)
        self.assertEqual(selected["recipe"], "a")
        self.assertTrue(selected["constraint_met"])

    def test_recursive_forbidden_scan(self) -> None:
        forbidden = {"label", "reference"}
        self.assertEqual(_forbidden_hits({"rows": [{"score": 0.2}]}, forbidden), [])
        self.assertEqual(_forbidden_hits({"rows": [{"label": "x"}]}, forbidden), ["label"])


if __name__ == "__main__":
    unittest.main()
