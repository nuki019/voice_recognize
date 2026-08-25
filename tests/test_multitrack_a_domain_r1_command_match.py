from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

from src.multitrack_a_domain_r1_command_match import (
    _forbidden_hits,
    _longest_adjacent,
    _switch_count,
    match_sample,
)


ROOT = Path(__file__).resolve().parents[1]


def _spec() -> dict:
    return json.loads((ROOT / "configs" / "multitrack_a_domain_r1_command_match.json").read_text(encoding="utf-8"))


def _bank(carriers: list[np.ndarray], others: list[np.ndarray] | None = None) -> dict:
    others = others or []
    dim = len(carriers[0]) if carriers else (len(others[0]) if others else 3)

    def padded(values: list[np.ndarray]) -> np.ndarray:
        result = np.zeros((2, dim), dtype=np.float32)
        for index, value in enumerate(values[:2]):
            result[index] = np.asarray(value, dtype=np.float32)
        return result

    return {
        "carrier_count": len(carriers),
        "carrier_campp": padded(carriers),
        "carrier_eres2netv2": padded(carriers),
        "other_count": len(others),
        "other_campp": padded(others),
        "other_eres2netv2": padded(others),
    }


def _candidate(uid: str, vector: np.ndarray, windows: list[int], *, activity: float = 0.5) -> dict:
    window_count = max(max(windows, default=0) + 1, 1)
    return {
        "global_track_uid": uid,
        "association_track_id": uid,
        "campp": np.asarray(vector, dtype=np.float32),
        "eres": np.asarray(vector, dtype=np.float32),
        "node_count": len(windows),
        "window_coverage": len(set(windows)) / window_count,
        "unknown_fraction": 1.0 - len(set(windows)) / window_count,
        "longest_adjacent_windows": _longest_adjacent(windows),
        "switch_count": 0,
        "track_completeness": len(set(windows)) / window_count,
        "path_integrity": True,
        "empty_track": False,
        "active_seconds": activity,
        "wav_path": f"{uid}.wav",
        "wav_sha256": uid.upper(),
    }


class TestCommandMatch(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = _spec()
        self.e0 = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
        self.e1 = np.asarray([0.0, 1.0, 0.0], dtype=np.float32)

    def test_longest_adjacent_support(self) -> None:
        self.assertEqual(_longest_adjacent([0, 1, 3, 4, 5]), 3)
        self.assertEqual(_longest_adjacent([]), 0)

    def test_switch_count_only_counts_adjacent_windows(self) -> None:
        self.assertEqual(_switch_count([0, 1, 3, 4], [0, 1, 0, 1]), 2)

    def test_no_carrier_rejects(self) -> None:
        result = match_sample([_candidate("g0", self.e0, [0, 1])], _bank([]), 2, self.spec)
        self.assertFalse(result["modes"]["carrier_only"]["accepted"])
        self.assertFalse(result["modes"]["carrier_minus_other"]["accepted"])

    def test_other_bank_suppresses_only_minus_other(self) -> None:
        weaker_carrier = np.asarray([0.8, 0.6, 0.0], dtype=np.float32)
        result = match_sample([_candidate("g0", self.e0, [0, 1])], _bank([weaker_carrier], [self.e0]), 2, self.spec)
        self.assertTrue(result["modes"]["carrier_only"]["accepted"])
        self.assertFalse(result["modes"]["carrier_minus_other"]["accepted"])

    def test_true_close_top2_is_retained(self) -> None:
        close = np.asarray([0.999, 0.03, 0.0], dtype=np.float32)
        close /= np.linalg.norm(close)
        result = match_sample(
            [_candidate("g0", self.e0, [0, 1]), _candidate("g1", close, [0, 1])],
            _bank([self.e0]),
            2,
            self.spec,
        )
        value = result["modes"]["carrier_only"]
        self.assertTrue(value["ambiguous"])
        self.assertEqual(sum(bool(path["selected_for_asr"]) for path in value["paths"]), 2)

    def test_track_and_bank_permutation_invariant(self) -> None:
        second = np.asarray([0.8, 0.6, 0.0], dtype=np.float32)
        candidates = [_candidate("g0", self.e0, [0, 1]), _candidate("g1", second, [0, 1])]
        first = match_sample(candidates, _bank([self.e0, second]), 2, self.spec)
        permuted = match_sample(list(reversed(candidates)), _bank([second, self.e0]), 2, self.spec)
        self.assertEqual(first, permuted)

    def test_single_window_activity_exception_is_frozen(self) -> None:
        low = match_sample([_candidate("g0", self.e0, [0], activity=0.14)], _bank([self.e0]), 1, self.spec)
        enough = match_sample([_candidate("g0", self.e0, [0], activity=0.15)], _bank([self.e0]), 1, self.spec)
        self.assertFalse(low["modes"]["carrier_only"]["accepted"])
        self.assertTrue(enough["modes"]["carrier_only"]["accepted"])

    def test_recursive_forbidden_key_scan(self) -> None:
        forbidden = {"label", "reference", "speaker"}
        self.assertEqual(_forbidden_hits({"safe": [{"label": 1}]}, forbidden), ["label"])
        self.assertEqual(_forbidden_hits({"carrier_similarity": 0.8}, forbidden), [])


if __name__ == "__main__":
    unittest.main()
