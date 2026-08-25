from __future__ import annotations

import unittest

from src.multitrack_a_domain_r2_text_pool import (
    _fixed_candidates,
    _forbidden_hits,
    _load_spec,
    gate_mode,
)
from src.multitrack_semantic_r3_gate_audit import R3Failure


def _path(uid: str, score: float) -> dict:
    return {"command_track_uid": uid, "score": score, "wav_path": f"{uid}.wav", "wav_sha256": "A" * 64}


class R2TextPoolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.spec, _, _ = _load_spec()

    def test_candidate_matrix_has_eight_fixed_and_four_qwen(self) -> None:
        self.assertEqual(len(_fixed_candidates(self.spec)), 8)
        qwen = [name for name, info in self.spec["candidate_matrix"].items() if info["stage"] == "qwen_scaffold"]
        self.assertEqual(len(qwen), 4)

    def test_gate_path_uid_conversion(self) -> None:
        value = gate_mode({"accepted": True, "top1": _path("u0", 0.5), "top2": _path("u1", 0.48)})
        self.assertEqual(value["top1"]["global_track_uid"], "u0")
        self.assertEqual(value["top2"]["global_track_uid"], "u1")
        self.assertTrue(value["ambiguous"])
        self.assertAlmostEqual(value["path_margin"], 0.02)

    def test_rejected_gate_is_empty(self) -> None:
        value = gate_mode({"accepted": False, "top1": None, "top2": None})
        self.assertFalse(value["accepted"])
        self.assertIsNone(value["top1"])

    def test_rejected_gate_cannot_carry_path(self) -> None:
        with self.assertRaises(R3Failure):
            gate_mode({"accepted": False, "top1": _path("u0", 0.5), "top2": None})

    def test_accepted_gate_requires_top1(self) -> None:
        with self.assertRaises(R3Failure):
            gate_mode({"accepted": True, "top1": None, "top2": None})

    def test_recursive_forbidden_scan(self) -> None:
        self.assertEqual(_forbidden_hits({"gates": [{"score": 0.5}]}, {"label"}), [])
        self.assertEqual(_forbidden_hits({"gates": [{"label": "x"}]}, {"label"}), ["label"])


if __name__ == "__main__":
    unittest.main()
