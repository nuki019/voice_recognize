from __future__ import annotations

import unittest

from src.multitrack_a_domain_r2_track_asr import (
    _forbidden_hits,
    _load_spec,
    build_tasks,
    merge_reused_and_new,
)
from src.multitrack_semantic_r3_gate_audit import R3Failure


def _path(uid: str) -> dict:
    return {
        "command_track_uid": uid,
        "wav_path": f"C:/{uid}.wav",
        "wav_sha256": "A" * 64,
    }


class R2IncrementalTrackAsrTests(unittest.TestCase):
    def test_protocol_freezes_incremental_counts(self) -> None:
        spec, _, _ = _load_spec()
        self.assertEqual(spec["execution"]["expected_unique_selected_wavs"], 1446)
        self.assertEqual(spec["execution"]["expected_reused_wavs"], 554)
        self.assertEqual(spec["execution"]["expected_new_wavs"], 892)

    def test_build_tasks_deduplicates_shared_top_path(self) -> None:
        rows = [
            {"sample_id": "s0", "candidates": {"G1": {"accepted": True, "top1": _path("u0"), "top2": None}}},
            {"sample_id": "s0", "candidates": {"G1": {"accepted": True, "top1": _path("u0"), "top2": None}}},
        ]
        tasks = build_tasks(rows, "G1")
        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0]["global_track_id"], "u0")

    def test_rejected_row_cannot_carry_track(self) -> None:
        rows = [{"sample_id": "s0", "candidates": {"G1": {"accepted": False, "top1": _path("u0"), "top2": None}}}]
        with self.assertRaises(R3Failure):
            build_tasks(rows, "G1")

    def test_merge_reused_and_new_preserves_task_order(self) -> None:
        tasks = [
            {"global_track_id": "u0", "item_id": "s0", "wav_path": "0.wav", "wav_sha256": "A" * 64},
            {"global_track_id": "u1", "item_id": "s1", "wav_path": "1.wav", "wav_sha256": "B" * 64},
        ]
        reused = {"u0": {"texts": {"firered": "旧"}, "statuses": {"firered": "ok"}}}
        new = {"u1": {"item_id": "u1", "text": "新", "status": "ok"}}
        rows, reused_count, new_count = merge_reused_and_new(tasks, "firered", reused, new)
        self.assertEqual([row["text"] for row in rows], ["旧", "新"])
        self.assertEqual((reused_count, new_count), (1, 1))

    def test_missing_result_is_hard_failure(self) -> None:
        tasks = [{"global_track_id": "u0", "item_id": "s0", "wav_path": "0.wav", "wav_sha256": "A" * 64}]
        with self.assertRaises(R3Failure):
            merge_reused_and_new(tasks, "firered", {}, {})

    def test_forbidden_scan_is_recursive(self) -> None:
        self.assertEqual(_forbidden_hits({"rows": [{"text": "x"}]}, {"label"}), [])
        self.assertEqual(_forbidden_hits({"rows": [{"label": "x"}]}, {"label"}), ["label"])


if __name__ == "__main__":
    unittest.main()
