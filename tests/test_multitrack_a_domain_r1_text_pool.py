from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

from src.multitrack_a_domain_r1_text_pool import (
    _candidate,
    _forbidden_hits,
    build_candidates,
    build_row,
    cluster_candidates,
    sample_id_from_pair,
)


ROOT = Path(__file__).resolve().parents[1]


def _spec() -> dict:
    return json.loads((ROOT / "configs" / "multitrack_a_domain_r1_text_pool.json").read_text(encoding="utf-8"))


def _track_cache(uid: str = "g0") -> dict:
    return {
        "global_track_id": uid,
        "item_id": "a1_demo",
        "statuses": {"firered": "ok", "sensevoice": "ok", "paraformer": "ok"},
        "texts": {
            "firered": "把灯打开",
            "sensevoice": "把灯打开。",
            "paraformer": "打开灯",
        },
    }


def _accepted_mode(*, top2: bool = False) -> dict:
    result = {
        "accepted": True,
        "ambiguous": top2,
        "path_margin": 0.1 if not top2 else 0.01,
        "top1": {"global_track_uid": "g0"},
        "top2": {"global_track_uid": "g1"} if top2 else None,
    }
    return result


class TestADomainTextPool(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = _spec()

    def test_sample_id_uses_registered_pair_hash_rule(self) -> None:
        row = {"wake_sha256": "A" * 64, "command_sha256": "B" * 64}
        expected = hashlib.sha256((("A" * 64) + "\x1f" + ("B" * 64)).encode()).hexdigest().upper()
        self.assertEqual(sample_id_from_pair(row), "a1_" + expected[:24])

    def test_acoustic_rejection_blocks_raw_and_track_candidates(self) -> None:
        raw = {"v5": "开灯", "firered_raw": "开灯", "sensevoice_small": "开灯", "paraformer_large": "开灯"}
        self.assertEqual(build_candidates(self.spec, {"accepted": False}, raw, {}, "track"), [])
        self.assertEqual(build_candidates(self.spec, {"accepted": False}, raw, {}, "full"), [])

    def test_track_and_full_pool_membership(self) -> None:
        raw = {"v5": "开灯", "firered_raw": "开灯", "sensevoice_small": "开灯。", "paraformer_large": "打开灯"}
        caches = {"g0": _track_cache()}
        track = build_candidates(self.spec, _accepted_mode(), raw, caches, "track")
        full = build_candidates(self.spec, _accepted_mode(), raw, caches, "full")
        self.assertEqual(len(track), 3)
        self.assertEqual(len(full), 7)
        self.assertEqual({row["origin"] for row in track}, {
            "track_firered_top1", "track_sensevoice_top1", "track_paraformer_top1",
        })
        self.assertTrue({"v5", "raw_firered", "raw_sensevoice", "raw_paraformer"}.issubset(
            {row["origin"] for row in full}
        ))

    def test_true_top2_adds_three_independent_track_hypotheses(self) -> None:
        raw = {"v5": "", "firered_raw": "", "sensevoice_small": "", "paraformer_large": ""}
        caches = {"g0": _track_cache("g0"), "g1": _track_cache("g1")}
        candidates = build_candidates(self.spec, _accepted_mode(top2=True), raw, caches, "track")
        self.assertEqual(len(candidates), 6)
        self.assertEqual(sum(row["path_rank"] == 2 for row in candidates), 3)

    def test_exact_merge_counts_families_not_duplicate_routes(self) -> None:
        candidates = [
            _candidate(self.spec, "track_firered_top1", "打开空调", "ok", path_rank=1, track_uid="g0"),
            _candidate(self.spec, "raw_firered", "打开空调", "ok"),
            _candidate(self.spec, "track_sensevoice_top1", "打开空调。", "ok", path_rank=1, track_uid="g0"),
        ]
        result = cluster_candidates(self.spec, "row_00000000", "carrier_only", "full", candidates)
        self.assertEqual(len(result["clusters"]), 1)
        self.assertEqual(result["clusters"][0]["family_support"], 2)
        self.assertEqual(result["clusters"][0]["member_count"], 3)

    def test_number_negation_and_opposite_action_do_not_overlap_merge(self) -> None:
        examples = [
            ("把温度调到二十二度", "把温度调到二十三度"),
            ("打开空调", "不要打开空调"),
            ("把灯打开", "把灯关闭"),
        ]
        for index, (left, right) in enumerate(examples):
            with self.subTest(index=index):
                candidates = [
                    _candidate(self.spec, "track_firered_top1", left, "ok", path_rank=1, track_uid="g0"),
                    _candidate(self.spec, "track_sensevoice_top1", right, "ok", path_rank=1, track_uid="g0"),
                ]
                result = cluster_candidates(self.spec, f"row_{index:08d}", "carrier_only", "track", candidates)
                self.assertEqual(len(result["clusters"]), 2)

    def test_short_text_only_exact_merges(self) -> None:
        candidates = [
            _candidate(self.spec, "track_firered_top1", "开灯", "ok", path_rank=1, track_uid="g0"),
            _candidate(self.spec, "track_sensevoice_top1", "开灯啊", "ok", path_rank=1, track_uid="g0"),
        ]
        result = cluster_candidates(self.spec, "row_00000000", "carrier_only", "track", candidates)
        self.assertEqual(len(result["clusters"]), 2)

    def test_high_overlap_complete_representative_is_deterministic(self) -> None:
        candidates = [
            _candidate(self.spec, "track_firered_top1", "请把客厅灯打开", "ok", path_rank=1, track_uid="g0"),
            _candidate(self.spec, "track_sensevoice_top1", "请把客厅的灯打开。", "ok", path_rank=1, track_uid="g0"),
        ]
        forward = cluster_candidates(self.spec, "row_00000000", "carrier_only", "track", candidates)
        reverse = cluster_candidates(self.spec, "row_00000000", "carrier_only", "track", list(reversed(candidates)))
        self.assertEqual(forward, reverse)
        self.assertTrue(all(row["candidate_id"].startswith("cand_") for row in forward["representatives"]))

    def test_guarded_invalid_output_does_not_enter_representatives(self) -> None:
        candidates = [
            _candidate(self.spec, "track_firered_top1", "<|zh|>", "ok", path_rank=1, track_uid="g0"),
            _candidate(self.spec, "track_sensevoice_top1", "开灯", "ok", path_rank=1, track_uid="g0"),
        ]
        result = cluster_candidates(self.spec, "row_00000000", "carrier_only", "track", candidates)
        self.assertEqual(len(result["guarded_out"]), 1)
        self.assertEqual(result["fixed"]["content"], "开灯")

    def test_build_row_keeps_both_acoustic_modes_independent(self) -> None:
        raw = {
            "v5": "开灯", "firered_raw": "打开灯", "sensevoice_small": "开灯。", "paraformer_large": "开 灯",
        }
        selection = {
            "sample_id": "a1_demo",
            "technical_failure": False,
            "modes": {
                "carrier_only": _accepted_mode(),
                "carrier_minus_other": {"accepted": False, "ambiguous": False, "path_margin": None, "top1": None, "top2": None},
            },
        }
        row = build_row(
            self.spec, "row_00000000", "a1_demo", {"row_id": "row_00000000", "candidates": raw},
            selection, {"g0": _track_cache()},
        )
        self.assertTrue(row["modes"]["carrier_only"]["acoustic_accepted"])
        self.assertFalse(row["modes"]["carrier_minus_other"]["acoustic_accepted"])
        self.assertNotEqual(row["modes"]["carrier_only"]["pools"]["full"]["fixed"]["content"], "")
        self.assertEqual(row["modes"]["carrier_minus_other"]["pools"]["full"]["fixed"]["content"], "")

    def test_recursive_forbidden_key_scan(self) -> None:
        forbidden = {"label", "reference", "speaker", "source"}
        self.assertEqual(_forbidden_hits({"safe": [{"label": 1}]}, forbidden), ["label"])
        self.assertEqual(_forbidden_hits({"origins": ["raw_firered"]}, forbidden), [])


if __name__ == "__main__":
    unittest.main()
