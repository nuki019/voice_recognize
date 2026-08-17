from __future__ import annotations

import unittest

from src.v33_mbr_rover_existing_predictions import deduplicate, fuse_row, guard_text, mbr_select, rover_select


class V33MbrRoverTests(unittest.TestCase):
    def test_mbr_uses_v5_as_the_fixed_tie_break(self) -> None:
        source, text, risk = mbr_select([("v5", "ab"), ("firered", "axb"), ("paraformer", "acb")])
        self.assertEqual((source, text), ("v5", "ab"))
        self.assertGreaterEqual(risk, 0.0)

    def test_mbr_selects_a_unique_medoid(self) -> None:
        source, text, _ = mbr_select([("v5", "ab"), ("firered", "axb"), ("paraformer", "axc")])
        self.assertEqual((source, text), ("firered", "axb"))

    def test_rover_requires_strict_non_v5_majority(self) -> None:
        self.assertEqual(rover_select([("v5", "abcd"), ("firered", "axcd"), ("paraformer", "axce")]), "axcd")
        self.assertEqual(rover_select([("v5", "ab"), ("firered", "axb")]), "ab")

    def test_duplicate_derived_paths_cannot_add_votes(self) -> None:
        candidates = deduplicate([("v5", "打开空调"), ("firered", "打开空调"), ("v27", "打开空调"), ("v28", "关闭空调")])
        self.assertEqual(candidates, [("v5", "打开空调"), ("v28", "关闭空调")])

    def test_v5_hard_reject_clears_every_fused_output(self) -> None:
        cfg = {"candidate_sets": {"core": ["v5", "firered_clean"], "all_frozen": ["v5", "firered_clean"]}}
        row = {"row_id": "row_00000000", "v5_rejected": True, "v5_text": ""}
        maps = {
            "v5_neutral": {row["row_id"]: row},
            "firered_v27_raw": {row["row_id"]: {"text": "应被清空"}},
            "v28s_rescue_guarded": {row["row_id"]: {"rescue_guarded": "应被清空"}},
            "sensevoice_small": {row["row_id"]: {"text": "应被清空"}},
            "paraformer_large": {row["row_id"]: {"text": "应被清空"}},
            "v32d_all_models": {row["row_id"]: {"v32_v1_best__text": "应被清空", "v32b_epoch20__text": "应被清空", "v32c_epoch07__text": "应被清空", "v32c_epoch08__text": "应被清空"}},
        }
        fused, _ = fuse_row(cfg, maps, row["row_id"])
        self.assertTrue(all(fused[field] == "" for field in (
            "mbr_core_v5_hard_gate_deduplicated", "rover_core_v5_hard_gate_deduplicated",
            "mbr_all_frozen_v5_hard_gate_deduplicated", "rover_all_frozen_v5_hard_gate_deduplicated",
        )))

    def test_guard_is_intrinsic_to_hypothesis(self) -> None:
        self.assertEqual(guard_text("<|zh|>打开空调")[0], "打开空调")
        self.assertIn("repeated", guard_text("哈哈哈哈")[1])


if __name__ == "__main__":
    unittest.main()
