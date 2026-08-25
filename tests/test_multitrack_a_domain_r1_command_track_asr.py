from __future__ import annotations

import json
import unittest
from pathlib import Path

from src.multitrack_a_domain_r1_command_track_asr import (
    _forbidden_hits,
    _load_spec,
    _validate_core_rows,
    build_tasks,
)
from src.multitrack_semantic_r3_gate_audit import R3Failure


ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = ROOT / "configs" / "multitrack_a_domain_r1_command_track_asr.json"


def _path(uid: str, wav: str | None = None) -> dict:
    return {
        "global_track_uid": uid,
        "wav_path": wav or f"{uid}.wav",
        "wav_sha256": uid.upper(),
    }


def _selection() -> list[dict]:
    return [
        {
            "sample_id": "s0",
            "technical_failure": False,
            "modes": {
                "carrier_only": {"accepted": True, "ambiguous": True, "path_margin": 0.01, "top1": _path("g0"), "top2": _path("g1")},
                "carrier_minus_other": {"accepted": True, "ambiguous": False, "path_margin": None, "top1": _path("g0"), "top2": None},
            },
        },
        {
            "sample_id": "s1",
            "technical_failure": False,
            "modes": {
                "carrier_only": {"accepted": True, "ambiguous": False, "path_margin": None, "top1": _path("g2"), "top2": None},
                "carrier_minus_other": {"accepted": False, "ambiguous": False, "path_margin": None, "top1": None, "top2": None},
            },
        },
    ]


class TestCommandTrackAsr(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
        self.modes = list(self.spec["execution"]["mode_priority"])

    def test_protocol_loads_with_frozen_engine_set(self) -> None:
        spec, path, digest = _load_spec(SPEC_PATH)
        self.assertEqual(path, SPEC_PATH.resolve())
        self.assertEqual(spec["execution"]["engines"], ["firered", "sensevoice", "paraformer"])
        self.assertEqual(len(digest), 64)

    def test_build_tasks_deduplicates_across_modes(self) -> None:
        tasks = build_tasks(_selection(), self.modes)
        self.assertEqual([row["global_track_id"] for row in tasks], ["g0", "g1", "g2"])
        self.assertEqual([row["item_id"] for row in tasks], ["s0", "s0", "s1"])

    def test_build_tasks_is_deterministic(self) -> None:
        first = build_tasks(_selection(), self.modes)
        second = build_tasks(_selection(), self.modes)
        self.assertEqual(first, second)

    def test_duplicate_uid_lineage_drift_is_rejected(self) -> None:
        rows = _selection()
        rows[0]["modes"]["carrier_minus_other"]["top1"] = _path("g0", "different.wav")
        with self.assertRaises(R3Failure):
            build_tasks(rows, self.modes)

    def test_mode_schema_drift_is_rejected(self) -> None:
        rows = _selection()
        rows[0]["modes"].pop("carrier_minus_other")
        with self.assertRaises(R3Failure):
            build_tasks(rows, self.modes)

    def test_core_output_schema_and_order(self) -> None:
        tasks = build_tasks(_selection(), self.modes)
        rows = [{"item_id": task["global_track_id"], "text": "打开灯", "status": "ok"} for task in tasks]
        _validate_core_rows(rows, tasks, self.spec)
        rows[0]["item_id"] = "wrong"
        with self.assertRaises(R3Failure):
            _validate_core_rows(rows, tasks, self.spec)

    def test_core_output_forbidden_field_is_rejected(self) -> None:
        tasks = build_tasks(_selection(), self.modes)
        rows = [{"item_id": task["global_track_id"], "text": "", "status": "ok"} for task in tasks]
        rows[0]["label"] = "x"
        with self.assertRaises(R3Failure):
            _validate_core_rows(rows, tasks, self.spec)

    def test_recursive_forbidden_scan(self) -> None:
        self.assertEqual(_forbidden_hits({"safe": [{"reference": "x"}]}, {"reference"}), ["reference"])
        self.assertEqual(_forbidden_hits({"texts": {"firered": "x"}}, {"reference"}), [])


if __name__ == "__main__":
    unittest.main()
