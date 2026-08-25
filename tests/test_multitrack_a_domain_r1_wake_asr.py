from __future__ import annotations

import pytest

from src.multitrack_a_domain_r1_wake_asr import (
    _forbidden_hits,
    _load_spec,
    build_tasks,
    validate_output,
)
from src.multitrack_semantic_r3_gate_audit import R3Failure


def test_spec_freezes_batch_ladder_and_label_blindness() -> None:
    spec, _, _ = _load_spec()
    assert spec["firered"]["oom_batch_ladder"] == [12, 8, 4, 2, 1]
    assert spec["execution"]["official_efficiency_batch"] == 1
    assert spec["scope"]["dataset_a_label_access"] == 0


def test_build_tasks_selects_only_wake_and_keeps_order() -> None:
    rows = [
        {"stream": "wake", "global_track_uid": "g0", "sample_id": "s0", "wav_path": "a.wav", "wav_sha256": "AA"},
        {"stream": "command", "global_track_uid": "g1", "sample_id": "s0", "wav_path": "b.wav", "wav_sha256": "BB"},
        {"stream": "wake", "global_track_uid": "g2", "sample_id": "s1", "wav_path": "c.wav", "wav_sha256": "CC"},
    ]
    tasks = build_tasks(rows)
    assert [row["global_track_id"] for row in tasks] == ["g0", "g2"]
    assert [row["item_id"] for row in tasks] == ["s0", "s1"]


def test_build_tasks_rejects_duplicate_uid() -> None:
    row = {"stream": "wake", "global_track_uid": "g0", "sample_id": "s0", "wav_path": "a.wav", "wav_sha256": "AA"}
    with pytest.raises(R3Failure, match="duplicate"):
        build_tasks([row, row])


def test_validate_output_enforces_exact_schema_and_forbidden_scan() -> None:
    spec, _, _ = _load_spec()
    row = {"global_track_id": "g", "item_id": "s", "text": "你好", "status": "ok", "batch_size": 1, "latency_ms_amortized": 1.0}
    validate_output([row], spec)
    with pytest.raises(R3Failure, match="schema"):
        validate_output([{**row, "label": "x"}], spec)


def test_recursive_forbidden_scan() -> None:
    assert _forbidden_hits({"rows": [{"reference": "x"}]}, {"reference"}) == ["reference"]
    assert _forbidden_hits({"rows": [{"text": "x"}]}, {"reference"}) == []
