from __future__ import annotations

import pytest

from src.multitrack_semantic_r3_gate_audit import R3Failure
from src.multitrack_semantic_r3_stage_c_wake_asr import (
    build_wake_tasks,
    is_capacity_error,
    load_spec,
    transcribe_tasks,
    validate_output_rows,
)


def test_spec_freezes_requested_oom_ladder() -> None:
    spec, _, _ = load_spec()
    assert spec["firered"]["oom_batch_ladder"] == [12, 8, 4, 2, 1]
    assert spec["scope"]["role_key_access"] == 0


def test_build_wake_tasks_filters_command_and_rejects_duplicate_ids() -> None:
    rows = [
        {"stream": "wake", "global_track_id": "g0", "item_id": "i0", "wav_path": "a.wav", "wav_sha256": "aa"},
        {"stream": "command", "global_track_id": "g1", "item_id": "i1", "wav_path": "b.wav", "wav_sha256": "bb"},
    ]
    assert [row["global_track_id"] for row in build_wake_tasks(rows, expected=1)] == ["g0"]
    with pytest.raises(R3Failure, match="duplicate"):
        build_wake_tasks([rows[0], rows[0]], expected=2)


def test_capacity_alias_recognizes_runtime_oom() -> None:
    aliases = ["out of memory", "unable to find an engine"]
    assert is_capacity_error(RuntimeError("CUDA out of memory"), aliases)
    assert is_capacity_error(RuntimeError("Unable to find an engine to execute this computation"), aliases)
    assert not is_capacity_error(ValueError("bad path"), aliases)


class _FallbackModel:
    def transcribe(self, ids: list[str], paths: list[str]) -> list[dict[str, str]]:
        assert len(ids) == len(paths)
        if len(ids) == 12:
            raise RuntimeError("CUDA out of memory")
        return [{"text": f"text-{value}"} for value in ids]


def test_transcribe_tasks_downgrades_from_12_to_8_and_keeps_order() -> None:
    tasks = [
        {"global_track_id": f"g{i}", "item_id": f"i{i}", "wav_path": f"{i}.wav", "wav_sha256": "A"}
        for i in range(16)
    ]
    state = {"ladder_index": 0}
    rows, stats = transcribe_tasks(
        _FallbackModel(), tasks, [12, 8, 4, 2, 1], ["out of memory"], state, empty_cache=lambda: None
    )
    assert [row["global_track_id"] for row in rows] == [f"g{i}" for i in range(16)]
    assert stats["capacity_failures_by_batch"] == {"12": 1}
    assert stats["rows_by_batch"] == {"8": 16}
    assert state["ladder_index"] == 1


class _BadSingletonModel:
    def transcribe(self, ids: list[str], paths: list[str]) -> list[dict[str, str]]:
        raise ValueError("bad waveform")


def test_noncapacity_singleton_becomes_auditable_error_row() -> None:
    task = {"global_track_id": "g", "item_id": "i", "wav_path": "a.wav", "wav_sha256": "A"}
    rows, stats = transcribe_tasks(
        _BadSingletonModel(), [task], [12, 8, 4, 2, 1], ["out of memory"], {"ladder_index": 0}, empty_cache=lambda: None
    )
    assert rows[0]["status"] == "error:ValueError"
    assert stats["row_errors"] == {"ValueError": 1}


def test_output_schema_rejects_role_or_label_fields() -> None:
    spec, _, _ = load_spec()
    valid = {
        "global_track_id": "g",
        "item_id": "i",
        "text": "你好",
        "status": "ok",
        "batch_size": 1,
        "latency_ms_amortized": 1.0,
    }
    validate_output_rows([valid], spec)
    with pytest.raises(R3Failure, match="forbidden"):
        validate_output_rows([{**valid, "label": "pos"}], spec)
