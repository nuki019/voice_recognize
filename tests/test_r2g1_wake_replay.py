from __future__ import annotations

import numpy as np

from src.r2g1_wake_replay import (
    _load_row_order,
    aggregate_identity_prototypes,
    build_candidate_trace,
    build_wake_rows,
)


def _unit(value: float) -> np.ndarray:
    vector = np.array([value, 1.0 - value, 0.5], dtype=np.float32)
    return vector / np.linalg.norm(vector)


def test_identity_prototypes_are_grouped_without_role_fields() -> None:
    tracks = [
        {"track_id": "t0", "relative_activity_fraction": 0.8, "active_seconds": 0.4, "technical_valid": True},
        {"track_id": "t1", "relative_activity_fraction": 0.6, "active_seconds": 0.3, "technical_valid": True},
    ]
    assignments = [
        {"sample_id": "s0", "global_identity_id": "g0", "track_id": "t0"},
        {"sample_id": "s0", "global_identity_id": "g0", "track_id": "t1"},
    ]
    result = aggregate_identity_prototypes(
        assignments,
        tracks,
        {"t0": _unit(1.0), "t1": _unit(0.9)},
        {"t0": _unit(1.0), "t1": _unit(0.9)},
    )
    row = result[("s0", "g0")]
    assert row["node_count"] == 2
    assert row["path_integrity"] is True
    assert np.isclose(np.linalg.norm(row["campp"]), 1.0)
    assert "label" not in row and "reference" not in row


def test_bank_rows_join_to_prototypes_and_trace_is_label_free() -> None:
    bank = [{
        "sample_id": "s0",
        "candidate": "W0_current_2s",
        "carriers": [{"global_identity_id": "g0", "token_coverage": 1.0, "active_seconds": 0.5}],
        "other_bank": [],
    }]
    prototypes = {("s0", "g0"): {
        "global_identity_id": "g0", "campp": _unit(1.0), "eres": _unit(1.0),
        "node_count": 1, "active_seconds": 0.5, "activity_fraction": 0.8,
        "path_integrity": True, "empty_track": False, "technical_valid": True,
        "technical_status": "ok",
    }}
    wake = build_wake_rows("W0_current_2s", bank, prototypes, {"s0": "唤醒词"})
    assert len(wake["s0"]) == 1
    row_order = [{"row_id": f"row_{index:08d}", "sample_id": f"s{index}"} for index in range(1838)]
    wake_by_sample = {f"s{index}": wake["s0"] for index in range(1838)}
    command_by_sample = {f"s{index}": [{
        "global_track_uid": "c0", "association_track_id": "c0", "campp": _unit(1.0), "eres": _unit(1.0),
        "support_ok": True, "wav_path": "c0.wav", "wav_sha256": "A" * 64,
        "node_count": 1, "window_coverage": 1.0, "longest_adjacent_windows": 1,
        "switch_count": 0, "path_integrity": True,
    }] for index in range(1838)}
    trace = build_candidate_trace(
        "W0_current_2s",
        row_order,
        wake_by_sample,
        command_by_sample,
        {"recipe": {"carrier_policy": "any_wake", "fusion": "mean"}},
        None,
        {"gate": {"top1_top2_score_margin": 0.05}},
    )
    assert len(trace) == 1838
    assert trace[0]["row_id"] == "row_00000000"
    assert "reference" not in trace[0]


def test_default_row_order_uses_frozen_row_map() -> None:
    neutral = [{"sample_id": f"s{index}"} for index in range(1838)]
    # Deliberately reverse the neutral-manifest order relative to the frozen
    # hypothesis row IDs.  The replay must follow row_map, not enumeration.
    neutral.reverse()
    row_map = {f"s{index}": f"row_{index:08d}" for index in range(1838)}
    rows = _load_row_order({}, {}, {"neutral": neutral, "row_map": row_map})
    assert rows[0] == {"row_id": "row_00000000", "sample_id": "s0"}
    assert rows[-1] == {"row_id": "row_00001837", "sample_id": "s1837"}
