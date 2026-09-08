from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.multitrack_semantic_r3_gate_audit import R3Failure
from src.r2g1_wake_multiscale_window import (
    _forbidden_hits,
    _load_spec,
    associate_tracks,
    build_enrollment_banks,
    capacity_markers,
    _candidate_evidence,
    generate_window_specs,
    load_checkpoint,
    materialize_window,
    raw_relative_recover,
    shared_peak_scale,
    synthetic_smoke,
    valid_region_mask,
    write_checkpoint,
    write_receipt_once,
    _track_npz_valid,
)


def test_protocol_freezes_scales_and_scope() -> None:
    spec, _, _ = _load_spec()
    assert spec["scope"]["dataset_a_label_access"] == 0
    assert spec["audio"]["backend_window_samples"] == 32000
    assert spec["audio"]["scales"]["short_1s"] == {"logical_window_samples": 16000, "hop_samples": 8000}
    assert spec["identity"]["global_identity_limit"] == 4


@pytest.mark.parametrize(
    ("total", "logical", "hop", "expected"),
    [
        (0, 16000, 8000, [0]),
        (15999, 16000, 8000, [0]),
        (16000, 16000, 8000, [0]),
        (17000, 16000, 8000, [0, 1000]),
        (32000, 32000, 16000, [0]),
        (50000, 32000, 16000, [0, 16000, 18000]),
    ],
)
def test_window_starts_are_deterministic_and_include_tail(total: int, logical: int, hop: int, expected: list[int]) -> None:
    rows = generate_window_specs("opaque", total, "short_1s" if logical == 16000 else "long_2s")
    assert [int(row["start_sample"]) for row in rows] == expected
    assert rows[0]["start_sample"] == 0
    assert all(int(row["valid_samples"]) <= int(row["logical_samples"]) for row in rows)


def test_window_materialization_masks_right_padding() -> None:
    audio = np.arange(17000, dtype=np.float32)
    rows = generate_window_specs("opaque", audio.size, "short_1s")
    extracted, mask = materialize_window(audio, rows[-1])
    assert extracted.shape == (32000,)
    assert int(mask.sum()) == 16000
    assert np.array_equal(extracted[:16000], audio[1000:17000])
    assert np.all(extracted[16000:] == 0.0)


def test_valid_mask_rejects_geometry_drift() -> None:
    assert valid_region_mask(3, 5, 8).tolist() == [True, True, True, False, False, False, False, False]
    with pytest.raises(R3Failure, match="geometry"):
        valid_region_mask(6, 5, 8)


def test_raw_relative_and_shared_pair_gain_preserve_pair_ratio() -> None:
    raw = np.array([[0.2, -0.2, 0.2, -0.2], [0.02, -0.02, 0.02, -0.02]], dtype=np.float32)
    raw_rms = np.sqrt(np.mean(raw * raw, axis=1))
    post = raw / raw_rms[:, None] * np.array([0.05, 0.10], dtype=np.float32)[:, None]
    post_rms = np.sqrt(np.mean(post * post, axis=1))
    recovered = raw_relative_recover(post, raw_rms, post_rms)
    assert np.allclose(recovered, raw, atol=2e-6)
    scaled, gain = shared_peak_scale(recovered, 0.1)
    assert gain == pytest.approx(0.5)
    before = np.sqrt(np.mean(recovered * recovered, axis=1))
    after = np.sqrt(np.mean(scaled * scaled, axis=1))
    assert after[1] / after[0] == pytest.approx(before[1] / before[0])


def _node(window: int, marker: str, vector: list[float]) -> dict:
    return {
        "scale": "short_1s",
        "window_index": window,
        "start_sample": window * 8000,
        "wav_sha256": marker,
        "campp": np.asarray(vector, dtype=np.float32),
        "eres": np.asarray(vector, dtype=np.float32),
        "active": True,
        "technical_valid": True,
    }


def test_association_is_permutation_invariant_and_capacity_marked() -> None:
    nodes = [_node(0, "a0", [1.0, 0.0]), _node(1, "a1", [1.0, 0.0]), _node(1, "b1", [0.0, 1.0])]
    first = associate_tracks(nodes)
    second = associate_tracks(list(reversed(nodes)))
    first_groups = sorted(sorted(row["node"]["wav_sha256"] for row in first["assignments"] if row["global_identity_id"] == identity["global_identity_id"]) for identity in first["identities"])
    second_groups = sorted(sorted(row["node"]["wav_sha256"] for row in second["assignments"] if row["global_identity_id"] == identity["global_identity_id"]) for identity in second["identities"])
    assert first_groups == second_groups
    assert first["global_identity_count"] == 2
    markers = capacity_markers(nodes + [_node(1, "c1", [0.5, 0.5])])
    assert markers == [{"scale": "short_1s", "window_index": 1, "marker": "LOCAL_SOURCE_CAPACITY_EXCEEDED", "active_local_tracks": 3, "local_track_limit": 2}]


def test_enrollment_bank_is_label_blind_and_retains_top2_on_close_margin() -> None:
    identities = [
        {"global_identity_id": "g0", "token_coverage": 1.0, "ctc_confidence": 0.9, "stability": 0.9, "active_seconds": 1.0},
        {"global_identity_id": "g1", "token_coverage": 0.9, "ctc_confidence": 0.9, "stability": 0.9, "active_seconds": 1.0},
        {"global_identity_id": "g2", "token_coverage": 0.0, "ctc_confidence": 0.0, "stability": 0.9, "active_seconds": 1.0},
    ]
    result = build_enrollment_banks(identities)
    assert [row["global_identity_id"] for row in result["carriers"]] == ["g0", "g1"]
    assert [row["global_identity_id"] for row in result["other_bank"]] == ["g2"]
    assert not _forbidden_hits(result, {"label", "cer", "pos", "neg", "reference"})


def test_sensitivity_candidate_requires_long_and_sensitivity_scales() -> None:
    assignments = [
        {"sample_id": "a", "global_identity_id": "g0", "scale": "long_2s"},
        {"sample_id": "a", "global_identity_id": "g0", "scale": "sensitivity_08s"},
        {"sample_id": "a", "global_identity_id": "g1", "scale": "long_2s"},
        {"sample_id": "a", "global_identity_id": "g2", "scale": "short_1s"},
    ]
    evidence = [
        {"sample_id": "a", "global_identity_id": "g0", "token_coverage": 1.0},
        {"sample_id": "a", "global_identity_id": "g1", "token_coverage": 0.5},
        {"sample_id": "a", "global_identity_id": "g2", "token_coverage": 0.2},
    ]
    selected = _candidate_evidence(evidence, assignments, "long_sensitivity")
    assert [row["global_identity_id"] for row in selected["a"]] == ["g0"]


def test_atomic_checkpoint_and_receipt_replay(tmp_path: Path) -> None:
    checkpoint = tmp_path / "progress.json"
    payload = {"schema_version": 1, "protocol_sha256": "A" * 64, "completed_windows": 1, "total_windows": 2}
    write_checkpoint(checkpoint, payload)
    write_checkpoint(checkpoint, {**payload, "completed_windows": 2})
    assert load_checkpoint(checkpoint, protocol_sha256="A" * 64)["completed_windows"] == 2
    receipt = tmp_path / "receipt.json"
    value = {"schema_version": 1, "status": "PASS", "role_key_access": 0}
    write_receipt_once(receipt, value)
    write_receipt_once(receipt, value)
    with pytest.raises(R3Failure, match="immutable receipt"):
        write_receipt_once(receipt, {**value, "status": "CHANGED"})


def test_resume_npz_validation_accepts_optional_quality_fields(tmp_path: Path) -> None:
    path = tmp_path / "track.npz"
    np.savez_compressed(
        path,
        tracks_postscaled=np.zeros((2, 32000), dtype=np.float32),
        tracks_raw_relative=np.zeros((2, 32000), dtype=np.float32),
        tracks_shared_scaled=np.ones((2, 32000), dtype=np.float32),
        raw_rms=np.ones(2, dtype=np.float32),
        postscaled_rms=np.ones(2, dtype=np.float32),
        shared_gain=np.asarray(1.0, dtype=np.float32),
        valid_samples=np.asarray(16000, dtype=np.int32),
        logical_samples=np.asarray(16000, dtype=np.int32),
        technical_valid=np.asarray(True, dtype=np.bool_),
    )
    assert _track_npz_valid(path)


def test_forbidden_scan_and_smoke_are_json_safe() -> None:
    assert _forbidden_hits({"nested": [{"Reference": "x"}]}, {"reference"}) == {"Reference"}
    result = synthetic_smoke()
    json.dumps(result, allow_nan=False)
    assert result["dataset_a_label_access"] == 0
