from __future__ import annotations

import numpy as np
import pytest

from src.multitrack_a_domain_r1_global_tracks import (
    _forbidden_hits,
    _global_uid,
    _load_spec,
    overlap_add,
)
from src.multitrack_semantic_r3_gate_audit import R3Failure


def test_spec_freezes_exact_length_zero_gap_and_label_blindness() -> None:
    spec, _, _ = _load_spec()
    assert spec["audio"]["output_length"] == "exact_original_samples"
    assert spec["audio"]["gap_fill"] == "zero"
    assert spec["scope"]["dataset_a_label_access"] == 0


def test_overlap_add_crossfades_and_preserves_exact_length() -> None:
    left = np.ones(32000, dtype=np.float32) * 0.1
    right = np.ones(32000, dtype=np.float32) * 0.2
    output, detail = overlap_add([left, right], [0, 16000], 48000, 0.98)
    assert output.shape == (48000,)
    assert np.isfinite(output).all()
    assert detail["covered_samples"] == 48000
    assert np.max(np.abs(output)) <= 0.2 + 1e-6


def test_overlap_add_fills_unselected_gap_with_zero() -> None:
    wave = np.ones(32000, dtype=np.float32) * 0.1
    output, _ = overlap_add([wave, wave], [0, 40000], 72000, 0.98)
    assert np.all(output[32000:40000] == 0.0)


def test_overlap_add_applies_one_global_peak_gain() -> None:
    wave = np.ones(32000, dtype=np.float32) * 2.0
    output, detail = overlap_add([wave], [0], 32000, 0.98)
    assert np.max(np.abs(output)) == pytest.approx(0.98, abs=1e-6)
    assert detail["peak_gain"] == pytest.approx(0.49, abs=1e-6)


def test_overlap_add_rejects_nonfinite_or_empty_contract() -> None:
    with pytest.raises(R3Failure):
        overlap_add([], [], 32000, 0.98)
    with pytest.raises(R3Failure):
        overlap_add([np.asarray([np.nan], dtype=np.float32)], [0], 1, 0.98)


def test_global_uid_is_opaque_stable_and_track_specific() -> None:
    row = {"sample_id": "opaque", "stream": "wake", "global_track_id": "g000"}
    assert _global_uid(row) == _global_uid(dict(row))
    assert _global_uid(row) != _global_uid({**row, "global_track_id": "g001"})
    assert _global_uid(row).startswith("a1g_")


def test_forbidden_scan_is_recursive() -> None:
    assert _forbidden_hits({"x": [{"label": "bad"}]}, {"label"}) == ["label"]
    assert _forbidden_hits({"sample_id": "opaque"}, {"label"}) == []
