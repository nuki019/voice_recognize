from __future__ import annotations

import numpy as np

from src.multitrack_semantic_r3_stage_c_i1_separation import (
    FORBIDDEN_RAW_FRAGMENTS,
    RAW_FIELDS,
    _opaque_item_id,
    _validate_row,
)


def test_opaque_item_id_is_stable_and_role_blind() -> None:
    first = _opaque_item_id("neutral_a", "A" * 64, 0)
    second = _opaque_item_id("neutral_a", "A" * 64, 0)
    assert first == second
    assert first.startswith("r3i1_")
    assert not any(fragment in first.casefold() for fragment in FORBIDDEN_RAW_FRAGMENTS)


def test_raw_schema_has_no_role_or_label_fields() -> None:
    assert "item_id" in RAW_FIELDS
    # `postscaled` is a registered signal-domain name and contains the
    # substring `pos`; the protocol forbids semantic label fields, not this
    # harmless measurement name.
    forbidden_names = {"split", "reference", "reference_text", "label", "cer", "pos", "neg", "original_id", "condition", "role", "speaker", "target", "interferer", "source", "expected"}
    assert not RAW_FIELDS & forbidden_names


def test_validate_row_accepts_complete_two_track_row(tmp_path) -> None:
    windows = 2
    samples = 32000
    item_id = "r3i1_0123456789ABCDEF01234567"
    tracks = np.zeros((windows, 2, samples), dtype=np.float32)
    tracks[:, 0, 10] = 0.1
    tracks[:, 1, 20] = 0.2
    path = tmp_path / f"{item_id}.npz"
    np.savez(
        path,
        item_id=np.asarray(item_id),
        technical_status=np.asarray("ok"),
        starts=np.asarray([0, 16000], dtype=np.int32),
        tracks_postscaled=tracks,
        raw_rms=np.ones((windows, 2), dtype=np.float32),
        raw_peak=np.ones((windows, 2), dtype=np.float32),
        raw_clip_fraction_cropped=np.zeros((windows, 2), dtype=np.float32),
        raw_clip_fraction_full=np.zeros((windows, 2), dtype=np.float32),
        input_rms=np.ones(windows, dtype=np.float32),
        postscaled_rms=np.ones((windows, 2), dtype=np.float32),
        postscaled_peak=np.ones((windows, 2), dtype=np.float32),
        shared_serialization_gain=np.ones(windows, dtype=np.float32),
        technical_track_valid=np.ones((windows, 2), dtype=np.bool_),
        original_samples=np.asarray(48000, dtype=np.int64),
    )
    result = _validate_row(path, item_id, samples)
    assert result["technical_status"] == "ok"
    assert result["windows"] == windows
