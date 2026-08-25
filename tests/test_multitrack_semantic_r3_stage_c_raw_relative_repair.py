from __future__ import annotations

import numpy as np

from src.multitrack_semantic_r3_stage_c_raw_relative_repair import (
    activity_statistics,
    pair_shared_peak_scale,
    recover_raw_relative,
)


def test_recover_raw_relative_restores_per_track_rms() -> None:
    rng = np.random.default_rng(20260824)
    raw = rng.normal(0.0, 1.0, size=(3, 2, 128)).astype(np.float32)
    raw[:, 1] *= 0.01
    raw_rms = np.sqrt(np.mean(raw * raw, axis=2))
    post = raw / raw_rms[:, :, None] * 0.05
    post_rms = np.sqrt(np.mean(post * post, axis=2))
    recovered, scales, error = recover_raw_relative(post, raw_rms, post_rms)
    assert scales.shape == (3, 2)
    assert error <= 2e-6
    assert np.max(np.abs(np.sqrt(np.mean(recovered * recovered, axis=2)) - raw_rms)) <= 2e-6


def test_shared_peak_scale_preserves_pair_ratio() -> None:
    pair = np.zeros((2, 32), dtype=np.float32)
    pair[0, 0] = 2.0
    pair[1, 0] = 0.02
    before = np.sqrt(np.mean(pair * pair, axis=1))
    scaled, gain = pair_shared_peak_scale(pair, 0.95)
    after = np.sqrt(np.mean(scaled * scaled, axis=1))
    assert gain == 0.475
    assert np.isclose(after[1] / after[0], before[1] / before[0])


def test_relative_activity_has_no_absolute_floor() -> None:
    audio = np.zeros(800, dtype=np.float32)
    audio[::2] = 1e-4
    fraction, seconds, threshold = activity_statistics(audio, 400, 0.2, 0.0)
    assert fraction > 0.0
    assert seconds > 0.0
    assert threshold > 0.0


def test_recovery_rejects_nonpositive_rms() -> None:
    tracks = np.ones((1, 2, 8), dtype=np.float32)
    try:
        recover_raw_relative(tracks, np.ones((1, 2)), np.zeros((1, 2)))
    except Exception as error:  # noqa: BLE001
        assert "nonpositive" in str(error)
    else:
        raise AssertionError("nonpositive postscaled RMS must fail")
