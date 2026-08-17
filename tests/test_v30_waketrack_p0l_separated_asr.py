from __future__ import annotations

import numpy as np

from src.v30_waketrack_p0l_separated_asr import (
    crossfade_window,
    guarded_text,
    reconstruct_track,
)


def test_crossfade_windows_are_complementary() -> None:
    first = crossfade_window(0, 3, 32000, 20000)
    middle = crossfade_window(1, 3, 32000, 20000)
    np.testing.assert_allclose(first[-12000:] + middle[:12000], 1.0, atol=2e-6)


def test_reconstruction_follows_per_chunk_selected_track() -> None:
    tracks = np.zeros((3, 2, 32000), dtype=np.float32)
    tracks[:, 0, :] = 0.1
    tracks[:, 1, :] = -0.2
    output = reconstruct_track(tracks, np.asarray([0, 1, 0]), [0, 20000, 40000], 72000, 0.95)
    assert output.shape == (72000,)
    assert np.isfinite(output).all()
    assert np.allclose(output[:10000], 0.1)
    assert np.allclose(output[34000:38000], -0.2)
    assert np.allclose(output[-10000:], 0.1)


def test_guard_rejects_empty_and_repetition() -> None:
    assert guarded_text("")[1:] == (False, "empty")
    assert guarded_text("关闭关闭关闭")[1:] == (False, "repetition")
    assert guarded_text("把温度调到十九度")[1] is True
