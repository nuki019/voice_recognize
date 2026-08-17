from __future__ import annotations

import numpy as np

from src.v30_waketrack_p0f_mossformer_gray_cascade import (
    derive_features,
    normalize_tracks_batch,
    permutation_equivalence,
)


def test_normalize_tracks_batch_preserves_all_batch_rows() -> None:
    rng = np.random.default_rng(7)
    inputs = rng.normal(size=(3, 1600)).astype(np.float32)
    raw = rng.normal(size=(2, 3, 1600)).astype(np.float32)
    result = normalize_tracks_batch(raw, inputs)
    assert result.shape == (3, 2, 1600)
    rms = np.sqrt(np.mean(result * result, axis=2))
    assert np.all(rms > 0.0)
    assert np.max(np.abs(result)) <= 0.98001


def test_permutation_equivalence_detects_swap() -> None:
    first = np.linspace(-0.2, 0.2, 100, dtype=np.float32)
    second = np.linspace(0.3, -0.1, 100, dtype=np.float32)
    batch = np.stack([first, second])
    single = np.stack([second, first])
    result = permutation_equivalence(batch, single)
    assert result["permutation"] == [1, 0]
    assert result["max_abs"] == 0.0


def test_derive_features_is_track_order_invariant() -> None:
    rng = np.random.default_rng(19)
    enrollment = rng.normal(size=192).astype(np.float32)
    enrollment /= np.linalg.norm(enrollment)
    full = rng.normal(size=(2, 192)).astype(np.float32)
    full /= np.linalg.norm(full, axis=1, keepdims=True)
    windows = rng.normal(size=(2, 8, 192)).astype(np.float32)
    windows /= np.linalg.norm(windows, axis=2, keepdims=True)
    original = {
        "presence_logit": 0.2,
        "activity_max_logit": 0.3,
        "activity_top2_logit": 0.1,
        "cosine_max": 0.4,
        "cosine_top2": 0.35,
    }
    left, selected_left, _ = derive_features(full, windows, enrollment, np.asarray([0.05, 0.04]), original)
    right, selected_right, _ = derive_features(
        full[::-1], windows[::-1], enrollment, np.asarray([0.04, 0.05]), original,
    )
    assert left.shape == (25,)
    assert np.allclose(left, right)
    assert selected_left == 1 - selected_right
