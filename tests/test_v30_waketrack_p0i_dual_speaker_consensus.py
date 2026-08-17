from __future__ import annotations

import numpy as np
import torch

from src.v30_waketrack_p0i_dual_speaker_consensus import (
    TrackSelector,
    consensus_feature_vector,
    selector_probabilities,
    track_pair_features,
)


def test_track_pair_features_swap_only_swaps_tracks() -> None:
    scores = np.asarray([[[0.8, 0.7], [0.2, 0.3]]], dtype=np.float32)
    original = track_pair_features(scores)
    swapped = track_pair_features(scores[:, ::-1])
    assert original.shape == (1, 2, 4)
    assert np.allclose(original[:, ::-1], swapped)


def test_shared_track_selector_is_permutation_equivariant() -> None:
    torch.manual_seed(7)
    model = TrackSelector(4, 8)
    scores = np.asarray([
        [[[0.8, 0.7], [0.2, 0.3]], [[0.1, 0.4], [0.9, 0.6]], [[0.6, 0.6], [0.3, 0.2]]],
    ], dtype=np.float32)
    features = track_pair_features(scores)
    left = selector_probabilities(model, features, torch.device("cpu"))
    right = selector_probabilities(model, features[:, :, ::-1], torch.device("cpu"))
    assert left.shape == (1, 3, 2)
    assert np.allclose(left[:, :, ::-1], right, atol=1e-7)


def test_consensus_feature_vector_is_track_order_invariant() -> None:
    p0h = np.linspace(-1.0, 1.0, 22, dtype=np.float32)
    eres = np.asarray([[0.8, 0.2], [0.1, 0.7], [0.6, 0.4]], dtype=np.float32)
    campp = np.asarray([[0.7, 0.3], [0.2, 0.8], [0.5, 0.45]], dtype=np.float32)
    probability = np.asarray([[0.9, 0.1], [0.2, 0.8], [0.7, 0.3]], dtype=np.float32)
    left = consensus_feature_vector(p0h, eres, campp, probability)
    right = consensus_feature_vector(p0h, eres[:, ::-1], campp[:, ::-1], probability[:, ::-1])
    assert left.shape == right.shape
    assert np.allclose(left, right, atol=1e-7)
