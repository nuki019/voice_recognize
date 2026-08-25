from __future__ import annotations

import numpy as np
import pytest

from src.multitrack_semantic_r3_minimal_causal_experiment import (
    _capacity_limited_embedding_batch,
    _is_cuda_capacity_error,
    paired_cluster_bootstrap,
    pairwise_legacy_gate_flags,
)


def _track(track_id: str, local_id: int, raw_rms: float) -> dict:
    return {
        "track_id": track_id,
        "local_track_id": local_id,
        "technical_valid": True,
        "model_output_unpostscaled_rms": raw_rms,
    }


def test_pairwise_duplicate_deletes_only_unpostscaled_weaker_track() -> None:
    x = np.sin(np.linspace(0.0, 20.0, 32000, dtype=np.float32))
    rows = [_track("t0", 0, 2.0), _track("t1", 1, 0.1)]
    embeddings = {
        "t0": np.asarray([1.0, 0.0], dtype=np.float32),
        "t1": np.asarray([1.0, 0.0], dtype=np.float32),
    }
    flags, qa = pairwise_legacy_gate_flags(
        rows,
        np.stack([x, x]),
        embeddings,
        embeddings,
        {
            "duplicate_wave_cosine_at_least": 0.985,
            "duplicate_embedding_cosine_at_least": 0.98,
            "leakage_raw_rms_ratio_below": 0.08,
            "leakage_wave_cosine_at_least": 0.9,
        },
    )
    assert flags[0] == {"S1_duplicate": False, "S2_leakage": False}
    assert flags[1] == {"S1_duplicate": True, "S2_leakage": False}
    assert qa["weaker_local_track_id"] == 1
    assert qa["unpostscaled_weaker_to_stronger_rms_ratio"] == pytest.approx(0.05)


def test_pairwise_flags_stay_off_when_a_track_is_technically_invalid() -> None:
    rows = [_track("t0", 0, 2.0), _track("t1", 1, 0.1)]
    rows[1]["technical_valid"] = False
    flags, qa = pairwise_legacy_gate_flags(
        rows,
        np.ones((2, 16), dtype=np.float32),
        {"t0": np.asarray([1.0]), "t1": np.asarray([1.0])},
        {"t0": np.asarray([1.0]), "t1": np.asarray([1.0])},
        {},
    )
    assert not any(flags[0].values())
    assert not any(flags[1].values())
    assert qa["weaker_local_track_id"] is None


def test_paired_cluster_bootstrap_is_exact_for_constant_delta() -> None:
    result = paired_cluster_bootstrap(
        [0.25, 0.25, 0.25, 0.25],
        ["s1", "s1", "s2", "s2"],
        resamples=200,
        seed=7,
    )
    assert result["point"] == pytest.approx(0.25)
    assert result["ci95"] == pytest.approx([0.25, 0.25])
    assert result["clusters"] == 2


def test_source_embedding_batch_preserves_proven_padded_frame_budget() -> None:
    batch, budget = _capacity_limited_embedding_batch(
        [34_080, 128_000], nominal_batch=128, reference_frames=32_000
    )
    assert budget == 4_096_000
    assert batch == 32
    assert batch * 128_000 <= budget


@pytest.mark.parametrize(
    "message",
    [
        "CUDA out of memory",
        "cudaErrorMemoryAllocation",
        "GET was unable to find an engine to execute this computation",
    ],
)
def test_cuda_capacity_aliases_trigger_batch_fallback(message: str) -> None:
    assert _is_cuda_capacity_error(RuntimeError(message))
