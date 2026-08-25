from __future__ import annotations

import numpy as np
import pytest

from src.multitrack_semantic_r3_gate_audit import R3Failure
from src.multitrack_semantic_r3_stage_c_gate_trace import (
    _cluster_nodes_cached,
    build_item_index_rows,
    legacy_link_score,
    load_spec,
    mixture_reconstruction_metrics,
    pair_counterfactual,
    validate_output_rows,
)


def _spec() -> dict:
    return load_spec()[0]


def test_item_index_uses_only_neutral_inputs_and_preserves_wake_command_order() -> None:
    neutral = [
        {
            "neutral_id": "n0",
            "wake_audio_path": "wake.wav",
            "wake_audio_sha256": "A",
            "wake_text": "你好",
            "command_audio_path": "command.wav",
            "command_audio_sha256": "B",
        }
    ]
    audio = [
        {"item_id": "i0", "audio_path": "opaque0.wav", "audio_sha256": "A", "sample_rate_hz": 16000, "samples": 10, "duration_seconds": 0.1},
        {"item_id": "i1", "audio_path": "opaque1.wav", "audio_sha256": "B", "sample_rate_hz": 16000, "samples": 20, "duration_seconds": 0.2},
    ]
    rows = build_item_index_rows(neutral, audio)
    assert [(row["item_id"], row["stream"]) for row in rows] == [("i0", "wake"), ("i1", "command")]
    assert all(set(row) == {"case_id", "item_id", "stream", "wake_text", "audio_path", "audio_sha256", "sample_rate_hz", "samples", "duration_seconds"} for row in rows)


def test_item_index_rejects_hash_or_order_drift() -> None:
    neutral = [{"neutral_id": "n", "wake_audio_path": "w", "wake_audio_sha256": "A", "wake_text": "x", "command_audio_path": None, "command_audio_sha256": None}]
    audio = [{"item_id": "i", "audio_path": "x", "audio_sha256": "B", "sample_rate_hz": 16000, "samples": 1, "duration_seconds": 0.1}]
    with pytest.raises(R3Failure, match="order or hash drift"):
        build_item_index_rows(neutral, audio)


def test_least_squares_reconstruction_residual_is_near_zero_for_exact_mix() -> None:
    left = np.linspace(-0.2, 0.2, 1000, dtype=np.float32)
    right = np.sin(np.linspace(0, 12, 1000)).astype(np.float32) * 0.1
    mixture = 0.7 * left - 0.3 * right
    result = mixture_reconstruction_metrics(mixture, left, right)
    assert result["least_squares_relative_residual"] < 1e-6
    assert result["least_squares_gain_left"] == pytest.approx(0.7, abs=1e-5)
    assert result["least_squares_gain_right"] == pytest.approx(-0.3, abs=1e-5)


def test_pair_counterfactual_records_duplicate_without_deleting_in_place() -> None:
    spec = _spec()
    wave = np.linspace(-1.0, 1.0, 320, dtype=np.float32)
    left = {"track_id": "a", "model_output_unpostscaled_rms": 2.0}
    right = {"track_id": "b", "model_output_unpostscaled_rms": 1.0}
    embedding = np.zeros(192, dtype=np.float32)
    embedding[0] = 1.0
    result = pair_counterfactual(left, right, wave, wave, embedding, embedding, embedding, embedding, wave * 2, spec)
    assert result["S1_duplicate_audit_trigger"] is True
    assert result["legacy_weaker_track_id"] == "b"
    assert "keep" not in result


def test_legacy_link_and_cached_clustering_are_deterministic() -> None:
    spec = _spec()
    unit = np.zeros(192, dtype=np.float32)
    unit[0] = 1.0
    nodes = [
        {"track_id": "a0", "window_index": 0, "start_sample": 0, "activity_fraction": 1.0, "campp": unit, "eres": unit},
        {"track_id": "b0", "window_index": 0, "start_sample": 0, "activity_fraction": 1.0, "campp": -unit, "eres": -unit},
        {"track_id": "a1", "window_index": 1, "start_sample": 16000, "activity_fraction": 1.0, "campp": unit, "eres": unit},
        {"track_id": "b1", "window_index": 1, "start_sample": 16000, "activity_fraction": 1.0, "campp": -unit, "eres": -unit},
    ]
    edge_map = {}
    for left in nodes[:2]:
        for right in nodes[2:]:
            score = legacy_link_score(left, right, 1.0 if left["track_id"][0] == right["track_id"][0] else 0.0, float(np.dot(left["campp"], right["campp"])), float(np.dot(left["eres"], right["eres"])), spec["legacy_g0"])
            edge_map[(left["track_id"], right["track_id"])] = {"G0_legacy_link_score": score}
    clusters = _cluster_nodes_cached(nodes, edge_map, spec)
    assert sorted([tuple(node["track_id"] for node in cluster["nodes"]) for cluster in clusters]) == [("a0", "a1"), ("b0", "b1")]


def test_role_blind_output_schema_rejects_label_keys() -> None:
    validate_output_rows([{"item_id": "x", "stream": "wake"}], _spec())
    with pytest.raises(R3Failure, match="forbidden"):
        validate_output_rows([{"item_id": "x", "label": 1}], _spec())
