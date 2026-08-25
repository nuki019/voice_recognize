from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.multitrack_semantic_r3_gate_audit import sha256_file
from src.multitrack_semantic_r3_stage_c import (
    R3Failure,
    audio_rms,
    ctc_token_runs,
    earliest_phrase_token_span,
    exact_tail_head_overlap_offset,
    load_spec,
    materialize_recipe_row,
    mix_at_sir,
    mix_components,
    project_frame_span_to_samples,
    projection_items,
    subsequence_starts,
    validate_neutral_row,
)


def _write_source(path: Path, audio: np.ndarray, sample_rate: int = 16000) -> dict[str, object]:
    sf.write(path, np.asarray(audio, dtype=np.float32), sample_rate, subtype="PCM_16")
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "speaker_id": "S0001",
        "text": "这是测试语音内容",
    }


def test_ctc_token_runs_preserves_repeated_tokens_separated_by_blank() -> None:
    alignment = [0, 5, 5, 0, 5, 0, 8, 8, 0]
    assert ctc_token_runs(alignment) == [
        {"token_id": 5, "frame_start": 1, "frame_end": 3},
        {"token_id": 5, "frame_start": 4, "frame_end": 5},
        {"token_id": 8, "frame_start": 6, "frame_end": 8},
    ]


def test_earliest_phrase_span_is_deterministic_for_repeated_phrase() -> None:
    assert subsequence_starts([1, 2, 3, 2, 3, 4], [2, 3]) == [1, 3]
    assert earliest_phrase_token_span([1, 2, 3, 2, 3, 4], [2, 3]) == (1, 3, 2)
    with pytest.raises(R3Failure):
        earliest_phrase_token_span([1, 2, 3], [8])


def test_direct_frame_projection_has_no_boundary_clip() -> None:
    assert project_frame_span_to_samples(2, 5, 10, 16000) == (3200, 8000)
    with pytest.raises(R3Failure):
        project_frame_span_to_samples(5, 5, 10, 16000)


@pytest.mark.parametrize(
    ("target", "interferer", "fraction", "expected_offset", "expected_overlap"),
    [(100, 80, 1.0, 20, 80), (100, 80, 0.5, 60, 40), (60, 100, 1.0, 0, 60), (60, 100, 0.5, 30, 30)],
)
def test_exact_tail_head_overlap_offset(
    target: int, interferer: int, fraction: float, expected_offset: int, expected_overlap: int
) -> None:
    offset = exact_tail_head_overlap_offset(target, interferer, fraction)
    overlap = min(target, offset + interferer) - offset
    assert offset == expected_offset
    assert overlap == expected_overlap


def test_mix_at_sir_hits_requested_active_rms_ratio() -> None:
    target = np.full(1600, 0.1, dtype=np.float32)
    interferer = np.full(800, 0.02, dtype=np.float32)
    output, trace = mix_at_sir(target, interferer, 5.0, 400, 0.95, 1e-8, "target", "interferer")
    assert output.shape == (1600,)
    assert trace["achieved_active_sir_db"] == pytest.approx(5.0, abs=1e-9)
    assert trace["shared_serialization_gain"] <= 1.0
    assert np.max(np.abs(output)) <= 0.95 + 1e-7


def test_mix_components_applies_one_shared_gain() -> None:
    left = np.ones(8, dtype=np.float32)
    right = np.ones(4, dtype=np.float32)
    output, trace = mix_components(
        {"left": left, "right": right},
        {"left": 1.0, "right": 1.0},
        {"left": 0, "right": 4},
        0.5,
    )
    assert output.tolist() == pytest.approx([0.25] * 4 + [0.5] * 4)
    assert trace["shared_serialization_gain"] == pytest.approx(0.25)


def test_projection_items_keeps_both_carriers_and_literal_phrase() -> None:
    spec, _, _ = load_spec()
    local = copy.deepcopy(spec)
    local["ctc_projection"]["expected_cases"] = 1
    local["ctc_projection"]["expected_items"] = 2
    phrase = "共同短语"
    assignment = [
        {
            "row_id": "row_1",
            "condition": "two_independent_carriers_same_reference",
            "wake_text_alignment": "CTC_PROJECTION_REQUIRED",
            "wake_text": phrase,
            "source_slots": [
                {
                    "role": "carrier_a",
                    "speaker_id": "S1",
                    "path": "D:/a.wav",
                    "sha256": "A" * 64,
                    "text": f"甲{phrase}乙",
                },
                {
                    "role": "carrier_b",
                    "speaker_id": "S2",
                    "path": "D:/b.wav",
                    "sha256": "B" * 64,
                    "text": f"丙{phrase}丁",
                },
            ],
        }
    ]
    items = projection_items(assignment, local)
    assert [row["role"] for row in items] == ["carrier_a", "carrier_b"]
    assert all(row["wake_text"] in row["official_transcript"] for row in items)


def test_neutral_schema_rejects_role_or_label_fields() -> None:
    spec, _, _ = load_spec()
    row = {
        "neutral_id": "n1",
        "wake_audio_path": "wake.wav",
        "wake_audio_sha256": "A" * 64,
        "wake_text": "唤醒文本",
        "command_audio_path": None,
        "command_audio_sha256": None,
    }
    validate_neutral_row(row, spec)
    row["label"] = 1
    with pytest.raises(R3Failure):
        validate_neutral_row(row, spec)


def test_materialize_command_overlap_uses_frozen_sir_and_overlap(tmp_path: Path) -> None:
    spec, _, _ = load_spec()
    wake = np.sin(np.linspace(0, 20, 16000, dtype=np.float32)) * 0.05
    command = np.sin(np.linspace(0, 30, 32000, dtype=np.float32)) * 0.07
    interferer = np.cos(np.linspace(0, 25, 16000, dtype=np.float32)) * 0.03
    wake_slot = _write_source(tmp_path / "wake.wav", wake)
    command_slot = _write_source(tmp_path / "command.wav", command)
    interferer_slot = _write_source(tmp_path / "interferer.wav", interferer)
    wake_slot["role"] = "target_wake"
    command_slot["role"] = "target_command"
    interferer_slot["role"] = "command_interferer"
    row = {
        "row_id": "e2e_1",
        "condition": "command_overlap",
        "wake_text": "这是测试语音内容",
        "sir_db": 0.0,
        "overlap_fraction": 0.5,
        "source_slots": [wake_slot, command_slot, interferer_slot],
    }
    wake_mix, command_mix, trace = materialize_recipe_row(row, {}, spec)
    assert command_mix is not None
    assert wake_mix.size == wake.size
    assert command_mix.size == 40000
    assert trace["command"]["actual_overlap_samples"] == 8000
    assert trace["command"]["achieved_active_sir_db"] == pytest.approx(0.0, abs=1e-9)
    assert audio_rms(command_mix) > 0.0
