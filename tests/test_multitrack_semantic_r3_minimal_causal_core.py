from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from src.multitrack_semantic_r3_gate_audit import R3Failure
from src.multitrack_semantic_r3_minimal_causal_core import (
    _neutral_id,
    _rms,
    mix_probe_row,
    primary_carrier_speaker,
    select_causal_probe,
    transform_e1_audio,
)


def _rows(condition: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    role = "present_wrong_phrase" if condition == "reference_absent_wrong_phrase" else "carrier"
    for speaker_index in range(60):
        speaker = f"S{speaker_index:04d}"
        for row_index in range(10):
            rows.append(
                {
                    "row_id": f"{condition}_{speaker}_{row_index}",
                    "task": "wake_registration",
                    "condition": condition,
                    "source_slots": [{"role": role, "speaker_id": speaker}],
                }
            )
    return rows


def test_primary_carrier_speaker_supports_present_wrong_phrase() -> None:
    row = {"row_id": "x", "source_slots": [{"role": "present_wrong_phrase", "speaker_id": "S0001"}]}
    assert primary_carrier_speaker(row) == "S0001"


def test_primary_carrier_speaker_rejects_ambiguous_row() -> None:
    row = {
        "row_id": "x",
        "source_slots": [
            {"role": "carrier", "speaker_id": "S0001"},
            {"role": "carrier", "speaker_id": "S0002"},
        ],
    }
    with pytest.raises(R3Failure):
        primary_carrier_speaker(row)


def test_select_causal_probe_is_deterministic_gender_and_speaker_balanced() -> None:
    conditions = {
        "clean_single_carrier": 128,
        "carrier_plus_interferer_sir_0": 128,
        "carrier_plus_interferer_sir_minus5": 128,
        "reference_absent_wrong_phrase": 128,
    }
    rows = [row for condition in conditions for row in _rows(condition)]
    gender = {f"S{index:04d}": "F" if index < 30 else "M" for index in range(60)}
    first = select_causal_probe(rows, gender, conditions, 20260902)
    second = select_causal_probe(rows, gender, conditions, 20260902)
    assert [row["row_id"] for row in first] == [row["row_id"] for row in second]
    assert len(first) == 512
    assert len({row["row_id"] for row in first}) == 512
    for condition, expected in conditions.items():
        selected = [row for row in first if row["condition"] == condition]
        assert len(selected) == expected
        speakers = [primary_carrier_speaker(row) for row in selected]
        assert Counter(gender[speaker] for speaker in speakers) == {"F": 64, "M": 64}
        per_speaker = Counter(speakers)
        assert set(per_speaker.values()) <= {2, 3}


def test_select_causal_probe_rejects_odd_gender_target() -> None:
    gender = {"S0000": "F", "S0001": "M"}
    rows = _rows("clean_single_carrier")
    with pytest.raises(R3Failure):
        select_causal_probe(rows, gender, {"clean_single_carrier": 127}, 1)


def test_neutral_id_is_deterministic_and_opaque() -> None:
    first = _neutral_id("ABC", "r3_dev_wake_00_0001")
    assert first == _neutral_id("ABC", "r3_dev_wake_00_0001")
    assert first.startswith("mcc_")
    assert "wake" not in first.lower()


def test_rms_handles_empty() -> None:
    assert _rms(np.array([], dtype=np.float32)) == 0.0


def test_mix_probe_row_reaches_requested_sir(monkeypatch: pytest.MonkeyPatch) -> None:
    carrier = np.full(160, 0.1, dtype=np.float32)
    interferer = np.full(80, 0.2, dtype=np.float32)
    by_path = {"carrier.wav": carrier, "interferer.wav": interferer}
    monkeypatch.setattr(
        "src.multitrack_semantic_r3_minimal_causal_core.sha256_file", lambda path: f"HASH_{path}".upper()
    )
    monkeypatch.setattr(
        "src.multitrack_semantic_r3_minimal_causal_core.read_mono_wav",
        lambda path, sample_rate: by_path[str(path)],
    )
    row = {
        "row_id": "row",
        "condition": "carrier_plus_interferer_sir_minus5",
        "sir_db": -5.0,
        "source_slots": [
            {"role": "carrier", "path": "carrier.wav", "sha256": "HASH_CARRIER.WAV"},
            {"role": "interferer", "path": "interferer.wav", "sha256": "HASH_INTERFERER.WAV"},
        ],
    }
    audio, trace = mix_probe_row(
        row, {"sample_rate_hz": 16000, "silence_rms_epsilon": 1e-8, "shared_peak_limit": 0.95}
    )
    assert audio.shape == carrier.shape
    assert trace["achieved_active_sir_db"] == pytest.approx(-5.0, abs=1e-6)
    assert trace["achieved_padded_sir_db"] != pytest.approx(-5.0, abs=1e-3)


def test_reference_absent_does_not_mix_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    present = np.linspace(-0.2, 0.2, 16, dtype=np.float32)
    reference = np.ones(16, dtype=np.float32) * 0.9
    by_path = {"present.wav": present, "reference.wav": reference}
    monkeypatch.setattr(
        "src.multitrack_semantic_r3_minimal_causal_core.sha256_file", lambda path: f"HASH_{path}".upper()
    )
    monkeypatch.setattr(
        "src.multitrack_semantic_r3_minimal_causal_core.read_mono_wav",
        lambda path, sample_rate: by_path[str(path)],
    )
    row = {
        "row_id": "row",
        "condition": "reference_absent_wrong_phrase",
        "source_slots": [
            {"role": "present_wrong_phrase", "path": "present.wav", "sha256": "HASH_PRESENT.WAV"},
            {
                "role": "reference_source_not_present",
                "path": "reference.wav",
                "sha256": "HASH_REFERENCE.WAV",
            },
        ],
    }
    audio, trace = mix_probe_row(
        row, {"sample_rate_hz": 16000, "silence_rms_epsilon": 1e-8, "shared_peak_limit": 0.95}
    )
    assert np.allclose(audio, present)
    assert trace["component_gains"]["reference_source_not_present"] == 0.0


def test_transform_e1_audio_crops_and_applies_gain() -> None:
    source = np.arange(20, dtype=np.float32) / 20.0
    output, trace = transform_e1_audio(source, "normal", 8, -20.0, 1.0 / 32768.0, crop_seed=3)
    assert np.allclose(output, source[3:11] * 0.1)
    assert trace["crop_start"] == 3
    assert trace["right_zero_padding"] == 0


def test_transform_e1_audio_pads_and_constructs_silence() -> None:
    source = np.ones(4, dtype=np.float32)
    normal, trace = transform_e1_audio(source, "normal", 8, 0.0, 1.0 / 32768.0, crop_seed=0)
    assert np.array_equal(normal[:4], source)
    assert np.array_equal(normal[4:], np.zeros(4, dtype=np.float32))
    assert trace["right_zero_padding"] == 4
    strict, _ = transform_e1_audio(source, "strict_silence", 8, 0.0, 1.0 / 32768.0, crop_seed=0)
    assert not np.any(strict)
    near, _ = transform_e1_audio(source, "near_silence", 8, 0.0, 1.0 / 32768.0, crop_seed=0)
    assert _rms(near) == pytest.approx(1.0 / 32768.0)
