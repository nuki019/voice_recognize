from __future__ import annotations

from contextlib import nullcontext

import numpy as np
import pytest

from src.multitrack_semantic_r3_gate_audit import (
    R3Failure,
    align_two_tracks,
    clearvoice_audio_norm,
    decode_i3_batched,
    i3_effective_batch_limit,
    load_protocol,
    official_padded_length,
    shared_serialization_gain,
    source_slot_budget,
    waveform_cosine,
)


def test_protocol_has_exact_two_candidates_and_shared_p2() -> None:
    cfg, _, _ = load_protocol()
    assert [row["id"] for row in cfg["a_candidates"]] == [
        "R3a_interface_control",
        "R3b_gate_aware_external_frozen",
    ]
    assert {row["text_downstream"] for row in cfg["a_candidates"]} == {"D0_p2_text_frozen"}


def test_protocol_keeps_raw_clip_audit_only() -> None:
    cfg, _, _ = load_protocol()
    gate = cfg["gate_registry"]["A2_raw_clip"]
    assert gate["signal_domain"] == "model_output_unpostscaled"
    assert gate["threshold"] == 0.02
    assert gate["action"] == "audit_only_never_reject"


def test_source_slot_budget_is_explicit_and_sufficiently_conservative() -> None:
    cfg, _, _ = load_protocol()
    budget = source_slot_budget(cfg)
    assert budget["wake_registration_source_slots"] == 6600
    assert budget["end_to_end_source_slots"] == 9600
    assert budget["required_speech_source_slots_per_split"] == 16200
    assert budget["noise_source_slots_per_split"] == 0
    assert budget["rir_source_slots_per_split"] == 0


def test_clearvoice_audio_norm_is_per_item_gain_invariant() -> None:
    rng = np.random.default_rng(7)
    audio = rng.normal(0.0, 0.03, 32000).astype(np.float32)
    first, first_scalar = clearvoice_audio_norm(audio)
    second, second_scalar = clearvoice_audio_norm(audio * 0.1)
    assert np.allclose(first, second, rtol=2e-4, atol=2e-6)
    assert second_scalar == pytest.approx(first_scalar * 0.1, rel=5e-4)


def test_clearvoice_audio_norm_rejects_strict_silence_before_model() -> None:
    with pytest.raises(R3Failure, match="silence"):
        clearvoice_audio_norm(np.zeros(32000, dtype=np.float32))


@pytest.mark.parametrize(
    ("samples", "expected"),
    [
        (8000, 32000),
        (31999, 32000),
        (32000, 56000),
        (40000, 56000),
        (56000, 56000),
        (72000, 120000),
        (96000, 144000),
    ],
)
def test_official_padding_reproduces_clearvoice_source(samples: int, expected: int) -> None:
    assert official_padded_length(samples, 32000, 24000) == expected


def test_two_track_alignment_is_permutation_invariant() -> None:
    x = np.linspace(0, 4 * np.pi, 32000, dtype=np.float32)
    reference = np.stack([np.sin(x), np.cos(x)]).astype(np.float32)
    candidate = reference[::-1].copy()
    aligned, permutation, score = align_two_tracks(reference, candidate)
    assert permutation == (1, 0)
    assert score == pytest.approx(1.0, abs=1e-6)
    assert np.array_equal(aligned, reference)


def test_shared_serialization_gain_does_not_change_track_ratio() -> None:
    tracks = np.asarray([[2.0, -1.0], [0.5, -0.25]], dtype=np.float32)
    limited, gain = shared_serialization_gain(tracks, 0.98)
    assert gain == pytest.approx(0.49)
    assert float(np.max(np.abs(limited))) == pytest.approx(0.98)
    assert limited[0, 0] / limited[1, 0] == pytest.approx(4.0)


def test_waveform_cosine_handles_zero_without_nan() -> None:
    assert waveform_cosine(np.zeros(8), np.ones(8)) == 0.0


class _FakeTensor:
    def __init__(self, value: np.ndarray) -> None:
        self.value = np.asarray(value, dtype=np.float32)

    def cuda(self) -> "_FakeTensor":
        return self

    def detach(self) -> "_FakeTensor":
        return self

    def float(self) -> "_FakeTensor":
        return self

    def cpu(self) -> "_FakeTensor":
        return self

    def numpy(self) -> np.ndarray:
        return self.value


class _FakeCuda:
    class OutOfMemoryError(RuntimeError):
        pass

    @staticmethod
    def empty_cache() -> None:
        return None


class _FakeTorch:
    cuda = _FakeCuda()

    @staticmethod
    def from_numpy(value: np.ndarray) -> _FakeTensor:
        return _FakeTensor(value)

    @staticmethod
    def inference_mode() -> nullcontext[None]:
        return nullcontext()


class _FakeSeparator:
    def __call__(self, tensor: _FakeTensor) -> list[_FakeTensor]:
        value = tensor.value
        return [_FakeTensor(value * 2.0), _FakeTensor(value * -0.5)]


def _minimal_decode_cfg() -> dict:
    return {
        "clearvoice_contract": {
            "audio_norm_target_db": -25.0,
            "audio_norm_eps": 1e-6,
            "decode_window_seconds": 2.0,
            "one_time_decode_seconds": 2.0,
            "sample_rate_hz": 16000,
        },
        "audio": {"window_samples": 32000},
        "models": {"mossformer": {"oom_batch_ladder": [8, 4, 2, 1]}},
    }


def test_i3_uses_true_batch_but_postscales_each_item_independently() -> None:
    rng = np.random.default_rng(11)
    base = rng.normal(0.0, 0.05, 32000).astype(np.float32)
    outputs, qa = decode_i3_batched(
        _FakeSeparator(), _FakeTorch(), [base, base * 0.1], _minimal_decode_cfg(), preferred_batch=8
    )
    assert qa["batch_usage"] == {"2": 1}
    assert len(outputs) == 2
    assert outputs[0].shape == (2, 32000)
    assert np.allclose(outputs[0], outputs[1], rtol=2e-4, atol=2e-6)
    for output in outputs:
        assert np.sqrt(np.mean(output[0] ** 2)) == pytest.approx(np.sqrt(np.mean(output[1] ** 2)), rel=1e-5)


def test_i3_batch_composition_does_not_change_same_item() -> None:
    rng = np.random.default_rng(13)
    first = rng.normal(0.0, 0.04, 32000).astype(np.float32)
    second = rng.normal(0.0, 0.02, 32000).astype(np.float32)
    alone, _ = decode_i3_batched(_FakeSeparator(), _FakeTorch(), [first], _minimal_decode_cfg(), preferred_batch=8)
    together, _ = decode_i3_batched(
        _FakeSeparator(), _FakeTorch(), [first, second], _minimal_decode_cfg(), preferred_batch=8
    )
    assert np.array_equal(alone[0], together[0])


def test_i3_wddm_policy_caps_official_short_audio_before_cuda_allocation() -> None:
    policy = {
        "task_length_batch_caps": {"32000": 32, "56000": 16},
        "cuda_oom_batch_ladder": [32, 16, 8, 4, 2, 1],
        "require_registered_task_length": True,
        "cap_reason": "PREEMPT_WDDM_SHARED_MEMORY_SPILL_EFFECTIVE_OOM",
    }
    assert i3_effective_batch_limit(32000, 32, policy) == 32
    assert i3_effective_batch_limit(56000, 32, policy) == 16
    assert i3_effective_batch_limit(56000, 64, policy) == 16
    assert i3_effective_batch_limit(56000, 8, policy) == 8


def test_i3_wddm_policy_records_preferred_32_effective_16() -> None:
    rng = np.random.default_rng(17)
    audios = [rng.normal(0.0, 0.03, 32000).astype(np.float32) for _ in range(17)]
    policy = {
        "task_length_batch_caps": {"32000": 32, "56000": 16},
        "cuda_oom_batch_ladder": [32, 16, 8, 4, 2, 1],
        "require_registered_task_length": True,
        "cap_reason": "PREEMPT_WDDM_SHARED_MEMORY_SPILL_EFFECTIVE_OOM",
    }
    outputs, qa = decode_i3_batched(
        _FakeSeparator(),
        _FakeTorch(),
        audios,
        _minimal_decode_cfg(),
        preferred_batch=32,
        execution_policy=policy,
    )
    assert len(outputs) == 17
    assert qa["batch_usage"] == {"1": 1, "16": 1}
    assert qa["length_batch_execution"]["56000"] == {
        "task_count": 17,
        "requested_preferred_batch": 32,
        "effective_max_batch": 16,
        "preemptive_effective_oom_cap_applied": True,
        "cap_reason": "PREEMPT_WDDM_SHARED_MEMORY_SPILL_EFFECTIVE_OOM",
        "cuda_oom_batch_ladder": [16, 8, 4, 2, 1],
    }
