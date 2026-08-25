from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.multitrack_semantic_r3_gate_audit import R3Failure
from src.multitrack_semantic_r3_stage_c_tracks import (
    MANIFEST_FIELDS,
    _audit_gate_flags,
    _is_cuda_capacity_error,
    _next_batch,
    _smoke_spec,
    _technical_validity,
    _track_id,
    _validate_embedding_matrix,
)


def _spec(tmp_path: Path) -> dict:
    return {
        "output_root": str(tmp_path / "formal"),
        "materialization": {
            "wav_root": str(tmp_path / "formal" / "wav"),
            "shard_root": str(tmp_path / "formal" / "shards"),
            "final_manifest": str(tmp_path / "formal" / "manifest.jsonl"),
            "progress": str(tmp_path / "formal" / "progress.json"),
        },
    }


def test_technical_validity_is_only_shape_finite_and_not_all_zero() -> None:
    valid, reasons = _technical_validity(np.ones(8, dtype=np.float32), 8)
    assert valid and reasons == []

    invalid, reasons = _technical_validity(np.zeros(8, dtype=np.float32), 8)
    assert not invalid and reasons == ["strict_all_zero"]

    invalid, reasons = _technical_validity(np.ones(7, dtype=np.float32), 8)
    assert not invalid and "shape_or_length" in reasons

    invalid, reasons = _technical_validity(np.asarray([np.nan] * 8, dtype=np.float32), 8)
    assert not invalid and "nonfinite_or_nonfloat" in reasons


def test_a2_and_other_nontechnical_flags_are_audit_only() -> None:
    flags = _audit_gate_flags(
        technical_valid=True,
        input_rms=0.0,
        raw_rms=0.0,
        raw_clip_fraction=1.0,
        activity_fraction=0.0,
        activity_seconds=0.0,
        spec={
            "audit_gates": {
                "A0_input_silence_rms_below": 1e-4,
                "A1_raw_near_zero_rms_below": 1e-5,
                "A2_raw_clip_fraction_above": 0.02,
                "S0_minimum_activity_seconds": 0.15,
                "S0_minimum_activity_fraction": 0.08,
            }
        },
    )
    assert flags == {
        "T0_contract": False,
        "A0_input_silence": True,
        "A1_raw_near_zero": True,
        "A2_raw_clip": True,
        "S0_activity": True,
    }


def test_track_id_is_opaque_and_stable() -> None:
    first = _track_id("opaque_item", 3, 1)
    assert first == _track_id("opaque_item", 3, 1)
    assert first.startswith("r3trk_")
    assert len(first) == len("r3trk_") + 32
    assert all(fragment not in first.casefold() for fragment in ("target", "speaker", "role", "pos", "neg"))
    assert first != _track_id("opaque_item", 3, 0)


def test_manifest_field_set_has_no_semantic_label_fields() -> None:
    forbidden = {
        "split",
        "reference",
        "reference_text",
        "label",
        "cer",
        "pos",
        "neg",
        "condition",
        "role",
        "speaker",
        "target",
        "interferer",
        "source",
        "expected",
    }
    assert MANIFEST_FIELDS.isdisjoint(forbidden)


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("CUDA out of memory", True),
        ("CUDAERRMemoryAllocation", True),
        ("Unable to find an engine to execute this computation", True),
        ("shape mismatch", False),
    ],
)
def test_oom_aliases_are_narrow(message: str, expected: bool) -> None:
    assert _is_cuda_capacity_error(RuntimeError(message), [
        "out of memory",
        "cudaerrmemoryallocation",
        "cudaerrormemoryallocation",
        "cuda error",
        "unable to find an engine to execute this computation",
    ]) is expected


def test_batch_ladder_is_exact_and_stops_at_one() -> None:
    ladder = [32, 16, 8, 4, 2, 1]
    assert _next_batch(32, ladder) == 16
    assert _next_batch(2, ladder) == 1
    assert _next_batch(1, ladder) is None
    with pytest.raises(R3Failure):
        _next_batch(12, ladder)


def test_embedding_shape_and_unit_normalization_are_enforced() -> None:
    matrix = np.zeros((2, 3), dtype=np.float32)
    matrix[:, 0] = 1.0
    _validate_embedding_matrix(matrix, 2, 3)
    with pytest.raises(R3Failure, match="unit normalized"):
        _validate_embedding_matrix(matrix * 2.0, 2, 3)
    with pytest.raises(R3Failure, match="invalid speaker embedding"):
        _validate_embedding_matrix(np.ones((1, 3), dtype=np.float32), 2, 3)


def test_bounded_smoke_redirects_every_mutable_path(tmp_path: Path) -> None:
    formal = _spec(tmp_path)
    smoke_root = tmp_path / "smoke"
    isolated = _smoke_spec(formal, smoke_root)
    assert isolated["output_root"] == str(smoke_root.resolve())
    assert isolated["output_root"] != formal["output_root"]
    assert all(str(smoke_root.resolve()) in isolated["materialization"][key] for key in (
        "wav_root", "shard_root", "final_manifest", "progress"
    ))
    assert formal["materialization"]["shard_root"] not in isolated["materialization"]["shard_root"]


def test_bounded_smoke_cannot_use_formal_root(tmp_path: Path) -> None:
    formal = _spec(tmp_path)
    with pytest.raises(R3Failure, match="distinct"):
        _smoke_spec(formal, formal["output_root"])
