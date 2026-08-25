from __future__ import annotations

import numpy as np
import pytest

from src.multitrack_a_domain_r1_acoustic_tracks import (
    MANIFEST_FIELDS,
    _forbidden_hits,
    _next_batch,
    _technical_validity,
    _track_id,
    _validate_embedding_matrix,
)
from src.multitrack_semantic_r3_gate_audit import R3Failure


def test_track_id_is_stable_opaque_and_local_track_sensitive() -> None:
    first = _track_id("a1_opaque_w", 2, 0)
    assert first == _track_id("a1_opaque_w", 2, 0)
    assert first.startswith("a1trk_")
    assert first != _track_id("a1_opaque_w", 2, 1)
    assert len(first) == len("a1trk_") + 32


def test_technical_validity_only_uses_contract_and_registered_status() -> None:
    valid, reasons = _technical_validity(np.ones(8, dtype=np.float32), True, 8)
    assert valid and reasons == []
    valid, reasons = _technical_validity(np.ones(8, dtype=np.float32), False, 8)
    assert not valid and reasons == ["upstream_technical_invalid"]
    valid, reasons = _technical_validity(np.zeros(8, dtype=np.float32), True, 8)
    assert not valid and "strict_all_zero" in reasons


def test_manifest_schema_has_no_label_keys() -> None:
    forbidden = {"split", "reference", "label", "cer", "pos", "neg", "class"}
    assert MANIFEST_FIELDS.isdisjoint(forbidden)
    assert _forbidden_hits({"nested": [{"reference": "bad"}]}, forbidden) == {"reference"}


def test_embedding_matrix_requires_unit_norm_and_exact_shape() -> None:
    matrix = np.zeros((2, 3), dtype=np.float32)
    matrix[:, 0] = 1.0
    _validate_embedding_matrix(matrix, 2, 3)
    with pytest.raises(R3Failure, match="unit normalized"):
        _validate_embedding_matrix(matrix * 2, 2, 3)
    with pytest.raises(R3Failure, match="invalid A speaker"):
        _validate_embedding_matrix(matrix[:1], 2, 3)


def test_embedding_oom_ladder_is_exact() -> None:
    ladder = [32, 16, 8, 4, 2, 1]
    assert _next_batch(32, ladder) == 16
    assert _next_batch(2, ladder) == 1
    assert _next_batch(1, ladder) is None
    with pytest.raises(R3Failure):
        _next_batch(12, ladder)
