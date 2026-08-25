from __future__ import annotations

import json

import numpy as np

from src.multitrack_a_domain_r1_raw_relative_trace import (
    _forbidden_hits,
    _relative_residual,
    recover_smoke,
)


def test_synthetic_recovery_is_within_registered_tolerance() -> None:
    result = recover_smoke()
    assert result["maximum_rms_error"] <= 2e-6
    assert result["maximum_direct_rms_difference"] <= 2e-6
    assert result["pair_ratio_difference"] <= 2e-6


def test_trace_forbidden_scan_is_recursive_and_key_based() -> None:
    forbidden = {"split", "reference", "label", "cer", "pos", "neg"}
    assert _forbidden_hits({"item_id": "opaque", "content": "ok"}, forbidden) == set()
    hits = _forbidden_hits({"nested": [{"Reference": "not allowed"}]}, forbidden)
    assert hits == {"Reference"}


def test_relative_residual_is_scale_invariant_for_exact_mixture() -> None:
    rng = np.random.default_rng(20260824)
    tracks = rng.normal(size=(2, 128)).astype(np.float64)
    mixture = 0.4 * tracks[0] - 1.7 * tracks[1]
    residual, summed = _relative_residual(mixture, tracks)
    assert residual < 1e-10
    assert summed > 0.01


def test_smoke_result_is_json_serializable() -> None:
    json.dumps(recover_smoke(), allow_nan=False)
