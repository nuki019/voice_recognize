from __future__ import annotations

import numpy as np

from src import v41g_a_shadow as shadow
from src import v41g_external_linear_acoustic_head as v41g


def test_protocol_is_single_frozen_primary_point() -> None:
    cfg = shadow.load_protocol(shadow.DEFAULT_PROTOCOL)
    assert cfg["evidence_boundary"]["candidate_count"] == 1
    assert cfg["evidence_boundary"]["dataset_a_threshold_selection"] is False
    assert cfg["evidence_boundary"]["balanced_and_wide_operating_points_forbidden"] is True
    assert cfg["candidate"]["operating_point"] == "primary_knee_5fa"
    assert cfg["candidate"]["threshold"] == 0.6713562244077564


def test_existing_a_cache_produces_exact_v41g_71d_features() -> None:
    cfg = shadow.load_protocol(shadow.DEFAULT_PROTOCOL)
    row_id, eres, campp = next(shadow._paired_scores(cfg))
    features = v41g.feature_vector(eres, campp)
    assert row_id.startswith("row_")
    assert features.shape == (71,)
    assert np.isfinite(features).all()


def test_rejected_row_is_empty_when_primary_gate_rejects() -> None:
    text, source, reasons = shadow.select_output(
        {"v5_rejected": True, "v5_text": "", "firered_text": "打开客厅空调", "firered_status": "ok"},
        False,
    )
    assert text == ""
    assert source == "v5_reject_preserved"
    assert reasons == []


def test_valid_guarded_text_is_used_when_primary_gate_accepts() -> None:
    text, source, reasons = shadow.select_output(
        {"v5_rejected": True, "v5_text": "", "firered_text": "打开客厅空调", "firered_status": "ok"},
        True,
    )
    assert text == "打开客厅空调"
    assert source == "v41g_primary_rescue_firered_guarded"
    assert reasons == []
