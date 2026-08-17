from __future__ import annotations

import torch

from src.v30_p0n_feature_export import (
    OnlineContractError,
    candidate_text_features,
    forced_alignment_features,
    protocol_contract_receipt,
    validate_online_record,
)


def test_nested_offline_field_is_rejected() -> None:
    try:
        validate_online_record({"row_id": "external_1", "features": {"reference": "x"}})
    except OnlineContractError:
        return
    raise AssertionError("nested reference should be rejected")


def test_candidate_text_feature_contract() -> None:
    features = candidate_text_features(
        {"v5_clean": "打开空调", "firered_raw": "打开空调", "separated_track": "打开空条"}
    )
    assert features["similarity_v5_clean__firered_raw"] == 1.0
    assert features["candidate_nonempty_count"] == 3


def test_ctc_alignment_features() -> None:
    logits = torch.full((8, 6), -9.0)
    for frame, token in enumerate([0, 1, 1, 0, 2, 2, 0, 0]):
        logits[frame, token] = 0.0
    result = forced_alignment_features(torch.log_softmax(logits, dim=-1), [1, 2])
    assert result["valid"] == 1
    assert result["token_count"] == 2
    assert 0.0 < result["token_frame_coverage"] <= 1.0


def test_protocol_and_code_contract_match() -> None:
    receipt = protocol_contract_receipt(
        __import__("pathlib").Path("configs/v30_p0n_external_three_way_selector_protocol.json")
    )
    assert receipt["status"] == "P0N_FEATURE_SCHEMA_VALIDATED"
    assert receipt["dataset_a_allowed"] is False
