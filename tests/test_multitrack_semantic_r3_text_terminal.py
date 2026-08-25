from __future__ import annotations

import pytest

from src.multitrack_semantic_r3_text_terminal import (
    R3TextTerminalFailure,
    finalize_acoustic_admitted_selection,
    load_spec,
)


def _spec() -> dict:
    return load_spec()[0]


def _candidates() -> list[dict[str, str]]:
    return [
        {"candidate_id": "c_para", "source": "paraformer_top1", "text": "打开客厅灯"},
        {"candidate_id": "c_fire", "source": "firered_top1", "text": "请打开客厅灯"},
    ]


def test_acoustic_reject_cannot_be_semantically_rescued() -> None:
    result = finalize_acoustic_admitted_selection(False, _candidates(), "c_fire", _spec())
    assert result["content"] == ""
    assert result["decision"] == "acoustic_reject"


def test_registered_qwen_winner_is_copied_byte_exactly() -> None:
    result = finalize_acoustic_admitted_selection(True, _candidates(), "c_para", _spec())
    assert result["content"] == "打开客厅灯"
    assert result["output_candidate_id"] == "c_para"
    assert result["fallback_reason"] == ""


@pytest.mark.parametrize("proposal", ["", "reject", "unregistered", None])
def test_qwen_reject_or_invalid_id_falls_back_without_emptying(proposal: str | None) -> None:
    result = finalize_acoustic_admitted_selection(True, _candidates(), proposal, _spec())
    assert result["content"] == "请打开客厅灯"
    assert result["output_candidate_id"] == "c_fire"
    assert result["fallback_reason"] == "qwen_reject_invalid_or_unregistered_id"


def test_intrinsic_guards_may_empty_only_when_every_candidate_is_invalid() -> None:
    candidates = [
        {"candidate_id": "empty", "source": "firered_top1", "text": ""},
        {"candidate_id": "loop", "source": "sensevoice_top1", "text": "打开打开打开打开打开"},
        {"candidate_id": "control", "source": "paraformer_top1", "text": "<|zh|>打开灯"},
    ]
    result = finalize_acoustic_admitted_selection(True, candidates, "", _spec())
    assert result["content"] == ""
    assert result["decision"] == "all_intrinsic_candidates_invalid"


def test_guarded_high_priority_candidate_falls_through_to_valid_existing_text() -> None:
    candidates = [
        {"candidate_id": "bad", "source": "firered_top1", "text": "<|zh|>打开灯"},
        {"candidate_id": "good", "source": "sensevoice_top1", "text": "打开灯"},
    ]
    result = finalize_acoustic_admitted_selection(True, candidates, "bad", _spec())
    assert result["content"] == "打开灯"
    assert result["output_candidate_id"] == "good"


def test_duplicate_or_unregistered_candidate_contract_is_rejected() -> None:
    duplicate = [
        {"candidate_id": "same", "source": "firered_top1", "text": "打开灯"},
        {"candidate_id": "same", "source": "sensevoice_top1", "text": "开灯"},
    ]
    with pytest.raises(R3TextTerminalFailure, match="unique"):
        finalize_acoustic_admitted_selection(True, duplicate, "same", _spec())
    with pytest.raises(R3TextTerminalFailure, match="unregistered candidate source"):
        finalize_acoustic_admitted_selection(
            True,
            [{"candidate_id": "x", "source": "generated_answer", "text": "好的"}],
            "x",
            _spec(),
        )
