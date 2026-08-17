from __future__ import annotations

from src.v38b_v5_reject_dual_temporal_a_shadow import SEALED_FIELDS, compose_prediction


def test_accepted_branch_preserves_v5_exactly() -> None:
    result = compose_prediction(
        rejected=False,
        v5_text="  保留原始文本。 ",
        firered_text="不应使用",
        gate=True,
        qwen_log_odds=9.0,
    )
    assert result["selected_text"] == "  保留原始文本。 "
    assert result["branch"] == "v5_accept_preserved"
    assert not result["rescue_gate"]


def test_rejected_branch_requires_gate_and_text_guard() -> None:
    passed = compose_prediction(rejected=True, v5_text="", firered_text="打开客厅灯", gate=True, qwen_log_odds=3.0)
    assert passed["selected_text"] == "打开客厅灯"
    assert passed["branch"] == "v38b_dual_temporal_firered_rescue"

    blocked = compose_prediction(rejected=True, v5_text="", firered_text="打开客厅灯", gate=False, qwen_log_odds=1.0)
    assert blocked["selected_text"] == ""
    assert blocked["branch"] == "v5_reject_preserved"

    guarded = compose_prediction(rejected=True, v5_text="", firered_text="啊啊啊啊啊", gate=True, qwen_log_odds=3.0)
    assert guarded["selected_text"] == ""
    assert guarded["branch"] == "guarded_rescue_fallback_v5_reject"


def test_sealed_schema_contains_no_label_fields() -> None:
    result = compose_prediction(rejected=True, v5_text="", firered_text="关灯", gate=True, qwen_log_odds=2.5)
    row = {"row_id": "row_00000000", **result}
    assert set(row) == SEALED_FIELDS
    assert not ({"split", "reference", "label", "cer", "pos", "neg", "v5_rejected"} & set(row))
