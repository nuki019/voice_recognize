from __future__ import annotations

from pathlib import Path

from src import v41f_content_selected_rescue_a_shadow as v41f


ROOT = Path(__file__).resolve().parents[1]


def test_protocol_is_single_frozen_candidate() -> None:
    cfg = v41f.load_protocol(ROOT / "configs" / "v41f_content_selected_rescue_a_shadow.json")
    assert cfg["candidate"]["count"] == 1
    assert cfg["candidate"]["threshold_mutable"] is False
    assert cfg["frozen_v41e"]["rule"]["threshold"] == 0.4
    assert cfg["frozen_v41e"]["rule"]["raw_wake_embedding_used"] is False


def test_output_policy_preserves_reject_without_gate() -> None:
    row = {"v5_rejected": True, "v5_text": "", "firered_text": "打开空调", "firered_status": "ok"}
    text, source, reasons = v41f.select_output(row, False)
    assert text == ""
    assert source == "v5_reject_preserved"
    assert reasons == []


def test_output_policy_uses_guarded_firered_for_rescue() -> None:
    row = {"v5_rejected": True, "v5_text": "", "firered_text": "打开空调", "firered_status": "ok"}
    text, source, reasons = v41f.select_output(row, True)
    assert text == "打开空调"
    assert source == "v41e_content_selected_rescue_firered_guarded"
    assert reasons == []
