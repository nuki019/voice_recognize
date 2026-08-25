from __future__ import annotations

from src.v47_branch_composition import majority_action
from src.v47_branch_composition import select_clean_accepted


def test_majority_action_uses_five_seed_consensus() -> None:
    action, counts = majority_action(
        ["reject", "firered_raw", "firered_raw", "separated_track", "firered_raw"],
        ["reject", "firered_raw", "separated_track"],
    )
    assert action == "firered_raw"
    assert counts == {"firered_raw": 3, "reject": 1, "separated_track": 1}


def test_majority_action_uses_frozen_tie_priority() -> None:
    action, _ = majority_action(
        ["firered_raw", "reject", "reject", "firered_raw"],
        ["reject", "firered_raw", "separated_track"],
    )
    assert action == "reject"


def test_clean_accepted_intrinsic_failure_falls_back_to_clean_v5() -> None:
    content, branch = select_clean_accepted("打开灯", "哈哈哈哈", 1)
    assert content == "打开灯"
    assert branch == "firered_guard_fallback_clean_v5"


def test_clean_accepted_empty_v5_uses_valid_firered() -> None:
    content, branch = select_clean_accepted("", "关闭空调", 0)
    assert content == "关闭空调"
    assert branch == "empty_clean_v5_choose_firered"


def test_clean_accepted_selector_failure_is_conservative() -> None:
    content, branch = select_clean_accepted("打开灯", "关闭灯", None)
    assert content == "打开灯"
    assert branch == "selector_failure_fallback_clean_v5"


def test_clean_accepted_never_rewrites_selected_text() -> None:
    assert select_clean_accepted("打开灯", "关闭灯", 0)[0] == "打开灯"
    assert select_clean_accepted("打开灯", "关闭灯", 1)[0] == "关闭灯"
