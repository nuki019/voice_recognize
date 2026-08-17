from __future__ import annotations

from src.v28_rule_family_external import cp_upper
from src.v28_rule_family_external import fixed_window_starts
from src.v28_rule_family_external import rule_evidence


def test_cp_upper_zero_false_accepts_is_positive() -> None:
    assert 0.004 < cp_upper(0, 640) < 0.005


def test_fixed_window_includes_tail() -> None:
    assert fixed_window_starts(16001, 12800, 6400) == [0, 3201]


def test_rule_evidence_is_deterministic() -> None:
    rows = [
        {"correct_asnorm": 1.0, "correct_raw": 0.5, "window_index": 0},
        {"correct_asnorm": 2.0, "correct_raw": 0.6, "window_index": 1},
        {"correct_asnorm": 3.0, "correct_raw": 0.7, "window_index": 2},
    ]
    assert rule_evidence(rows, "max_raw", 0.05) == 3.0
    assert rule_evidence(rows, "top2_mean", 0.05) == 2.5
    assert rule_evidence(rows, "top3_mean", 0.05) == 2.0
    assert rule_evidence(rows, "two_adjacent", 0.05) == 2.0
    assert rule_evidence(rows, "window_count_adjusted_max", 0.05) < 3.0
