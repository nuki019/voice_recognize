from __future__ import annotations

from src.v28_firered_asnorm_rescue import asnorm
from src.v28_firered_asnorm_rescue import fixed_window_starts
from src.v28_firered_asnorm_rescue import guarded_text


def test_fixed_window_starts_covers_tail() -> None:
    assert fixed_window_starts(100, 40, 20) == [0, 20, 40, 60]
    assert fixed_window_starts(101, 40, 20) == [0, 20, 40, 60, 61]
    assert fixed_window_starts(20, 40, 20) == [0]


def test_asnorm_matches_symmetric_formula() -> None:
    value = asnorm(0.5, (0.1, 0.2), (0.2, 0.1), 0.01)
    assert value == 2.5


def test_guarded_text_uses_only_output_intrinsics() -> None:
    assert guarded_text("<|zh|>打开空调")[0] == "打开空调"
    assert guarded_text("")[1] == ["empty"]
    assert "repeated" in guarded_text("哈哈哈哈")[1]
