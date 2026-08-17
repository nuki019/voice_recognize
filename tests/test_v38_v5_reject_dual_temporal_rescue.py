from __future__ import annotations

import numpy as np

from src.v38_v5_reject_dual_temporal_rescue import (
    cp_upper,
    decide,
    max_run,
    window_starts,
)


def _rule(**overrides):
    value = {
        "campp_raw_threshold": 0.4,
        "campp_asnorm_threshold": 2.0,
        "eres_raw_threshold": 0.4,
        "minimum_consecutive_windows": 2,
        "maximum_peak_index_distance": 1,
        "minimum_active_window_rms": 0.003,
        "qwen_log_odds_threshold": 2.125,
    }
    value.update(overrides)
    return value


def test_window_starts_covers_short_and_tail() -> None:
    assert window_starts(100, 200, 80) == [0]
    assert window_starts(400, 200, 80) == [0, 80, 160, 200]


def test_max_run_counts_only_consecutive_evidence() -> None:
    assert max_run(np.asarray([True, True, False, True])) == 2
    assert max_run(np.asarray([False, False])) == 0


def test_decide_requires_qwen_and_both_backbones_and_time() -> None:
    campp = {"raw": [0.2, 0.6, 0.61, 0.1], "asnorm": [0.1, 3.0, 3.1, 0.2]}
    eres = {"raw": [0.1, 0.55, 0.56, 0.2]}
    rms = [0.01, 0.01, 0.01, 0.01]
    assert decide(_rule(), campp, eres, 2.5, rms)
    assert not decide(_rule(), campp, eres, 2.0, rms)
    assert not decide(_rule(), campp, {"raw": [0.1, 0.55, 0.2, 0.56]}, 2.5, rms)
    assert not decide(_rule(), campp, eres, 2.5, [0.01, 0.001, 0.001, 0.01])


def test_decide_rejects_misaligned_peaks() -> None:
    campp = {"raw": [0.7, 0.6, 0.6, 0.6], "asnorm": [4.0, 3.0, 3.0, 3.0]}
    eres = {"raw": [0.5, 0.5, 0.5, 0.9]}
    assert not decide(_rule(maximum_peak_index_distance=1), campp, eres, 3.0, [0.01] * 4)


def test_cp_upper_zero_over_1200_is_below_one_percent() -> None:
    assert cp_upper(0, 1200) < 0.01

