import math
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import pytest
except ModuleNotFoundError:  # The project runtime intentionally has no pytest.
    class _Approx:
        def __init__(self, expected, abs=None):
            self.expected = expected
            self.atol = 1e-12 if abs is None else float(abs)

        def __eq__(self, actual):
            return bool(np.allclose(actual, self.expected, rtol=1e-12, atol=self.atol))

    class _Raises:
        def __init__(self, expected):
            self.expected = expected

        def __enter__(self):
            return self

        def __exit__(self, error_type, error, traceback):
            if error_type is None:
                raise AssertionError(f"expected {self.expected.__name__} was not raised")
            return issubclass(error_type, self.expected)

    class _PytestCompatibility:
        @staticmethod
        def approx(expected, abs=None):
            return _Approx(expected, abs=abs)

        @staticmethod
        def raises(expected):
            return _Raises(expected)

    pytest = _PytestCompatibility()

from src.v29_p1b5_metrics import (
    cluster_bootstrap_rate_upper,
    clopper_pearson_upper,
    evaluate_presence_rows,
    score_windows_against_prototypes,
    select_joint_cp_threshold,
    speaker_cluster_paired_bootstrap,
    window_evidence,
)


def test_clopper_pearson_zero_error_endpoint_and_validation():
    expected = 1.0 - 0.05 ** (1.0 / 600)
    assert clopper_pearson_upper(0, 600) == pytest.approx(expected, abs=1e-15)
    assert clopper_pearson_upper(600, 600) == 1.0
    assert clopper_pearson_upper(0, 0) == 1.0
    with pytest.raises(ValueError):
        clopper_pearson_upper(2, 1)


def test_prototype_aggregations_score_windows_deterministically():
    windows = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    prototypes = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)

    centroid = score_windows_against_prototypes(windows, prototypes, "centroid")
    maximum = score_windows_against_prototypes(windows, prototypes, "max")
    top2 = score_windows_against_prototypes(windows, prototypes, "top2_mean")

    assert centroid.tolist() == pytest.approx([math.sqrt(0.5), math.sqrt(0.5)])
    assert maximum.tolist() == pytest.approx([1.0, 1.0])
    assert top2.tolist() == pytest.approx([0.5, 0.5])
    assert np.array_equal(
        centroid,
        score_windows_against_prototypes(windows, prototypes, "centroid"),
    )


def test_window_evidence_rules_preserve_order_for_adjacent_min():
    scores = [0.9, 0.2, 0.8, 0.7]
    assert window_evidence(scores, "max") == pytest.approx(0.9)
    assert window_evidence(scores, "top2_mean") == pytest.approx(0.85)
    assert window_evidence(scores, "adjacent_min") == pytest.approx(0.7)
    assert window_evidence(scores, "length_corrected_max") == pytest.approx(
        0.9 - 0.05 * math.log(4)
    )
    assert window_evidence([0.4], "adjacent_min") == pytest.approx(0.4)


def test_joint_threshold_is_lowest_value_passing_both_cp_gates():
    absent = [0.8] + [0.1] * 599
    wrong = [0.9] + [0.2] * 599
    result = select_joint_cp_threshold(absent, wrong)

    assert result["feasible"] is True
    assert result["threshold"] == pytest.approx(0.8)
    assert result["target_absent_errors"] == 1
    assert result["wrong_enrollment_errors"] == 1
    assert result["target_absent_cp_upper"] <= 0.01
    assert result["wrong_enrollment_cp_upper"] <= 0.01


def test_joint_threshold_reports_capacity_no_go_when_zero_errors_are_insufficient():
    result = select_joint_cp_threshold([0.1] * 100, [0.2] * 100)
    assert result["feasible"] is False
    assert result["threshold"] is None
    assert result["reason"] == "zero_error_cp_upper_exceeds_limit"
    assert result["zero_error_cp_upper"]["target_absent"] > 0.01
    assert result["zero_error_cp_upper"]["wrong_enrollment"] > 0.01


def test_presence_metrics_cover_all_registered_strata_and_conditions():
    rows = [
        {"condition": "clean_target_present", "target_present": True, "evidence": 0.9, "identity_correct": True},
        {"condition": "clean_target_present", "target_present": True, "evidence": 0.4, "identity_correct": False},
        {"condition": "overlap", "target_present": True, "evidence": 0.8, "identity_correct": True},
        {"condition": "overlap", "target_present": True, "evidence": 0.2, "identity_correct": True},
        {"condition": "target_absent", "target_present": False, "evidence": 0.7, "identity_correct": False},
        {"condition": "target_absent", "target_present": False, "evidence": 0.1, "identity_correct": False},
        {"condition": "target_absent", "target_present": False, "evidence": 0.05, "identity_correct": False},
        {"condition": "wrong_enrollment", "target_present": False, "evidence": 0.6, "identity_correct": False},
        {"condition": "wrong_enrollment", "target_present": False, "evidence": 0.02, "identity_correct": False},
    ]
    metrics = evaluate_presence_rows(rows, 0.5)

    assert metrics["clean_recall"] == pytest.approx(0.5)
    assert metrics["complex_recall"] == pytest.approx(0.5)
    assert metrics["target_present_recall"] == pytest.approx(0.5)
    assert metrics["identity_accuracy"] == pytest.approx(0.75)
    assert metrics["false_accepts"] == 1
    assert metrics["fpr"] == pytest.approx(1.0 / 3.0)
    assert metrics["wrong_enrollment_errors"] == 1
    assert metrics["wrong_enrollment_error_rate"] == pytest.approx(0.5)
    assert metrics["condition_metrics"]["overlap"]["recall"] == pytest.approx(0.5)
    assert metrics["condition_metrics"]["target_absent"]["false_accept_rate"] == pytest.approx(1.0 / 3.0)


def test_speaker_cluster_paired_bootstrap_is_deterministic_and_paired():
    rows = [
        {"speaker_id": "S1", "A0": 0.40, "A1": 0.50, "A2": 0.70},
        {"speaker_id": "S1", "A0": 0.50, "A1": 0.55, "A2": 0.75},
        {"speaker_id": "S2", "A0": 0.20, "A1": 0.30, "A2": 0.60},
        {"speaker_id": "S3", "A0": 0.60, "A1": 0.65, "A2": 0.80},
    ]
    first = speaker_cluster_paired_bootstrap(rows, seed=17)
    second = speaker_cluster_paired_bootstrap(rows, seed=17)

    assert first == second
    assert first["replicates"] == 2000
    assert first["speaker_clusters"] == 3
    for baseline in ("A0", "A1"):
        comparison = first["comparisons"][baseline]
        assert comparison["delta_candidate_minus_baseline"] > 0.0
        assert comparison["ci95"][0] > 0.0
        assert comparison["p_not_better"] == 0.0


def test_cluster_bootstrap_rate_upper_preserves_cluster_dependence():
    rows = [
        {"speaker": "S1", "error": 1},
        {"speaker": "S1", "error": 1},
        {"speaker": "S2", "error": 0},
        {"speaker": "S2", "error": 0},
        {"speaker": "S3", "error": 0},
        {"speaker": "S3", "error": 0},
    ]
    first = cluster_bootstrap_rate_upper(rows, cluster_key="speaker", seed=9)
    second = cluster_bootstrap_rate_upper(rows, cluster_key="speaker", seed=9)
    assert first == second
    assert first["clusters"] == 3
    assert first["observed_rate"] == pytest.approx(1.0 / 3.0)
    assert first["upper"] >= first["observed_rate"]


if __name__ == "__main__":
    tests = [
        value
        for name, value in globals().items()
        if name.startswith("test_") and callable(value)
    ]
    tests.sort(key=lambda value: value.__name__)
    for test in tests:
        test()
    print(f"{len(tests)} deterministic V29-P1b5 metric tests passed")
