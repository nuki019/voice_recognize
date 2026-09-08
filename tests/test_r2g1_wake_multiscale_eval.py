from __future__ import annotations

from src.r2g1_wake_multiscale_eval import _cluster_bootstrap, _metric


def _rows() -> list[dict[str, str]]:
    return [
        {"row_id": "row_00000000", "sample_id": "s0", "cluster_id": "c0", "class": "positive", "reference_text": "你好"},
        {"row_id": "row_00000001", "sample_id": "s1", "cluster_id": "c1", "class": "negative", "reference_text": ""},
    ]


def test_metric_counts_positive_cer_and_negative_rejection_separately() -> None:
    rows = _rows()
    metric = _metric(rows, {"row_00000000": "你", "row_00000001": "误接收"})
    assert metric["error_characters"] == 1
    assert metric["reference_characters"] == 2
    assert metric["negative_false_accepts"] == 1
    assert metric["rr"] == 0.0


def test_cluster_bootstrap_is_deterministic() -> None:
    rows = _rows()
    candidate = {"row_00000000": "你好", "row_00000001": ""}
    baseline = {"row_00000000": "", "row_00000001": ""}
    first = _cluster_bootstrap(rows, candidate, baseline, seed=7, replicates=40)
    second = _cluster_bootstrap(rows, candidate, baseline, seed=7, replicates=40)
    assert first == second
    assert first["clusters"] == 2
