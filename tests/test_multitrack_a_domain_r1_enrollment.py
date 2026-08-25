from __future__ import annotations

import numpy as np

from src.multitrack_a_domain_r1_enrollment import (
    _forbidden_hits,
    _load_spec,
    prototype,
    select_banks,
)


def _candidate(uid: str, coverage: float, nodes: int, stability: float | None, text: str = "你好天天") -> dict:
    vector = np.ones(192, dtype=np.float32) / np.sqrt(192)
    return {"global_track_uid": uid, "coverage": coverage, "node_count": nodes, "stability": stability, "asr_text": text, "asr_status": "ok", "active_seconds": 0.5, "energy_mean": 0.5, "campp": vector, "eres": vector}


def test_spec_freezes_content_threshold_and_singleton_semantics() -> None:
    spec, _, _ = _load_spec()
    assert spec["selection"]["wake_phrase_coverage_minimum"] == 0.60
    assert spec["selection"]["singleton_stability"] == "not_estimable"
    assert spec["scope"]["dataset_a_label_access"] == 0


def test_singleton_prototype_stability_is_not_estimable() -> None:
    vector = np.ones(192, dtype=np.float32)
    centroid, stability = prototype([vector])
    assert stability is None
    assert np.linalg.norm(centroid) == np.float32(1.0)


def test_multi_node_stability_is_estimated() -> None:
    vector = np.ones(192, dtype=np.float32)
    _, stability = prototype([vector, vector])
    assert stability is not None and stability > 0.999


def test_content_eligible_singleton_can_be_carrier() -> None:
    spec, _, _ = _load_spec()
    carriers, others = select_banks([_candidate("g0", 1.0, 1, None), _candidate("g1", 0.0, 2, 0.9, "天气不错")], spec)
    assert [row["global_track_uid"] for row in carriers] == ["g0"]
    assert [row["global_track_uid"] for row in others] == ["g1"]


def test_close_two_content_carriers_retain_top2() -> None:
    spec, _, _ = _load_spec()
    carriers, _ = select_banks([_candidate("g0", 1.0, 1, None), _candidate("g1", 0.9, 1, None)], spec)
    assert [row["global_track_uid"] for row in carriers] == ["g0", "g1"]


def test_empty_or_low_coverage_is_not_carrier() -> None:
    spec, _, _ = _load_spec()
    carriers, _ = select_banks([_candidate("g0", 1.0, 1, None, ""), _candidate("g1", 0.59, 2, 0.9)], spec)
    assert carriers == []


def test_forbidden_scan_recursive() -> None:
    assert _forbidden_hits({"rows": [{"label": "x"}]}, {"label"}) == ["label"]
    assert _forbidden_hits({"rows": [{"coverage": 1.0}]}, {"label"}) == []
