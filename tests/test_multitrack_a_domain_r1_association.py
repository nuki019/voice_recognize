from __future__ import annotations

from collections import defaultdict

import numpy as np

from src.multitrack_a_domain_r1_association import (
    _associate_case,
    _case_groups,
    _forbidden_hits,
    _link_score,
    _load_spec,
)


def _vector(index: int) -> np.ndarray:
    value = np.zeros(192, dtype=np.float32)
    value[index] = 1.0
    return value


def _node(window: int, local: int, identity: int, marker: str) -> dict:
    phase = 0.01 if identity == 0 else 0.03
    wave = np.sin(np.arange(32000, dtype=np.float32) * phase)
    return {
        "sample_id": "opaque",
        "stream": "command",
        "window_index": window,
        "start_sample": window * 16000,
        "local_track_id": local,
        "track_id": marker,
        "wav_sha256": marker,
        "relative_activity_fraction": 0.8,
        "relative_activity_seconds": 1.6,
        "pair_energy_fraction": 0.5,
        "campp": _vector(identity),
        "eres": _vector(identity),
        "wave": wave,
    }


def _canonical(assignments: list[dict]) -> set[frozenset[str]]:
    groups: dict[str, set[str]] = defaultdict(set)
    for value in assignments:
        groups[value["global_track_id"]].add(value["node"]["track_id"])
    return {frozenset(value) for value in groups.values()}


def test_spec_freezes_role_blind_fixed_link_rule() -> None:
    spec, _, _ = _load_spec()
    assert spec["scope"]["dataset_a_label_access"] == 0
    assert spec["association"]["candidate_gap_windows"] == [1, 2]
    assert spec["association"]["minimum_link_score"] == 0.0


def test_same_identity_link_is_higher_than_different_identity() -> None:
    spec, _, _ = _load_spec()
    left = _node(0, 0, 0, "a0")
    same = _node(1, 1, 0, "a1")
    other = _node(1, 0, 1, "b1")
    assert _link_score(left, same, spec)["score"] > _link_score(left, other, spec)["score"]


def test_association_is_invariant_to_local_channel_permutation() -> None:
    spec, _, _ = _load_spec()
    original = [
        _node(0, 0, 0, "a0"), _node(0, 1, 1, "b0"),
        _node(1, 0, 1, "b1"), _node(1, 1, 0, "a1"),
    ]
    swapped = [{**value, "local_track_id": 1 - value["local_track_id"]} for value in reversed(original)]
    assert _canonical(_associate_case(original, spec)) == _canonical(_associate_case(swapped, spec))
    assert _canonical(_associate_case(original, spec)) == {frozenset({"a0", "a1"}), frozenset({"b0", "b1"})}


def test_same_window_nodes_never_share_one_global_track() -> None:
    spec, _, _ = _load_spec()
    assignments = _associate_case([_node(0, 0, 0, "a"), _node(0, 1, 0, "b")], spec)
    assert len({value["global_track_id"] for value in assignments}) == 2


def test_grouping_preserves_first_seen_item_and_stream_order() -> None:
    rows = [
        {"sample_id": "a", "stream": "wake"},
        {"sample_id": "a", "stream": "command"},
        {"sample_id": "a", "stream": "wake"},
        {"sample_id": "b", "stream": "wake"},
    ]
    groups = _case_groups(rows)
    assert [(sample, stream, len(values)) for sample, stream, values in groups] == [
        ("a", "wake", 2), ("a", "command", 1), ("b", "wake", 1)
    ]


def test_recursive_forbidden_scan_rejects_reference_fields() -> None:
    assert _forbidden_hits({"trace": [{"label": "x"}]}, {"label"}) == ["label"]
    assert _forbidden_hits({"trace": [{"sample_id": "opaque"}]}, {"label"}) == []
