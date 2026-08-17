from __future__ import annotations

import numpy as np
import pandas as pd

from src.v30_p0n_three_way_selector_cv import (
    ACTION_FIRERED_RAW,
    ACTION_REJECT,
    ACTION_SEPARATED,
    ONLINE_FEATURE_NAMES,
    offline_targets,
    source_actions,
    track_pair_features,
    validate_online_schema,
)


def test_online_schema_has_no_label_or_oracle_fields() -> None:
    validate_online_schema(ONLINE_FEATURE_NAMES)
    lowered = " ".join(ONLINE_FEATURE_NAMES).lower()
    for forbidden in ("split", "reference", "label", "cer", "oracle", "manual"):
        assert forbidden not in lowered


def test_track_features_are_invariant_to_global_track_swap() -> None:
    eres = np.asarray([[0.8, 0.2], [0.7, 0.1], [0.3, 0.6]], dtype=np.float64)
    campp = np.asarray([[0.4, 0.1], [0.5, 0.2], [0.2, 0.7]], dtype=np.float64)
    left = track_pair_features(eres, campp)
    right = track_pair_features(eres[:, ::-1], campp[:, ::-1])
    assert left == right


def test_oracle_tie_prefers_reject_then_raw_then_separated() -> None:
    rejected = pd.DataFrame(
        [
            {
                "row_id": "row_a",
                "split": "pos",
                "reference_text": "开灯",
                "v5_errors": 2,
                "cluster_id": "c1",
            },
            {
                "row_id": "row_b",
                "split": "pos",
                "reference_text": "开灯",
                "v5_errors": 2,
                "cluster_id": "c2",
            },
            {
                "row_id": "row_c",
                "split": "neg",
                "reference_text": "",
                "v5_errors": 0,
                "cluster_id": "c3",
            },
        ]
    )
    presence, source, errors, groups = offline_targets(
        rejected,
        ["", "开灯", "乱说"],
        ["", "开灯", "开灯"],
        np.asarray([False, True, True]),
        np.asarray([False, True, True]),
    )
    assert presence.tolist() == [1, 1, 0]
    assert source.tolist() == [ACTION_REJECT, ACTION_FIRERED_RAW, ACTION_REJECT]
    assert errors[1, ACTION_FIRERED_RAW] == errors[1, ACTION_SEPARATED] == 0
    assert groups.tolist() == ["c1", "c2", "c3"]


def test_source_action_never_selects_a_guard_failed_text() -> None:
    probabilities = np.asarray(
        [
            [0.01, 0.98, 0.01],
            [0.01, 0.10, 0.89],
            [0.60, 0.20, 0.20],
        ],
        dtype=np.float64,
    )
    actions = source_actions(
        "learned_reject_raw_separated",
        probabilities,
        np.asarray([False, True, True]),
        np.asarray([True, False, True]),
    )
    assert actions.tolist() == [ACTION_REJECT, ACTION_FIRERED_RAW, ACTION_REJECT]
