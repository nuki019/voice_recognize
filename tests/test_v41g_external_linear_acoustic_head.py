from __future__ import annotations

import copy
from pathlib import Path

import numpy as np

from src import v41g_external_linear_acoustic_head as v41g


ROOT = Path(__file__).resolve().parents[1]


def payload(selected: int = 0) -> dict[str, np.ndarray]:
    scores = np.asarray(
        [
            [[0.7, 0.1], [0.2, 0.6]],
            [[0.8, 0.1], [0.1, 0.7]],
            [[0.6, 0.2], [0.2, 0.5]],
        ],
        dtype=np.float32,
    )
    return {
        "wake_content_selected_track": np.asarray(selected, dtype=np.int8),
        "tracks_to_wake_tracks": scores,
        "wake_content_similarity": np.asarray([0.9, 0.2], dtype=np.float32),
        "wake_content_margin": np.asarray(0.7, dtype=np.float32),
        "raw_to_raw": np.asarray(999.0, dtype=np.float32),
        "raw_to_wake_tracks": np.full(2, 999.0, dtype=np.float32),
        "tracks_to_raw": np.full((3, 2), 999.0, dtype=np.float32),
    }


def test_protocol_freezes_three_external_operating_points() -> None:
    cfg = v41g.load_protocol(ROOT / "configs" / "v41g_external_linear_acoustic_head.json")
    assert cfg["evidence_boundary"]["dataset_a_label_access"] == 0
    assert cfg["linear_head"]["raw_wake_scores_forbidden"] is True
    assert cfg["linear_head"]["qwen_features_forbidden"] is True
    assert [row["false_accept_budget_of_1200"] for row in cfg["linear_head"]["operating_points"]] == [5, 8, 10]
    assert v41g._primary_name(cfg) == "primary_knee_5fa"


def test_feature_contract_is_71d_and_ignores_raw_wake_scores() -> None:
    eres = payload()
    campp = payload()
    baseline = v41g.feature_vector(eres, campp)
    assert baseline.shape == (71,)
    assert len(v41g.feature_names()) == 71

    changed_eres = copy.deepcopy(eres)
    changed_campp = copy.deepcopy(campp)
    for changed in (changed_eres, changed_campp):
        changed["raw_to_raw"] = np.asarray(-999.0, dtype=np.float32)
        changed["raw_to_wake_tracks"][:] = -999.0
        changed["tracks_to_raw"][:] = -999.0
    np.testing.assert_array_equal(v41g.feature_vector(changed_eres, changed_campp), baseline)


def test_operating_point_selection_respects_false_accept_budget() -> None:
    probabilities = np.asarray([0.95, 0.85, 0.75, 0.65, 0.55, 0.45])
    labels = np.asarray([1, 1, 1, 0, 0, 0])
    conditions = np.asarray(
        ["clean_target_present", "command_overlap", "command_overlap", "target_absent", "wrong_enrollment", "target_absent"]
    )
    point = v41g.select_operating_point(probabilities, labels, conditions, 1, 1)
    assert point["target_recall"] == 1.0
    assert point["false_accepts"] == 1
    assert point["threshold"] == 0.65


def test_identity_tracker_is_label_free_and_chooses_joint_best_track() -> None:
    eres = payload()
    campp = payload()
    assert v41g._identity_tracker_path(eres, campp) == [0, 0, 0]
    changed_eres = copy.deepcopy(eres)
    changed_campp = copy.deepcopy(campp)
    for changed in (changed_eres, changed_campp):
        changed["tracks_to_wake_tracks"][1, 0, 0] = 0.1
        changed["tracks_to_wake_tracks"][1, 1, 0] = 0.99
    assert v41g._identity_tracker_path(changed_eres, changed_campp) == [0, 1, 0]


def test_core_context_restores_v41b_globals() -> None:
    protocol = ROOT / "configs" / "v41g_external_linear_acoustic_head.json"
    old_id = v41g.core.PROTOCOL_ID
    old_loader = v41g.core.load_protocol
    with v41g.core_v41g_context(protocol):
        assert v41g.core.PROTOCOL_ID == v41g.PROTOCOL_ID
        assert v41g.core.load_protocol is not old_loader
    assert v41g.core.PROTOCOL_ID == old_id
    assert v41g.core.load_protocol is old_loader
