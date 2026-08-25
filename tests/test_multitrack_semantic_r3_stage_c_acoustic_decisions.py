from __future__ import annotations

import numpy as np

from src.multitrack_semantic_r3_stage_c_acoustic_decisions import (
    bank_similarity_details,
    c0_legacy_dp,
    command_candidate_features,
    forbidden_key_hits,
    load_spec,
    longest_consecutive,
    normalized_similarity,
    select_wake_candidates,
)


WAKE = {
    "normalized_edit_similarity_minimum": 0.6,
    "speaker_stability_minimum": 0.4,
    "coverage_weight": 0.7,
    "stability_weight": 0.3,
    "retain_top2_score_margin_below": 0.12,
    "maximum_target_tracks": 2,
    "maximum_interferer_tracks": 4,
}

COMMAND = {
    "target_similarity_minimum": 0.45,
    "interferer_over_target_margin": 0.03,
    "interferer_beta": 0.5,
    "minimum_adjacent_support_windows": 2,
    "top1_top2_path_margin": 0.05,
    "birth_penalty": 0.2,
    "death_penalty": 0.15,
    "beam_width": 16,
    "topk_values": [1, 2, 3],
}


def unit(index: int) -> np.ndarray:
    value = np.zeros(4, dtype=np.float32)
    value[index] = 1.0
    return value


def test_frozen_spec_is_role_blind_and_uses_d1_terminal() -> None:
    spec, _, _ = load_spec()
    assert spec["scope"]["role_key_access"] == 0
    assert spec["scope"]["dataset_a_label_access"] == 0
    assert (
        spec["inputs"]["nondestructive_text_terminal_receipt"]["terminal_id"]
        == "D1_acoustic_admitted_nondestructive_selector"
    )


def test_normalized_similarity_matches_legacy_character_definition() -> None:
    assert normalized_similarity("打开，空调！", "打开空调") == 1.0
    assert normalized_similarity("打开空调", "打开灯") == 0.5
    assert normalized_similarity("", "打开空调") == 0.0


def test_w0_selects_matching_track_and_keeps_other_as_interferer() -> None:
    candidates = [
        {
            "global_track_id": "g0",
            "wake_phrase_coverage": 1.0,
            "speaker_stability": 0.9,
            "asr_status": "ok",
        },
        {
            "global_track_id": "g1",
            "wake_phrase_coverage": 0.0,
            "speaker_stability": 0.8,
            "asr_status": "ok",
        },
    ]
    selected, interferers = select_wake_candidates(candidates, WAKE)
    assert [row["global_track_id"] for row in selected] == ["g0"]
    assert [row["global_track_id"] for row in interferers] == ["g1"]


def test_w0_top2_route_is_deterministic_and_error_rows_are_ineligible() -> None:
    candidates = [
        {
            "global_track_id": "g1",
            "wake_phrase_coverage": 0.90,
            "speaker_stability": 0.90,
            "asr_status": "ok",
        },
        {
            "global_track_id": "g0",
            "wake_phrase_coverage": 0.91,
            "speaker_stability": 0.90,
            "asr_status": "ok",
        },
        {
            "global_track_id": "g2",
            "wake_phrase_coverage": 1.0,
            "speaker_stability": 1.0,
            "asr_status": "error:RuntimeError",
        },
    ]
    selected, _ = select_wake_candidates(candidates, WAKE)
    assert [row["global_track_id"] for row in selected] == ["g0", "g1"]


def test_dual_backbone_similarity_uses_minimum_of_backbones() -> None:
    details = bank_similarity_details(unit(0), unit(1), np.stack([unit(0)]), np.stack([unit(1)]))
    assert details == {"campp": 1.0, "eres2netv2": 1.0, "dual_min": 1.0}
    mismatch = bank_similarity_details(unit(0), unit(1), np.stack([unit(0)]), np.stack([unit(2)]))
    assert mismatch["dual_min"] == 0.0


def test_longest_consecutive_ignores_duplicates_and_breaks_on_gap() -> None:
    assert longest_consecutive([4, 1, 2, 2, 5, 8]) == 2
    assert longest_consecutive([]) == 0


def test_global_command_candidate_requires_identity_margin_and_persistence() -> None:
    row = {
        "global_track_id": "g",
        "node_count": 2,
        "window_indices": [0, 1],
    }
    node_features = [{"target_dual_min": 0.8}, {"target_dual_min": 0.7}]
    result = command_candidate_features(
        global_row=row,
        campp=unit(0),
        eres2netv2=unit(1),
        target_campp=np.stack([unit(0)]),
        target_eres2netv2=np.stack([unit(1)]),
        interferer_campp=np.stack([unit(2)]),
        interferer_eres2netv2=np.stack([unit(3)]),
        total_windows=2,
        node_features=node_features,
        cfg=COMMAND,
    )
    assert result["C0_identity_pass"]
    assert result["C1_interferer_pass"]
    assert result["C2_persistence_pass"]
    assert result["C2_global_control_accepted"]
    assert result["node_target_topk_mean"]["2"] == 0.75


def test_global_command_candidate_rejects_singleton_in_mult_window_item() -> None:
    result = command_candidate_features(
        global_row={"global_track_id": "g", "node_count": 1, "window_indices": [1]},
        campp=unit(0),
        eres2netv2=unit(1),
        target_campp=np.stack([unit(0)]),
        target_eres2netv2=np.stack([unit(1)]),
        interferer_campp=np.empty((0, 4), dtype=np.float32),
        interferer_eres2netv2=np.empty((0, 4), dtype=np.float32),
        total_windows=3,
        node_features=[{"target_dual_min": 1.0}],
        cfg=COMMAND,
    )
    assert not result["C2_persistence_pass"]
    assert not result["C2_global_control_accepted"]


def test_c0_local_dp_accepts_two_adjacent_valid_nodes() -> None:
    nodes = [
        {
            "track_id": "a",
            "window_index": 0,
            "C0_node_valid": True,
            "control_score": 0.8,
        },
        {
            "track_id": "b",
            "window_index": 1,
            "C0_node_valid": True,
            "control_score": 0.8,
        },
    ]
    result = c0_legacy_dp(nodes, 2, {("a", "b"): 1.0}, COMMAND)
    assert result["accepted"]
    assert result["paths"][0]["states"] == ["a", "b"]
    assert result["paths"][0]["persistent_support_windows"] == 2


def test_c0_local_dp_rejects_isolated_node_but_allows_single_window_exception() -> None:
    node = {
        "track_id": "a",
        "window_index": 0,
        "C0_node_valid": True,
        "control_score": 0.8,
    }
    assert not c0_legacy_dp([node], 2, {}, COMMAND)["accepted"]
    assert c0_legacy_dp([node], 1, {}, COMMAND)["accepted"]


def test_forbidden_key_scan_is_recursive() -> None:
    assert forbidden_key_hits({"safe": [{"label": 1}]}, {"label"}) == {"label"}
    assert forbidden_key_hits({"target_similarity": 0.9}, {"target_speaker_id"}) == set()
