from __future__ import annotations

import copy
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import v48_v56_successor as subject


def _cfg() -> dict:
    return subject.config()


def test_three_state_dp_is_track_permutation_invariant() -> None:
    cfg = _cfg()
    emissions = np.asarray([[0.72, 0.11], [0.65, 0.20], [0.08, 0.83]], dtype=np.float64)
    assert subject.permutation_dp_check(emissions, cfg)


def test_three_state_dp_symmetric_tie_is_reconstruction_safe() -> None:
    cfg = _cfg()
    emissions = np.full((3, 2), 0.4, dtype=np.float64)
    result = subject.three_state_dp(emissions, cfg)
    assert subject.permutation_dp_check(emissions, cfg)
    assert result["reconstruction_target_path"] == [0, 0, 0]


def test_four_state_global_tracker_is_track_permutation_invariant() -> None:
    cfg = _cfg()
    emissions = np.asarray([[0.72, 0.11], [0.41, 0.39], [0.08, 0.83]], dtype=np.float64)
    assert subject.global_tracker_permutation_check(emissions, cfg)
    result = subject.four_state_global_tracker(emissions, cfg)
    assert set(result) >= {"coverage", "unknown_fraction", "switch_count", "path_margin", "accepted"}


def test_global_transition_table_is_finite() -> None:
    cfg = _cfg()
    values = [subject._global_transition(left, right, cfg) for left in range(4) for right in range(4)]
    assert np.isfinite(np.asarray(values)).all()


def test_overlap_add_crossfade_is_finite_and_peak_limited() -> None:
    tracks = np.zeros((3, 2, 8), dtype=np.float32)
    tracks[:, 0, :] = 1.0
    tracks[:, 1, :] = -1.0
    result = subject.overlap_add_path(tracks, [0, 4, 8], [1, 2, 1], 16, 0.75)
    assert result.shape == (16,)
    assert np.isfinite(result).all()
    assert float(np.max(np.abs(result))) <= 0.750001


def test_family_vote_counts_correlated_tracks_as_one_family() -> None:
    cfg = _cfg()
    texts = {
        "firered_raw": "打开灯",
        "firered_track_top1": "打开灯",
        "firered_track_top2": "打开灯",
        "sensevoice_raw": "关闭灯",
        "paraformer_raw": "关闭灯",
        "v5": "关闭灯",
    }
    vote = subject.family_vote(texts, cfg)
    assert vote["text"] == "打开灯"
    assert vote["supporting_families"] == 2
    assert vote["score"] == 2.0


def test_action_sources_fall_back_without_inventing_text() -> None:
    cfg = _cfg()
    row = {
        "texts": {
            "firered_raw": "",
            "firered_track_top1": "",
            "firered_track_top2": "",
            "sensevoice_raw": "保底文本",
            "paraformer_raw": "",
            "v5": "保底文本",
        }
    }
    actions = subject.action_texts(row, cfg, {name: 1.0 for name in cfg["family_vote"]["priority"]})
    assert actions["A0_empty"] == ""
    assert actions["A1_firered_raw"] == "保底文本"
    assert actions["A2_firered_track_top1"] == "保底文本"
    assert actions["A5_firered_track_top2"] == "保底文本"


def test_track_reliability_requires_finite_aligned_nonempty_audio() -> None:
    row = {"track_qa": {"top1": {"finite": True, "track_alignment": True, "empty_track": False}}}
    assert subject._track_is_reliable(row, "top1")
    row["track_qa"]["top1"]["track_alignment"] = False
    assert not subject._track_is_reliable(row, "top1")


def test_v55_qwen_gate_requires_acoustic_and_pragmatic_acceptance() -> None:
    row = {
        "acoustic": {"target_minus_beta_interferer_max": 0.8},
        "global_tracker": {"accepted": True, "target_windows": 2},
    }
    freeze = {
        "gates": {
            "V52d_target_plus_interferer_bank": {
                "selected": {"threshold": 0.5},
                "status": "frozen",
            }
        }
    }
    actions = {"A4_family_vote": "打开灯"}
    decisions = {
        subject._text_key("打开灯"): {
            "valid": True,
            "decision": "keep",
            "response_obligation": "execute",
            "speech_act": "command",
        }
    }
    assert subject._v55_gate_state(row, freeze, decisions, actions)["qwen_eligible"]
    decisions[subject._text_key("打开灯")]["decision"] = "reject"
    decisions[subject._text_key("打开灯")]["response_obligation"] = "none"
    assert not subject._v55_gate_state(row, freeze, decisions, actions)["qwen_eligible"]


def test_v56d_conflict_gate_does_not_peek_at_top2_text() -> None:
    cfg = _cfg()
    weights = {name: 1.0 for name in cfg["family_vote"]["priority"]}
    row = {
        "texts": {
            "v5": "打开灯",
            "firered_raw": "打开灯",
            "firered_track_top1": "打开灯",
            "firered_track_top2": "完全不同的后验文本",
            "sensevoice_raw": "打开灯",
            "paraformer_raw": "打开灯",
        },
        "track_qa": {
            "top1": {"finite": True, "track_alignment": True, "empty_track": False},
            "top2": {"finite": True, "track_alignment": True, "empty_track": False},
        },
    }
    assert not subject._v56d_preliminary_conflict(row, cfg, weights)


def test_cost_sensitive_utility_has_fixed_negative_penalty() -> None:
    assert subject.action_utility("打开灯", True, "打开灯", 40.14) == 3.0
    assert subject.action_utility("打开灯", True, "", 40.14) == 0.0
    assert subject.action_utility("", False, "打开灯", 40.14) == -40.14
    assert subject.action_utility("", False, "", 40.14) == 0.0


def test_strict_final_and_recursive_forbidden_scan() -> None:
    rows = [{"row_id": "row_1", "content": "打开灯"}]
    assert all(set(row) == {"row_id", "content"} for row in rows)
    assert subject.forbidden_hits(rows, {"split", "reference", "label", "cer", "pos", "neg"}) == []
    assert subject.forbidden_hits(
        [{"row_id": "row_1", "nested": {"reference": "泄漏"}}],
        {"reference"},
    ) == ["reference"]


def test_partial_checkpoint_requires_exact_prefix() -> None:
    with tempfile.TemporaryDirectory() as name:
        path = Path(name) / "partial.jsonl"
        path.write_text(
            json.dumps({"row_id": "r0", "text": "a"}, ensure_ascii=False) + "\n"
            + json.dumps({"row_id": "r1", "text": "b"}, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        assert [row["row_id"] for row in subject._resume_partial(path, ["r0", "r1", "r2"])] == ["r0", "r1"]
        try:
            subject._resume_partial(path, ["r1", "r0", "r2"])
        except subject.SuccessorFailure:
            pass
        else:
            raise AssertionError("a reordered partial checkpoint must be rejected")


def test_qwen_global_unavailable_fails_open_to_keep(monkeypatch=None) -> None:
    cfg = copy.deepcopy(_cfg())
    with tempfile.TemporaryDirectory() as name:
        cfg["output"]["root"] = name
        originals = {
            "_all_online_texts": subject._all_online_texts,
            "load_qwen": subject.load_qwen,
            "master_config": subject.master_config,
            "master_protected_hashes": subject.master_protected_hashes,
            "git_state": subject.git_state,
        }
        try:
            subject._all_online_texts = lambda _cfg_value, _splits: {subject._text_key("打开灯"): "打开灯"}
            subject.load_qwen = lambda _master: (_ for _ in ()).throw(FileNotFoundError("missing model"))
            subject.master_config = lambda: {}
            subject.master_protected_hashes = lambda _master: {}
            subject.git_state = lambda: {"commit": "synthetic", "branch": "test", "dirty": False}
            receipt = subject.run_pragmatic_cache(cfg, ["a"])
            row = subject.read_jsonl(Path(receipt["output"]["path"]))[0]
            assert receipt["global_model_error"].startswith("FileNotFoundError")
            assert row["valid"] is False
            assert row["decision"] == "keep"
        finally:
            for key, value in originals.items():
                setattr(subject, key, value)


def test_holm_bonferroni_is_monotone() -> None:
    result = subject.holm_bonferroni({"a": 0.001, "b": 0.02, "c": 0.04})
    ordered = sorted(result.values(), key=lambda row: row["rank"])
    assert [row["adjusted_p"] for row in ordered] == sorted(row["adjusted_p"] for row in ordered)
    assert result["a"]["reject_null"] is True


def test_synthetic_label_key_is_snapshotted_and_not_reparsed() -> None:
    cfg = copy.deepcopy(_cfg())
    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        key_path = root / "key.jsonl"
        cluster_path = root / "clusters.jsonl"
        identifiers = ["r0", "r1", "r2", "r3"]
        keys = [
            {"row_id": "r0", "split": "pos", "reference_text": "开灯", "original_id": "0"},
            {"row_id": "r1", "split": "pos", "reference_text": "关灯", "original_id": "1"},
            {"row_id": "r2", "split": "neg", "reference_text": "", "original_id": "2"},
            {"row_id": "r3", "split": "neg", "reference_text": "", "original_id": "3"},
        ]
        clusters = [{"row_id": row_id, "cluster_id": f"c{index // 2}"} for index, row_id in enumerate(identifiers)]
        key_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in keys), encoding="utf-8")
        cluster_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in clusters), encoding="utf-8")
        cfg["output"]["root"] = str(root / "output")
        cfg["dataset_a_inputs"]["evaluation_key"] = str(key_path)
        cfg["dataset_a_inputs"]["evaluation_key_sha256"] = subject.sha256_file(key_path)
        cfg["dataset_a_inputs"]["cluster_assignments"] = str(cluster_path)
        cfg["dataset_a_inputs"]["cluster_assignments_sha256"] = subject.sha256_file(cluster_path)
        cfg["dataset_a_reporting"].update({"positive_rows": 2, "negative_rows": 2, "reference_characters": 4})
        originals = {
            "master_config": subject.master_config,
            "master_protected_hashes": subject.master_protected_hashes,
            "git_state": subject.git_state,
        }
        try:
            subject.master_config = lambda: {}
            subject.master_protected_hashes = lambda _master: {}
            subject.git_state = lambda: {"commit": "synthetic", "branch": "test", "dirty": False}
            first, first_receipt = subject._label_snapshot(cfg, identifiers, {"sealed": {"x": "ok"}, "blocked": {}, "missing": []})
            key_path.unlink()
            cluster_path.unlink()
            second, second_receipt = subject._label_snapshot(cfg, identifiers, {"sealed": {"x": "ok"}, "blocked": {}, "missing": []})
            assert first == second
            assert first_receipt["snapshot"]["sha256"] == second_receipt["snapshot"]["sha256"]
            assert second_receipt["dataset_a_label_join_count"] == 1
        finally:
            for key, value in originals.items():
                setattr(subject, key, value)


def test_synthetic_paired_cluster_bootstrap_detects_improvement() -> None:
    keys = [
        {"row_id": "p0", "split": "pos", "reference_text": "开灯"},
        {"row_id": "p1", "split": "pos", "reference_text": "关灯"},
        {"row_id": "n0", "split": "neg", "reference_text": ""},
        {"row_id": "n1", "split": "neg", "reference_text": ""},
    ]
    base = subject.metric_rows(keys, {"p0": "", "p1": "", "n0": "误放", "n1": ""})
    candidate = subject.metric_rows(keys, {"p0": "开灯", "p1": "关灯", "n0": "", "n1": ""})
    clusters = {"p0": "c0", "p1": "c1", "n0": "c0", "n1": "c1"}
    result = subject.paired_cluster_assignment_bootstrap(
        base,
        candidate,
        {"p0", "p1"},
        {"n0", "n1"},
        clusters,
        200,
        7,
    )
    assert result["quality_delta_candidate_minus_v5"]["ci95"][0] > 0.0


def main() -> None:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_") and callable(value)]
    for test in tests:
        test()
    print(f"PASS {len(tests)} tests")


if __name__ == "__main__":
    main()
