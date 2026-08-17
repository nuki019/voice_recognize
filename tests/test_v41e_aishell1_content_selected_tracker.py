from __future__ import annotations

import copy
import io
import tarfile
import tempfile
from pathlib import Path

import numpy as np

from src import v41e_aishell1_content_selected_tracker as v41e


ROOT = Path(__file__).resolve().parents[1]


def payload(selected: int = 0) -> dict[str, np.ndarray]:
    values = np.zeros((3, 2, 2), dtype=np.float32)
    return {
        "wake_content_selected_track": np.asarray(selected, dtype=np.int8),
        "tracks_to_wake_tracks": values,
        "tracks_to_raw": np.full((3, 2), 99.0, dtype=np.float32),
        "raw_to_raw": np.asarray(99.0, dtype=np.float32),
    }


def test_protocol_freezes_content_selected_only_rule() -> None:
    cfg = v41e.load_protocol(ROOT / "configs" / "v41e_aishell1_content_selected_tracker.json", verify_inputs=False)
    assert cfg["wake_track"]["raw_wake_embedding_allowed"] is False
    assert cfg["wake_track"]["dual_hypothesis_allowed"] is False
    assert cfg["fixed_rule_family"]["minimum_consecutive_windows"] == 2
    assert cfg["fixed_rule_family"]["campp_selected_track_thresholds"] == [0.4, 0.425, 0.45]


def test_fixed_rule_requires_same_track_and_consecutive_windows() -> None:
    eres = payload()
    campp = payload()
    eres["tracks_to_wake_tracks"][0, 0, 0] = 0.6
    eres["tracks_to_wake_tracks"][1, 0, 0] = 0.6
    campp["tracks_to_wake_tracks"][0, 0, 0] = 0.6
    campp["tracks_to_wake_tracks"][1, 0, 0] = 0.6
    assert v41e.fixed_rule_detail(eres, campp, 0.45)["accepted"] is True

    split_backbones = payload()
    split_backbones["tracks_to_wake_tracks"][0, 1, 0] = 0.7
    split_backbones["tracks_to_wake_tracks"][1, 1, 0] = 0.7
    assert v41e.fixed_rule_detail(eres, split_backbones, 0.45)["accepted"] is False

    nonconsecutive_eres = payload()
    nonconsecutive_campp = payload()
    for window in (0, 2):
        nonconsecutive_eres["tracks_to_wake_tracks"][window, 0, 0] = 0.7
        nonconsecutive_campp["tracks_to_wake_tracks"][window, 0, 0] = 0.7
    assert v41e.fixed_rule_detail(nonconsecutive_eres, nonconsecutive_campp, 0.45)["accepted"] is False


def test_raw_wake_scores_cannot_change_decision() -> None:
    eres = payload()
    campp = payload()
    baseline = v41e.fixed_rule_detail(eres, campp, 0.45)
    changed_eres = copy.deepcopy(eres)
    changed_campp = copy.deepcopy(campp)
    changed_eres["tracks_to_raw"][:] = -999.0
    changed_campp["tracks_to_raw"][:] = 999.0
    changed_eres["raw_to_raw"] = np.asarray(-999.0)
    changed_campp["raw_to_raw"] = np.asarray(999.0)
    changed = v41e.fixed_rule_detail(changed_eres, changed_campp, 0.45)
    assert changed == baseline


def test_core_context_restores_v41b_globals() -> None:
    old_id = v41e.core.PROTOCOL_ID
    old_loader = v41e.core.load_protocol
    with v41e.core_v41e_context():
        assert v41e.core.PROTOCOL_ID == v41e.PROTOCOL_ID
        assert v41e.core.load_protocol is v41e.load_protocol
    assert v41e.core.PROTOCOL_ID == old_id
    assert v41e.core.load_protocol is old_loader


def test_nested_speaker_archive_partition_is_read_from_member_root() -> None:
    with tempfile.TemporaryDirectory() as temporary_name:
        archive = Path(temporary_name) / "S1234.tar.gz"
        data = b"RIFFsynthetic"
        with tarfile.open(archive, "w:gz") as handle:
            member = tarfile.TarInfo("train/S1234/BAC009S1234W0001.wav")
            member.size = len(data)
            handle.addfile(member, io.BytesIO(data))
        value = v41e._speaker_archive_metadata(archive)
    assert value["speaker_id"] == "S1234"
    assert value["partition"] == "train"
    assert value["wav_members"] == 1
