from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import v48_v56_a_alignment_r2 as subject


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def _fixture(root: Path):
    paired_root = root / "paired"
    neutral_root = root / "neutral"
    paired_root.mkdir()
    neutral_root.mkdir()
    paired = []
    neutral = []
    for index, payload in enumerate((b"first", b"second", b"third")):
        wake = paired_root / f"wake_{index}.wav"
        command = paired_root / f"command_{index}.wav"
        wake.write_bytes(b"wake-" + payload)
        command.write_bytes(b"command-" + payload)
        paired.append(
            {
                "row_id": f"row_{index}",
                "wake_audio_path": wake.name,
                "command_audio_path": command.name,
                "wake_sha256": _hash(wake),
                "command_sha256": _hash(command),
            }
        )
        source_wake = neutral_root / f"a_{index}.wav"
        source_command = neutral_root / f"b_{index}.wav"
        source_wake.write_bytes(wake.read_bytes())
        source_command.write_bytes(command.read_bytes())
        neutral.append({"唤醒音频": source_wake.name, "识别音频": source_command.name, "唤醒文本": f"wake {index}"})
    return paired, neutral, paired_root, neutral_root


def test_hash_join_restores_paired_order() -> None:
    with tempfile.TemporaryDirectory() as name:
        paired, neutral, paired_root, neutral_root = _fixture(Path(name))
        aligned, audit = subject.align_neutral_sources(paired, [neutral[2], neutral[0], neutral[1]], paired_root, neutral_root)
        assert [row["唤醒文本"] for row in aligned] == ["wake 0", "wake 1", "wake 2"]
        assert audit["rows"] == 3
        assert audit["permutation_changed_rows"] == 3
        assert audit["identity_order"] is False


def test_hash_join_rejects_duplicate_neutral_pair() -> None:
    with tempfile.TemporaryDirectory() as name:
        paired, neutral, paired_root, neutral_root = _fixture(Path(name))
        duplicated = [neutral[0], dict(neutral[0]), neutral[2]]
        try:
            subject.align_neutral_sources(paired, duplicated, paired_root, neutral_root)
        except subject.AlignmentFailure as error:
            assert "duplicate audio pairs" in str(error)
        else:
            raise AssertionError("duplicate neutral audio pair must fail")


def test_hash_join_rejects_missing_pair() -> None:
    with tempfile.TemporaryDirectory() as name:
        paired, neutral, paired_root, neutral_root = _fixture(Path(name))
        replacement_wake = neutral_root / "replacement.wav"
        replacement_wake.write_bytes(b"unmatched")
        changed = [dict(row) for row in neutral]
        changed[1]["唤醒音频"] = replacement_wake.name
        try:
            subject.align_neutral_sources(paired, changed, paired_root, neutral_root)
        except subject.AlignmentFailure as error:
            assert "key sets differ" in str(error)
        else:
            raise AssertionError("missing audio-pair match must fail")


def test_atomic_json_is_replay_deterministic() -> None:
    with tempfile.TemporaryDirectory() as name:
        path = Path(name) / "receipt.json"
        payload = {"status": "ok", "rows": 3}
        first = subject.write_json(path, payload)
        second = subject.write_json(path, payload)
        assert first == second
        try:
            subject.write_json(path, {"status": "drift"})
        except subject.AlignmentFailure:
            pass
        else:
            raise AssertionError("existing receipt drift must fail")


def main() -> None:
    tests = [value for key, value in sorted(globals().items()) if key.startswith("test_") and callable(value)]
    for test in tests:
        test()
    print(f"PASS {len(tests)} tests")


if __name__ == "__main__":
    main()
