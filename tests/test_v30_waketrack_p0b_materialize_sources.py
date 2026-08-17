from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.v30_waketrack_p0b_materialize_sources import (
    referenced_members,
    safe_output_path,
    speaker_from_member,
    split_speaker_map,
)


class V30P0BMaterializationTests(unittest.TestCase):
    def test_speaker_from_member(self) -> None:
        member = "LibriSpeech/train-clean-100/19/198/19-198-0000.flac"
        self.assertEqual(speaker_from_member(member), "19")
        with self.assertRaises(ValueError):
            speaker_from_member("../bad.flac")

    def test_referenced_members_ignores_null(self) -> None:
        rows = [{
            "enrollment_archive_member": "a.flac",
            "target_archive_member": None,
            "interferer_archive_member": "b.flac",
        }]
        self.assertEqual(referenced_members(rows), {"a.flac", "b.flac"})

    def test_split_map_rejects_overlap(self) -> None:
        manifest = {"splits": {"train": [{"speaker_id": "1"}], "dev": [{"speaker_id": "1"}]}}
        with self.assertRaises(RuntimeError):
            split_speaker_map(manifest)

    def test_safe_output_path_stays_below_root(self) -> None:
        member = "LibriSpeech/train-clean-100/19/198/19-198-0000.flac"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = safe_output_path(root, "train", member)
            path.relative_to(root.resolve())
            self.assertEqual(path.name, "19-198-0000.flac")


if __name__ == "__main__":
    unittest.main()
