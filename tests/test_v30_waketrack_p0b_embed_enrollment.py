from __future__ import annotations

import unittest

from src.v30_waketrack_p0b_embed_enrollment import required_enrollments, source_path_map


class V30P0BEnrollmentEmbeddingTests(unittest.TestCase):
    def test_required_enrollments_excludes_evaluation(self) -> None:
        rows = [
            {"split": "train", "enrollment_archive_member": "a"},
            {"split": "dev", "enrollment_archive_member": "b"},
            {"split": "evaluation", "enrollment_archive_member": "c"},
        ]
        self.assertEqual(required_enrollments(rows, {"train", "dev"}), {"a": "train", "b": "dev"})

    def test_required_enrollment_cannot_cross_split(self) -> None:
        rows = [
            {"split": "train", "enrollment_archive_member": "a"},
            {"split": "dev", "enrollment_archive_member": "a"},
        ]
        with self.assertRaises(RuntimeError):
            required_enrollments(rows, {"train", "dev"})

    def test_source_map_rejects_duplicates(self) -> None:
        rows = [{"archive_member": "a"}, {"archive_member": "a"}]
        with self.assertRaises(RuntimeError):
            source_path_map(rows)


if __name__ == "__main__":
    unittest.main()
