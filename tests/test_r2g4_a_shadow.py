from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tools import run_r2g4_a_shadow as shadow
from tools import run_r2g4_shadow_matrix as matrix


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows),
        encoding="utf-8",
    )


class R2G4AShadowTests(unittest.TestCase):
    def test_shadow_watchdog_times_out_without_blocking_caller(self) -> None:
        with self.assertRaises(matrix._ShadowTimeout):
            matrix._call_with_timeout(lambda: __import__("time").sleep(0.05), 0.001)

    def test_shadow_watchdog_returns_completed_value(self) -> None:
        self.assertEqual(matrix._call_with_timeout(lambda: "ok", 0.5), "ok")

    def test_prepare_preserves_mixed_id_types_and_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.json"
            manifest = root / "neutral.jsonl"
            receipt = root / "prepare_receipt.json"
            source.write_text(
                json.dumps(
                    [
                        {"id": 1, "wake_text": "打开", "command_audio_path": "a.wav"},
                        {"id": "1", "wake_text": "关闭", "command_audio_path": "b.wav"},
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            first = shadow.prepare_neutral_manifest(source, manifest, receipt)
            second = shadow.prepare_neutral_manifest(source, manifest, receipt)
            self.assertEqual(first, second)
            rows = shadow.read_records(manifest)
            self.assertEqual([row["row_id"] for row in rows], [1, "1"])
            self.assertIsInstance(rows[0]["row_id"], int)
            self.assertIsInstance(rows[1]["row_id"], str)
            self.assertEqual(first["dataset_a_label_access"], 0)
            self.assertEqual(first["row_id_sequence_sha256"], shadow._sequence_digest([1, "1"]))

    def test_prepare_rejects_label_fields_before_writing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.jsonl"
            manifest = root / "neutral.jsonl"
            _write_jsonl(source, [{"id": "x", "split": "pos", "wake_text": "唤醒"}])
            with self.assertRaises(shadow.ShadowError):
                shadow.prepare_neutral_manifest(source, manifest)
            self.assertFalse(manifest.exists())

    def _build_fixture(self, root: Path) -> dict[str, Path]:
        source = root / "input.jsonl"
        manifest = root / "neutral.jsonl"
        predictions = root / "candidate.jsonl"
        baseline = root / "baseline.jsonl"
        labels = root / "labels.jsonl"
        clusters = root / "clusters.jsonl"
        _write_jsonl(
            source,
            [
                {"id": 1, "wake_text": "唤醒一", "command_audio_path": "a.wav"},
                {"id": "two", "wake_text": "唤醒二", "command_audio_path": "b.wav"},
                {"id": 3, "wake_text": "唤醒三", "command_audio_path": "c.wav"},
                {"id": "four", "wake_text": "唤醒四", "command_audio_path": "d.wav"},
            ],
        )
        shadow.prepare_neutral_manifest(source, manifest)
        ids = [row["row_id"] for row in shadow.read_records(manifest)]
        _write_jsonl(
            predictions,
            [
                {"row_id": ids[0], "content": "甲乙"},
                {"row_id": ids[1], "content": ""},
                {"row_id": ids[2], "content": "丙"},
                {"row_id": ids[3], "content": ""},
            ],
        )
        _write_jsonl(
            baseline,
            [
                {"row_id": ids[0], "content": "甲"},
                {"row_id": ids[1], "content": "误接受"},
                {"row_id": ids[2], "content": "丙丁"},
                {"row_id": ids[3], "content": ""},
            ],
        )
        _write_jsonl(
            labels,
            [
                {"row_id": ids[0], "split": "pos", "reference_text": "甲乙"},
                {"row_id": ids[1], "split": "neg"},
                {"row_id": ids[2], "split": "pos", "reference_text": "丙丁"},
                {"row_id": ids[3], "split": "neg"},
            ],
        )
        _write_jsonl(
            clusters,
            [
                {"row_id": ids[0], "cluster_id": "speaker-a"},
                {"row_id": ids[1], "cluster_id": "speaker-a"},
                {"row_id": ids[2], "cluster_id": "speaker-b"},
                {"row_id": ids[3], "cluster_id": "speaker-b"},
            ],
        )
        return {
            "manifest": manifest,
            "predictions": predictions,
            "baseline": baseline,
            "labels": labels,
            "clusters": clusters,
        }

    def test_seal_rejects_forbidden_prediction_and_evaluation_requires_seal(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = self._build_fixture(root)
            bad = root / "bad.jsonl"
            _write_jsonl(bad, [{"row_id": 1, "content": "甲乙", "reference_text": "泄漏"}, {"row_id": "two", "content": ""}, {"row_id": 3, "content": "丙"}, {"row_id": "four", "content": ""}])
            with self.assertRaises(shadow.ShadowError):
                shadow.seal_predictions(fixture["manifest"], bad, root / "bad_out")
            with self.assertRaises(shadow.ShadowError):
                shadow.evaluate_sealed(fixture["manifest"], fixture["labels"], fixture["clusters"], output_path=root / "eval.json")

    def test_seal_and_one_time_evaluation_report_metrics_and_bootstrap(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = self._build_fixture(root)
            output_dir = root / "sealed"
            seal = shadow.seal_predictions(fixture["manifest"], fixture["predictions"], output_dir)
            self.assertEqual(seal["status"], "PREDICTIONS_SEALED_BEFORE_LABEL_JOIN")
            self.assertEqual(seal["dataset_a_label_access"], 0)
            sealed_rows = shadow.read_records(seal["sealed_prediction"]["path"])
            self.assertEqual(list(sealed_rows[0]), ["content", "row_id"])
            self.assertNotIn("split", sealed_rows[0])

            result_path = output_dir / "evaluation.json"
            result = shadow.evaluate_sealed(
                fixture["manifest"],
                fixture["labels"],
                fixture["clusters"],
                seal_receipt_path=output_dir / "prediction_seal_receipt.json",
                baseline_predictions_path=fixture["baseline"],
                output_path=result_path,
                bootstrap_iters=2000,
                seed=7,
            )
            self.assertEqual(result["dataset_a_label_access"], 1)
            self.assertEqual(result["label_join_count"], 1)
            self.assertEqual(result["metrics"]["candidate"]["errors"], 1)
            self.assertEqual(result["metrics"]["candidate"]["false_accepts"], 0)
            self.assertEqual(result["metrics"]["candidate"]["rr"], 1.0)
            self.assertEqual(result["metrics"]["baseline"]["false_accepts"], 1)
            self.assertEqual(result["delta_candidate_minus_baseline"]["new_false_accepts"], -1)
            bootstrap = result["paired_cluster_bootstrap"]
            self.assertTrue(bootstrap["paired"])
            self.assertEqual(bootstrap["requested_replicates"], 2000)
            self.assertEqual(bootstrap["valid_replicates"], 2000)

            # Existing evaluation receipt is returned without opening labels.
            fixture["labels"].unlink()
            repeated = shadow.evaluate_sealed(
                fixture["manifest"],
                fixture["labels"],
                fixture["clusters"],
                seal_receipt_path=output_dir / "prediction_seal_receipt.json",
                baseline_predictions_path=fixture["baseline"],
                output_path=result_path,
                bootstrap_iters=2000,
                seed=7,
            )
            self.assertEqual(repeated, result)

    def test_bootstrap_is_deterministic(self) -> None:
        joined = [
            {"row_id": "a", "positive": True, "reference": "甲", "cluster_id": "s1"},
            {"row_id": "b", "positive": False, "reference": "", "cluster_id": "s1"},
            {"row_id": "c", "positive": True, "reference": "乙", "cluster_id": "s2"},
            {"row_id": "d", "positive": False, "reference": "", "cluster_id": "s2"},
        ]
        first = shadow.paired_cluster_bootstrap(joined, ["甲", "" , "", ""], ["", "误", "乙", ""], iterations=2000, seed=19)
        second = shadow.paired_cluster_bootstrap(joined, ["甲", "" , "", ""], ["", "误", "乙", ""], iterations=2000, seed=19)
        self.assertEqual(first, second)

    def test_failed_post_join_evaluation_cannot_reconsume_labels(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = self._build_fixture(root)
            output_dir = root / "sealed"
            shadow.seal_predictions(fixture["manifest"], fixture["predictions"], output_dir)
            output = output_dir / "failed_eval.json"
            # Omit clusters: labels are read and marked consumed, then the
            # protocol must fail closed instead of allowing a second join.
            with self.assertRaises(shadow.ShadowError):
                shadow.evaluate_sealed(
                    fixture["manifest"],
                    fixture["labels"],
                    seal_receipt_path=output_dir / "prediction_seal_receipt.json",
                    output_path=output,
                    bootstrap_iters=10,
                )
            marker = output_dir / "failed_eval.json.label_join_started.json"
            self.assertTrue(marker.exists())
            with self.assertRaises(shadow.ShadowError):
                shadow.evaluate_sealed(
                    fixture["manifest"],
                    fixture["labels"],
                    fixture["clusters"],
                    seal_receipt_path=output_dir / "prediction_seal_receipt.json",
                    output_path=output,
                    bootstrap_iters=10,
                )

    def test_embedded_cluster_assignments_do_not_reread_label_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = self._build_fixture(root)
            label_rows = shadow.read_records(fixture["labels"])
            for index, row in enumerate(label_rows):
                row["cluster_id"] = "speaker-a" if index < 2 else "speaker-b"
            _write_jsonl(fixture["labels"], label_rows)
            output_dir = root / "sealed"
            shadow.seal_predictions(fixture["manifest"], fixture["predictions"], output_dir)
            original_reader = shadow.read_records
            calls: list[Path] = []

            def tracking_reader(path: str | Path) -> list[dict]:
                calls.append(Path(path).resolve())
                return original_reader(path)

            with mock.patch.object(shadow, "read_records", side_effect=tracking_reader):
                shadow.evaluate_sealed(
                    fixture["manifest"],
                    fixture["labels"],
                    fixture["labels"],
                    seal_receipt_path=output_dir / "prediction_seal_receipt.json",
                    output_path=output_dir / "evaluation.json",
                    bootstrap_iters=20,
                )
            self.assertEqual(calls.count(fixture["labels"].resolve()), 1)


if __name__ == "__main__":
    unittest.main()
