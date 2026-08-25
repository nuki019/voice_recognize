from __future__ import annotations

import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import v48_v56_throughput_quality as subject


def _synthetic_build_payload(*, forbidden_trace: bool = False, omit: str | None = None):
    identifiers = ["row_0"]
    predictions = {}
    traces = {}
    for candidate in subject.V56_CANDIDATES:
        if candidate == omit:
            continue
        predictions[candidate] = [{"row_id": "row_0", "content": "打开灯"}]
        trace = {"row_id": "row_0", "decision": "keep"}
        if forbidden_trace:
            trace["nested"] = {"reference": "禁止泄漏"}
        traces[candidate] = [trace]
    return identifiers, predictions, traces


class ThroughputQualityTests(unittest.TestCase):
    def test_candidate_names_stay_fixed_and_batch1_claim_is_narrow(self) -> None:
        spec = subject.protocol()
        self.assertFalse(spec["candidate_identity"]["rename_candidates"])
        self.assertFalse(spec["candidate_identity"]["add_algorithm_version"])
        self.assertEqual(tuple(spec["candidate_identity"]["v56_candidates"]), subject.V56_CANDIDATES)
        self.assertFalse(spec["execution_contract"]["claim_v56b_v56c_v56d_true_batch1_efficiency"])
        self.assertFalse(spec["execution_contract"]["claim_dataset_a_v56_true_batch1_execution"])
        self.assertTrue(spec["execution_contract"]["final_submission_candidate_requires_new_true_batch1_efficiency_retest"])
        self.assertEqual(spec["execution_contract"]["formal_default_profile_unchanged"], "v5_post_block")

    def test_build_fails_closed_when_any_v56_candidate_is_missing(self) -> None:
        payload = _synthetic_build_payload(omit="V56d_conflict_only_expensive_path")
        config = {"fresh_external_test": {"rows": 1}, "forbidden_prediction_fields": ["reference"]}
        with (
            mock.patch.object(subject.parent, "_require_frozen_runner"),
            mock.patch.object(subject.parent, "_v56_baseline", return_value="V55a_acoustic_only"),
            mock.patch.object(subject.parent, "build_candidate_outputs", return_value=payload),
            mock.patch.object(subject.parent, "master_config", return_value={"expected_rows": 1}),
        ):
            with self.assertRaisesRegex(subject.ThroughputQualityFailure, "candidate registry drift"):
                subject._build(config, "fresh_test")

    def test_build_fails_closed_on_recursive_forbidden_trace_field(self) -> None:
        payload = _synthetic_build_payload(forbidden_trace=True)
        config = {"fresh_external_test": {"rows": 1}, "forbidden_prediction_fields": ["reference"]}
        with (
            mock.patch.object(subject.parent, "_require_frozen_runner"),
            mock.patch.object(subject.parent, "_v56_baseline", return_value="V55a_acoustic_only"),
            mock.patch.object(subject.parent, "build_candidate_outputs", return_value=payload),
            mock.patch.object(subject.parent, "master_config", return_value={"expected_rows": 1}),
        ):
            with self.assertRaisesRegex(subject.ThroughputQualityFailure, "forbidden fields"):
                subject._build(config, "a")

    def test_external_evaluation_temporarily_ignores_unrelated_batch1_receipts(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            seal_path = root / "external-seal.json"
            amendment_path = root / "external-amendment.json"
            evaluation_path = root / "fresh_test" / "V48_V56_FRESH_TEST_EVALUATION_RECEIPT.json"
            seal_path.write_text("{}\n", encoding="utf-8")
            original_efficiency = lambda _cfg, _split: {"sentinel": {}}
            observed = {}

            def fake_evaluate(_args: argparse.Namespace) -> None:
                observed["during"] = subject.parent._efficiency_receipts({}, "fresh_test")
                evaluation_path.parent.mkdir(parents=True, exist_ok=True)
                evaluation_path.write_text(
                    json.dumps({"candidates": {"V56a_skip_equal_qwen": {}}}) + "\n",
                    encoding="utf-8",
                )

            with (
                mock.patch.object(subject, "_require_freeze", return_value={}),
                mock.patch.object(subject, "cfg", return_value={}),
                mock.patch.object(subject, "EXTERNAL_SEAL_PATH", seal_path),
                mock.patch.object(subject, "EXTERNAL_EVAL_PATH", amendment_path),
                mock.patch.object(subject.parent, "external_root", return_value=root),
                mock.patch.object(subject.parent, "stage_evaluate_external", side_effect=fake_evaluate),
                mock.patch.object(subject.parent, "_efficiency_receipts", original_efficiency),
            ):
                subject.stage_evaluate_external(argparse.Namespace())
                self.assertEqual(observed["during"], {})
                self.assertIs(subject.parent._efficiency_receipts, original_efficiency)
            self.assertTrue(amendment_path.is_file())

    def test_v56_final_lineage_is_throughput_diagnostic_and_patch_is_restored(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            a_seal = root / "a-seal.json"
            amendment_path = root / "total-amendment.json"
            total_path = root / "V43_V56_TOTAL_EVALUATION_RECEIPT.json"
            a_seal.write_text("{}\n", encoding="utf-8")
            baseline_lineage = lambda candidate: f"original:{candidate}"
            observed = {}

            def fake_evaluate(_args: argparse.Namespace) -> None:
                observed["v56"] = subject.parent._lineage_class("V56a_skip_equal_qwen")
                observed["v55"] = subject.parent._lineage_class("V55a_acoustic_only")
                total_path.write_text(
                    json.dumps({"candidates": {"V56a_skip_equal_qwen": {}}, "blocked_candidates": {}}) + "\n",
                    encoding="utf-8",
                )

            with (
                mock.patch.object(subject, "_require_freeze", return_value={}),
                mock.patch.object(subject, "A_SEAL_PATH", a_seal),
                mock.patch.object(subject, "OUTPUT_ROOT", root),
                mock.patch.object(subject, "TOTAL_AMENDMENT_PATH", amendment_path),
                mock.patch.object(subject.parent, "stage_evaluate_a", side_effect=fake_evaluate),
                mock.patch.object(subject.parent, "_lineage_class", baseline_lineage),
                mock.patch.object(subject.parent, "master_config", return_value={}),
                mock.patch.object(subject.parent, "master_protected_hashes", return_value={}),
            ):
                subject.stage_evaluate_a(argparse.Namespace())
                self.assertEqual(
                    observed["v56"],
                    "external_frozen_clean_throughput_batch_quality_diagnostic_requires_batch1_efficiency_retest",
                )
                self.assertEqual(observed["v55"], "original:V55a_acoustic_only")
                self.assertIs(subject.parent._lineage_class, baseline_lineage)
            self.assertTrue(amendment_path.is_file())


if __name__ == "__main__":
    unittest.main()
