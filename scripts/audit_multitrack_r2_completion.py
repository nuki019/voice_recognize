"""Independent completion audit for the frozen multitrack R2 protocol run.

The audit reads only already-sealed predictions, traces, receipts, and derived
evaluation artifacts.  It never opens the Dataset A label snapshot.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from src import multitrack_semantic_r2 as r2


REQUIRED_CANDIDATE_FILES = {
    "protocol.json",
    "prepare_receipt.json",
    "prediction_seal_receipt.json",
    "predictions_sealed.jsonl",
    "decision_trace_sealed.jsonl",
    "evaluation_rows.csv",
    "evaluation_receipt.json",
    "experiment_matrix.csv",
    "result.md",
}

REQUIRED_SHARED_RECEIPTS = {
    "R2_PROTOCOL_FREEZE_RECEIPT.json",
    "A_NEUTRAL_MANIFEST_RECEIPT.json",
    "WAKE_SLIDING_SEPARATION_RECEIPT.json",
    "WAKE_ENROLLMENT_BANK_RECEIPT.json",
    "COMMAND_SLIDING_SEPARATION_RECEIPT.json",
    "LOCAL_TRACK_CLEANING_RECEIPT.json",
    "TARGET_PATH_RECEIPT.json",
    "VARIABLE_GLOBAL_CLUSTER_RECEIPT.json",
    "TARGET_RECONSTRUCTION_RECEIPT.json",
    "TARGET_MULTI_ASR_RECEIPT.json",
    "HYPOTHESIS_BUILD_RECEIPT.json",
    "PROMPT_FREEZE_RECEIPT.json",
    "QWEN_OVERLAP_SELECTOR_RECEIPT.json",
    "QWEN_BINARY_RECEIPT.json",
    "QWEN_FINAL_SELECTOR_RECEIPT.json",
    "ALL_CANDIDATES_SEALED_RECEIPT.json",
    "ALL_CANDIDATES_VERIFIED_RECEIPT.json",
    "DATASET_A_EVALUATION_STARTED_RECEIPT.json",
    "R2_TOTAL_EVALUATION_RECEIPT.json",
}


def _csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _run_check(command: list[str]) -> dict[str, Any]:
    completed = subprocess.run(
        command,
        cwd=r2.ROOT,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        check=False,
    )
    return {
        "command": command,
        "exit_code": completed.returncode,
        "stdout": completed.stdout.strip(),
        "stderr": completed.stderr.strip(),
    }


def audit() -> dict[str, Any]:
    cfg = r2.config()
    root = r2.output_root(cfg)
    issues: list[str] = []

    missing_shared = sorted(name for name in REQUIRED_SHARED_RECEIPTS if not (root / name).is_file())
    if missing_shared:
        issues.append(f"missing shared receipts: {missing_shared}")
    shared_receipt_hashes = {
        name: r2.sha256_file(root / name)
        for name in sorted(REQUIRED_SHARED_RECEIPTS)
        if (root / name).is_file()
    }
    if (root / "R2_ACTIVE_WRITER.lock").exists():
        issues.append("R2 active-writer lock still exists after pipeline exit")

    neutral = r2.read_jsonl(root / "a_neutral_manifest.jsonl")
    neutral_ids = [str(row["row_id"]) for row in neutral]
    expected_candidates = list(map(str, cfg["candidates"]))
    candidate_root = root / "candidates"
    observed_candidates = sorted(path.name for path in candidate_root.iterdir() if path.is_dir())
    if sorted(expected_candidates) != observed_candidates:
        issues.append("candidate directory set differs from the frozen 14-candidate set")

    all_verified = r2.read_json(root / "ALL_CANDIDATES_VERIFIED_RECEIPT.json")
    total = r2.read_json(root / "R2_TOTAL_EVALUATION_RECEIPT.json")
    per_candidate: dict[str, Any] = {}
    for candidate in expected_candidates:
        directory = candidate_root / candidate
        observed_files = {path.name for path in directory.iterdir() if path.is_file()}
        if observed_files != REQUIRED_CANDIDATE_FILES:
            issues.append(
                f"{candidate}: file set mismatch missing={sorted(REQUIRED_CANDIDATE_FILES-observed_files)} "
                f"extra={sorted(observed_files-REQUIRED_CANDIDATE_FILES)}"
            )

        predictions = r2.read_jsonl(directory / "predictions_sealed.jsonl")
        traces = r2.read_jsonl(directory / "decision_trace_sealed.jsonl")
        prediction_ids = [str(row.get("row_id")) for row in predictions]
        trace_ids = [str(row.get("row_id")) for row in traces]
        exact_prediction_schema = all(
            set(row) == {"row_id", "content"}
            and isinstance(row.get("row_id"), str)
            and isinstance(row.get("content"), str)
            for row in predictions
        )
        forbidden = sorted(set(r2.forbidden_hits(predictions) + r2.forbidden_hits(traces)))
        if prediction_ids != neutral_ids:
            issues.append(f"{candidate}: sealed prediction order/coverage mismatch")
        if trace_ids != neutral_ids:
            issues.append(f"{candidate}: sealed trace order/coverage mismatch")
        if not exact_prediction_schema:
            issues.append(f"{candidate}: sealed prediction schema is not exactly row_id/content")
        if forbidden:
            issues.append(f"{candidate}: forbidden fields in seal: {forbidden}")

        seal = r2.read_json(directory / "prediction_seal_receipt.json")
        prepare = r2.read_json(directory / "prepare_receipt.json")
        evaluation = r2.read_json(directory / "evaluation_receipt.json")
        evaluation_rows = _csv_rows(directory / "evaluation_rows.csv")
        matrix_rows = _csv_rows(directory / "experiment_matrix.csv")
        result_text = (directory / "result.md").read_text(encoding="utf-8")

        checks = {
            "files": len(observed_files),
            "prediction_rows": len(predictions),
            "trace_rows": len(traces),
            "evaluation_rows": len(evaluation_rows),
            "experiment_matrix_rows": len(matrix_rows),
            "prediction_schema_exact": exact_prediction_schema,
            "forbidden_field_hits": forbidden,
            "prediction_sha256": r2.sha256_file(directory / "predictions_sealed.jsonl"),
            "trace_sha256": r2.sha256_file(directory / "decision_trace_sealed.jsonl"),
            "evaluation_rows_sha256": r2.sha256_file(directory / "evaluation_rows.csv"),
            "bootstrap_replicates": int(
                evaluation.get("paired_cluster_assignment_bootstrap", {}).get("replicates", -1)
            ),
            "mcnemar_present": isinstance(evaluation.get("mcnemar_exact"), dict),
            "holm_families": sorted(evaluation.get("holm_bonferroni", {})),
            "seal_label_access_count": int(seal.get("dataset_a_label_access_count", -1)),
            "evaluation_label_access_count": int(evaluation.get("dataset_a_label_access_count", -1)),
            "evidence_boundary_present": "A_POSTHOC_DIAGNOSTIC" in result_text,
            "formal_default_present": "run_final.ps1 -Profile v5_post_block" in result_text,
        }
        expected_verified = all_verified.get("candidates", {}).get(candidate, {})
        if checks["prediction_sha256"] != seal.get("prediction", {}).get("sha256"):
            issues.append(f"{candidate}: prediction hash differs from seal receipt")
        if checks["trace_sha256"] != seal.get("trace", {}).get("sha256"):
            issues.append(f"{candidate}: trace hash differs from seal receipt")
        if checks["prediction_sha256"] != expected_verified.get("prediction_sha256"):
            issues.append(f"{candidate}: prediction hash differs from verify-all receipt")
        if checks["trace_sha256"] != expected_verified.get("trace_sha256"):
            issues.append(f"{candidate}: trace hash differs from verify-all receipt")
        if checks["evaluation_rows_sha256"] != evaluation.get("evaluation_rows", {}).get("sha256"):
            issues.append(f"{candidate}: evaluation row hash differs from evaluation receipt")
        if int(prepare.get("rows", -1)) != 1838 or int(seal.get("rows", -1)) != 1838:
            issues.append(f"{candidate}: prepare/seal row count is not 1838")
        if len(predictions) != 1838 or len(traces) != 1838 or len(evaluation_rows) != 1838:
            issues.append(f"{candidate}: artifact row count is not 1838")
        if len(matrix_rows) != 1:
            issues.append(f"{candidate}: experiment matrix does not have one row")
        if checks["bootstrap_replicates"] != 2000:
            issues.append(f"{candidate}: bootstrap replicate count is not 2000")
        if not checks["mcnemar_present"]:
            issues.append(f"{candidate}: McNemar result missing")
        if checks["holm_families"] != ["cer_vs_v5", "quality_vs_v5", "rr_vs_v5"]:
            issues.append(f"{candidate}: Holm family set mismatch")
        if checks["seal_label_access_count"] != 0 or checks["evaluation_label_access_count"] != 1:
            issues.append(f"{candidate}: label-access transaction counts are invalid")
        if not checks["evidence_boundary_present"] or not checks["formal_default_present"]:
            issues.append(f"{candidate}: result boundary/default statement missing")
        per_candidate[candidate] = checks

    total_matrix_rows = _csv_rows(root / "experiment_matrix.csv")
    if len(total_matrix_rows) != 14:
        issues.append("total experiment_matrix.csv does not have 14 rows")
    mechanism = r2.read_json(root / "MECHANISM_ATTRIBUTION.json")
    required_mechanisms = mechanism.get("required_mechanisms", {})
    required_mechanism_prefixes = {str(index) for index in range(1, 11)}
    observed_prefixes = {str(key).split("_", 1)[0] for key in required_mechanisms}
    if not required_mechanism_prefixes.issubset(observed_prefixes):
        issues.append("one or more required mechanism-attribution items 1..10 are missing")

    verified_hash = r2.sha256_file(root / "ALL_CANDIDATES_VERIFIED_RECEIPT.json")
    evaluation_started = r2.read_json(root / "DATASET_A_EVALUATION_STARTED_RECEIPT.json")
    if evaluation_started.get("verified_receipt_sha256") != verified_hash:
        issues.append("evaluation-start transaction is not bound to the current verify-all receipt")
    if int(all_verified.get("dataset_a_label_access_count", -1)) != 0:
        issues.append("verify-all receipt reports label access before evaluation")
    if int(evaluation_started.get("dataset_a_label_access_count", -1)) != 1:
        issues.append("evaluation-start receipt does not report exactly one label access")
    if int(total.get("dataset_a_label_access_count", -1)) != 1:
        issues.append("total evaluation receipt does not report exactly one label access")
    if not bool(total.get("labels_read_only_after_every_candidate_seal_verified")):
        issues.append("total receipt does not prove labels were read after all seals")
    if total.get("evidence_class") != "A_POSTHOC_DIAGNOSTIC_ONLY":
        issues.append("total receipt evidence class is not A_POSTHOC_DIAGNOSTIC_ONLY")
    if total.get("efficiency_gate_status") != "DEFERRED_BY_USER_NOT_RUN":
        issues.append("efficiency gate is not recorded as user-deferred")
    if len(total.get("pareto_front", [])) == 0:
        issues.append("Pareto front is missing")
    multiple_testing = total.get("multiple_testing", {})
    if multiple_testing.get("method") != "Holm-Bonferroni":
        issues.append("total receipt multiple-testing method mismatch")
    if sorted(multiple_testing.get("families", {})) != ["cer_vs_v5", "quality_vs_v5", "rr_vs_v5"]:
        issues.append("total receipt Holm family set mismatch")

    efficiency_artifacts = sorted(
        str(path.relative_to(root))
        for path in root.rglob("*")
        if path.is_file() and "efficiency" in path.name.lower()
    )
    if efficiency_artifacts:
        issues.append(f"unexpected efficiency artifacts exist: {efficiency_artifacts}")

    freeze = r2.read_json(root / "R2_PROTOCOL_FREEZE_RECEIPT.json")
    frozen_hashes = freeze["hashes"]
    current_frozen_hashes = {
        "protocol": r2.sha256_file(r2.ROOT / "configs" / "multitrack_semantic_r2_protocol.json"),
        "runner": r2.sha256_file(r2.ROOT / "src" / "multitrack_semantic_r2.py"),
        "tests": r2.sha256_file(r2.ROOT / "tests" / "test_multitrack_semantic_r2.py"),
        "design": r2.sha256_file(
            r2.ROOT / "docs" / "xh202615_multitrack_acoustic_semantic_pipeline_protocol_2026-08-20.md"
        ),
    }
    for name, value in current_frozen_hashes.items():
        if value != frozen_hashes.get(name):
            issues.append(f"frozen {name} hash drifted")
    protected = r2.protected_hashes(cfg)
    if protected != freeze.get("protected_files"):
        issues.append("formal protected file hashes drifted")

    adaptation = r2.read_json(root / "COMMAND_SEPARATION_BATCH_ADAPTATION_RECEIPT.json")
    command_separation = r2.read_json(root / "COMMAND_SLIDING_SEPARATION_RECEIPT.json")
    if bool(adaptation.get("candidate_definition_changed")) or bool(adaptation.get("frozen_files_changed")):
        issues.append("operational batch adaptation claims a frozen/candidate change")
    if int(adaptation.get("resume_checkpoint", {}).get("done", -1)) != 384:
        issues.append("operational batch adaptation resume checkpoint mismatch")
    if int(command_separation.get("rows", -1)) != 1838 or int(command_separation.get("windows", -1)) != 4371:
        issues.append("command separation coverage mismatch")
    if int(command_separation.get("technical_errors", -1)) != 0:
        issues.append("command separation technical errors are nonzero")
    prefix_histogram = adaptation.get("completed_prefix_batch_histogram_before_restart", {})
    resumed_histogram = command_separation.get("microbatch_histogram", {})
    prefix_windows = sum(int(batch) * int(count) for batch, count in prefix_histogram.items())
    resumed_windows = sum(int(batch) * int(count) for batch, count in resumed_histogram.items())
    if prefix_windows + resumed_windows != 4371:
        issues.append("combined pre/post-restart microbatch histogram does not cover all command windows")

    pytest_result = _run_check(
        [sys.executable, "-m", "pytest", "tests/test_multitrack_semantic_r2.py", "-q"]
    )
    ruff_result = _run_check(
        [
            sys.executable,
            "-m",
            "ruff",
            "check",
            "--select",
            "F,E9",
            "src/multitrack_semantic_r2.py",
            "tests/test_multitrack_semantic_r2.py",
            "scripts/run_multitrack_r2_vram_capped.py",
            "scripts/audit_multitrack_r2_completion.py",
        ]
    )
    if pytest_result["exit_code"] != 0:
        issues.append("frozen unit test command failed")
    if ruff_result["exit_code"] != 0:
        issues.append("static check command failed")

    return {
        "schema_version": 1,
        "artifact_type": "R2_COMPLETION_AUDIT_RECEIPT",
        "status": "COMPLETE_PROTOCOL_PLAN_AUDITED" if not issues else "COMPLETION_AUDIT_FAILED",
        "created_at": r2.utc_now(),
        "issues": issues,
        "candidate_count": len(per_candidate),
        "candidate_artifacts": per_candidate,
        "shared_receipts": shared_receipt_hashes,
        "shared_receipts_missing": missing_shared,
        "total_experiment_matrix_rows": len(total_matrix_rows),
        "pareto_front": total.get("pareto_front", []),
        "p2_metrics": total.get("candidate_results", {}).get("P2_answer_scaffold_binary_or", {}).get("metrics"),
        "p2_primary_success": bool(total.get("p2_primary_success")),
        "mechanism_items": sorted(required_mechanisms),
        "dataset_a_label_access_count_recorded": int(total.get("dataset_a_label_access_count", -1)),
        "additional_label_source_access_by_audit": 0,
        "labels_read_only_after_every_candidate_seal_verified": bool(
            total.get("labels_read_only_after_every_candidate_seal_verified")
        ),
        "evidence_class": total.get("evidence_class"),
        "efficiency_gate_status": total.get("efficiency_gate_status"),
        "efficiency_artifacts": efficiency_artifacts,
        "frozen_hashes": current_frozen_hashes,
        "protected_files": protected,
        "operational_batch_adaptation_receipt_sha256": r2.sha256_file(
            root / "COMMAND_SEPARATION_BATCH_ADAPTATION_RECEIPT.json"
        ),
        "command_microbatch_window_coverage": {
            "before_restart": prefix_windows,
            "after_restart": resumed_windows,
            "total": prefix_windows + resumed_windows,
        },
        "all_candidates_verified_receipt_sha256": verified_hash,
        "total_evaluation_receipt_sha256": r2.sha256_file(root / "R2_TOTAL_EVALUATION_RECEIPT.json"),
        "tests": {"pytest": pytest_result, "ruff": ruff_result},
        "audit_script": {
            "path": str(Path(__file__).resolve()),
            "sha256": r2.sha256_file(Path(__file__).resolve()),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-receipt", action="store_true")
    args = parser.parse_args()
    result = audit()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["issues"]:
        raise SystemExit(1)
    if args.write_receipt:
        path = r2.output_root(r2.config()) / "R2_COMPLETION_AUDIT_RECEIPT.json"
        if path.exists():
            raise RuntimeError(f"immutable audit receipt already exists: {path}")
        r2.write_json_new(path, result)


if __name__ == "__main__":
    main()
