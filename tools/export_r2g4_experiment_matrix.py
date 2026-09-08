#!/usr/bin/env python3
"""Export an experiment matrix from an already completed A-shadow receipt.

This utility is intentionally read-only with respect to the evaluation inputs:
it never opens the Dataset-A label file and never rewrites the evaluation
receipt.  The CSV is a derived, append-only artifact for audit and reporting.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import run_r2g4_a_shadow as shadow  # noqa: E402


def _number(value: Any) -> Any:
    return value if value is not None else ""


def export(evaluation_path: Path, output_path: Path, receipt_path: Path) -> dict[str, Any]:
    if not evaluation_path.is_file():
        raise SystemExit(f"missing evaluation receipt: {evaluation_path}")
    if output_path.exists() or receipt_path.exists():
        raise SystemExit("refusing to overwrite an existing derived artifact")
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    if evaluation.get("status") != "A_SHADOW_MATRIX_EVALUATED":
        raise SystemExit("evaluation receipt is not complete")
    if evaluation.get("evaluation_class") != "A_ADAPTED_NOT_B_CLEAN":
        raise SystemExit("unexpected evaluation class")

    baseline = str(evaluation["baseline_candidate"])
    metrics = evaluation["metrics"]
    partitions = evaluation["partition_metrics"]
    paired = evaluation["paired"]
    rows: list[dict[str, Any]] = []
    for candidate, candidate_partitions in partitions.items():
        delta = paired[candidate]["delta"]
        bootstrap = paired[candidate].get("bootstrap") or {}
        bootstrap_delta = bootstrap.get("delta_candidate_minus_baseline") or {}
        if candidate == baseline:
            decision = "BASELINE"
        elif float(delta["quality_equal"]) > 0 and float(delta["cer"]) <= 0 and float(delta["rr"]) >= 0:
            decision = "QUALITY_IMPROVED"
        else:
            decision = "QUALITY_NOT_IMPROVED"
        for partition, partition_metric in candidate_partitions.items():
            if partition_metric is None:
                continue
            is_all = partition == "all"
            row = {
                "created_at": evaluation["created_at"],
                "evaluation_class": evaluation["evaluation_class"],
                "candidate": candidate,
                "partition": partition,
                **partition_metric,
                "baseline_candidate": baseline,
                "delta_cer_vs_baseline": delta["cer"] if is_all else "",
                "delta_rr_vs_baseline": delta["rr"] if is_all else "",
                "delta_quality_vs_baseline": delta["quality_equal"] if is_all else "",
                "error_characters_reduced": delta["error_characters_reduced"] if is_all else "",
                "new_false_accepts": delta["new_false_accepts"] if is_all else "",
                "bootstrap_iterations": bootstrap.get("valid_replicates", "") if is_all else "",
                "bootstrap_cer_ci95_low": _number((bootstrap_delta.get("cer") or {}).get("ci95", [None, None])[0]) if is_all else "",
                "bootstrap_cer_ci95_high": _number((bootstrap_delta.get("cer") or {}).get("ci95", [None, None])[1]) if is_all else "",
                "bootstrap_rr_ci95_low": _number((bootstrap_delta.get("rr") or {}).get("ci95", [None, None])[0]) if is_all else "",
                "bootstrap_rr_ci95_high": _number((bootstrap_delta.get("rr") or {}).get("ci95", [None, None])[1]) if is_all else "",
                "bootstrap_quality_ci95_low": _number((bootstrap_delta.get("quality_equal") or {}).get("ci95", [None, None])[0]) if is_all else "",
                "bootstrap_quality_ci95_high": _number((bootstrap_delta.get("quality_equal") or {}).get("ci95", [None, None])[1]) if is_all else "",
                "bootstrap_quality_p_not_better": _number((bootstrap_delta.get("quality_equal") or {}).get("p_not_better")) if is_all else "",
                "seed": (bootstrap.get("seed") if is_all else ""),
                "manifest_sha256": evaluation["manifest"]["sha256"],
                "runner_sha256": evaluation["runner_sha256"],
                "decision": decision if is_all else "PARTITION_DIAGNOSTIC",
            }
            rows.append(row)

    matrix_sha = shadow.write_experiment_matrix(output_path, rows)
    receipt = {
        "schema_version": 1,
        "artifact_type": "R2G4_A_SHADOW_EXPERIMENT_MATRIX_EXPORT_RECEIPT",
        "status": "EXPERIMENT_MATRIX_EXPORTED",
        "created_at": shadow.utc_now(),
        "evaluation_class": evaluation["evaluation_class"],
        "dataset_a_label_access": "not_read_by_exporter",
        "source_evaluation": {
            "path": str(evaluation_path),
            "sha256": shadow.sha256_file(evaluation_path),
            "status": evaluation["status"],
            "label_join_count": evaluation.get("label_join_count"),
        },
        "experiment_matrix": {"path": str(output_path), "sha256": matrix_sha, "rows": len(rows)},
        "candidate_names": evaluation["candidate_names"],
        "manifest": evaluation["manifest"],
        "runner_sha256": evaluation["runner_sha256"],
    }
    shadow.atomic_write_json(receipt_path, receipt)
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--receipt", required=True, type=Path)
    args = parser.parse_args(argv)
    result = export(args.evaluation, args.output, args.receipt)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
