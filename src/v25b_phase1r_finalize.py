"""Create the final, evidence-backed Phase 1R completion receipt.

This is a receipt builder only. It does not load audio, invoke ``src.infer``,
read the retired external test waveform, access Dataset A, or train a model.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_EXTERNAL_ROOT = Path(r"D:\XH-202615_V25b_external_data")
DEFAULT_SUCCESSOR_ROOT = Path(r"D:\XH-202615_V25b_successor_holdout")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(4 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest().upper()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def artifact_receipt(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "exists": path.is_file(),
        "bytes": path.stat().st_size if path.is_file() else None,
        "sha256": sha256_file(path) if path.is_file() else None,
    }


def current_git_commit(repo_root: Path) -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_root,
        text=True,
    ).strip()


def summarize_gradients(phase1r_root: Path, seed: str) -> dict[str, Any]:
    path = phase1r_root / f"gradient_contributions_seed_{seed}.csv"
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    by_loss: dict[str, list[dict[str, float]]] = {}
    for row in rows:
        loss_name = str(row["loss_name"])
        by_loss.setdefault(loss_name, []).append(
            {
                key: float(row[key])
                for key in (
                    "global_gradient_norm",
                    "cosine_with_total_gradient",
                    "gradient_wake_projection",
                    "gradient_frame_head",
                    "gradient_utterance_head",
                )
            }
        )
    summary: dict[str, Any] = {}
    for loss_name, values in sorted(by_loss.items()):
        summary[loss_name] = {
            f"mean_{key}": statistics.fmean(item[key] for item in values)
            for key in values[0]
        }
        summary[loss_name]["batch_count"] = len(values)
    return summary


def hard_negative_coverage(summary: dict[str, Any]) -> dict[str, Any]:
    hard_conditions = {
        "non_target_only",
        "target_plus_non_target",
        "target_plus_non_target_plus_noise",
    }
    composition = [
        row
        for row in summary["sample_composition"]
        if row["condition"] in hard_conditions
    ]
    by_split: dict[str, dict[str, Any]] = {}
    for split in ("train", "dev"):
        rows = [row for row in composition if row["split"] == split]
        by_split[split] = {
            "conditions": sorted(row["condition"] for row in rows),
            "recipe_count": sum(int(row["recipe_count"]) for row in rows),
            "non_target_frame_count": sum(int(row["non_target_frames"]) for row in rows),
            "non_speech_frame_count": sum(int(row["non_speech_frames"]) for row in rows),
        }
    by_seed: dict[str, Any] = {}
    for seed, seed_report in sorted(summary["seeds"].items()):
        metrics = seed_report["modes"]["correct"]["summary"]["condition_metrics"]
        by_seed[seed] = {
            condition: {
                "count": metrics[condition]["count"],
                "negative_count": metrics[condition]["negative_count"],
                "at_0.001": metrics[condition]["at_0.001"],
                "at_0.005": metrics[condition]["at_0.005"],
                "at_0.01": metrics[condition]["at_0.01"],
            }
            for condition in sorted(hard_conditions)
        }
    return {
        "definition": sorted(hard_conditions),
        "by_split": by_split,
        "correct_enrollment_by_seed": by_seed,
    }


def operating_point_evidence(summary: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for seed, seed_report in sorted(summary["seeds"].items()):
        correct = seed_report["modes"]["correct"]["summary"]
        result[seed] = {
            "fpr_0.001": correct["fpr_0.001"],
            "fpr_0.005": correct["fpr_0.005"],
            "fpr_0.01": correct["fpr_0.01"],
            "target_only": correct["condition_metrics"]["target_only"],
            "sir_buckets": correct["sir_buckets"],
            "overlap_buckets": correct["overlap_buckets"],
        }
    return result


def score_tail_evidence(summary: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for seed, seed_report in sorted(summary["seeds"].items()):
        result[seed] = {}
        for mode in ("correct", "wrong", "random_exchange", "zero"):
            mode_summary = seed_report["modes"][mode]["summary"]
            result[seed][mode] = {
                "positive_score_tail": mode_summary["positive_score_tail"],
                "negative_score_tail": mode_summary["negative_score_tail"],
                "auroc": mode_summary["auroc"],
            }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external-root", default=str(DEFAULT_EXTERNAL_ROOT))
    parser.add_argument("--successor-root", default=str(DEFAULT_SUCCESSOR_ROOT))
    parser.add_argument("--repo-root", default=".")
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    external_root = Path(args.external_root).resolve()
    successor_root = Path(args.successor_root).resolve()
    phase1_root = external_root / "phase1"
    phase1r_root = external_root / "phase1r"

    summary_path = phase1r_root / "phase1r_summary.json"
    freeze_path = phase1_root / "phase1_freeze_receipt.json"
    phase1_completion_path = phase1_root / "phase1_completion_receipt.json"
    successor_receipt_path = successor_root / "successor_holdout_receipt.json"
    summary = read_json(summary_path)
    freeze = read_json(freeze_path)
    phase1_completion = read_json(phase1_completion_path)
    successor = read_json(successor_receipt_path)

    failure = summary["failure_attribution"]
    v02 = summary["v02_protocol"]
    boundary = summary["data_boundary"]
    disjoint = successor["speaker_disjoint"]
    required_boundary_pass = all(
        boundary.get(key) is False
        for key in (
            "dataset_a_read",
            "src_infer_imported",
            "new_model_training",
            "mixture_waveforms_written",
            "submission_threshold_search",
        )
    )
    successor_pass = (
        successor.get("status") == "FROZEN_UNUSED_SUCCESSOR_HOLDOUT"
        and disjoint.get("pass") is True
        and disjoint.get("intersection_count") == 0
    )
    v02_pass = (
        v02.get("max_declared_changes") == 2
        and len(v02.get("selected_changes", [])) == 2
        and v02.get("no_combination_search") is True
        and v02.get("training_status") == "NOT_STARTED"
    )
    decision = (
        "GO_TO_V25B_V02_TRAINING"
        if failure.get("primary_failure_mode") == "speaker conditioning 无效"
        and required_boundary_pass
        and successor_pass
        and v02_pass
        else "STOP_PVAD_AND_PIVOT_V25A"
    )

    audit_names = [
        "phase1r_summary.json",
        "label_alignment.csv",
        "sample_composition.csv",
        "enrollment_assignment.csv",
        "causal_condition_metrics.csv",
        "gradient_contributions_seed_20260808.csv",
        "gradient_contributions_seed_20260809.csv",
        "pooling_probe_seed_20260808.csv",
        "pooling_probe_seed_20260809.csv",
        "seed_divergence.csv",
        "dev_failure_cases.csv",
        "train_dev_examples.pt",
    ]
    audit_artifacts = [artifact_receipt(phase1r_root / name) for name in audit_names]

    completion = {
        "schema_version": 1,
        "protocol_id": "XH-202615-V25b-Phase1R",
        "receipt_type": "phase1r_completion",
        "created_at": utc_now(),
        "status": "COMPLETE" if decision.startswith("GO_") else "COMPLETE_WITH_STOP",
        "decision": decision,
        "phase1_freeze": {
            "freeze_receipt": str(freeze_path),
            "freeze_receipt_sha256": sha256_file(freeze_path),
            "completion_receipt": str(phase1_completion_path),
            "completion_receipt_sha256": sha256_file(phase1_completion_path),
            "frozen_git_commit": freeze["git"]["commit"],
            "phase1_completion_decision": phase1_completion["decision"],
            "phase1r_git_commit_at_receipt": current_git_commit(repo_root),
        },
        "scope_boundary": {
            "external_train_dev_used_for_failure_attribution": True,
            "external_test": "historical_regression_only; not re-evaluated in Phase 1R",
            "external_test_model_inference": False,
            "dataset_a_accessed": boundary["dataset_a_read"],
            "src_infer_imported": boundary["src_infer_imported"],
            "new_model_training": boundary["new_model_training"],
            "mixture_waveforms_written": boundary["mixture_waveforms_written"],
            "submission_threshold_search": boundary["submission_threshold_search"],
        },
        "audit_evidence": {
            "recipe_counts": summary["recipe_counts"],
            "alignment": summary["alignment"],
            "sample_composition": summary["sample_composition"],
            "enrollment_assignment": summary["enrollment_assignment"],
            "causal_modes": sorted(
                summary["seeds"][next(iter(summary["seeds"]))]["modes"]
            ),
            "score_tail_evidence": score_tail_evidence(summary),
            "operating_point_evidence": operating_point_evidence(summary),
            "hard_negative_coverage": hard_negative_coverage(summary),
            "pooling_by_seed": {
                seed: report["pooling"]
                for seed, report in sorted(summary["seeds"].items())
            },
            "gradient_contributions_by_seed": {
                seed: summarize_gradients(phase1r_root, seed)
                for seed in sorted(summary["seeds"])
            },
            "failure_attribution": failure,
            "seed_divergence": summary["seed_divergence"],
            "failure_case_count": summary["failure_case_count"],
            "audited_seeds": sorted(summary["seeds"]),
        },
        "v02_protocol": v02,
        "successor_holdout": {
            "receipt": str(successor_receipt_path),
            "receipt_sha256": sha256_file(successor_receipt_path),
            "status": successor["status"],
            "archive": successor["archive"],
            "license": successor["license"],
            "speaker_disjoint": disjoint,
            "selection": successor["selection"],
        },
        "gates": {
            "primary_failure_is_conditioning": failure.get("primary_failure_mode")
            == "speaker conditioning 无效",
            "read_only_boundary_pass": required_boundary_pass,
            "successor_holdout_pass": successor_pass,
            "v02_protocol_pass": v02_pass,
        },
        "artifacts": {
            "phase1r_audit": audit_artifacts,
            "successor_holdout": [
                artifact_receipt(successor_root / "successor_holdout_manifest.json"),
                artifact_receipt(successor_root / "speaker_manifest.json"),
                artifact_receipt(successor_root / "source_file_manifest.jsonl"),
                artifact_receipt(successor_root / "successor_holdout_receipt.json"),
                artifact_receipt(successor_root / "successor_holdout_receipt.sha256"),
                artifact_receipt(successor_root / "licenses" / "CC-BY-4.0-legalcode.txt"),
                artifact_receipt(successor_root / "licenses" / "ATTRIBUTION.md"),
                artifact_receipt(successor_root / "source_pages" / "openslr_12.html"),
            ],
        },
    }
    output_path = phase1r_root / "phase1r_completion_receipt.json"
    sidecar_path = phase1r_root / "phase1r_completion_receipt.sha256"
    completion["artifacts"]["completion_receipt"] = str(output_path)
    completion["artifacts"]["completion_receipt_sha256_sidecar"] = str(sidecar_path)
    write_json(output_path, completion)
    output_sha256 = sha256_file(output_path)
    sidecar_path.write_text(f"{output_sha256} *{output_path.name}\n", encoding="ascii")
    print(json.dumps(completion, ensure_ascii=False, indent=2))
    print(f"FINAL_DECISION={decision}")


if __name__ == "__main__":
    main()
