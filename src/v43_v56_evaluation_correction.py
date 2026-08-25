"""Evaluation-only correction for the sealed XH-202615 V43-V56 campaign.

No candidate prediction is regenerated or modified.  The runner reuses the
single immutable Dataset A label snapshot, scores exact sealed final text with
the official metric normalizer, and uses a frozen label-free V5 identity cache
as the formal baseline.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from . import v48_v56_throughput_quality as throughput


parent = throughput.parent
ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / "configs/v43_v56_evaluation_correction_protocol.json"
RUNNER_PATH = Path(__file__).resolve()
TEST_PATH = ROOT / "tests/test_v43_v56_evaluation_correction.py"
CAMPAIGN_ROOT = Path("D:/XH-202615_V43_V56")
CORRECTION_ROOT = CAMPAIGN_ROOT / "evaluation_correction"
FREEZE_PATH = CORRECTION_ROOT / "EVALUATION_CORRECTION_FREEZE_RECEIPT.json"
INVALIDATION_PATH = CORRECTION_ROOT / "ORIGINAL_TOTAL_EVALUATION_INVALIDATION_RECEIPT.json"
SUMMARY_PATH = CORRECTION_ROOT / "EVALUATION_CORRECTION_SUMMARY_RECEIPT.json"
VERIFY_PATH = CORRECTION_ROOT / "EVALUATION_CORRECTION_VERIFICATION_RECEIPT.json"
CORRECTED_TOTAL_PATH = CAMPAIGN_ROOT / "V43_V56_TOTAL_EVALUATION_CORRECTED_RECEIPT.json"
CORRECTED_MATRIX_PATH = CAMPAIGN_ROOT / "experiment_matrix_corrected.csv"


class EvaluationCorrectionFailure(RuntimeError):
    pass


def protocol() -> dict[str, Any]:
    return parent.read_json(PROTOCOL_PATH)


def cfg() -> dict[str, Any]:
    return throughput.cfg()


def _spec_path(item: dict[str, Any]) -> Path:
    return parent.resolve(str(item["path"]))


def _verify_spec_item(item: dict[str, Any], label: str) -> str:
    return parent.require_hash(_spec_path(item), str(item["sha256"]), label)


def metric_rows_exact(
    key_rows: Sequence[dict[str, Any]], texts: dict[str, str]
) -> dict[str, dict[str, Any]]:
    """Score immutable final text without any candidate-time guard."""

    identifiers = [str(row.get("row_id") or "") for row in key_rows]
    if (
        len(identifiers) != len(set(identifiers))
        or any(not row_id for row_id in identifiers)
        or set(texts) != set(identifiers)
    ):
        raise EvaluationCorrectionFailure("evaluation text/key row-id contract mismatch")
    result: dict[str, dict[str, Any]] = {}
    for key in key_rows:
        row_id = str(key["row_id"])
        split = str(key.get("split") or "")
        if split not in {"pos", "neg"}:
            raise EvaluationCorrectionFailure(f"unexpected split for {row_id}: {split}")
        text = str(texts[row_id] or "")
        reference = str(key.get("reference_text") or "") if split == "pos" else ""
        errors, characters = parent.cer_counts(reference, text) if split == "pos" else (0, 0)
        target = parent.normalize_text(reference) if split == "pos" else ""
        result[row_id] = {
            "text": text,
            "errors": int(errors),
            "chars": int(characters),
            "nonempty": bool(parent.normalize_text(text)),
            "exact_correct": parent.normalize_text(text) == target,
        }
    return result


def _snapshot(spec: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    receipt_item = spec["frozen_inputs"]["dataset_a_snapshot_receipt"]
    snapshot_item = spec["frozen_inputs"]["dataset_a_snapshot"]
    _verify_spec_item(receipt_item, "Dataset A single-join snapshot receipt")
    _verify_spec_item(snapshot_item, "Dataset A single-join snapshot")
    receipt = parent.read_json(_spec_path(receipt_item))
    if (
        receipt.get("status") != "DATASET_A_LABELS_PARSED_ONCE_INTO_ATOMIC_EVALUATION_ONLY_SNAPSHOT"
        or int(receipt.get("dataset_a_label_join_count", -1)) != 1
        or str(receipt.get("snapshot", {}).get("sha256")) != str(snapshot_item["sha256"])
    ):
        raise EvaluationCorrectionFailure("Dataset A snapshot receipt contract drift")
    rows = parent.read_jsonl(_spec_path(snapshot_item))
    expected = int(spec["corrected_scoring_contract"]["evaluated_candidates"])
    if len(rows) != 1838 or len({str(row.get("row_id") or "") for row in rows}) != 1838:
        raise EvaluationCorrectionFailure("Dataset A snapshot row contract drift")
    if expected != 47:
        raise EvaluationCorrectionFailure("correction candidate-count contract drift")
    return rows, receipt


def _formal_v5_texts(
    spec: dict[str, Any], identifiers: Sequence[str]
) -> tuple[dict[str, str], dict[str, Any]]:
    receipt_item = spec["frozen_inputs"]["v33_evaluation_receipt"]
    prediction_item = spec["frozen_inputs"]["v33_label_free_predictions"]
    _verify_spec_item(receipt_item, "V33 V5 identity evaluation receipt")
    _verify_spec_item(prediction_item, "V33 label-free V5 identity predictions")
    receipt = parent.read_json(_spec_path(receipt_item))
    sealed = dict(receipt.get("sealed_prediction") or {})
    if str(sealed.get("sha256")) != str(prediction_item["sha256"]):
        raise EvaluationCorrectionFailure("V33 receipt/prediction hash disagreement")
    rows = parent.read_jsonl(_spec_path(prediction_item))
    if parent.strict_ids(rows, len(identifiers), "V33 formal V5 identity rows") != list(identifiers):
        raise EvaluationCorrectionFailure("V33 V5 identity row order drift")
    field = str(spec["corrected_scoring_contract"]["baseline_field"])
    if any(field not in row for row in rows):
        raise EvaluationCorrectionFailure(f"V33 V5 identity field missing: {field}")
    texts = {str(row["row_id"]): str(row[field] or "") for row in rows}
    return texts, receipt


def _candidate_version(master: dict[str, Any], candidate: str) -> str:
    for version, names in master["candidates"].items():
        if candidate in names:
            return str(version)
    raise EvaluationCorrectionFailure(f"unregistered candidate: {candidate}")


def _candidate_texts(
    master: dict[str, Any], candidate: str, identifiers: Sequence[str]
) -> tuple[dict[str, str], dict[str, Any], Path]:
    version = _candidate_version(master, candidate)
    directory = parent.resolve(master["output_root"]) / version / candidate
    seal_path = directory / "prediction_seal_receipt.json"
    seal = parent.read_json(seal_path)
    prediction_path = Path(str(seal["prediction"]["path"]))
    parent.require_hash(prediction_path, str(seal["prediction"]["sha256"]), f"{candidate} sealed prediction")
    rows = parent.read_jsonl(prediction_path)
    if parent.strict_ids(rows, len(identifiers), f"{candidate} exact sealed rows") != list(identifiers):
        raise EvaluationCorrectionFailure(f"{candidate} prediction order drift")
    if any(set(row) != {"row_id", "content"} for row in rows):
        raise EvaluationCorrectionFailure(f"{candidate} strict-final schema drift")
    texts = {str(row["row_id"]): str(row["content"] or "") for row in rows}
    return texts, seal, directory


def _baseline_summary(
    snapshot_rows: Sequence[dict[str, Any]], baseline_texts: dict[str, str]
) -> tuple[dict[str, dict[str, Any]], dict[str, Any], list[str], list[str]]:
    baseline = metric_rows_exact(snapshot_rows, baseline_texts)
    positive_ids = [str(row["row_id"]) for row in snapshot_rows if str(row["split"]) == "pos"]
    negative_ids = [str(row["row_id"]) for row in snapshot_rows if str(row["split"]) == "neg"]
    metrics = parent.summarize_a_candidate(baseline, baseline, positive_ids, negative_ids)
    return baseline, metrics, positive_ids, negative_ids


def _assert_v5_invariant(spec: dict[str, Any], metrics: dict[str, Any]) -> None:
    required = spec["detected_invariant_failure"]
    checks = {
        "error_characters": int(metrics["error_characters"]) == int(required["required_v5_error_characters"]),
        "reference_characters": int(metrics["reference_characters"]) == int(required["required_v5_reference_characters"]),
        "cer": abs(float(metrics["cer"]) - float(required["required_v5_cer"])) < 1e-15,
        "false_accepts": int(metrics["negative_false_accepts"]) == int(required["required_v5_false_accepts"]),
        "rr": abs(float(metrics["rr"]) - float(required["required_v5_rr"])) < 1e-15,
    }
    if not all(checks.values()):
        raise EvaluationCorrectionFailure(f"formal V5 invariant still fails: {checks}")


def audit() -> dict[str, Any]:
    spec = protocol()
    throughput._require_freeze()
    checked = {
        name: _verify_spec_item(item, name.replace("_", " "))
        for name, item in spec["frozen_inputs"].items()
    }
    config = cfg()
    master = parent.master_config()
    protected = parent.master_protected_hashes(master)
    if protected != spec["protected_files"]:
        raise EvaluationCorrectionFailure("protected-file hash drift")
    states = parent._all_candidate_states(config)
    expected_blocks = set(spec["corrected_scoring_contract"]["blocked_candidates"])
    if len(states["sealed"]) != 47 or set(states["blocked"]) != expected_blocks or states["missing"]:
        raise EvaluationCorrectionFailure(
            f"candidate accounting drift: sealed={len(states['sealed'])}, blocked={sorted(states['blocked'])}, missing={states['missing']}"
        )
    snapshot_rows, snapshot_receipt = _snapshot(spec)
    identifiers = [str(row["row_id"]) for row in snapshot_rows]
    baseline_texts, v33_receipt = _formal_v5_texts(spec, identifiers)
    _, baseline_metrics, _, _ = _baseline_summary(snapshot_rows, baseline_texts)
    _assert_v5_invariant(spec, baseline_metrics)
    invalid_total = parent.read_json(_spec_path(spec["frozen_inputs"]["invalid_original_total"]))
    observed = invalid_total.get("v5", {})
    required = spec["detected_invariant_failure"]
    if (
        int(observed.get("error_characters", -1)) != int(required["invalid_total_observed_v5_error_characters"])
        or abs(float(observed.get("cer", -1.0)) - float(required["invalid_total_observed_v5_cer"])) > 1e-15
    ):
        raise EvaluationCorrectionFailure("invalid original total no longer matches frozen failure evidence")
    mutated: dict[str, list[str]] = {}
    campaign_root = parent.resolve(master["output_root"])
    for candidate in sorted(states["sealed"]):
        version = _candidate_version(master, candidate)
        seal = parent.read_json(campaign_root / version / candidate / "prediction_seal_receipt.json")
        rows = parent.read_jsonl(Path(str(seal["prediction"]["path"])))
        changed = [
            str(row["row_id"])
            for row in rows
            if str(row["content"] or "") != parent.clean_text(row["content"])
        ]
        if changed:
            mutated[candidate] = changed
    return {
        "status": "EVALUATION_CORRECTION_AUDIT_PASS",
        "checked_hashes": checked,
        "sealed_candidates": len(states["sealed"]),
        "blocked_candidates": sorted(states["blocked"]),
        "dataset_a_label_join_count": int(snapshot_receipt["dataset_a_label_join_count"]),
        "original_evaluation_key_rereads": 0,
        "formal_v5_metrics": baseline_metrics,
        "v33_status": v33_receipt["status"],
        "invalid_original_v5_metrics": observed,
        "sealed_predictions_mutated_by_invalid_evaluator": mutated,
        "protected_files": protected,
    }


def _write_or_verify(path: Path, payload: dict[str, Any], stable_keys: Sequence[str]) -> str:
    return parent.write_or_verify_json(path, payload, stable_keys=tuple(stable_keys))


def stage_audit(_: argparse.Namespace) -> None:
    print(json.dumps(audit(), ensure_ascii=False, indent=2))


def stage_freeze(_: argparse.Namespace) -> None:
    value = audit()
    receipt = {
        "schema_version": 1,
        "artifact_type": "V43_V56_EVALUATION_CORRECTION_FREEZE_RECEIPT",
        "status": "EVALUATION_ONLY_CORRECTION_IMPLEMENTATION_FROZEN_WITHOUT_PREDICTION_CHANGES_OR_LABEL_REJOIN",
        "created_at": parent.utc_now(),
        "protocol": {"path": str(PROTOCOL_PATH), "sha256": parent.sha256_file(PROTOCOL_PATH)},
        "runner": {"path": str(RUNNER_PATH), "sha256": parent.sha256_file(RUNNER_PATH)},
        "tests": {"path": str(TEST_PATH), "sha256": parent.sha256_file(TEST_PATH)},
        "formal_v5_metrics": value["formal_v5_metrics"],
        "sealed_candidates": value["sealed_candidates"],
        "blocked_candidates": value["blocked_candidates"],
        "prediction_bytes_changed": False,
        "candidate_parameters_changed": False,
        "dataset_a_label_join_count": 1,
        "original_evaluation_key_rereads": 0,
        "protected_files": value["protected_files"],
        "git": parent.git_state(),
    }
    _write_or_verify(
        FREEZE_PATH,
        receipt,
        (
            "status", "protocol", "runner", "tests", "formal_v5_metrics", "sealed_candidates",
            "blocked_candidates", "prediction_bytes_changed", "candidate_parameters_changed",
            "dataset_a_label_join_count", "original_evaluation_key_rereads", "protected_files",
        ),
    )
    print(json.dumps({"status": receipt["status"], "receipt": str(FREEZE_PATH)}, ensure_ascii=False))


def _require_freeze() -> dict[str, Any]:
    if not FREEZE_PATH.is_file():
        raise EvaluationCorrectionFailure("freeze evaluation correction before recomputing metrics")
    receipt = parent.read_json(FREEZE_PATH)
    parent.require_hash(PROTOCOL_PATH, str(receipt["protocol"]["sha256"]), "correction protocol freeze")
    parent.require_hash(RUNNER_PATH, str(receipt["runner"]["sha256"]), "correction runner freeze")
    parent.require_hash(TEST_PATH, str(receipt["tests"]["sha256"]), "correction tests freeze")
    return receipt


def _write_invalidation(value: dict[str, Any]) -> str:
    spec = protocol()
    original = spec["frozen_inputs"]["invalid_original_total"]
    payload = {
        "schema_version": 1,
        "artifact_type": "V43_V56_ORIGINAL_TOTAL_EVALUATION_INVALIDATION_RECEIPT",
        "status": "ORIGINAL_TOTAL_AND_PER_CANDIDATE_EVALUATION_ARTIFACTS_SUPERSEDED_PREDICTION_SEALS_PRESERVED",
        "created_at": parent.utc_now(),
        "invalid_original_total": original,
        "root_causes": spec["detected_invariant_failure"]["root_causes"],
        "invalid_original_v5_metrics": value["invalid_original_v5_metrics"],
        "required_formal_v5_metrics": value["formal_v5_metrics"],
        "sealed_predictions_mutated_by_invalid_evaluator": value["sealed_predictions_mutated_by_invalid_evaluator"],
        "scope": "All original evaluation receipts, evaluation rows, experiment matrices, result markdown, Pareto, tests, and baseline-relative decisions are superseded. All prediction seals and blocked receipts remain immutable valid inputs.",
        "prediction_bytes_invalidated": False,
        "dataset_a_label_join_count": 1,
        "original_evaluation_key_rereads": 0,
        "correction_freeze_receipt_sha256": parent.sha256_file(FREEZE_PATH),
    }
    return _write_or_verify(
        INVALIDATION_PATH,
        payload,
        (
            "status", "invalid_original_total", "root_causes", "invalid_original_v5_metrics",
            "required_formal_v5_metrics", "sealed_predictions_mutated_by_invalid_evaluator",
            "scope", "prediction_bytes_invalidated", "dataset_a_label_join_count",
            "original_evaluation_key_rereads", "correction_freeze_receipt_sha256",
        ),
    )


def _corrected_result_markdown(
    candidate: str,
    lineage: str,
    metrics: dict[str, Any],
    bootstrap: dict[str, Any],
    gates: dict[str, bool],
) -> str:
    quality = bootstrap["quality_delta_candidate_minus_v5"]
    return (
        f"# {candidate} Dataset A 修正评估\n\n"
        f"本文件只修正评估口径；候选预测字节未改变。lineage：`{lineage}`。\n\n"
        f"- CER：`{metrics['error_characters']}/{metrics['reference_characters']} = {metrics['cer']:.10f}`\n"
        f"- RR：`{1.0 - metrics['rr']:.10f}` FPR，`{metrics['rr']:.10f}` RR；误接受 `{metrics['negative_false_accepts']}` 条\n"
        f"- 等权质量：`{metrics['equal_weight_quality']:.10f}`\n"
        f"- 相对正式 V5：CER 改善 `{metrics['cer_absolute_improvement']:.10f}`，RR 变化 `{metrics['rr_delta']:.10f}`\n"
        f"- 质量差 95% cluster-assignment bootstrap CI：`{quality['ci95']}`\n"
        f"- A 诊断门：`{'PASS' if all(gates.values()) else 'NO_GO'}`\n\n"
        "边界：修正评估直接计分已封存 content，不再次执行候选期文本守卫；Dataset A 结果不得反馈修改预测或参数。\n"
    )


def stage_evaluate(_: argparse.Namespace) -> None:
    freeze = _require_freeze()
    if CORRECTED_TOTAL_PATH.is_file():
        total = parent.read_json(CORRECTED_TOTAL_PATH)
        print(json.dumps({"status": total["status"], "candidates": len(total["candidates"]), "reused": True}, ensure_ascii=False))
        return
    value = audit()
    invalidation_sha = _write_invalidation(value)
    spec = protocol()
    config = cfg()
    master = parent.master_config()
    states = parent._all_candidate_states(config)
    snapshot_rows, snapshot_receipt = _snapshot(spec)
    identifiers = [str(row["row_id"]) for row in snapshot_rows]
    baseline_texts, _ = _formal_v5_texts(spec, identifiers)
    baseline, baseline_metrics, positive_ids, negative_ids = _baseline_summary(snapshot_rows, baseline_texts)
    _assert_v5_invariant(spec, baseline_metrics)
    positive_set, negative_set = set(positive_ids), set(negative_ids)
    clusters = {str(row["row_id"]): str(row["cluster_id"]) for row in snapshot_rows}
    reporting = config["dataset_a_reporting"]

    candidate_maps: dict[str, dict[str, dict[str, Any]]] = {}
    candidate_seals: dict[str, dict[str, Any]] = {}
    candidate_dirs: dict[str, Path] = {}
    metrics: dict[str, dict[str, Any]] = {}
    bootstraps: dict[str, dict[str, Any]] = {}
    mcnemar: dict[str, dict[str, Any]] = {}
    for candidate in sorted(states["sealed"]):
        texts, seal, directory = _candidate_texts(master, candidate, identifiers)
        current = metric_rows_exact(snapshot_rows, texts)
        candidate_maps[candidate] = current
        candidate_seals[candidate] = seal
        candidate_dirs[candidate] = directory
        metrics[candidate] = parent.summarize_a_candidate(baseline, current, positive_ids, negative_ids)
        bootstraps[candidate] = parent.paired_cluster_assignment_bootstrap(
            baseline,
            current,
            positive_set,
            negative_set,
            clusters,
            int(reporting["bootstrap_replicates"]),
            int(reporting["bootstrap_seed"]),
        )
        v5_only = candidate_only = 0
        for row_id in identifiers:
            v5_correct = bool(baseline[row_id]["exact_correct"])
            current_correct = bool(current[row_id]["exact_correct"])
            v5_only += int(v5_correct and not current_correct)
            candidate_only += int(current_correct and not v5_correct)
        mcnemar[candidate] = {
            "v5_only_correct": v5_only,
            "candidate_only_correct": candidate_only,
            "two_sided_exact_p": parent.exact_mcnemar_p(v5_only, candidate_only),
        }

    holm_quality = parent.holm_bonferroni(
        {candidate: item["quality_delta_candidate_minus_v5"]["p_not_better"] for candidate, item in bootstraps.items()}
    )
    holm_cer = parent.holm_bonferroni(
        {candidate: item["cer_delta_candidate_minus_v5"]["p_not_better"] for candidate, item in bootstraps.items()}
    )
    holm_rr = parent.holm_bonferroni(
        {candidate: item["rr_delta_candidate_minus_v5"]["p_not_better"] for candidate, item in bootstraps.items()}
    )

    git = dict(freeze["git"])
    candidate_results: dict[str, Any] = {}
    matrix_rows: list[dict[str, Any]] = []
    for candidate in sorted(states["sealed"]):
        directory = candidate_dirs[candidate]
        current = candidate_maps[candidate]
        metric = metrics[candidate]
        bootstrap = bootstraps[candidate]
        original_receipt_path = directory / "evaluation_receipt.json"
        original_receipt = parent.read_json(original_receipt_path)
        lineage = str(original_receipt.get("lineage_class") or parent._lineage_class(candidate))
        external = dict(original_receipt.get("external_gate") or {"status": "NOT_APPLICABLE"})
        detail_rows: list[dict[str, Any]] = []
        for key in snapshot_rows:
            row_id = str(key["row_id"])
            split = str(key["split"])
            detail_rows.append(
                {
                    "row_id": row_id,
                    "split": split,
                    "original_id": key["original_id"],
                    "cluster_id": key["cluster_id"],
                    "reference_text": key["reference_text"],
                    "v5_text": baseline[row_id]["text"],
                    "candidate_text": current[row_id]["text"],
                    "v5_errors": baseline[row_id]["errors"] if split == "pos" else "",
                    "candidate_errors": current[row_id]["errors"] if split == "pos" else "",
                    "error_delta_candidate_minus_v5": current[row_id]["errors"] - baseline[row_id]["errors"] if split == "pos" else "",
                    "v5_nonempty": int(bool(baseline[row_id]["nonempty"])),
                    "candidate_nonempty": int(bool(current[row_id]["nonempty"])),
                    "v5_exact_correct": int(bool(baseline[row_id]["exact_correct"])),
                    "candidate_exact_correct": int(bool(current[row_id]["exact_correct"])),
                    "change_category": parent._change_category(split, baseline[row_id], current[row_id]),
                }
            )
        rows_path = directory / "evaluation_rows_corrected.csv"
        rows_sha = parent.write_csv_or_verify(rows_path, detail_rows, list(detail_rows[0]))
        trade = metric["error_reduction_per_new_false_accept"]
        gates = {
            "cer_absolute_improvement_ge_0_03": float(metric["cer_absolute_improvement"]) >= float(reporting["minimum_cer_absolute_improvement"]),
            "rr_ge_0_92": float(metric["rr"]) >= float(reporting["minimum_rr"]),
            "quality_ci_direction_positive": float(bootstrap["quality_delta_candidate_minus_v5"]["ci95"][0]) > 0.0,
            "quality_holm_adjusted_p_lt_0_05": float(holm_quality[candidate]["adjusted_p"]) < 0.05,
            "error_reduction_per_new_false_accept_ge_40_14": metric["new_false_accepts"] <= 0
            or (trade is not None and float(trade) >= float(reporting["minimum_error_reduction_per_new_false_accept"])),
        }
        corrected_receipt_path = directory / "evaluation_receipt_corrected.json"
        corrected_created_at = (
            str(parent.read_json(corrected_receipt_path)["created_at"])
            if corrected_receipt_path.is_file()
            else parent.utc_now()
        )
        corrected_receipt = {
            "schema_version": 1,
            "artifact_type": "V43_V56_CANDIDATE_DATASET_A_CORRECTED_EVALUATION_RECEIPT",
            "status": "CORRECTED_FROM_SINGLE_EXISTING_LABEL_SNAPSHOT_WITH_EXACT_SEALED_TEXT",
            "created_at": corrected_created_at,
            "candidate": candidate,
            "version": _candidate_version(master, candidate),
            "lineage_class": lineage,
            "metrics": metric,
            "paired_cluster_assignment_bootstrap": bootstrap,
            "holm_bonferroni": {
                "quality": holm_quality[candidate],
                "cer": holm_cer[candidate],
                "rr": holm_rr[candidate],
            },
            "mcnemar_exact": mcnemar[candidate],
            "a_diagnostic_gates": gates,
            "a_diagnostic_decision": "PASS" if all(gates.values()) else "NO_GO",
            "external_gate": external,
            "prediction_bytes_changed": False,
            "sealed_text_scored_without_candidate_guard": True,
            "formal_v5_baseline": spec["frozen_inputs"]["v33_label_free_predictions"],
            "dataset_a_snapshot_sha256": spec["frozen_inputs"]["dataset_a_snapshot"]["sha256"],
            "dataset_a_label_join_count": 1,
            "original_evaluation_key_rereads": 0,
            "evaluation_rows": {"path": str(rows_path), "sha256": rows_sha, "rows": len(detail_rows)},
            "prediction_seal_receipt": {
                "path": str(directory / "prediction_seal_receipt.json"),
                "sha256": parent.sha256_file(directory / "prediction_seal_receipt.json"),
            },
            "prediction": candidate_seals[candidate]["prediction"],
            "invalid_original_evaluation_receipt": {
                "path": str(original_receipt_path),
                "sha256": parent.sha256_file(original_receipt_path),
            },
            "invalidation_receipt_sha256": invalidation_sha,
            "correction_protocol_sha256": parent.sha256_file(PROTOCOL_PATH),
            "correction_runner_sha256": parent.sha256_file(RUNNER_PATH),
            "protected_files": parent.master_protected_hashes(master),
            "git": git,
        }
        corrected_receipt_sha = _write_or_verify(
            corrected_receipt_path,
            corrected_receipt,
            (
                "status", "candidate", "version", "lineage_class", "metrics",
                "paired_cluster_assignment_bootstrap", "holm_bonferroni", "mcnemar_exact",
                "a_diagnostic_gates", "a_diagnostic_decision", "external_gate",
                "prediction_bytes_changed", "sealed_text_scored_without_candidate_guard",
                "formal_v5_baseline", "dataset_a_snapshot_sha256", "dataset_a_label_join_count",
                "original_evaluation_key_rereads", "evaluation_rows", "prediction_seal_receipt",
                "prediction", "invalid_original_evaluation_receipt", "invalidation_receipt_sha256",
                "correction_protocol_sha256", "correction_runner_sha256", "protected_files",
            ),
        )
        runtime = dict(candidate_seals[candidate].get("runtime") or {})
        matrix_row = {
            "created_at": corrected_receipt["created_at"],
            "git_commit": git["commit"],
            "git_dirty_status_sha256": git["status_sha256"],
            "candidate": candidate,
            "version": corrected_receipt["version"],
            "lineage_class": lineage,
            "random_seed": int(reporting["bootstrap_seed"]),
            "data_split": "Dataset_A_single_snapshot_corrected_evaluation",
            "cer": metric["cer"],
            "error_characters": metric["error_characters"],
            "rr": metric["rr"],
            "negative_false_accepts": metric["negative_false_accepts"],
            "equal_weight_quality": metric["equal_weight_quality"],
            "quality_delta_ci95": json.dumps(bootstrap["quality_delta_candidate_minus_v5"]["ci95"]),
            "quality_holm_adjusted_p": holm_quality[candidate]["adjusted_p"],
            "prediction_runtime_seconds": runtime.get("seconds_this_invocation", runtime.get("runtime_seconds", "")),
            "batch1_efficiency_status": "SEPARATE_EVIDENCE_REQUIRED_OR_NOT_APPLICABLE",
            "external_gate_status": external.get("status", "NOT_APPLICABLE"),
            "a_diagnostic_decision": corrected_receipt["a_diagnostic_decision"],
            "prediction_sha256": candidate_seals[candidate]["prediction"]["sha256"],
            "corrected_evaluation_receipt_sha256": corrected_receipt_sha,
        }
        matrix_sha = parent.write_csv_or_verify(
            directory / "experiment_matrix_corrected.csv", [matrix_row], list(matrix_row)
        )
        result_sha = parent.write_text_or_verify(
            directory / "result_corrected.md",
            _corrected_result_markdown(candidate, lineage, metric, bootstrap, gates),
        )
        candidate_results[candidate] = {
            "status": corrected_receipt["status"],
            "metrics": metric,
            "a_diagnostic_decision": corrected_receipt["a_diagnostic_decision"],
            "external_gate_status": external.get("status", "NOT_APPLICABLE"),
            "prediction_sha256": candidate_seals[candidate]["prediction"]["sha256"],
            "corrected_evaluation_receipt": {"path": str(corrected_receipt_path), "sha256": corrected_receipt_sha},
            "experiment_matrix_corrected_sha256": matrix_sha,
            "result_corrected_sha256": result_sha,
        }
        matrix_rows.append(matrix_row)

    total_matrix_sha = parent.write_csv_or_verify(CORRECTED_MATRIX_PATH, matrix_rows, list(matrix_rows[0]))
    invalid_total = parent.read_json(_spec_path(spec["frozen_inputs"]["invalid_original_total"]))
    metrics_with_v5 = {"V5": baseline_metrics, **metrics}
    total = {
        "schema_version": 1,
        "artifact_type": "V43_V56_TOTAL_DATASET_A_CORRECTED_EVALUATION_RECEIPT",
        "status": "ALL_47_RUNNABLE_CANDIDATES_CORRECTLY_EVALUATED_FROM_ONE_SNAPSHOT_AND_THREE_BLOCKS_ACCOUNTED",
        "created_at": parent.utc_now(),
        "dataset_a_label_join_count": 1,
        "original_evaluation_key_rereads": 0,
        "prediction_bytes_changed": False,
        "formal_default_profile_unchanged": "v5_post_block",
        "v5": baseline_metrics,
        "formal_v5_source": spec["frozen_inputs"]["v33_label_free_predictions"],
        "candidates": candidate_results,
        "blocked_candidates": invalid_total["blocked_candidates"],
        "pareto_front_including_v5": parent._pareto_front(metrics_with_v5),
        "multiple_testing": {
            "method": "Holm-Bonferroni",
            "hypothesis_families": ["quality_delta", "cer_delta", "rr_delta"],
            "alpha": 0.05,
            "candidate_count": len(candidate_results),
        },
        "cluster_assignment_summary": snapshot_receipt["cluster_summary"],
        "scoring_contract": spec["corrected_scoring_contract"],
        "invalid_original_total": spec["frozen_inputs"]["invalid_original_total"],
        "original_total_invalidation_receipt": {"path": str(INVALIDATION_PATH), "sha256": invalidation_sha},
        "experiment_matrix": {"path": str(CORRECTED_MATRIX_PATH), "sha256": total_matrix_sha, "rows": len(matrix_rows)},
        "correction_freeze_receipt_sha256": parent.sha256_file(FREEZE_PATH),
        "correction_protocol_sha256": parent.sha256_file(PROTOCOL_PATH),
        "correction_runner_sha256": parent.sha256_file(RUNNER_PATH),
        "throughput_execution_disclosure": spec["frozen_inputs"]["throughput_total_amendment"],
        "interpretation_boundary": "Dataset A remains a one-time final diagnostic. This correction changes evaluation provenance only and may not change any candidate prediction, parameter, prompt, threshold, or formal default.",
        "protected_files": parent.master_protected_hashes(master),
        "git": git,
    }
    total_sha = _write_or_verify(
        CORRECTED_TOTAL_PATH,
        total,
        tuple(key for key in total if key not in {"created_at", "git"}),
    )
    summary = {
        "schema_version": 1,
        "artifact_type": "V43_V56_EVALUATION_CORRECTION_SUMMARY_RECEIPT",
        "status": "CORRECTED_TOTAL_WRITTEN_AND_ORIGINAL_EVALUATION_INVALIDATED",
        "created_at": parent.utc_now(),
        "corrected_total": {"path": str(CORRECTED_TOTAL_PATH), "sha256": total_sha},
        "invalid_original_total": spec["frozen_inputs"]["invalid_original_total"],
        "invalidation_receipt": {"path": str(INVALIDATION_PATH), "sha256": invalidation_sha},
        "candidates": len(candidate_results),
        "blocked": len(states["blocked"]),
        "formal_v5_metrics": baseline_metrics,
        "prediction_bytes_changed": False,
        "dataset_a_label_join_count": 1,
        "original_evaluation_key_rereads": 0,
        "protected_files": freeze["protected_files"],
    }
    _write_or_verify(
        SUMMARY_PATH,
        summary,
        (
            "status", "corrected_total", "invalid_original_total", "invalidation_receipt",
            "candidates", "blocked", "formal_v5_metrics", "prediction_bytes_changed",
            "dataset_a_label_join_count", "original_evaluation_key_rereads", "protected_files",
        ),
    )
    print(
        json.dumps(
            {
                "status": total["status"],
                "candidates": len(candidate_results),
                "blocked": len(states["blocked"]),
                "v5": baseline_metrics,
                "pareto": total["pareto_front_including_v5"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def stage_verify(_: argparse.Namespace) -> None:
    freeze = _require_freeze()
    spec = protocol()
    if not CORRECTED_TOTAL_PATH.is_file() or not INVALIDATION_PATH.is_file() or not SUMMARY_PATH.is_file():
        raise EvaluationCorrectionFailure("corrected total, invalidation, or summary receipt missing")
    total = parent.read_json(CORRECTED_TOTAL_PATH)
    if len(total.get("candidates", {})) != 47 or len(total.get("blocked_candidates", {})) != 3:
        raise EvaluationCorrectionFailure("corrected final accounting drift")
    _assert_v5_invariant(spec, dict(total["v5"]))
    master = parent.master_config()
    for candidate, item in total["candidates"].items():
        receipt_path = Path(str(item["corrected_evaluation_receipt"]["path"]))
        parent.require_hash(
            receipt_path,
            str(item["corrected_evaluation_receipt"]["sha256"]),
            f"{candidate} corrected evaluation",
        )
        receipt = parent.read_json(receipt_path)
        prediction_path = Path(str(receipt["prediction"]["path"]))
        parent.require_hash(prediction_path, str(item["prediction_sha256"]), f"{candidate} unchanged prediction")
        rows_path = Path(str(receipt["evaluation_rows"]["path"]))
        parent.require_hash(rows_path, str(receipt["evaluation_rows"]["sha256"]), f"{candidate} corrected rows")
        parent.require_hash(
            receipt_path.parent / "experiment_matrix_corrected.csv",
            str(item["experiment_matrix_corrected_sha256"]),
            f"{candidate} corrected matrix",
        )
        parent.require_hash(
            receipt_path.parent / "result_corrected.md",
            str(item["result_corrected_sha256"]),
            f"{candidate} corrected result",
        )
    protected = parent.master_protected_hashes(master)
    if protected != freeze["protected_files"]:
        raise EvaluationCorrectionFailure("protected-file hash drift after correction")
    receipt = {
        "schema_version": 1,
        "artifact_type": "V43_V56_EVALUATION_CORRECTION_VERIFICATION_RECEIPT",
        "status": "CORRECTED_TOTAL_VERIFIED_47_SEALS_UNCHANGED_3_BLOCKS_ACCOUNTED",
        "created_at": parent.utc_now(),
        "corrected_total": {"path": str(CORRECTED_TOTAL_PATH), "sha256": parent.sha256_file(CORRECTED_TOTAL_PATH)},
        "invalidation_receipt_sha256": parent.sha256_file(INVALIDATION_PATH),
        "summary_receipt_sha256": parent.sha256_file(SUMMARY_PATH),
        "candidates": 47,
        "blocked": 3,
        "formal_v5_metrics": total["v5"],
        "prediction_bytes_changed": False,
        "dataset_a_label_join_count": 1,
        "original_evaluation_key_rereads": 0,
        "protected_files": protected,
    }
    _write_or_verify(
        VERIFY_PATH,
        receipt,
        tuple(key for key in receipt if key != "created_at"),
    )
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


def stage_run(args: argparse.Namespace) -> None:
    if not FREEZE_PATH.is_file():
        stage_freeze(args)
    stage_evaluate(args)
    stage_verify(args)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("audit", "freeze", "evaluate", "verify", "run"))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    handlers = {
        "audit": stage_audit,
        "freeze": stage_freeze,
        "evaluate": stage_evaluate,
        "verify": stage_verify,
        "run": stage_run,
    }
    handlers[args.stage](args)


if __name__ == "__main__":
    main()
