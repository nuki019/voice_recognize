"""Evaluate V5 and twelve frozen A-domain R2 candidates from the immutable R1 snapshot."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.metrics import cer_counts, normalize_text
from src.multitrack_a_domain_r1_evaluation import _mcnemar, _subset_snapshot, _write_text_new
from src.multitrack_semantic_r2 import (
    exact_mcnemar_p,
    holm_bonferroni,
    metric_rows,
    paired_cluster_assignment_bootstrap,
    pareto_front,
    sha256_text,
    summarize_candidate,
    write_csv_new,
)
from src.multitrack_semantic_r3_gate_audit import (
    REPO_ROOT,
    R3Failure,
    WriterLock,
    git_state,
    load_json,
    read_jsonl,
    resolve,
    sha256_file,
    utc_now,
    verify_hash,
    write_json_new,
)


DEFAULT_SPEC = REPO_ROOT / "configs" / "multitrack_a_domain_r2_evaluation.json"
TEST_PATH = REPO_ROOT / "tests" / "test_multitrack_a_domain_r2_evaluation.py"
RUNNER_PATH = Path(__file__).resolve()
EXPECTED_ROWS = 1838
PARTITIONS = ("dev", "holdout", "all")
GATES = ("G1_high_recall", "G2_fpr20", "G3_utility40", "G4_balanced")
CANDIDATES = tuple(
    candidate
    for number in range(1, 5)
    for candidate in (
        f"R2G{number}_track_fixed",
        f"R2G{number}_full_fixed",
        f"R2G{number}_full_scaffold",
    )
)


def _root(spec: Mapping[str, Any]) -> Path:
    return resolve(spec["outputs"]["output_root"])


def _out(spec: Mapping[str, Any], key: str) -> Path:
    return _root(spec) / str(spec["outputs"][key])


def _load_spec(path: str | Path = DEFAULT_SPEC) -> tuple[dict[str, Any], Path, str]:
    spec_path = resolve(path)
    spec = load_json(spec_path)
    if spec.get("artifact_type") != "XH202615_A_DOMAIN_R2_EVALUATION_SPEC":
        raise R3Failure("unexpected A-domain R2 evaluation artifact type")
    if spec.get("status") != "PREREGISTERED_AFTER_ALL_TWELVE_R2_PREDICTION_SEALS_BEFORE_SNAPSHOT_JOIN":
        raise R3Failure("A-domain R2 evaluation protocol status drift")
    scope = spec.get("scope", {})
    if not bool(scope.get("candidate_predictions_complete")) or bool(scope.get("formal_default_modified")):
        raise R3Failure("R2 evaluation scope/default drift")
    if int(scope.get("original_dataset_a_key_rereads", -1)) != 0:
        raise R3Failure("R2 evaluation permits an original key reread")
    if scope.get("evidence_class") != "A_ADAPTED_DEVELOPMENT_NOT_B_CLEAN":
        raise R3Failure("R2 evaluation evidence class drift")
    evaluation = spec.get("evaluation", {})
    if list(map(str, evaluation.get("partitions", []))) != list(PARTITIONS) or evaluation.get("primary_partition") != "holdout":
        raise R3Failure("R2 evaluation partition contract drift")
    if int(evaluation.get("positive_rows", -1)) != 1364 or int(evaluation.get("negative_rows", -1)) != 474:
        raise R3Failure("R2 evaluation class-count contract drift")
    if int(evaluation.get("reference_characters", -1)) != 9512:
        raise R3Failure("R2 evaluation reference-character contract drift")
    if int(evaluation.get("bootstrap_replicates", -1)) != 2000 or int(evaluation.get("bootstrap_seed", -1)) != 20260824:
        raise R3Failure("R2 evaluation bootstrap contract drift")
    if list(evaluation.get("holm_family", [])) != list(CANDIDATES):
        raise R3Failure("R2 evaluation Holm family drift")
    if tuple(spec.get("candidates", {}).keys()) != CANDIDATES:
        raise R3Failure("R2 evaluation candidate order drift")
    hard = evaluation.get("baseline_hard_gate", {})
    if hard != {"error_characters": 3748, "reference_characters": 9512, "negative_false_accepts": 33}:
        raise R3Failure("R2 evaluation V5 hard gate drift")
    if evaluation.get("snapshot_policy") != "reuse_immutable_r1_snapshot_after_started_receipt_no_original_key_read":
        raise R3Failure("R2 evaluation snapshot reuse policy drift")
    if not bool(evaluation.get("holdout_is_diagnostic_only")) or not bool(evaluation.get("no_candidate_or_threshold_changes_after_join")):
        raise R3Failure("R2 evaluation post-join governance drift")
    return spec, spec_path, sha256_file(spec_path)


def _protected(spec: Mapping[str, Any]) -> dict[str, str]:
    actual = {str(path): sha256_file(path) for path in spec["protected_files"]}
    expected = {str(path): str(value).upper() for path, value in spec["protected_files"].items()}
    if actual != expected:
        raise R3Failure("protected file hash drift")
    return actual


def _registered_jsonl(info: Mapping[str, Any], label: str) -> list[dict[str, Any]]:
    verify_hash(info["path"], info["sha256"], label)
    rows = read_jsonl(info["path"])
    if len(rows) != int(info["rows"]):
        raise R3Failure(f"{label} row drift")
    return rows


def _verify_receipt(info: Mapping[str, Any], label: str, *, label_access_zero: bool = False) -> dict[str, Any]:
    verify_hash(info["path"], info["sha256"], label)
    receipt = load_json(info["path"])
    if receipt.get("status") != info["required_status"]:
        raise R3Failure(f"{label} status drift")
    if label_access_zero and int(receipt.get("dataset_a_label_access", -1)) != 0:
        raise R3Failure(f"{label} label isolation drift")
    return receipt


def _load_label_free_inputs(spec: Mapping[str, Any]) -> dict[str, Any]:
    inputs = spec["inputs"]
    _verify_receipt(inputs["text_pool_verify_receipt"], "R2 text-pool verify", label_access_zero=True)
    _verify_receipt(inputs["qwen_verify_receipt"], "R2 Qwen verify", label_access_zero=True)
    r1_verify = _verify_receipt(inputs["r1_evaluation_verify_receipt"], "R1 evaluation verify")
    snapshot_receipt = _verify_receipt(inputs["r1_snapshot_receipt"], "R1 snapshot receipt")
    snapshot_info = inputs["evaluation_snapshot"]
    registered = snapshot_receipt.get("snapshot", {})
    if (
        str(resolve(registered.get("path", ""))) != str(resolve(snapshot_info["path"]))
        or str(registered.get("sha256", "")).upper() != str(snapshot_info["sha256"]).upper()
        or int(registered.get("rows", -1)) != int(snapshot_info["rows"])
        or str(r1_verify.get("snapshot_sha256", "")).upper() != str(snapshot_info["sha256"]).upper()
    ):
        raise R3Failure("R2 registered immutable snapshot lineage drift")
    snapshot_path = resolve(snapshot_info["path"])
    if not snapshot_path.is_file() or snapshot_path.stat().st_size <= 0:
        raise R3Failure("registered immutable R1 evaluation snapshot unavailable")
    for name in ("reused_r1_evaluation_runner", "reused_metric_core"):
        verify_hash(inputs[name]["path"], inputs[name]["sha256"], name)
    hypotheses = _registered_jsonl(inputs["text_hypotheses"], "R2 text hypotheses")
    qwen_trace = _registered_jsonl(inputs["qwen_trace"], "R2 Qwen trace")
    expected_ids = [f"row_{index:08d}" for index in range(EXPECTED_ROWS)]
    for label, rows in (("hypothesis", hypotheses), ("Qwen trace", qwen_trace)):
        if [str(row.get("row_id") or "") for row in rows] != expected_ids:
            raise R3Failure(f"R2 {label} order drift")
    if any(tuple(row.get("gates", {}).keys()) != GATES for row in hypotheses):
        raise R3Failure("R2 evaluation hypothesis gate drift")

    baseline_info = spec["baseline"]
    verify_hash(baseline_info["prediction"], baseline_info["prediction_sha256"], "V5 prediction")
    verify_hash(baseline_info["seal"], baseline_info["seal_sha256"], "V5 prediction seal")
    baseline_seal = load_json(baseline_info["seal"])
    if baseline_seal.get("candidate_id") != "V5":
        raise R3Failure("R2 evaluation V5 seal drift")
    baseline_rows = read_jsonl(baseline_info["prediction"])
    if len(baseline_rows) != EXPECTED_ROWS or any(set(row) != {"row_id", "content"} for row in baseline_rows):
        raise R3Failure("R2 evaluation V5 prediction schema drift")
    if [str(row["row_id"]) for row in baseline_rows] != expected_ids:
        raise R3Failure("R2 evaluation V5 prediction order drift")

    candidate_maps: dict[str, dict[str, str]] = {}
    candidate_state: dict[str, Any] = {
        "V5": {
            "prediction_path": str(resolve(baseline_info["prediction"])),
            "prediction_sha256": sha256_file(resolve(baseline_info["prediction"])),
            "seal_path": str(resolve(baseline_info["seal"])),
            "seal_sha256": sha256_file(resolve(baseline_info["seal"])),
            "rows": EXPECTED_ROWS,
            "gate": "formal_frozen_baseline",
            "pool": "raw",
            "stage": "baseline",
        }
    }
    for candidate_id, info in spec["candidates"].items():
        verify_hash(info["prediction"], info["prediction_sha256"], f"{candidate_id} prediction")
        verify_hash(info["seal"], info["seal_sha256"], f"{candidate_id} seal")
        seal = load_json(info["seal"])
        if seal.get("candidate_id") != candidate_id or int(seal.get("dataset_a_label_access", -1)) != 0:
            raise R3Failure(f"{candidate_id} prediction seal drift")
        rows = read_jsonl(info["prediction"])
        if len(rows) != EXPECTED_ROWS or any(set(row) != {"row_id", "content"} for row in rows):
            raise R3Failure(f"{candidate_id} prediction schema/coverage drift")
        if [str(row["row_id"]) for row in rows] != expected_ids:
            raise R3Failure(f"{candidate_id} prediction order drift")
        candidate_maps[candidate_id] = {str(row["row_id"]): str(row["content"]) for row in rows}
        candidate_state[candidate_id] = {
            "prediction_path": str(resolve(info["prediction"])),
            "prediction_sha256": sha256_file(resolve(info["prediction"])),
            "seal_path": str(resolve(info["seal"])),
            "seal_sha256": sha256_file(resolve(info["seal"])),
            "rows": len(rows),
            "gate": str(info["gate"]),
            "pool": str(info["pool"]),
            "stage": str(info["stage"]),
        }
    _protected(spec)
    return {
        "row_ids": expected_ids,
        "baseline_map": {str(row["row_id"]): str(row["content"]) for row in baseline_rows},
        "candidate_maps": candidate_maps,
        "candidate_state": candidate_state,
        "hypotheses": {str(row["row_id"]): row for row in hypotheses},
        "qwen_trace": {str(row["row_id"]): row for row in qwen_trace},
        "snapshot_registration": {
            "path": str(snapshot_path),
            "sha256": str(snapshot_info["sha256"]).upper(),
            "rows": int(snapshot_info["rows"]),
            "source_receipt_sha256": sha256_file(resolve(inputs["r1_snapshot_receipt"]["path"])),
        },
    }


def audit(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, spec_path, spec_sha = _load_spec(path)
    values = _load_label_free_inputs(spec)
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R2_EVALUATION_AUDIT_RECEIPT",
        "status": "A_DOMAIN_R2_EVALUATION_READY_WITHOUT_SNAPSHOT_READ",
        "protocol_id": spec["protocol_id"],
        "protocol_path": str(spec_path),
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "systems": len(values["candidate_state"]),
        "candidate_state": values["candidate_state"],
        "registered_immutable_snapshot": values["snapshot_registration"],
        "immutable_snapshot_content_reads": 0,
        "original_dataset_a_key_content_reads": 0,
        "runner_sha256": sha256_file(RUNNER_PATH),
        "test_sha256": sha256_file(TEST_PATH),
        "formal_default_modified": False,
        "protected_files": _protected(spec),
        "git": git_state(),
    }
    with WriterLock(_root(spec), str(spec["outputs"]["writer_lock"])):
        write_json_new(_out(spec, "audit_receipt"), receipt)
    return receipt


def _synthetic_metrics() -> dict[str, Any]:
    snapshot = [
        {"row_id": "r0", "split": "pos", "reference_text": "打开灯"},
        {"row_id": "r1", "split": "pos", "reference_text": "关闭灯"},
        {"row_id": "r2", "split": "neg", "reference_text": ""},
    ]
    baseline = metric_rows(snapshot, {"r0": "打开灯", "r1": "", "r2": "噪声"})
    candidate = metric_rows(snapshot, {"r0": "打开灯", "r1": "关闭灯", "r2": ""})
    summary = summarize_candidate(baseline, candidate, ["r0", "r1"], ["r2"])
    if int(summary["error_characters"]) != 0 or int(summary["negative_false_accepts"]) != 0:
        raise R3Failure("R2 synthetic metric accounting failed")
    if float(summary["cer_absolute_improvement"]) <= 0 or float(summary["rr_delta"]) <= 0:
        raise R3Failure("R2 synthetic metric direction failed")
    if exact_mcnemar_p(0, 2) != 0.5:
        raise R3Failure("R2 synthetic McNemar test failed")
    return {
        "positive_cer_accounting": True,
        "negative_rr_accounting": True,
        "paired_delta_direction": True,
        "mcnemar_exact": True,
        "prediction_schema": ["row_id", "content"],
    }


def synthetic_smoke(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(path)
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R2_EVALUATION_SYNTHETIC_SMOKE_RECEIPT",
        "status": "A_DOMAIN_R2_EVALUATION_SYNTHETIC_SMOKE_PASSED",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "checks": _synthetic_metrics(),
        "immutable_snapshot_content_reads": 0,
        "original_dataset_a_key_content_reads": 0,
        "runner_sha256": sha256_file(RUNNER_PATH),
        "test_sha256": sha256_file(TEST_PATH),
        "formal_default_modified": False,
        "protected_files": _protected(spec),
    }
    with WriterLock(_root(spec), str(spec["outputs"]["writer_lock"])):
        write_json_new(_out(spec, "synthetic_smoke_receipt"), receipt)
    return receipt


def freeze(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, spec_path, spec_sha = _load_spec(path)
    audit_path = _out(spec, "audit_receipt")
    smoke_path = _out(spec, "synthetic_smoke_receipt")
    if not audit_path.is_file() or not smoke_path.is_file():
        raise R3Failure("R2 evaluation audit/smoke required before freeze")
    runner_sha = sha256_file(RUNNER_PATH)
    test_sha = sha256_file(TEST_PATH)
    for receipt, status in (
        (load_json(audit_path), "A_DOMAIN_R2_EVALUATION_READY_WITHOUT_SNAPSHOT_READ"),
        (load_json(smoke_path), "A_DOMAIN_R2_EVALUATION_SYNTHETIC_SMOKE_PASSED"),
    ):
        if receipt.get("status") != status or receipt.get("protocol_sha256") != spec_sha:
            raise R3Failure("R2 evaluation pre-freeze receipt drift")
        if receipt.get("runner_sha256") != runner_sha or receipt.get("test_sha256") != test_sha:
            raise R3Failure("R2 evaluation code/test changed after pre-freeze evidence")
        if int(receipt.get("immutable_snapshot_content_reads", -1)) != 0:
            raise R3Failure("R2 evaluation snapshot read before freeze")
    values = _load_label_free_inputs(spec)
    state_sha = sha256_text(json.dumps(values["candidate_state"], ensure_ascii=False, sort_keys=True, separators=(",", ":")))
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R2_EVALUATION_FREEZE_RECEIPT",
        "status": "A_DOMAIN_R2_EVALUATION_FROZEN_BEFORE_SNAPSHOT_JOIN",
        "protocol_id": spec["protocol_id"],
        "protocol_path": str(spec_path),
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "runner_sha256": runner_sha,
        "test_sha256": test_sha,
        "audit_receipt_sha256": sha256_file(audit_path),
        "synthetic_smoke_receipt_sha256": sha256_file(smoke_path),
        "candidate_state": values["candidate_state"],
        "candidate_state_sha256": state_sha,
        "registered_immutable_snapshot": values["snapshot_registration"],
        "evaluation": spec["evaluation"],
        "immutable_snapshot_content_reads": 0,
        "original_dataset_a_key_content_reads": 0,
        "formal_default_modified": False,
        "protected_files": _protected(spec),
        "git": git_state(),
    }
    with WriterLock(_root(spec), str(spec["outputs"]["writer_lock"])):
        write_json_new(_out(spec, "freeze_receipt"), receipt)
    return receipt


def _require_frozen(spec: Mapping[str, Any], spec_sha: str) -> dict[str, Any]:
    path = _out(spec, "freeze_receipt")
    if not path.is_file():
        raise R3Failure("freeze R2 evaluation before starting snapshot join")
    receipt = load_json(path)
    if receipt.get("protocol_sha256") != spec_sha:
        raise R3Failure("R2 evaluation frozen protocol drift")
    if receipt.get("runner_sha256") != sha256_file(RUNNER_PATH) or receipt.get("test_sha256") != sha256_file(TEST_PATH):
        raise R3Failure("R2 evaluation frozen runner/test drift")
    return receipt


def start(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(path)
    frozen = _require_frozen(spec, spec_sha)
    values = _load_label_free_inputs(spec)
    state_sha = sha256_text(json.dumps(values["candidate_state"], ensure_ascii=False, sort_keys=True, separators=(",", ":")))
    if state_sha != frozen["candidate_state_sha256"]:
        raise R3Failure("R2 candidate state changed after evaluation freeze")
    with WriterLock(_root(spec), str(spec["outputs"]["writer_lock"])):
        state_path = _root(spec) / "CANDIDATE_STATE_SUMMARY.json"
        state_file_sha = write_json_new(state_path, values["candidate_state"])
        receipt = {
            "schema_version": 1,
            "artifact_type": "XH202615_A_DOMAIN_R2_SNAPSHOT_JOIN_STARTED_RECEIPT",
            "status": "DATASET_A_SNAPSHOT_JOIN_STARTED_AFTER_THIRTEEN_SEALS",
            "protocol_id": spec["protocol_id"],
            "protocol_sha256": spec_sha,
            "created_at": utc_now(),
            "candidate_state": {"path": str(state_path), "sha256": state_file_sha, "systems": len(values["candidate_state"])},
            "candidate_state_sha256": state_sha,
            "registered_immutable_snapshot": values["snapshot_registration"],
            "immutable_snapshot_content_reads": 0,
            "original_dataset_a_key_content_reads": 0,
            "predictions_may_not_change_after_this_receipt": True,
            "formal_default_modified": False,
            "protected_files": _protected(spec),
            "git": git_state(),
        }
        write_json_new(_out(spec, "started_receipt"), receipt)
    return receipt


def _validate_snapshot(spec: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], row_ids: Sequence[str]) -> dict[str, Any]:
    schema = {"row_id", "sample_id", "partition", "class", "reference_text", "cluster_id"}
    if len(rows) != EXPECTED_ROWS or any(set(row) != schema for row in rows):
        raise R3Failure("R2 immutable evaluation snapshot schema/coverage drift")
    if [str(row["row_id"]) for row in rows] != list(row_ids):
        raise R3Failure("R2 immutable evaluation snapshot order drift")
    counts = Counter((str(row["partition"]), str(row["class"])) for row in rows)
    expected = {("dev", "positive"): 955, ("dev", "negative"): 332, ("holdout", "positive"): 409, ("holdout", "negative"): 142}
    if dict(counts) != expected:
        raise R3Failure(f"R2 immutable snapshot class/partition drift: {dict(counts)}")
    reference_characters = sum(cer_counts(str(row["reference_text"]), "")[1] for row in rows if row["class"] == "positive")
    if reference_characters != int(spec["evaluation"]["reference_characters"]):
        raise R3Failure("R2 immutable snapshot reference-character drift")
    cluster_counts = Counter(str(row["cluster_id"]) for row in rows)
    return {
        "class_counts": dict(Counter(str(row["class"]) for row in rows)),
        "partition_counts": dict(Counter(str(row["partition"]) for row in rows)),
        "reference_characters": reference_characters,
        "cluster_summary": {
            "clusters": len(cluster_counts),
            "singleton_clusters": sum(value == 1 for value in cluster_counts.values()),
            "singleton_fraction": sum(value == 1 for value in cluster_counts.values()) / max(1, len(cluster_counts)),
            "maximum_cluster_size": max(cluster_counts.values()),
        },
    }


def _read_snapshot_once(spec: Mapping[str, Any], row_ids: Sequence[str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    info = spec["inputs"]["evaluation_snapshot"]
    path = resolve(info["path"])
    payload = path.read_bytes()
    actual = hashlib.sha256(payload).hexdigest().upper()
    if actual != str(info["sha256"]).upper():
        raise R3Failure("R2 immutable R1 snapshot hash drift")
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(payload.decode("utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise R3Failure(f"R2 immutable snapshot non-object at line {number}")
        rows.append(value)
    summary = _validate_snapshot(spec, rows, row_ids)
    return rows, summary


def _attribution(
    spec: Mapping[str, Any], candidate_id: str, snapshot_row: Mapping[str, Any], prediction_text: str,
    errors: int, v5_errors: int, hypothesis: Mapping[str, Any], qwen_trace: Mapping[str, Any],
) -> tuple[str, int | None, bool]:
    info = spec["candidates"][candidate_id]
    gate = str(info["gate"])
    pool_name = str(info["pool"])
    stage = str(info["stage"])
    mode = hypothesis["gates"][gate]
    representatives = mode["pools"][pool_name]["representatives"]
    class_name = str(snapshot_row["class"])
    if class_name == "negative":
        if not normalize_text(prediction_text):
            return "correct_reject", None, False
        return ("negative_semantic_false_keep" if stage.startswith("qwen") else "negative_acoustic_false_accept"), None, False
    reference = str(snapshot_row["reference_text"])
    oracle_errors = [cer_counts(reference, str(value["text"]))[0] for value in representatives]
    oracle_error = min(oracle_errors) if oracle_errors else None
    if not normalize_text(prediction_text):
        if not bool(mode["acoustic_accepted"]):
            return "acoustic_gate_reject", oracle_error, v5_errors < errors
        if stage.startswith("qwen"):
            reason = str(qwen_trace.get("candidates", {}).get(candidate_id, {}).get("fallback_reason", ""))
            if reason == "zero_keep_reject":
                return "semantic_zero_keep", oracle_error, v5_errors < errors
        return "text_pool_empty_after_acoustic_accept", oracle_error, v5_errors < errors
    if errors == 0:
        return "correct", oracle_error, False
    if oracle_error is not None and oracle_error == 0:
        return "oracle_available_but_selection_wrong", oracle_error, v5_errors < errors
    if oracle_error is not None and oracle_error < errors:
        return "selection_regret_within_pool", oracle_error, v5_errors < errors
    return "all_pool_hypotheses_wrong", oracle_error, v5_errors < errors


def _detail_rows(
    spec: Mapping[str, Any], candidate_id: str, snapshot: Sequence[Mapping[str, Any]],
    metrics_map: Mapping[str, Mapping[str, Any]], baseline_map: Mapping[str, Mapping[str, Any]],
    values: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    details: list[dict[str, Any]] = []
    attribution_rows: Counter[str] = Counter()
    attribution_errors: Counter[str] = Counter()
    v5_better_rows = 0
    oracle_available_wrong = 0
    for key in snapshot:
        row_id = str(key["row_id"])
        current = metrics_map[row_id]
        baseline = baseline_map[row_id]
        attribution, oracle_error, v5_better = _attribution(
            spec, candidate_id, key, str(current["text"]), int(current["errors"]), int(baseline["errors"]),
            values["hypotheses"][row_id], values["qwen_trace"][row_id],
        )
        attribution_rows[attribution] += 1
        attribution_errors[attribution] += int(current["errors"])
        v5_better_rows += int(v5_better)
        oracle_available_wrong += int(attribution == "oracle_available_but_selection_wrong")
        details.append({
            "row_id": row_id,
            "partition": str(key["partition"]),
            "class": str(key["class"]),
            "reference_text": str(key["reference_text"]),
            "prediction_text": str(current["text"]),
            "errors": int(current["errors"]),
            "reference_characters": int(current["chars"]),
            "nonempty": bool(current["nonempty"]),
            "exact_correct": bool(current["exact_correct"]),
            "v5_text": str(baseline["text"]),
            "v5_errors": int(baseline["errors"]),
            "v5_nonempty": bool(baseline["nonempty"]),
            "error_delta_vs_v5": int(current["errors"]) - int(baseline["errors"]),
            "attribution": attribution,
            "v5_better": v5_better,
            "pool_oracle_error": "" if oracle_error is None else int(oracle_error),
        })
    return details, {
        "row_counts": dict(attribution_rows),
        "positive_error_characters": dict(attribution_errors),
        "v5_better_rows": v5_better_rows,
        "oracle_available_but_selection_wrong_rows": oracle_available_wrong,
    }


def _candidate_markdown(candidate_id: str, receipt: Mapping[str, Any]) -> str:
    lines = [f"# {candidate_id} A-domain R2 评估", ""]
    for partition in PARTITIONS:
        metric = receipt["partitions"][partition]["metrics"]
        lines.extend([
            f"## {partition}", "",
            f"- CER：`{metric['error_characters']}/{metric['reference_characters']} = {metric['cer']:.10f}`",
            f"- RR：`{metric['rr']:.10f}`；负样本误接受 `{metric['negative_false_accepts']}`",
            f"- 等权质量：`{metric['equal_weight_quality']:.10f}`；相对 V5 `{metric['equal_weight_quality_delta']:+.10f}`",
            "",
        ])
    lines.extend([
        "## 错误归因（全量）", "", "```json",
        json.dumps(receipt["error_attribution"], ensure_ascii=False, indent=2, sort_keys=True),
        "```", "",
        "本结果仅为 A-adapted 诊断，不自动替换正式 V5，也不反馈修改本轮门限、prompt 或候选。", "",
    ])
    return "\n".join(lines)


def _total_markdown(total: Mapping[str, Any]) -> str:
    lines = [
        "# XH-202615 A-domain R2 总评估", "",
        "V5 与十二个 R2 候选均在复用不可变 R1 evaluation snapshot 前封存；holdout 为主诊断分区，结果不得反馈修改本轮候选。", "",
    ]
    for partition in ("holdout", "all", "dev"):
        lines.extend([f"## {partition}", "", "| 候选 | CER | RR | 误接受 | 等权质量 | 相对 V5 |", "|---|---:|---:|---:|---:|---:|"])
        for candidate, metric in total["metrics"][partition].items():
            lines.append(
                f"| {candidate} | {metric['cer']:.6f} | {metric['rr']:.6f} | {metric['negative_false_accepts']} | "
                f"{metric['equal_weight_quality']:.6f} | {metric['equal_weight_quality_delta']:+.6f} |"
            )
        lines.extend(["", f"Pareto：`{', '.join(total['pareto_front'][partition])}`", ""])
    cluster = total["cluster_assignment_summary"]
    lines.extend([
        "## 统计边界", "",
        f"cluster 数 `{cluster['clusters']}`，单例占比 `{cluster['singleton_fraction']:.4f}`。因此只称 paired cluster-assignment bootstrap，不称真实 speaker bootstrap。", "",
        "本轮没有重读原 Dataset A dev/holdout key，只复用先前封存的不可变 evaluation snapshot。", "",
        "正式默认仍为 `run_final.ps1 -Profile v5_post_block`，本评估不会自动替换。", "",
    ])
    return "\n".join(lines)


def evaluate(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(path)
    _require_frozen(spec, spec_sha)
    started_path = _out(spec, "started_receipt")
    if not started_path.is_file():
        raise R3Failure("write R2 snapshot-join started receipt before opening immutable snapshot")
    started = load_json(started_path)
    if started.get("status") != "DATASET_A_SNAPSHOT_JOIN_STARTED_AFTER_THIRTEEN_SEALS" or int(started.get("immutable_snapshot_content_reads", -1)) != 0:
        raise R3Failure("R2 snapshot-join started receipt drift")
    values = _load_label_free_inputs(spec)
    with WriterLock(_root(spec), str(spec["outputs"]["writer_lock"])):
        snapshot, snapshot_summary = _read_snapshot_once(spec, values["row_ids"])
        snapshot_info = values["snapshot_registration"]
        reuse_receipt = {
            "schema_version": 1,
            "artifact_type": "XH202615_A_DOMAIN_R2_EVALUATION_SNAPSHOT_REUSE_RECEIPT",
            "status": "A_DOMAIN_R2_IMMUTABLE_R1_SNAPSHOT_REUSED",
            "protocol_id": spec["protocol_id"],
            "protocol_sha256": spec_sha,
            "created_at": utc_now(),
            "snapshot": snapshot_info,
            "summary": snapshot_summary,
            "immutable_snapshot_content_reads_in_transaction": 1,
            "original_dataset_a_key_content_reads": 0,
            "original_dataset_a_key_rereads": 0,
            "formal_default_modified": False,
            "protected_files": _protected(spec),
        }
        reuse_receipt_sha = write_json_new(_out(spec, "snapshot_reuse_receipt"), reuse_receipt)

        all_texts = {"V5": values["baseline_map"], **values["candidate_maps"]}
        metric_maps: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
        summaries: dict[str, dict[str, dict[str, Any]]] = {}
        bootstraps: dict[str, dict[str, Any]] = {partition: {} for partition in PARTITIONS}
        mcnemar: dict[str, dict[str, Any]] = {partition: {} for partition in PARTITIONS}
        for partition_index, partition in enumerate(PARTITIONS):
            subset = _subset_snapshot(snapshot, partition)
            positive_ids = [str(row["row_id"]) for row in subset if row["split"] == "pos"]
            negative_ids = [str(row["row_id"]) for row in subset if row["split"] == "neg"]
            metric_maps[partition] = {name: metric_rows(subset, texts) for name, texts in all_texts.items()}
            baseline = metric_maps[partition]["V5"]
            summaries[partition] = {
                name: summarize_candidate(baseline, rows, positive_ids, negative_ids)
                for name, rows in metric_maps[partition].items()
            }
            cluster_map = {str(row["row_id"]): str(row["cluster_id"]) for row in snapshot if partition == "all" or str(row["partition"]) == partition}
            for candidate_id in CANDIDATES:
                bootstraps[partition][candidate_id] = paired_cluster_assignment_bootstrap(
                    baseline, metric_maps[partition][candidate_id], set(positive_ids), set(negative_ids),
                    cluster_map, int(spec["evaluation"]["bootstrap_replicates"]),
                    int(spec["evaluation"]["bootstrap_seed"]) + partition_index,
                )
                mcnemar[partition][candidate_id] = _mcnemar(baseline, metric_maps[partition][candidate_id])
        hard = spec["evaluation"]["baseline_hard_gate"]
        v5_all = summaries["all"]["V5"]
        if (
            int(v5_all["error_characters"]) != int(hard["error_characters"])
            or int(v5_all["reference_characters"]) != int(hard["reference_characters"])
            or int(v5_all["negative_false_accepts"]) != int(hard["negative_false_accepts"])
        ):
            raise R3Failure(f"formal V5 hard gate failed in R2 evaluation: {v5_all}")
        holm: dict[str, dict[str, Any]] = {}
        for partition in PARTITIONS:
            holm[partition] = {
                "quality": holm_bonferroni({candidate: bootstraps[partition][candidate]["quality_delta_candidate_minus_v5"]["p_not_better"] for candidate in CANDIDATES}, float(spec["evaluation"]["holm_alpha"])),
                "cer": holm_bonferroni({candidate: bootstraps[partition][candidate]["cer_delta_candidate_minus_v5"]["p_not_better"] for candidate in CANDIDATES}, float(spec["evaluation"]["holm_alpha"])),
                "rr": holm_bonferroni({candidate: bootstraps[partition][candidate]["rr_delta_candidate_minus_v5"]["p_not_better"] for candidate in CANDIDATES}, float(spec["evaluation"]["holm_alpha"])),
                "mcnemar": holm_bonferroni({candidate: mcnemar[partition][candidate]["p"] for candidate in CANDIDATES}, float(spec["evaluation"]["holm_alpha"])),
            }

        candidate_receipts: dict[str, Any] = {}
        matrix_rows: list[dict[str, Any]] = []
        evaluation_time = str(reuse_receipt["created_at"])
        for candidate_id in ("V5", *CANDIDATES):
            if candidate_id == "V5":
                info = spec["baseline"]
                lineage = {"gate": "formal_frozen_baseline", "pool": "raw", "stage": "baseline"}
                details: list[dict[str, Any]] = []
                for key in snapshot:
                    row_id = str(key["row_id"])
                    current = metric_maps["all"]["V5"][row_id]
                    details.append({
                        "row_id": row_id, "partition": str(key["partition"]), "class": str(key["class"]),
                        "reference_text": str(key["reference_text"]), "prediction_text": str(current["text"]),
                        "errors": int(current["errors"]), "reference_characters": int(current["chars"]),
                        "nonempty": bool(current["nonempty"]), "exact_correct": bool(current["exact_correct"]),
                        "v5_text": str(current["text"]), "v5_errors": int(current["errors"]),
                        "v5_nonempty": bool(current["nonempty"]), "error_delta_vs_v5": 0,
                        "attribution": "baseline", "v5_better": False, "pool_oracle_error": "",
                    })
                attribution = {"row_counts": {"baseline": EXPECTED_ROWS}, "positive_error_characters": {"baseline": int(v5_all["error_characters"])}, "v5_better_rows": 0, "oracle_available_but_selection_wrong_rows": 0}
            else:
                info = spec["candidates"][candidate_id]
                lineage = {"gate": str(info["gate"]), "pool": str(info["pool"]), "stage": str(info["stage"])}
                details, attribution = _detail_rows(
                    spec, candidate_id, snapshot, metric_maps["all"][candidate_id], metric_maps["all"]["V5"], values,
                )
            prediction_path, seal_path = resolve(info["prediction"]), resolve(info["seal"])
            directory = _root(spec) / str(spec["outputs"]["candidate_root"]) / candidate_id
            detail_path = directory / "evaluation_rows.csv"
            detail_sha = write_csv_new(detail_path, details, list(details[0]))
            partitions_payload: dict[str, Any] = {}
            for partition in PARTITIONS:
                partitions_payload[partition] = {
                    "metrics": summaries[partition][candidate_id],
                    "paired_cluster_assignment_bootstrap_vs_v5": None if candidate_id == "V5" else bootstraps[partition][candidate_id],
                    "mcnemar_exact_vs_v5": None if candidate_id == "V5" else mcnemar[partition][candidate_id],
                    "holm_bonferroni_vs_v5": None if candidate_id == "V5" else {family: holm[partition][family][candidate_id] for family in holm[partition]},
                }
                metric = summaries[partition][candidate_id]
                matrix_rows.append({
                    "candidate": candidate_id, "partition": partition,
                    "gate": lineage["gate"], "pool": lineage["pool"], "stage": lineage["stage"],
                    "cer": metric["cer"], "error_characters": metric["error_characters"],
                    "reference_characters": metric["reference_characters"], "rr": metric["rr"],
                    "negative_false_accepts": metric["negative_false_accepts"],
                    "equal_weight_quality": metric["equal_weight_quality"],
                    "quality_delta_vs_v5": metric["equal_weight_quality_delta"],
                    "cer_absolute_improvement_vs_v5": metric["cer_absolute_improvement"],
                    "rr_delta_vs_v5": metric["rr_delta"],
                    "quality_holm_adjusted_p": "" if candidate_id == "V5" else holm[partition]["quality"][candidate_id]["adjusted_p"],
                    "prediction_sha256": sha256_file(prediction_path),
                    "decision": "a_adapted_diagnostic_only_no_parameter_feedback",
                })
            candidate_receipt = {
                "schema_version": 1,
                "artifact_type": "XH202615_A_DOMAIN_R2_CANDIDATE_EVALUATION_RECEIPT",
                "status": "A_DOMAIN_R2_CANDIDATE_EVALUATED",
                "protocol_id": spec["protocol_id"], "protocol_sha256": spec_sha,
                "created_at": evaluation_time, "candidate": candidate_id, "lineage": lineage,
                "partitions": partitions_payload, "error_attribution": attribution,
                "evaluation_rows": {"path": str(detail_path), "sha256": detail_sha, "rows": len(details)},
                "prediction": {"path": str(prediction_path), "sha256": sha256_file(prediction_path), "rows": EXPECTED_ROWS},
                "prediction_seal_receipt": {"path": str(seal_path), "sha256": sha256_file(seal_path)},
                "snapshot_sha256": snapshot_info["sha256"],
                "decision": "a_adapted_diagnostic_only_no_parameter_feedback",
                "formal_default_modified": False, "protected_files": _protected(spec),
            }
            receipt_path = directory / "evaluation_receipt.json"
            receipt_sha = write_json_new(receipt_path, candidate_receipt)
            markdown_path = directory / "result.md"
            markdown_sha = _write_text_new(markdown_path, _candidate_markdown(candidate_id, candidate_receipt))
            candidate_receipts[candidate_id] = {"path": str(receipt_path), "sha256": receipt_sha, "result_markdown": {"path": str(markdown_path), "sha256": markdown_sha}}

        matrix_path = _out(spec, "experiment_matrix")
        matrix_sha = write_csv_new(matrix_path, matrix_rows, list(matrix_rows[0]))
        pareto = {partition: pareto_front(summaries[partition]) for partition in PARTITIONS}
        total = {
            "schema_version": 1,
            "artifact_type": "XH202615_A_DOMAIN_R2_TOTAL_EVALUATION_RECEIPT",
            "status": "A_DOMAIN_R2_THIRTEEN_SYSTEMS_EVALUATED",
            "protocol_id": spec["protocol_id"], "protocol_sha256": spec_sha,
            "created_at": evaluation_time, "primary_partition": spec["evaluation"]["primary_partition"],
            "metrics": summaries, "pareto_front": pareto, "holm_bonferroni": holm,
            "candidate_receipts": candidate_receipts,
            "experiment_matrix": {"path": str(matrix_path), "sha256": matrix_sha, "rows": len(matrix_rows)},
            "snapshot": snapshot_info,
            "snapshot_reuse_receipt": {"path": str(_out(spec, "snapshot_reuse_receipt")), "sha256": reuse_receipt_sha},
            "cluster_assignment_summary": snapshot_summary["cluster_summary"],
            "cluster_claim": spec["evaluation"]["cluster_claim"],
            "immutable_snapshot_content_reads": 1,
            "original_dataset_a_key_content_reads": 0,
            "original_dataset_a_key_rereads": 0,
            "candidate_or_parameter_changes_after_join": 0,
            "formal_default_modified": False, "protected_files": _protected(spec), "git": git_state(),
        }
        summary_path = _out(spec, "summary_markdown")
        summary_sha = _write_text_new(summary_path, _total_markdown(total))
        total["summary_markdown"] = {"path": str(summary_path), "sha256": summary_sha}
        write_json_new(_out(spec, "total_receipt"), total)
    return total


def verify(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(path)
    _require_frozen(spec, spec_sha)
    total_path = _out(spec, "total_receipt")
    if not total_path.is_file():
        raise R3Failure("A-domain R2 total evaluation receipt missing")
    total = load_json(total_path)
    if total.get("status") != "A_DOMAIN_R2_THIRTEEN_SYSTEMS_EVALUATED" or total.get("protocol_sha256") != spec_sha:
        raise R3Failure("A-domain R2 total evaluation receipt drift")
    verify_hash(total["snapshot"]["path"], total["snapshot"]["sha256"], "R2 evaluation snapshot")
    verify_hash(total["snapshot_reuse_receipt"]["path"], total["snapshot_reuse_receipt"]["sha256"], "R2 snapshot reuse receipt")
    verify_hash(total["experiment_matrix"]["path"], total["experiment_matrix"]["sha256"], "R2 experiment matrix")
    verify_hash(total["summary_markdown"]["path"], total["summary_markdown"]["sha256"], "R2 summary markdown")
    if len(total["candidate_receipts"]) != 13:
        raise R3Failure("R2 total evaluation system count drift")
    for candidate, info in total["candidate_receipts"].items():
        verify_hash(info["path"], info["sha256"], f"{candidate} evaluation receipt")
        verify_hash(info["result_markdown"]["path"], info["result_markdown"]["sha256"], f"{candidate} result markdown")
        receipt = load_json(info["path"])
        verify_hash(receipt["evaluation_rows"]["path"], receipt["evaluation_rows"]["sha256"], f"{candidate} evaluation rows")
        verify_hash(receipt["prediction"]["path"], receipt["prediction"]["sha256"], f"{candidate} prediction")
        verify_hash(receipt["prediction_seal_receipt"]["path"], receipt["prediction_seal_receipt"]["sha256"], f"{candidate} prediction seal")
    result = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R2_EVALUATION_VERIFY_RECEIPT",
        "status": "A_DOMAIN_R2_TOTAL_EVALUATION_VERIFIED",
        "protocol_id": spec["protocol_id"], "protocol_sha256": spec_sha,
        "created_at": utc_now(), "systems": len(total["candidate_receipts"]),
        "partitions": list(PARTITIONS), "total_receipt_sha256": sha256_file(total_path),
        "snapshot_sha256": sha256_file(resolve(total["snapshot"]["path"])),
        "immutable_snapshot_content_reads": int(total["immutable_snapshot_content_reads"]),
        "original_dataset_a_key_content_reads": int(total["original_dataset_a_key_content_reads"]),
        "candidate_or_parameter_changes_after_join": 0,
        "formal_default_modified": False, "protected_files": _protected(spec),
    }
    with WriterLock(_root(spec), str(spec["outputs"]["writer_lock"])):
        write_json_new(_out(spec, "verify_receipt"), result)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("audit", "synthetic-smoke", "freeze", "start", "evaluate", "verify"))
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    args = parser.parse_args(argv)
    result = {
        "audit": audit,
        "synthetic-smoke": synthetic_smoke,
        "freeze": freeze,
        "start": start,
        "evaluate": evaluate,
        "verify": verify,
    }[args.command](args.spec)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
