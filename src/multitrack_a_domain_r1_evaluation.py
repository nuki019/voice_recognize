"""Evaluate the nine frozen A-domain R1 systems after a one-time key snapshot."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.metrics import cer_counts, normalize_text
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
    write_jsonl_new,
)


DEFAULT_SPEC = REPO_ROOT / "configs" / "multitrack_a_domain_r1_evaluation.json"
TEST_PATH = REPO_ROOT / "tests" / "test_multitrack_a_domain_r1_evaluation.py"
RUNNER_PATH = Path(__file__).resolve()
EXPECTED_ROWS = 1838
PARTITIONS = ("dev", "holdout", "all")


def _root(spec: Mapping[str, Any]) -> Path:
    return resolve(spec["outputs"]["output_root"])


def _out(spec: Mapping[str, Any], key: str) -> Path:
    return _root(spec) / str(spec["outputs"][key])


def _load_spec(path: str | Path = DEFAULT_SPEC) -> tuple[dict[str, Any], Path, str]:
    spec_path = resolve(path)
    spec = load_json(spec_path)
    if spec.get("artifact_type") != "XH202615_A_DOMAIN_R1_EVALUATION_SPEC":
        raise R3Failure("unexpected A-domain evaluation artifact type")
    if spec.get("status") != "PREREGISTERED_AFTER_ALL_EIGHT_PREDICTION_SEALS_BEFORE_KEY_READ":
        raise R3Failure("A-domain evaluation protocol status drift")
    scope = spec.get("scope", {})
    if not bool(scope.get("candidate_predictions_complete")):
        raise R3Failure("evaluation protocol does not bind complete predictions")
    if int(scope.get("role_key_access_before_start", -1)) != 0 or int(scope.get("dataset_a_label_access_before_start", -1)) != 0:
        raise R3Failure("evaluation pre-start isolation drift")
    if bool(scope.get("formal_default_modified")):
        raise R3Failure("evaluation protocol modifies formal default")
    evaluation = spec.get("evaluation", {})
    if list(map(str, evaluation.get("partitions", []))) != list(PARTITIONS) or evaluation.get("primary_partition") != "holdout":
        raise R3Failure("evaluation partition contract drift")
    if int(evaluation.get("positive_rows", -1)) != 1364 or int(evaluation.get("negative_rows", -1)) != 474:
        raise R3Failure("evaluation class-count contract drift")
    if int(evaluation.get("reference_characters", -1)) != 9512:
        raise R3Failure("evaluation reference-character contract drift")
    if int(evaluation.get("bootstrap_replicates", -1)) != 2000 or int(evaluation.get("bootstrap_seed", -1)) != 20260824:
        raise R3Failure("evaluation bootstrap contract drift")
    if list(evaluation.get("holm_family", [])) != list(spec.get("candidates", {}).keys()):
        raise R3Failure("evaluation Holm family/candidate order drift")
    gate = evaluation.get("baseline_hard_gate", {})
    if gate != {"error_characters": 3748, "reference_characters": 9512, "negative_false_accepts": 33}:
        raise R3Failure("evaluation V5 hard gate drift")
    if not bool(evaluation.get("holdout_is_diagnostic_only")) or not bool(evaluation.get("no_candidate_or_threshold_changes_after_join")):
        raise R3Failure("evaluation post-join governance drift")
    if spec["control_keys"].get("read_policy") != "after_started_receipt_read_each_original_key_once_then_resume_only_from_snapshot":
        raise R3Failure("evaluation key-read policy drift")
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
        raise R3Failure(f"{label} row drift: {len(rows)}")
    return rows


def _pair_sample_id(row: Mapping[str, Any]) -> str:
    wake_sha = str(row.get("wake_sha256") or "").upper()
    command_sha = str(row.get("command_sha256") or "").upper()
    if len(wake_sha) != 64 or len(command_sha) != 64:
        raise R3Failure("evaluation paired-manifest hash drift")
    digest = hashlib.sha256((wake_sha + "\x1f" + command_sha).encode("utf-8")).hexdigest().upper()
    return "a1_" + digest[:24]


def _load_label_free_inputs(spec: Mapping[str, Any]) -> dict[str, Any]:
    inputs = spec["inputs"]
    for name in ("text_pool_verify_receipt", "qwen_verify_receipt"):
        info = inputs[name]
        verify_hash(info["path"], info["sha256"], name)
        receipt = load_json(info["path"])
        if receipt.get("status") != info["required_status"] or int(receipt.get("dataset_a_label_access", -1)) != 0:
            raise R3Failure(f"{name} status/isolation drift")
    paired = _registered_jsonl(inputs["paired_manifest"], "paired manifest")
    v5_rows = _registered_jsonl(inputs["v5_neutral"], "V5 neutral predictions")
    clusters = _registered_jsonl(inputs["cluster_assignments"], "cluster assignments")
    hypotheses = _registered_jsonl(inputs["text_hypotheses"], "text hypotheses")
    qwen_trace = _registered_jsonl(inputs["qwen_trace"], "Qwen trace")
    expected_ids = [f"row_{index:08d}" for index in range(EXPECTED_ROWS)]
    for label, rows in (
        ("paired", paired), ("V5", v5_rows), ("cluster", clusters),
        ("hypothesis", hypotheses), ("Qwen trace", qwen_trace),
    ):
        if [str(row.get("row_id") or "") for row in rows] != expected_ids:
            raise R3Failure(f"{label} row order drift")
    text_field = str(inputs["v5_neutral"]["text_field"])
    if any(set(row) != {"row_id", "v5_rejected", text_field} or not isinstance(row["v5_rejected"], bool) for row in v5_rows):
        raise R3Failure("V5 neutral schema drift")
    if any(set(row) != {"row_id", "cluster_id"} for row in clusters):
        raise R3Failure("cluster assignment schema drift")
    candidate_rows: dict[str, list[dict[str, Any]]] = {}
    candidate_maps: dict[str, dict[str, str]] = {}
    candidate_state: dict[str, Any] = {}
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
        candidate_rows[candidate_id] = rows
        candidate_maps[candidate_id] = {str(row["row_id"]): str(row["content"]) for row in rows}
        candidate_state[candidate_id] = {
            "prediction_path": str(resolve(info["prediction"])),
            "prediction_sha256": sha256_file(resolve(info["prediction"])),
            "seal_path": str(resolve(info["seal"])),
            "seal_sha256": sha256_file(resolve(info["seal"])),
            "rows": len(rows),
            "mode": str(info["mode"]),
            "stage": str(info["stage"]),
        }
    for partition, info in spec["control_keys"].items():
        if partition == "read_policy":
            continue
        path = resolve(info["path"])
        if not path.is_file() or path.stat().st_size <= 0:
            raise R3Failure(f"registered control key is unavailable: {partition}")
        # Deliberately do not hash or open key content before the started receipt.
    _protected(spec)
    cluster_counts = Counter(str(row["cluster_id"]) for row in clusters)
    return {
        "paired": paired,
        "row_ids": expected_ids,
        "row_to_sample": {str(row["row_id"]): _pair_sample_id(row) for row in paired},
        "sample_to_row": {_pair_sample_id(row): str(row["row_id"]) for row in paired},
        "v5_rows": v5_rows,
        "v5_map": {str(row["row_id"]): str(row[text_field]) for row in v5_rows},
        "clusters": {str(row["row_id"]): str(row["cluster_id"]) for row in clusters},
        "cluster_summary": {
            "clusters": len(cluster_counts),
            "singleton_clusters": sum(value == 1 for value in cluster_counts.values()),
            "singleton_fraction": sum(value == 1 for value in cluster_counts.values()) / max(1, len(cluster_counts)),
            "maximum_cluster_size": max(cluster_counts.values()),
        },
        "hypotheses": {str(row["row_id"]): row for row in hypotheses},
        "qwen_trace": {str(row["row_id"]): row for row in qwen_trace},
        "candidate_rows": candidate_rows,
        "candidate_maps": candidate_maps,
        "candidate_state": candidate_state,
    }


def audit(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, spec_path, spec_sha = _load_spec(path)
    values = _load_label_free_inputs(spec)
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R1_EVALUATION_AUDIT_RECEIPT",
        "status": "A_DOMAIN_R1_EVALUATION_READY_WITHOUT_KEY_READ",
        "protocol_id": spec["protocol_id"],
        "protocol_path": str(spec_path),
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "rows": len(values["row_ids"]),
        "candidate_state": values["candidate_state"],
        "cluster_assignment_summary": values["cluster_summary"],
        "registered_control_keys": {
            name: {"path": str(resolve(info["path"])), "registered_sha256": str(info["sha256"]), "rows": int(info["rows"])}
            for name, info in spec["control_keys"].items() if name != "read_policy"
        },
        "original_key_content_reads": 0,
        "dataset_a_label_access_in_this_stage": 0,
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
        raise R3Failure("synthetic metric accounting failed")
    if float(summary["cer_absolute_improvement"]) <= 0 or float(summary["rr_delta"]) <= 0:
        raise R3Failure("synthetic metric direction failed")
    if exact_mcnemar_p(0, 2) != 0.5:
        raise R3Failure("synthetic McNemar exact test failed")
    return {
        "positive_cer_accounting": True,
        "negative_rr_accounting": True,
        "paired_delta_direction": True,
        "mcnemar_exact": True,
        "prediction_schema": ["row_id", "content"],
    }


def synthetic_smoke(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(path)
    checks = _synthetic_metrics()
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R1_EVALUATION_SYNTHETIC_SMOKE_RECEIPT",
        "status": "A_DOMAIN_R1_EVALUATION_SYNTHETIC_SMOKE_PASSED",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "checks": checks,
        "original_key_content_reads": 0,
        "dataset_a_label_access_in_this_stage": 0,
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
        raise R3Failure("evaluation audit/smoke required before freeze")
    runner_sha = sha256_file(RUNNER_PATH)
    test_sha = sha256_file(TEST_PATH)
    for receipt, status in (
        (load_json(audit_path), "A_DOMAIN_R1_EVALUATION_READY_WITHOUT_KEY_READ"),
        (load_json(smoke_path), "A_DOMAIN_R1_EVALUATION_SYNTHETIC_SMOKE_PASSED"),
    ):
        if receipt.get("status") != status or receipt.get("protocol_sha256") != spec_sha:
            raise R3Failure("evaluation pre-freeze receipt drift")
        if receipt.get("runner_sha256") != runner_sha or receipt.get("test_sha256") != test_sha:
            raise R3Failure("evaluation code/test changed after pre-freeze evidence")
        if int(receipt.get("original_key_content_reads", -1)) != 0:
            raise R3Failure("evaluation key was read before freeze")
    values = _load_label_free_inputs(spec)
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R1_EVALUATION_FREEZE_RECEIPT",
        "status": "A_DOMAIN_R1_EVALUATION_FROZEN_BEFORE_KEY_READ",
        "protocol_id": spec["protocol_id"],
        "protocol_path": str(spec_path),
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "runner_sha256": runner_sha,
        "test_sha256": test_sha,
        "audit_receipt_sha256": sha256_file(audit_path),
        "synthetic_smoke_receipt_sha256": sha256_file(smoke_path),
        "candidate_state": values["candidate_state"],
        "candidate_state_sha256": sha256_text(json.dumps(values["candidate_state"], ensure_ascii=False, sort_keys=True, separators=(",", ":"))),
        "evaluation": spec["evaluation"],
        "error_attribution": spec["error_attribution"],
        "original_key_content_reads": 0,
        "dataset_a_label_access_in_this_stage": 0,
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
        raise R3Failure("freeze evaluation before starting label join")
    receipt = load_json(path)
    if receipt.get("protocol_sha256") != spec_sha:
        raise R3Failure("evaluation frozen protocol drift")
    if receipt.get("runner_sha256") != sha256_file(RUNNER_PATH) or receipt.get("test_sha256") != sha256_file(TEST_PATH):
        raise R3Failure("evaluation frozen runner/test drift")
    return receipt


def _baseline_paths(spec: Mapping[str, Any]) -> tuple[Path, Path]:
    root = _root(spec) / str(spec["outputs"]["baseline_root"]) / "V5"
    return root / "predictions_sealed.jsonl", root / "prediction_seal_receipt.json"


def start(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(path)
    frozen = _require_frozen(spec, spec_sha)
    values = _load_label_free_inputs(spec)
    baseline_rows = [{"row_id": row_id, "content": values["v5_map"][row_id]} for row_id in values["row_ids"]]
    with WriterLock(_root(spec), str(spec["outputs"]["writer_lock"])):
        prediction_path, seal_path = _baseline_paths(spec)
        prediction_sha = write_jsonl_new(prediction_path, baseline_rows)
        baseline_seal = {
            "schema_version": 1,
            "artifact_type": "XH202615_A_DOMAIN_R1_V5_PREDICTION_SEAL_RECEIPT",
            "status": "A_DOMAIN_R1_V5_PREDICTION_SEALED_BEFORE_LABEL_JOIN",
            "protocol_id": spec["protocol_id"],
            "protocol_sha256": spec_sha,
            "candidate_id": "V5",
            "created_at": utc_now(),
            "prediction": {"path": str(prediction_path), "sha256": prediction_sha, "rows": len(baseline_rows)},
            "v5_neutral_sha256": sha256_file(resolve(spec["inputs"]["v5_neutral"]["path"])),
            "original_key_content_reads": 0,
            "dataset_a_label_access_in_this_stage": 0,
            "formal_default_modified": False,
            "protected_files": _protected(spec),
        }
        baseline_seal_sha = write_json_new(seal_path, baseline_seal)
        state = {
            "V5": {
                "prediction_path": str(prediction_path),
                "prediction_sha256": prediction_sha,
                "seal_path": str(seal_path),
                "seal_sha256": baseline_seal_sha,
                "rows": len(baseline_rows),
                "mode": "formal_frozen_baseline",
                "stage": "baseline",
            },
            **values["candidate_state"],
        }
        state_path = _root(spec) / "CANDIDATE_STATE_SUMMARY.json"
        state_sha = write_json_new(state_path, state)
        started = {
            "schema_version": 1,
            "artifact_type": "XH202615_A_DOMAIN_R1_LABEL_JOIN_STARTED_RECEIPT",
            "status": "DATASET_A_LABEL_JOIN_STARTED_AFTER_NINE_SEALS",
            "protocol_id": spec["protocol_id"],
            "protocol_sha256": spec_sha,
            "created_at": utc_now(),
            "candidate_state": {"path": str(state_path), "sha256": state_sha, "candidates": len(state)},
            "candidate_state_sha256_matches_freeze_eight": frozen["candidate_state_sha256"],
            "registered_control_keys": {
                name: {"path": str(resolve(info["path"])), "registered_sha256": str(info["sha256"]), "rows": int(info["rows"])}
                for name, info in spec["control_keys"].items() if name != "read_policy"
            },
            "prepare_stage_dataset_a_label_access_count": 1,
            "original_key_content_reads": 0,
            "dataset_a_label_access_in_this_stage": 0,
            "predictions_may_not_change_after_this_receipt": True,
            "formal_default_modified": False,
            "protected_files": _protected(spec),
            "git": git_state(),
        }
        write_json_new(_out(spec, "started_receipt"), started)
    return started


def _read_key_once(info: Mapping[str, Any], partition: str) -> list[dict[str, Any]]:
    path = resolve(info["path"])
    payload = path.read_bytes()
    actual = hashlib.sha256(payload).hexdigest().upper()
    if actual != str(info["sha256"]).upper():
        raise R3Failure(f"{partition} control-key hash drift")
    text = payload.decode("utf-8-sig")
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise R3Failure(f"{partition} control-key non-object at line {number}")
        rows.append(value)
    if len(rows) != int(info["rows"]):
        raise R3Failure(f"{partition} control-key row drift")
    return rows


def _validate_snapshot(spec: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], values: Mapping[str, Any]) -> None:
    expected_schema = {"row_id", "sample_id", "partition", "class", "reference_text", "cluster_id"}
    if len(rows) != EXPECTED_ROWS or any(set(row) != expected_schema for row in rows):
        raise R3Failure("evaluation snapshot schema/coverage drift")
    if [str(row["row_id"]) for row in rows] != values["row_ids"]:
        raise R3Failure("evaluation snapshot order drift")
    if any(str(row["sample_id"]) != values["row_to_sample"][str(row["row_id"])] for row in rows):
        raise R3Failure("evaluation snapshot sample lineage drift")
    counts = Counter((str(row["partition"]), str(row["class"])) for row in rows)
    expected = {
        ("dev", "positive"): int(spec["control_keys"]["dev"]["positive_rows"]),
        ("dev", "negative"): int(spec["control_keys"]["dev"]["negative_rows"]),
        ("holdout", "positive"): int(spec["control_keys"]["holdout"]["positive_rows"]),
        ("holdout", "negative"): int(spec["control_keys"]["holdout"]["negative_rows"]),
    }
    if dict(counts) != expected:
        raise R3Failure(f"evaluation snapshot class counts drift: {dict(counts)}")


def _materialize_snapshot(spec: Mapping[str, Any], values: Mapping[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    snapshot_path = _out(spec, "snapshot")
    receipt_path = _out(spec, "snapshot_receipt")
    if receipt_path.is_file():
        receipt = load_json(receipt_path)
        verify_hash(receipt["snapshot"]["path"], receipt["snapshot"]["sha256"], "evaluation snapshot")
        rows = read_jsonl(receipt["snapshot"]["path"])
        _validate_snapshot(spec, rows, values)
        return rows, receipt
    if snapshot_path.is_file():
        rows = read_jsonl(snapshot_path)
        _validate_snapshot(spec, rows, values)
        recovered = True
        original_reads = 0
    else:
        key_rows: list[tuple[str, dict[str, Any]]] = []
        for partition in ("dev", "holdout"):
            for row in _read_key_once(spec["control_keys"][partition], partition):
                key_rows.append((partition, row))
        original_reads = 2
        recovered = False
        by_row: dict[str, dict[str, Any]] = {}
        required = {
            "sample_id", "original_id", "class", "reference_text", "wake_text",
            "wake_audio_sha256", "command_audio_sha256", "pair_key", "source_row_hash",
        }
        for partition, row in key_rows:
            if set(row) != required:
                raise R3Failure(f"{partition} control-key schema drift")
            sample_id = str(row["sample_id"])
            row_id = values["sample_to_row"].get(sample_id)
            if row_id is None or row_id in by_row:
                raise R3Failure("evaluation key sample/row mapping drift")
            class_name = str(row["class"])
            if class_name not in {"positive", "negative"}:
                raise R3Failure("evaluation key class drift")
            by_row[row_id] = {
                "row_id": row_id,
                "sample_id": sample_id,
                "partition": partition,
                "class": class_name,
                "reference_text": str(row["reference_text"]) if class_name == "positive" else "",
                "cluster_id": values["clusters"][row_id],
            }
        rows = [by_row[row_id] for row_id in values["row_ids"]]
        _validate_snapshot(spec, rows, values)
        write_jsonl_new(snapshot_path, rows)
    snapshot_sha = sha256_file(snapshot_path)
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R1_EVALUATION_SNAPSHOT_RECEIPT",
        "status": "A_DOMAIN_R1_EVALUATION_KEYS_SNAPSHOTTED_ONCE",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": sha256_file(DEFAULT_SPEC),
        "created_at": utc_now(),
        "snapshot": {"path": str(snapshot_path), "sha256": snapshot_sha, "rows": len(rows)},
        "registered_key_hashes": {name: str(spec["control_keys"][name]["sha256"]) for name in ("dev", "holdout")},
        "original_key_content_reads_in_snapshot_transaction": original_reads,
        "original_key_rereads": 0,
        "recovered_from_existing_atomic_snapshot_without_key_reread": recovered,
        "prepare_stage_dataset_a_label_access_count": 1,
        "class_counts": dict(Counter(str(row["class"]) for row in rows)),
        "partition_counts": dict(Counter(str(row["partition"]) for row in rows)),
        "reference_characters": sum(cer_counts(str(row["reference_text"]), "")[1] for row in rows if row["class"] == "positive"),
        "formal_default_modified": False,
        "protected_files": _protected(spec),
    }
    write_json_new(receipt_path, receipt)
    return rows, receipt


def _subset_snapshot(rows: Sequence[Mapping[str, Any]], partition: str) -> list[dict[str, Any]]:
    selected = rows if partition == "all" else [row for row in rows if str(row["partition"]) == partition]
    return [
        {
            "row_id": str(row["row_id"]),
            "split": "pos" if str(row["class"]) == "positive" else "neg",
            "reference_text": str(row["reference_text"]),
        }
        for row in selected
    ]


def _mcnemar(baseline: Mapping[str, Mapping[str, Any]], candidate: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    baseline_only = sum(bool(baseline[row_id]["exact_correct"]) and not bool(candidate[row_id]["exact_correct"]) for row_id in baseline)
    candidate_only = sum(not bool(baseline[row_id]["exact_correct"]) and bool(candidate[row_id]["exact_correct"]) for row_id in baseline)
    return {
        "baseline_only_correct": baseline_only,
        "candidate_only_correct": candidate_only,
        "p": exact_mcnemar_p(baseline_only, candidate_only),
    }


def _attribution(
    spec: Mapping[str, Any], candidate_id: str, snapshot_row: Mapping[str, Any], prediction_text: str,
    errors: int, v5_errors: int, hypothesis: Mapping[str, Any], qwen_trace: Mapping[str, Any],
) -> tuple[str, int | None, bool]:
    info = spec["candidates"][candidate_id]
    mode_name = str(info["mode"])
    stage = str(info["stage"])
    mode = hypothesis["modes"][mode_name]
    pool_name = "track" if stage == "fixed_track" else "full"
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
            reason = str(qwen_trace["candidates"][candidate_id]["fallback_reason"])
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
    summary = {
        "row_counts": dict(attribution_rows),
        "positive_error_characters": dict(attribution_errors),
        "v5_better_rows": v5_better_rows,
        "oracle_available_but_selection_wrong_rows": oracle_available_wrong,
    }
    return details, summary


def _candidate_markdown(candidate_id: str, receipt: Mapping[str, Any]) -> str:
    lines = [f"# {candidate_id} A-domain R1 评估", ""]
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
        "## 错误归因（全量）", "",
        "```json", json.dumps(receipt["error_attribution"], ensure_ascii=False, indent=2, sort_keys=True), "```", "",
        "本结果仅为 A-adapted 诊断，不自动替换正式 V5，也不反馈修改本轮门限、prompt 或候选。", "",
    ])
    return "\n".join(lines)


def evaluate(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(path)
    _require_frozen(spec, spec_sha)
    started_path = _out(spec, "started_receipt")
    if not started_path.is_file():
        raise R3Failure("write label-join started receipt before opening keys")
    started = load_json(started_path)
    if started.get("status") != "DATASET_A_LABEL_JOIN_STARTED_AFTER_NINE_SEALS" or int(started.get("original_key_content_reads", -1)) != 0:
        raise R3Failure("label-join started receipt drift")
    values = _load_label_free_inputs(spec)
    with WriterLock(_root(spec), str(spec["outputs"]["writer_lock"])):
        snapshot, snapshot_receipt = _materialize_snapshot(spec, values)
        snapshot_sha = sha256_file(_out(spec, "snapshot"))
        all_texts = {"V5": values["v5_map"], **values["candidate_maps"]}
        metric_maps: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
        summaries: dict[str, dict[str, dict[str, Any]]] = {}
        bootstraps: dict[str, dict[str, Any]] = {partition: {} for partition in PARTITIONS}
        mcnemar: dict[str, dict[str, Any]] = {partition: {} for partition in PARTITIONS}
        partition_snapshots: dict[str, list[dict[str, Any]]] = {}
        for partition_index, partition in enumerate(PARTITIONS):
            subset = _subset_snapshot(snapshot, partition)
            partition_snapshots[partition] = subset
            positive_ids = [str(row["row_id"]) for row in subset if row["split"] == "pos"]
            negative_ids = [str(row["row_id"]) for row in subset if row["split"] == "neg"]
            metric_maps[partition] = {name: metric_rows(subset, texts) for name, texts in all_texts.items()}
            baseline = metric_maps[partition]["V5"]
            summaries[partition] = {
                name: summarize_candidate(baseline, rows, positive_ids, negative_ids)
                for name, rows in metric_maps[partition].items()
            }
            cluster_map = {row_id: values["clusters"][row_id] for row_id in positive_ids + negative_ids}
            for candidate_id in spec["candidates"]:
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
            raise R3Failure(f"formal V5 hard gate failed after snapshot: {v5_all}")
        holm: dict[str, dict[str, Any]] = {}
        for partition in PARTITIONS:
            holm[partition] = {
                "quality": holm_bonferroni({
                    candidate: bootstraps[partition][candidate]["quality_delta_candidate_minus_v5"]["p_not_better"]
                    for candidate in spec["evaluation"]["holm_family"]
                }, float(spec["evaluation"]["holm_alpha"])),
                "cer": holm_bonferroni({
                    candidate: bootstraps[partition][candidate]["cer_delta_candidate_minus_v5"]["p_not_better"]
                    for candidate in spec["evaluation"]["holm_family"]
                }, float(spec["evaluation"]["holm_alpha"])),
                "rr": holm_bonferroni({
                    candidate: bootstraps[partition][candidate]["rr_delta_candidate_minus_v5"]["p_not_better"]
                    for candidate in spec["evaluation"]["holm_family"]
                }, float(spec["evaluation"]["holm_alpha"])),
                "mcnemar": holm_bonferroni({
                    candidate: mcnemar[partition][candidate]["p"]
                    for candidate in spec["evaluation"]["holm_family"]
                }, float(spec["evaluation"]["holm_alpha"])),
            }
        candidate_receipts: dict[str, Any] = {}
        matrix_rows: list[dict[str, Any]] = []
        evaluation_time = str(snapshot_receipt["created_at"])
        for candidate_id in ("V5", *spec["candidates"].keys()):
            if candidate_id == "V5":
                prediction_path, seal_path = _baseline_paths(spec)
                lineage = {"mode": "formal_frozen_baseline", "stage": "baseline"}
            else:
                info = spec["candidates"][candidate_id]
                prediction_path, seal_path = resolve(info["prediction"]), resolve(info["seal"])
                lineage = {"mode": str(info["mode"]), "stage": str(info["stage"])}
            details, attribution = (
                ([], {"row_counts": {}, "positive_error_characters": {}, "v5_better_rows": 0, "oracle_available_but_selection_wrong_rows": 0})
                if candidate_id == "V5"
                else _detail_rows(
                    spec, candidate_id, snapshot, metric_maps["all"][candidate_id], metric_maps["all"]["V5"], values,
                )
            )
            if candidate_id == "V5":
                details = []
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
            directory = _root(spec) / str(spec["outputs"]["candidate_root"]) / candidate_id
            fields = list(details[0])
            detail_path = directory / "evaluation_rows.csv"
            detail_sha = write_csv_new(detail_path, details, fields)
            partitions_payload: dict[str, Any] = {}
            for partition in PARTITIONS:
                partitions_payload[partition] = {
                    "metrics": summaries[partition][candidate_id],
                    "paired_cluster_assignment_bootstrap_vs_v5": None if candidate_id == "V5" else bootstraps[partition][candidate_id],
                    "mcnemar_exact_vs_v5": None if candidate_id == "V5" else mcnemar[partition][candidate_id],
                    "holm_bonferroni_vs_v5": None if candidate_id == "V5" else {
                        family: holm[partition][family][candidate_id] for family in holm[partition]
                    },
                }
                metric = summaries[partition][candidate_id]
                matrix_rows.append({
                    "candidate": candidate_id,
                    "partition": partition,
                    "mode": lineage["mode"],
                    "stage": lineage["stage"],
                    "cer": metric["cer"],
                    "error_characters": metric["error_characters"],
                    "reference_characters": metric["reference_characters"],
                    "rr": metric["rr"],
                    "negative_false_accepts": metric["negative_false_accepts"],
                    "equal_weight_quality": metric["equal_weight_quality"],
                    "quality_delta_vs_v5": metric["equal_weight_quality_delta"],
                    "cer_absolute_improvement_vs_v5": metric["cer_absolute_improvement"],
                    "rr_delta_vs_v5": metric["rr_delta"],
                    "quality_holm_adjusted_p": "" if candidate_id == "V5" else holm[partition]["quality"][candidate_id]["adjusted_p"],
                    "prediction_sha256": sha256_file(prediction_path),
                    "decision": "diagnostic_only_no_parameter_feedback",
                })
            candidate_receipt = {
                "schema_version": 1,
                "artifact_type": "XH202615_A_DOMAIN_R1_CANDIDATE_EVALUATION_RECEIPT",
                "status": "A_DOMAIN_R1_CANDIDATE_EVALUATED",
                "protocol_id": spec["protocol_id"],
                "protocol_sha256": spec_sha,
                "created_at": evaluation_time,
                "candidate": candidate_id,
                "lineage": lineage,
                "partitions": partitions_payload,
                "error_attribution": attribution,
                "evaluation_rows": {"path": str(detail_path), "sha256": detail_sha, "rows": len(details)},
                "prediction": {"path": str(prediction_path), "sha256": sha256_file(prediction_path), "rows": EXPECTED_ROWS},
                "prediction_seal_receipt": {"path": str(seal_path), "sha256": sha256_file(seal_path)},
                "snapshot_sha256": snapshot_sha,
                "decision": "diagnostic_only_no_parameter_feedback",
                "formal_default_modified": False,
                "protected_files": _protected(spec),
            }
            receipt_path = directory / "evaluation_receipt.json"
            receipt_sha = write_json_new(receipt_path, candidate_receipt)
            markdown_path = directory / "result.md"
            markdown = _candidate_markdown(candidate_id, candidate_receipt)
            markdown_sha = _write_text_new(markdown_path, markdown)
            candidate_receipts[candidate_id] = {
                "path": str(receipt_path), "sha256": receipt_sha,
                "result_markdown": {"path": str(markdown_path), "sha256": markdown_sha},
            }
        matrix_path = _out(spec, "experiment_matrix")
        matrix_sha = write_csv_new(matrix_path, matrix_rows, list(matrix_rows[0]))
        pareto = {partition: pareto_front(summaries[partition]) for partition in PARTITIONS}
        total = {
            "schema_version": 1,
            "artifact_type": "XH202615_A_DOMAIN_R1_TOTAL_EVALUATION_RECEIPT",
            "status": "A_DOMAIN_R1_NINE_SYSTEMS_EVALUATED",
            "protocol_id": spec["protocol_id"],
            "protocol_sha256": spec_sha,
            "created_at": evaluation_time,
            "primary_partition": spec["evaluation"]["primary_partition"],
            "metrics": summaries,
            "pareto_front": pareto,
            "holm_bonferroni": holm,
            "candidate_receipts": candidate_receipts,
            "experiment_matrix": {"path": str(matrix_path), "sha256": matrix_sha, "rows": len(matrix_rows)},
            "snapshot": {"path": str(_out(spec, "snapshot")), "sha256": snapshot_sha, "rows": len(snapshot)},
            "snapshot_receipt_sha256": sha256_file(_out(spec, "snapshot_receipt")),
            "cluster_assignment_summary": values["cluster_summary"],
            "cluster_claim": spec["evaluation"]["cluster_claim"],
            "prepare_stage_dataset_a_label_access_count": 1,
            "evaluation_original_key_content_reads": int(snapshot_receipt["original_key_content_reads_in_snapshot_transaction"]),
            "evaluation_original_key_rereads": int(snapshot_receipt["original_key_rereads"]),
            "candidate_or_parameter_changes_after_join": 0,
            "formal_default_modified": False,
            "protected_files": _protected(spec),
            "git": git_state(),
        }
        summary_path = _out(spec, "summary_markdown")
        summary_sha = _write_text_new(summary_path, _total_markdown(total))
        total["summary_markdown"] = {"path": str(summary_path), "sha256": summary_sha}
        write_json_new(_out(spec, "total_receipt"), total)
    return total


def _write_text_new(path: Path, text: str) -> str:
    payload = text if text.endswith("\n") else text + "\n"
    temporary = path.with_name(path.name + ".evaluation.partial")
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = payload.encode("utf-8")
    if path.exists():
        if path.read_bytes() != encoded:
            raise R3Failure(f"frozen text artifact drift: {path}")
        return hashlib.sha256(encoded).hexdigest().upper()
    temporary.write_bytes(encoded)
    temporary.replace(path)
    return hashlib.sha256(encoded).hexdigest().upper()


def _total_markdown(total: Mapping[str, Any]) -> str:
    lines = [
        "# XH-202615 A-domain R1 总评估", "",
        "本轮九个系统全部在标签解封前封存。holdout 是预注册主诊断分区，但结果不得反馈修改本轮候选。", "",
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
        "正式默认仍为 `run_final.ps1 -Profile v5_post_block`，本评估不会自动替换。", "",
    ])
    return "\n".join(lines)


def verify(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(path)
    _require_frozen(spec, spec_sha)
    total_path = _out(spec, "total_receipt")
    if not total_path.is_file():
        raise R3Failure("A-domain total evaluation receipt missing")
    total = load_json(total_path)
    if total.get("status") != "A_DOMAIN_R1_NINE_SYSTEMS_EVALUATED" or total.get("protocol_sha256") != spec_sha:
        raise R3Failure("A-domain total evaluation receipt drift")
    verify_hash(total["snapshot"]["path"], total["snapshot"]["sha256"], "evaluation snapshot")
    verify_hash(total["experiment_matrix"]["path"], total["experiment_matrix"]["sha256"], "experiment matrix")
    verify_hash(total["summary_markdown"]["path"], total["summary_markdown"]["sha256"], "summary markdown")
    for candidate, info in total["candidate_receipts"].items():
        verify_hash(info["path"], info["sha256"], f"{candidate} evaluation receipt")
        verify_hash(info["result_markdown"]["path"], info["result_markdown"]["sha256"], f"{candidate} result markdown")
        receipt = load_json(info["path"])
        verify_hash(receipt["evaluation_rows"]["path"], receipt["evaluation_rows"]["sha256"], f"{candidate} evaluation rows")
        verify_hash(receipt["prediction"]["path"], receipt["prediction"]["sha256"], f"{candidate} prediction")
        verify_hash(receipt["prediction_seal_receipt"]["path"], receipt["prediction_seal_receipt"]["sha256"], f"{candidate} prediction seal")
    result = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R1_EVALUATION_VERIFY_RECEIPT",
        "status": "A_DOMAIN_R1_TOTAL_EVALUATION_VERIFIED",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "systems": len(total["candidate_receipts"]),
        "partitions": list(PARTITIONS),
        "total_receipt_sha256": sha256_file(total_path),
        "snapshot_sha256": sha256_file(resolve(total["snapshot"]["path"])),
        "candidate_or_parameter_changes_after_join": 0,
        "formal_default_modified": False,
        "protected_files": _protected(spec),
    }
    with WriterLock(_root(spec), str(spec["outputs"]["writer_lock"])):
        write_json_new(_out(spec, "verify_receipt"), result)
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("audit", "synthetic-smoke", "freeze", "start", "evaluate", "verify"))
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    args = parser.parse_args(argv)
    if args.command == "audit":
        result = audit(args.spec)
    elif args.command == "synthetic-smoke":
        result = synthetic_smoke(args.spec)
    elif args.command == "freeze":
        result = freeze(args.spec)
    elif args.command == "start":
        result = start(args.spec)
    elif args.command == "evaluate":
        result = evaluate(args.spec)
    else:
        result = verify(args.spec)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
