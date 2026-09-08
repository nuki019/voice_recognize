"""Seal and evaluate the isolated R2G1 wake multi-scale replay.

The prediction seal is label-free.  ``evaluate-once`` opens the immutable
Dataset-A snapshot only after every candidate prediction has been sealed and
never feeds the resulting metrics back into a candidate decision.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from src.metrics import edit_distance, normalize_text
from src.multitrack_semantic_r3_gate_audit import R3Failure, WriterLock
from src.r2g1_wake_multiscale_window import (
    DEFAULT_FORBIDDEN,
    assert_trace_clean,
    read_json,
    read_jsonl,
    resolve,
    sha256_file,
    write_json_new,
    write_jsonl_new,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER_PATH = Path(__file__).resolve()
DEFAULT_CONFIG = REPO_ROOT / "configs" / "r2g1_wake_multiscale_eval_protocol.json"
EXPECTED_CANDIDATES = (
    "W0_current_2s",
    "W1_short_1s_only",
    "W2_dualscale_2s_1s",
    "W3_dualscale_ctc_top2",
    "W4_dualscale_ctc_k4_i3",
    "W5_short_08s_sensitivity",
)
EXPECTED_ROWS = 1838
EVALUATION_FORBIDDEN = DEFAULT_FORBIDDEN - {"cer"}


def _check_hash(ref: Mapping[str, Any] | str | Path, label: str) -> Path:
    if isinstance(ref, Mapping):
        raw_path = ref.get("path")
        expected = ref.get("sha256")
    else:
        raw_path, expected = ref, None
    if not raw_path:
        raise R3Failure(f"{label} path missing")
    path = resolve(str(raw_path))
    if not path.is_file():
        raise R3Failure(f"{label} missing: {path}")
    if expected and sha256_file(path) != str(expected).upper():
        raise R3Failure(f"{label} hash drift: {path}")
    return path


def _read_ref(ref: Mapping[str, Any] | str | Path, label: str) -> list[dict[str, Any]]:
    path = _check_hash(ref, label)
    rows = read_jsonl(path)
    if isinstance(ref, Mapping) and ref.get("rows") is not None and len(rows) != int(ref["rows"]):
        raise R3Failure(f"{label} row drift: {len(rows)}")
    return rows


def _load_config(path: str | Path = DEFAULT_CONFIG) -> tuple[dict[str, Any], Path, str]:
    config_path = resolve(path)
    config = read_json(config_path)
    if config.get("artifact_type") != "XH202615_R2G1_WAKE_MULTISCALE_EVAL_PROTOCOL":
        raise R3Failure("R2G1 evaluation artifact type drift")
    if config.get("status") != "PREREGISTERED_BEFORE_LABEL_JOIN":
        raise R3Failure("R2G1 evaluation protocol must be preregistered")
    if str(config.get("evidence_class")) != "A_ADAPTED_POSTHOC_DIAGNOSTIC":
        raise R3Failure("R2G1 evaluation evidence class drift")
    if int(config.get("dataset_a_label_access", -1)) != 0 or bool(config.get("formal_default_modified")):
        raise R3Failure("R2G1 evaluation scope/default drift")
    if tuple(config.get("candidates", [])) != EXPECTED_CANDIDATES:
        raise R3Failure("R2G1 evaluation candidate matrix drift")
    if str(config.get("gate_key")) != "G1_high_recall":
        raise R3Failure("R2G1 evaluation gate drift")
    replay = config.get("replay_protocol")
    if not isinstance(replay, Mapping):
        raise R3Failure("R2G1 replay protocol reference missing")
    replay_path = _check_hash(replay.get("path"), "R2G1 replay protocol")
    if replay.get("sha256") and sha256_file(replay_path) != str(replay["sha256"]).upper():
        raise R3Failure("R2G1 replay protocol hash drift")
    freeze_path = _check_hash(replay.get("freeze_receipt"), "R2G1 replay freeze receipt")
    if replay.get("freeze_receipt_sha256") and sha256_file(freeze_path) != str(replay["freeze_receipt_sha256"]).upper():
        raise R3Failure("R2G1 replay freeze receipt hash drift")
    freeze = read_json(freeze_path)
    if freeze.get("status") not in {
        "R2G1_WAKE_REPLAY_FROZEN_BEFORE_SCORE_TRACE_V2",
        "R2G1_WAKE_REPLAY_FROZEN_BEFORE_SCORE_TRACE_V3",
    }:
        raise R3Failure("R2G1 replay freeze status drift")
    return config, config_path, sha256_file(config_path)


def _output_root(config: Mapping[str, Any]) -> Path:
    return resolve(config["outputs"]["output_root"])


def _row_order(rows: Sequence[Mapping[str, Any]]) -> None:
    if len(rows) != EXPECTED_ROWS:
        raise R3Failure(f"R2G1 prediction row count drift: {len(rows)}")
    expected = [f"row_{index:08d}" for index in range(EXPECTED_ROWS)]
    if [str(row.get("row_id")) for row in rows] != expected:
        raise R3Failure("R2G1 prediction row order drift")


def _load_replay_receipt(config: Mapping[str, Any]) -> tuple[dict[str, Any], Path]:
    replay_config_path = _check_hash(config["replay_protocol"]["path"], "R2G1 replay protocol")
    replay_config = read_json(replay_config_path)
    replay_root = resolve(replay_config["output_root"])
    total_path = replay_root / str(replay_config.get("outputs", {}).get("total_receipt", "R2G1_WAKE_REPLAY_RECEIPT.json"))
    if not total_path.is_file():
        raise R3Failure("R2G1 score trace receipt is missing")
    total = read_json(total_path)
    if total.get("status") != "A_ADAPTED_POSTHOC_DIAGNOSTIC":
        raise R3Failure("R2G1 score trace receipt status drift")
    if int(total.get("rows", -1)) != EXPECTED_ROWS:
        raise R3Failure("R2G1 score trace row count drift")
    return total, total_path


def _load_frozen_text(config: Mapping[str, Any]) -> tuple[list[dict[str, str]], Path]:
    info = config["frozen_text_prediction"]
    receipt_path = _check_hash(info["receipt"], "frozen command prediction receipt")
    receipt = read_json(receipt_path)
    if receipt.get("status") != "A_DOMAIN_R2_FIXED_PREDICTION_SEALED" or int(receipt.get("dataset_a_label_access", -1)) != 0:
        raise R3Failure("frozen command prediction is not label-free sealed")
    rows = _read_ref(info, "frozen command prediction")
    _row_order(rows)
    if any(set(row) != {"row_id", "content"} for row in rows):
        raise R3Failure("frozen command prediction schema drift")
    return [{"row_id": str(row["row_id"]), "content": str(row.get("content") or "")} for row in rows], receipt_path


def freeze_protocol(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Freeze the prediction/evaluation boundary before any Dataset-A read."""

    config, config_path, config_sha = _load_config(path)
    output_root = _output_root(config)
    _frozen, frozen_receipt_path = _load_frozen_text(config)
    replay_freeze_path = _check_hash(config["replay_protocol"]["freeze_receipt"], "R2G1 replay freeze receipt")
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_R2G1_WAKE_MULTISCALE_EVAL_FREEZE_RECEIPT",
        "status": "R2G1_WAKE_MULTISCALE_EVAL_FROZEN_BEFORE_LABEL_JOIN",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_id": str(config["protocol_id"]),
        "config_path": str(config_path),
        "config_sha256": config_sha,
        "replay_freeze_receipt_sha256": sha256_file(replay_freeze_path),
        "frozen_text_receipt_sha256": sha256_file(frozen_receipt_path),
        "runner_sha256": sha256_file(RUNNER_PATH),
        "dataset_a_label_access": 0,
        "new_cer_rr": False,
        "formal_default_modified": False,
    }
    target = output_root / "R2G1_WAKE_MULTISCALE_EVAL_FREEZE_RECEIPT.json"
    return {"receipt": receipt, "sha256": write_json_new(target, receipt)}


def freeze_protocol_v2(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Append a new evaluation boundary after the replay row-map repair."""

    config, config_path, config_sha = _load_config(path)
    output_root = _output_root(config)
    predecessor = output_root / "R2G1_WAKE_MULTISCALE_EVAL_FREEZE_RECEIPT.json"
    if not predecessor.is_file():
        raise R3Failure("R2G1 evaluation predecessor freeze receipt is required")
    prior = read_json(predecessor)
    if prior.get("frozen_text_receipt_sha256") != sha256_file(resolve(config["frozen_text_prediction"]["receipt"])):
        raise R3Failure("R2G1 evaluation predecessor frozen-text binding drift")
    replay_freeze_path = _check_hash(config["replay_protocol"]["freeze_receipt"], "R2G1 replay freeze receipt")
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_R2G1_WAKE_MULTISCALE_EVAL_FREEZE_RECEIPT_V2",
        "status": "R2G1_WAKE_MULTISCALE_EVAL_FROZEN_BEFORE_LABEL_JOIN_V2",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_id": str(config["protocol_id"]),
        "config_path": str(config_path),
        "config_sha256": config_sha,
        "predecessor_freeze_receipt_sha256": sha256_file(predecessor),
        "replay_freeze_receipt_sha256": sha256_file(replay_freeze_path),
        "runner_sha256": sha256_file(RUNNER_PATH),
        "dataset_a_label_access": 0,
        "new_cer_rr": False,
        "formal_default_modified": False,
    }
    target = output_root / "R2G1_WAKE_MULTISCALE_EVAL_FREEZE_RECEIPT_V2.json"
    return {"receipt": receipt, "sha256": write_json_new(target, receipt)}


def freeze_protocol_v3(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Bind the metric-receipt audit repair after a failed first attempt."""

    config, config_path, config_sha = _load_config(path)
    output_root = _output_root(config)
    predecessor = output_root / "R2G1_WAKE_MULTISCALE_EVAL_FREEZE_RECEIPT_V2.json"
    if not predecessor.is_file():
        raise R3Failure("R2G1 evaluation V2 freeze receipt is required")
    prior = read_json(predecessor)
    if str(prior.get("config_sha256", "")).upper() != str(config_sha).upper():
        raise R3Failure("R2G1 evaluation V2 predecessor config hash drift")
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_R2G1_WAKE_MULTISCALE_EVAL_FREEZE_RECEIPT_V3",
        "status": "R2G1_WAKE_MULTISCALE_EVAL_FROZEN_BEFORE_LABEL_JOIN_V3",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_id": str(config["protocol_id"]),
        "config_path": str(config_path),
        "config_sha256": config_sha,
        "predecessor_freeze_receipt_sha256": sha256_file(predecessor),
        "runner_sha256": sha256_file(RUNNER_PATH),
        "metric_receipt_audit": "cer_allowed_only_in_post_join_metrics",
        "dataset_a_label_access": 0,
        "new_cer_rr": False,
        "formal_default_modified": False,
    }
    target = output_root / "R2G1_WAKE_MULTISCALE_EVAL_FREEZE_RECEIPT_V3.json"
    return {"receipt": receipt, "sha256": write_json_new(target, receipt)}


def _require_eval_freeze(config: Mapping[str, Any], config_sha: str) -> Path:
    """Require the append-only boundary receipt matching the active config."""

    target = _output_root(config) / "R2G1_WAKE_MULTISCALE_EVAL_FREEZE_RECEIPT_V2.json"
    if not target.is_file():
        raise R3Failure("R2G1 evaluation V2 freeze receipt is required before prediction sealing")
    receipt = read_json(target)
    if receipt.get("status") != "R2G1_WAKE_MULTISCALE_EVAL_FROZEN_BEFORE_LABEL_JOIN_V2":
        raise R3Failure("R2G1 evaluation V2 freeze status drift")
    if str(receipt.get("config_sha256", "")).upper() != str(config_sha).upper():
        raise R3Failure("R2G1 evaluation V2 freeze config hash drift")
    return target


def seal_predictions(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Create six immutable row_id/content prediction files without labels."""

    config, config_path, config_sha = _load_config(path)
    eval_freeze_path = _require_eval_freeze(config, config_sha)
    total, total_path = _load_replay_receipt(config)
    frozen, frozen_receipt_path = _load_frozen_text(config)
    output_root = _output_root(config)
    prediction_root = output_root / str(config["outputs"].get("prediction_root", "predictions"))
    seal_pattern = str(config["outputs"]["prediction_seal_receipt_pattern"])
    prediction_pattern = str(config["outputs"]["prediction_pattern"])
    result: dict[str, Any] = {
        "schema_version": 1,
        "artifact_type": "XH202615_R2G1_WAKE_MULTISCALE_PREDICTION_SEAL_RECEIPT",
        "status": "R2G1_WAKE_MULTISCALE_PREDICTIONS_SEALED_BEFORE_LABEL_JOIN",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_id": str(config["protocol_id"]),
        "protocol_sha256": config_sha,
        "replay_receipt_sha256": sha256_file(total_path),
        "evaluation_freeze_receipt_sha256": sha256_file(eval_freeze_path),
        "frozen_text_receipt_sha256": sha256_file(frozen_receipt_path),
        "candidates": {},
        "dataset_a_label_access": 0,
        "new_cer_rr": False,
        "formal_default_modified": False,
    }
    with WriterLock(output_root, str(config["outputs"]["writer_lock"])):
        for candidate in EXPECTED_CANDIDATES:
            info = total.get("candidates", {}).get(candidate)
            if not isinstance(info, Mapping):
                raise R3Failure(f"missing score trace receipt: {candidate}")
            trace_ref = info.get("trace")
            trace_path = _check_hash(trace_ref, f"{candidate} score trace")
            trace = read_jsonl(trace_path)
            _row_order(trace)
            predictions: list[dict[str, str]] = []
            gate_key = str(config["gate_key"])
            for trace_row, base in zip(trace, frozen, strict=True):
                if str(trace_row.get("row_id")) != base["row_id"]:
                    raise R3Failure(f"{candidate} trace/prediction order drift")
                decision = trace_row.get("candidates", {}).get(gate_key, {})
                accepted = bool(decision.get("accepted", False))
                predictions.append({"row_id": base["row_id"], "content": base["content"] if accepted else ""})
            prediction_path = prediction_root / prediction_pattern.format(candidate=candidate)
            prediction_sha = write_jsonl_new(prediction_path, predictions)
            seal = {
                "schema_version": 1,
                "artifact_type": "XH202615_R2G1_WAKE_MULTISCALE_CANDIDATE_PREDICTION_SEAL",
                "status": "R2G1_WAKE_CANDIDATE_PREDICTION_SEALED",
                "protocol_id": str(config["protocol_id"]),
                "candidate": candidate,
                "gate_key": gate_key,
                "rows": len(predictions),
                "nonempty_predictions": sum(bool(normalize_text(row["content"])) for row in predictions),
                "prediction": {"path": str(prediction_path), "sha256": prediction_sha, "rows": len(predictions)},
                "score_trace": {"path": str(trace_path), "sha256": str(trace_ref["sha256"]).upper() if isinstance(trace_ref, Mapping) else sha256_file(trace_path), "rows": len(trace)},
                "frozen_text_prediction_sha256": sha256_file(resolve(config["frozen_text_prediction"]["path"])),
                "dataset_a_label_access": 0,
                "new_cer_rr": False,
                "formal_default_modified": False,
            }
            seal_path = output_root / seal_pattern.format(candidate=candidate)
            seal_sha = write_json_new(seal_path, seal)
            result["candidates"][candidate] = {"prediction": seal["prediction"], "seal": {"path": str(seal_path), "sha256": seal_sha}}
        total_seal_path = output_root / "R2G1_WAKE_MULTISCALE_PREDICTION_SEAL_RECEIPT.json"
        result["config_path"] = str(config_path)
        result["runner_sha256"] = sha256_file(RUNNER_PATH)
        result_sha = write_json_new(total_seal_path, result)
    result["receipt"] = {"path": str(total_seal_path), "sha256": result_sha}
    return result


def _prediction_map(path: str | Path) -> dict[str, str]:
    rows = read_jsonl(path)
    _row_order(rows)
    return {str(row["row_id"]): str(row.get("content") or "") for row in rows}


def _metric(rows: Sequence[Mapping[str, Any]], predictions: Mapping[str, str]) -> dict[str, Any]:
    errors = reference_characters = positive_accepts = positive_rejects = negative_false_accepts = negative_correct_rejects = 0
    exact_rows = 0
    for row in rows:
        row_id = str(row["row_id"])
        content = str(predictions.get(row_id, ""))
        label = str(row.get("class") or "")
        reference = normalize_text(str(row.get("reference_text") or ""))
        hypothesis = normalize_text(content)
        if label == "positive":
            reference_characters += len(reference)
            errors += edit_distance(reference, hypothesis)
            accepted = bool(hypothesis)
            positive_accepts += int(accepted)
            positive_rejects += int(not accepted)
            exact_rows += int(reference == hypothesis)
        elif label == "negative":
            accepted = bool(hypothesis)
            negative_false_accepts += int(accepted)
            negative_correct_rejects += int(not accepted)
            exact_rows += int(not accepted)
        else:
            raise R3Failure(f"unknown A class: {label}")
    cer_value = errors / max(1, reference_characters)
    rr = negative_correct_rejects / max(1, negative_false_accepts + negative_correct_rejects)
    quality = 0.5 * (1.0 - cer_value) + 0.5 * rr
    return {
        "rows": len(rows),
        "error_characters": errors,
        "reference_characters": reference_characters,
        "cer": cer_value,
        "positive_accepts": positive_accepts,
        "positive_rejects": positive_rejects,
        "negative_false_accepts": negative_false_accepts,
        "negative_correct_rejects": negative_correct_rejects,
        "rr": rr,
        "equal_weight_quality": quality,
        "exact_decision_rows": exact_rows,
    }


def _cluster_bootstrap(rows: Sequence[Mapping[str, Any]], candidate: Mapping[str, str], baseline: Mapping[str, str], seed: int = 20260826, replicates: int = 2000) -> dict[str, Any]:
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row.get("cluster_id") or row["sample_id"])].append(row)
    clusters = list(groups.values())
    rng = np.random.default_rng(seed)
    cer_deltas: list[float] = []
    rr_deltas: list[float] = []
    quality_deltas: list[float] = []
    for _ in range(int(replicates)):
        selected = [row for index in rng.integers(0, len(clusters), size=len(clusters)) for row in clusters[int(index)]]
        cand_metric = _metric(selected, candidate)
        base_metric = _metric(selected, baseline)
        cer_deltas.append(float(cand_metric["cer"] - base_metric["cer"]))
        rr_deltas.append(float(cand_metric["rr"] - base_metric["rr"]))
        quality_deltas.append(float(cand_metric["equal_weight_quality"] - base_metric["equal_weight_quality"]))

    def summary(values: Sequence[float]) -> dict[str, Any]:
        array = np.asarray(values, dtype=np.float64)
        return {
            "median": float(np.quantile(array, 0.5)),
            "ci95": [float(np.quantile(array, 0.025)), float(np.quantile(array, 0.975))],
            "p_not_better": float(np.mean(array >= 0.0)),
        }

    return {
        "method": "paired_cluster_assignment_bootstrap",
        "clusters": len(clusters),
        "replicates": int(replicates),
        "seed": int(seed),
        "cer_delta_candidate_minus_v5": summary(cer_deltas),
        "rr_delta_candidate_minus_v5": summary(rr_deltas),
        "quality_delta_candidate_minus_v5": summary(quality_deltas),
        "claim_boundary": "cluster assignments reused; not verified speaker bootstrap",
    }


def _mcnemar(rows: Sequence[Mapping[str, Any]], candidate: Mapping[str, str], baseline: Mapping[str, str]) -> dict[str, Any]:
    baseline_only = candidate_only = 0
    for row in rows:
        label = str(row.get("class") or "")
        reference = normalize_text(str(row.get("reference_text") or ""))

        def correct(prediction: str) -> bool:
            hypothesis = normalize_text(prediction)
            return (label == "positive" and hypothesis == reference) or (label == "negative" and not hypothesis)

        base_ok = correct(str(baseline.get(str(row["row_id"]), "")))
        cand_ok = correct(str(candidate.get(str(row["row_id"]), "")))
        baseline_only += int(base_ok and not cand_ok)
        candidate_only += int(cand_ok and not base_ok)
    total = baseline_only + candidate_only
    try:
        from scipy.stats import binomtest

        p_value = float(binomtest(min(baseline_only, candidate_only), total, 0.5).pvalue) if total else 1.0
    except Exception:
        p_value = 1.0
    return {"baseline_only_correct": baseline_only, "candidate_only_correct": candidate_only, "p": p_value}


def evaluate_once(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Open A labels once after prediction sealing and write immutable metrics."""

    config, config_path, config_sha = _load_config(path)
    eval_freeze_path = _require_eval_freeze(config, config_sha)
    output_root = _output_root(config)
    seal_path = output_root / "R2G1_WAKE_MULTISCALE_PREDICTION_SEAL_RECEIPT.json"
    if not seal_path.is_file():
        raise R3Failure("prediction seal is required before evaluation")
    seal = read_json(seal_path)
    if seal.get("status") != "R2G1_WAKE_MULTISCALE_PREDICTIONS_SEALED_BEFORE_LABEL_JOIN":
        raise R3Failure("prediction seal status drift")
    if any(candidate not in seal.get("candidates", {}) for candidate in EXPECTED_CANDIDATES):
        raise R3Failure("incomplete R2G1 prediction seal")
    started_path = output_root / "R2G1_WAKE_MULTISCALE_LABEL_JOIN_STARTED_RECEIPT.json"
    started = {
        "schema_version": 1,
        "artifact_type": "XH202615_R2G1_WAKE_MULTISCALE_LABEL_JOIN_STARTED_RECEIPT",
        "status": "R2G1_WAKE_MULTISCALE_LABEL_JOIN_STARTED_AFTER_ALL_PREDICTION_SEALS",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_id": str(config["protocol_id"]),
        "config_sha256": config_sha,
        "prediction_seal_sha256": sha256_file(seal_path),
        "evaluation_freeze_receipt_sha256": sha256_file(eval_freeze_path),
        "dataset_a_label_access_before_this_receipt": 0,
        "formal_default_modified": False,
    }
    write_json_new(started_path, started)
    snapshot_rows = _read_ref(config["a_snapshot"], "R1 evaluation snapshot")
    _row_order(snapshot_rows)
    baseline_path = _check_hash(config["v5_baseline_rows"], "V5 baseline evaluation rows")
    with baseline_path.open("r", encoding="utf-8-sig", newline="") as handle:
        baseline_rows = list(csv.DictReader(handle))
    if len(baseline_rows) != EXPECTED_ROWS or [str(row.get("row_id")) for row in baseline_rows] != [str(row["row_id"]) for row in snapshot_rows]:
        raise R3Failure("V5 baseline row order drift")
    baseline_predictions = {str(row["row_id"]): str(row.get("v5_text") or "") for row in baseline_rows}
    subsets = {
        "all": snapshot_rows,
        "dev": [row for row in snapshot_rows if str(row.get("partition")) == "dev"],
        "holdout": [row for row in snapshot_rows if str(row.get("partition")) == "holdout"],
    }
    metrics: dict[str, Any] = {}
    prediction_paths: dict[str, dict[str, str]] = {}
    for candidate in EXPECTED_CANDIDATES:
        info = seal["candidates"][candidate]["prediction"]
        prediction_path = _check_hash(info, f"{candidate} prediction")
        prediction_paths[candidate] = {"path": str(prediction_path), "sha256": sha256_file(prediction_path)}
    for partition, rows in subsets.items():
        metrics[partition] = {"V5": _metric(rows, baseline_predictions)}
        for candidate in EXPECTED_CANDIDATES:
            prediction = _prediction_map(prediction_paths[candidate]["path"])
            metrics[partition][candidate] = _metric(rows, prediction)
            metrics[partition][candidate]["paired_bootstrap_vs_v5"] = _cluster_bootstrap(rows, prediction, baseline_predictions)
            metrics[partition][candidate]["mcnemar_exact_vs_v5"] = _mcnemar(rows, prediction, baseline_predictions)
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_R2G1_WAKE_MULTISCALE_EVALUATION_RECEIPT",
        "status": "R2G1_WAKE_MULTISCALE_EVALUATED_ONCE_AFTER_PREDICTION_SEALS",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_id": str(config["protocol_id"]),
        "protocol_sha256": config_sha,
        "evidence_class": "A_ADAPTED_POSTHOC_DIAGNOSTIC",
        "metrics": metrics,
        "prediction_seal_sha256": sha256_file(seal_path),
        "snapshot": {"path": str(resolve(config["a_snapshot"]["path"])), "sha256": sha256_file(resolve(config["a_snapshot"]["path"])), "rows": len(snapshot_rows), "content_reads_in_this_transaction": 1},
        "v5_baseline_rows": {"path": str(baseline_path), "sha256": sha256_file(baseline_path), "rows": len(baseline_rows)},
        "label_join_started_receipt_sha256": sha256_file(started_path),
        "dataset_a_label_access": 1,
        "holdout_results_used_to_change_candidates": False,
        "new_formal_default": False,
        "formal_default_profile": "v5_post_block",
        "runner_sha256": sha256_file(RUNNER_PATH),
    }
    markdown_lines = ["# R2G1 唤醒多尺度 A-adapted 诊断", "", "本报告只表示 A-adapted posthoc diagnostic；正式默认仍为 v5_post_block。", ""]
    for partition in ("all", "dev", "holdout"):
        markdown_lines.extend([f"## {partition}", "", "| candidate | CER | RR | quality | FA |", "|---|---:|---:|---:|---:|"])
        for candidate, value in metrics[partition].items():
            markdown_lines.append(f"| {candidate} | {value['cer']:.6f} | {value['rr']:.6f} | {value['equal_weight_quality']:.6f} | {value['negative_false_accepts']} |")
        markdown_lines.append("")
    markdown_path = output_root / str(config["outputs"]["evaluation_markdown"])
    if markdown_path.exists():
        raise R3Failure(f"evaluation markdown already exists: {markdown_path}")
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text("\n".join(markdown_lines), encoding="utf-8")
    receipt["evaluation_markdown"] = {"path": str(markdown_path), "sha256": sha256_file(markdown_path)}
    receipt_path = output_root / str(config["outputs"]["evaluation_receipt"])
    # Evaluation receipts intentionally contain aggregate metric keys such as
    # ``cer``; raw traces and all pre-join artifacts continue to use the
    # stricter default forbidden-key set.
    write_json_new(receipt_path, receipt, forbidden=EVALUATION_FORBIDDEN)
    return receipt


def record_no_go(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Record the already-observed technical failure without rereading A labels."""

    config, config_path, config_sha = _load_config(path)
    output_root = _output_root(config)
    started_path = output_root / "R2G1_WAKE_MULTISCALE_LABEL_JOIN_STARTED_RECEIPT.json"
    markdown_path = output_root / str(config["outputs"]["evaluation_markdown"])
    if not started_path.is_file() or not markdown_path.is_file():
        raise R3Failure("failed evaluation artifacts are missing")
    no_go = {
        "schema_version": 1,
        "artifact_type": "XH202615_R2G1_WAKE_MULTISCALE_EVALUATION_NO_GO_RECEIPT",
        "status": "NO_GO_TECHNICAL",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_id": str(config["protocol_id"]),
        "config_path": str(config_path),
        "config_sha256": config_sha,
        "failure_stage": "final_evaluation_receipt_write",
        "failure_type": "R3Failure",
        "failure_message": "evaluation receipt audit rejected aggregate metric key cer",
        "label_join_started_receipt": {"path": str(started_path), "sha256": sha256_file(started_path)},
        "partial_markdown": {"path": str(markdown_path), "sha256": sha256_file(markdown_path)},
        "dataset_a_label_access_count": 1,
        "candidate_or_parameter_changes_after_join": 0,
        "formal_default_modified": False,
        "next_route": "new_external_protocol_required_before_any_additional_label_read",
    }
    target = output_root / "R2G1_WAKE_MULTISCALE_EVALUATION_NO_GO_RECEIPT.json"
    return {"receipt": no_go, "sha256": write_json_new(target, no_go)}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "freeze-v2", "freeze-v3", "seal-predictions", "evaluate-once", "record-no-go"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args(argv)
    if args.command == "freeze":
        result = freeze_protocol(args.config)
    elif args.command == "freeze-v2":
        result = freeze_protocol_v2(args.config)
    elif args.command == "freeze-v3":
        result = freeze_protocol_v3(args.config)
    elif args.command == "seal-predictions":
        result = seal_predictions(args.config)
    elif args.command == "evaluate-once":
        result = evaluate_once(args.config)
    else:
        result = record_no_go(args.config)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
