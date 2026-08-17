"""One-shot Dataset A shadow for the externally frozen V38b V5-reject rescue.

All stages before ``evaluate-once`` are label-free.  The accepted V5 branch is
preserved byte-for-byte.  Only V5 rejects may receive guarded FireRed text, and
only when the fixed V38b dual-backbone temporal rule passes.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gc
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import psutil
import torch

from .batched_speaker import FunASRBatchSpeakerScorer
from .metrics import cer_counts, normalize_text
from .v35_qwen_constrained_selector import (
    ROOT,
    bootstrap_metrics,
    exact_mcnemar_p,
    git_state,
    guard_text,
    load_clusters,
    protected_hashes,
    read_json,
    read_jsonl,
    require_expected_hash,
    sha256_file,
    summarize_candidate,
    utc_now,
    validate_rows,
    write_csv_once,
    write_json_once,
    write_jsonl_once,
    writer_lock,
)
from .v38_v5_reject_dual_temporal_rescue import decide, embed_paths_true_batch, normalize_rows


CONFIG_PATH = ROOT / "configs" / "v38b_v5_reject_dual_temporal_a_shadow.json"
PROTOCOL_ID = "XH-202615-V38b-V5-reject-dual-temporal-A-shadow-v1"
SEALED_FIELDS = {
    "row_id",
    "selected_text",
    "branch",
    "rescue_gate",
    "guard_reasons",
    "qwen_log_odds",
}
LABEL_FIELDS = {"split", "reference", "reference_text", "label", "cer", "pos", "neg", "original_id"}


def config() -> dict[str, Any]:
    value = read_json(CONFIG_PATH)
    if value.get("protocol_id") != PROTOCOL_ID:
        raise RuntimeError("unexpected V38b A-shadow protocol")
    if not bool(value.get("candidate", {}).get("only_candidate")):
        raise RuntimeError("V38b A-shadow must contain exactly one candidate")
    return value


def resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def output_root(cfg: dict[str, Any]) -> Path:
    return resolve(str(cfg["output_root"]))


def artifact(path: Path, rows: int | None = None) -> dict[str, Any]:
    value: dict[str, Any] = {"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}
    if rows is not None:
        value["rows"] = rows
    return value


def write_text_once(path: Path, text: str) -> str:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)
    return sha256_file(path)


def boundary_path(cfg: dict[str, Any], key: str) -> Path:
    return resolve(str(cfg["data_boundary"][key]["path"]))


def verify_protocol(cfg: dict[str, Any]) -> dict[str, Any]:
    checked: dict[str, Any] = {}
    authorization = cfg["external_authorization"]
    protocol_path = resolve(str(authorization["protocol"]))
    receipt_path = resolve(str(authorization["receipt"]))
    require_expected_hash(protocol_path, str(authorization["protocol_sha256"]), "V38b external protocol")
    require_expected_hash(receipt_path, str(authorization["receipt_sha256"]), "V38b external test receipt")
    external = read_json(receipt_path)
    if external.get("status") != authorization["required_status"] or external.get("decision") != authorization["required_decision"]:
        raise RuntimeError("V38b external test did not authorize this A seal")
    if external.get("frozen_rule") != cfg["fixed_rule"]:
        raise RuntimeError("A-shadow rule differs from the externally frozen V38b rule")
    checked["external_protocol"] = artifact(protocol_path)
    checked["external_receipt"] = artifact(receipt_path)

    for key, spec in cfg["data_boundary"].items():
        if key.startswith("expected_"):
            continue
        path = resolve(str(spec["path"]))
        require_expected_hash(path, str(spec["sha256"]), key)
        checked[key] = artifact(path)
        if "receipt" in spec:
            side = resolve(str(spec["receipt"]))
            require_expected_hash(side, str(spec["receipt_sha256"]), f"{key} receipt")
            checked[f"{key}_receipt"] = artifact(side)

    eres = cfg["eres2netv2"]
    checkpoint = resolve(str(eres["checkpoint"]))
    require_expected_hash(checkpoint, str(eres["checkpoint_sha256"]), "ERes2NetV2 checkpoint")
    checked["eres2netv2_checkpoint"] = artifact(checkpoint)
    for relative, expected in cfg["protected_files"].items():
        require_expected_hash(ROOT / relative, str(expected), f"protected file {relative}")
    return checked


def load_label_free_inputs(cfg: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    expected = int(cfg["data_boundary"]["expected_rows"])
    rejected_expected = int(cfg["data_boundary"]["expected_v5_rejected"])
    windows_expected = int(cfg["data_boundary"]["expected_windows"])
    paired = read_jsonl(boundary_path(cfg, "paired_manifest"))
    v5 = read_jsonl(boundary_path(cfg, "v5_neutral"))
    firered = read_jsonl(boundary_path(cfg, "firered_raw"))
    validate_rows(paired, expected, "paired manifest")
    validate_rows(v5, expected, "V5 neutral")
    validate_rows(firered, expected, "FireRed raw")
    if any(set(row) != {"row_id", "v5_rejected", "v5_text"} for row in v5):
        raise RuntimeError("V5 neutral schema mismatch")
    rejected_ids = [str(row["row_id"]) for row in v5 if bool(row["v5_rejected"])]
    if len(rejected_ids) != rejected_expected:
        raise RuntimeError("V5 rejected count mismatch")

    cases = read_jsonl(boundary_path(cfg, "rejected_case_map"))
    if len(cases) != rejected_expected or any(set(row) != {"case_id", "row_id"} for row in cases):
        raise RuntimeError("rejected case map schema/count mismatch")
    if [str(row["row_id"]) for row in cases] != rejected_ids:
        raise RuntimeError("rejected case map does not match frozen V5 rejects")
    if len({str(row["case_id"]) for row in cases}) != rejected_expected:
        raise RuntimeError("duplicate rejected case IDs")

    windows = read_jsonl(boundary_path(cfg, "window_manifest"))
    campp = read_jsonl(boundary_path(cfg, "campp_raw"))
    qwen = read_jsonl(boundary_path(cfg, "qwen_scores"))
    if len(windows) != windows_expected or len(campp) != windows_expected or len(qwen) != rejected_expected:
        raise RuntimeError("sealed feature count mismatch")
    if any({str(key).lower() for key in row} & LABEL_FIELDS for rows in (windows, campp, qwen) for row in rows):
        raise RuntimeError("label-derived field found in inference features")
    case_ids = [str(row["case_id"]) for row in cases]
    if [str(row["case_id"]) for row in qwen] != case_ids:
        raise RuntimeError("Qwen score/case order mismatch")
    grouped_windows: defaultdict[str, int] = defaultdict(int)
    grouped_campp: defaultdict[str, int] = defaultdict(int)
    for row in windows:
        grouped_windows[str(row["case_id"])] += 1
    for row in campp:
        grouped_campp[str(row["case_id"])] += 1
    if set(grouped_windows) != set(case_ids) or dict(grouped_windows) != dict(grouped_campp):
        raise RuntimeError("CAM++/window case structure mismatch")
    return {
        "paired": paired,
        "v5": v5,
        "firered": firered,
        "cases": cases,
        "windows": windows,
        "campp": campp,
        "qwen": qwen,
    }


def verify_prepare_identity(cfg: dict[str, Any]) -> None:
    receipt_path = output_root(cfg) / "PREPARE_RECEIPT.json"
    if not receipt_path.is_file():
        raise RuntimeError("prepare receipt required")
    receipt = read_json(receipt_path)
    require_expected_hash(CONFIG_PATH, str(receipt["protocol_sha256"]), "frozen A-shadow protocol")
    require_expected_hash(Path(__file__).resolve(), str(receipt["runner_sha256"]), "frozen A-shadow runner")


def stage_prepare_audit(_: argparse.Namespace) -> None:
    cfg = config()
    root = output_root(cfg)
    receipt_path = root / "PREPARE_RECEIPT.json"
    if receipt_path.exists():
        verify_prepare_identity(cfg)
        print(json.dumps(read_json(receipt_path), ensure_ascii=False, indent=2))
        return
    root.mkdir(parents=True, exist_ok=True)
    checked = verify_protocol(cfg)
    inputs = load_label_free_inputs(cfg)
    with writer_lock(root):
        receipt = {
            "schema_version": 1,
            "artifact_type": "V38B_A_SHADOW_PREPARE_RECEIPT",
            "protocol_id": PROTOCOL_ID,
            "status": "V38B_A_LABEL_FREE_INPUTS_FROZEN",
            "created_at": utc_now(),
            "dataset_a_audio_access": 0,
            "dataset_a_label_access": 0,
            "evaluation_key_read": False,
            "counts": {
                "rows": len(inputs["v5"]),
                "v5_accepted": sum(not bool(row["v5_rejected"]) for row in inputs["v5"]),
                "v5_rejected": len(inputs["cases"]),
                "windows": len(inputs["windows"]),
            },
            "candidate_count": 1,
            "candidate_id": cfg["candidate"]["id"],
            "fixed_rule": cfg["fixed_rule"],
            "inputs": checked,
            "protocol_sha256": sha256_file(CONFIG_PATH),
            "runner_sha256": sha256_file(Path(__file__).resolve()),
            "protected_files": protected_hashes(cfg),
            "git": git_state(),
        }
        write_json_once(receipt_path, receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


def _group_windows(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["case_id"])].append(row)
    return {key: sorted(value, key=lambda item: int(item["window_index"])) for key, value in grouped.items()}


def _load_eres_rows(root: Path, receipt: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    paths = sorted((root / "eres_score_shards").glob("*.jsonl"))
    if receipt is not None:
        expected = {str(Path(item["path"]).resolve()): str(item["sha256"]) for item in receipt["shards"]}
        if {str(path.resolve()) for path in paths} != set(expected):
            raise RuntimeError("ERes shard set differs from its receipt")
        for path in paths:
            require_expected_hash(path, expected[str(path.resolve())], "ERes score shard")
    for path in paths:
        rows.extend(read_jsonl(path))
    return rows


def stage_score_eres(_: argparse.Namespace) -> None:
    cfg = config()
    verify_protocol(cfg)
    verify_prepare_identity(cfg)
    root = output_root(cfg)
    receipt_path = root / "ERES2NETV2_SCORE_RECEIPT.json"
    if receipt_path.exists():
        print(json.dumps(read_json(receipt_path), ensure_ascii=False, indent=2))
        return
    inputs = load_label_free_inputs(cfg)
    paired_by_id = {str(row["row_id"]): row for row in inputs["paired"]}
    windows = _group_windows(inputs["windows"])
    source_root = boundary_path(cfg, "paired_manifest").parent
    window_root = boundary_path(cfg, "window_manifest").parent
    model_cfg = cfg["eres2netv2"]
    shard_cases = int(model_cfg["shard_cases"])
    shard_root = root / "eres_score_shards"
    shard_root.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    os.environ["MODELSCOPE_OFFLINE"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    with writer_lock(root):
        scorer = FunASRBatchSpeakerScorer(model=str(model_cfg["model_id"]), device=str(model_cfg["device"]), batch_input=True)
        for offset in range(0, len(inputs["cases"]), shard_cases):
            current = inputs["cases"][offset:offset + shard_cases]
            end = offset + len(current)
            shard = shard_root / f"{offset:05d}_{end - 1:05d}.jsonl"
            if shard.exists():
                existing = read_jsonl(shard)
                if [row["case_id"] for row in existing] != [row["case_id"] for row in current]:
                    raise RuntimeError("existing ERes shard has wrong case order")
                continue
            enrollments: list[Path] = []
            case_windows: list[list[Path]] = []
            paths: list[Path] = []
            for case in current:
                paired = paired_by_id[str(case["row_id"])]
                enrollment = source_root / str(paired["wake_audio_path"])
                require_expected_hash(enrollment, str(paired["wake_sha256"]), f"wake audio {case['case_id']}")
                values: list[Path] = []
                for window in windows[str(case["case_id"])]:
                    path = window_root / str(window["path"])
                    require_expected_hash(path, str(window["sha256"]), f"window {case['case_id']}/{window['window_index']}")
                    values.append(path)
                enrollments.append(enrollment)
                case_windows.append(values)
                paths.append(enrollment)
                paths.extend(values)
            embedded: dict[str, np.ndarray] = {}
            batch_size = int(model_cfg["batch_size"])
            for batch_start in range(0, len(paths), batch_size):
                batch_paths = paths[batch_start:batch_start + batch_size]
                embedded.update(embed_paths_true_batch(scorer, batch_paths, batch_size))
            output: list[dict[str, Any]] = []
            for case, enrollment, values in zip(current, enrollments, case_windows, strict=True):
                enroll = normalize_rows(np.asarray([embedded[str(enrollment.resolve())]], dtype=np.float32))[0]
                vectors = normalize_rows(np.stack([embedded[str(path.resolve())] for path in values]))
                raw = vectors @ enroll
                output.append({"case_id": str(case["case_id"]), "raw": [round(float(value), 7) for value in raw]})
            write_jsonl_once(shard, output)
            print(f"V38b A ERes2NetV2 {end}/{len(inputs['cases'])}", flush=True)
        del scorer
        gc.collect()
        torch.cuda.empty_cache()
        shards = sorted(shard_root.glob("*.jsonl"))
        all_rows = _load_eres_rows(root)
        if [row["case_id"] for row in all_rows] != [row["case_id"] for row in inputs["cases"]]:
            raise RuntimeError("sealed ERes rows are incomplete or out of order")
        receipt = {
            "schema_version": 1,
            "artifact_type": "V38B_A_ERES2NETV2_SCORE_RECEIPT",
            "protocol_id": PROTOCOL_ID,
            "status": "V38B_A_LABEL_FREE_ERES_SCORES_SEALED",
            "created_at": utc_now(),
            "rows": len(all_rows),
            "shards": [{"path": str(path), "sha256": sha256_file(path)} for path in shards],
            "runtime_seconds": time.perf_counter() - started,
            "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / 1048576,
            "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / 1048576,
            "rss_mb": psutil.Process().memory_info().rss / 1048576,
            "model_id": model_cfg["model_id"],
            "model_sha256": model_cfg["checkpoint_sha256"],
            "dataset_a_label_access": 0,
            "evaluation_key_read": False,
            "protocol_sha256": sha256_file(CONFIG_PATH),
            "runner_sha256": sha256_file(Path(__file__).resolve()),
        }
        write_json_once(receipt_path, receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


def compose_prediction(*, rejected: bool, v5_text: str, firered_text: str, gate: bool, qwen_log_odds: float | None) -> dict[str, Any]:
    if not rejected:
        return {
            "selected_text": v5_text,
            "branch": "v5_accept_preserved",
            "rescue_gate": False,
            "guard_reasons": [],
            "qwen_log_odds": None,
        }
    safe, reasons = guard_text(firered_text)
    if gate and not reasons:
        text, branch = safe, "v38b_dual_temporal_firered_rescue"
    elif gate:
        text, branch = "", "guarded_rescue_fallback_v5_reject"
    else:
        text, branch = "", "v5_reject_preserved"
    return {
        "selected_text": text,
        "branch": branch,
        "rescue_gate": bool(gate),
        "guard_reasons": reasons,
        "qwen_log_odds": qwen_log_odds,
    }


def stage_seal_predictions(_: argparse.Namespace) -> None:
    cfg = config()
    verify_protocol(cfg)
    verify_prepare_identity(cfg)
    root = output_root(cfg)
    eres_receipt_path = root / "ERES2NETV2_SCORE_RECEIPT.json"
    seal_path = root / "PREDICTION_SEAL_RECEIPT.json"
    prediction_path = root / "predictions.jsonl"
    if seal_path.exists():
        print(json.dumps(read_json(seal_path), ensure_ascii=False, indent=2))
        return
    if prediction_path.exists() or not eres_receipt_path.is_file():
        raise RuntimeError("ERes receipt required and prediction destination must be unused")
    inputs = load_label_free_inputs(cfg)
    eres_receipt = read_json(eres_receipt_path)
    eres_rows = _load_eres_rows(root, eres_receipt)
    eres_by_case = {str(row["case_id"]): row for row in eres_rows}
    case_by_row = {str(row["row_id"]): str(row["case_id"]) for row in inputs["cases"]}
    window_by_case = _group_windows(inputs["windows"])
    campp_by_case: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in inputs["campp"]:
        campp_by_case[str(row["case_id"])].append(row)
    for case_id in campp_by_case:
        campp_by_case[case_id].sort(key=lambda item: int(item["window_index"]))
    qwen_by_case = {str(row["case_id"]): row for row in inputs["qwen"]}
    firered_by_id = {str(row["row_id"]): row for row in inputs["firered"]}
    rule = cfg["fixed_rule"]
    output: list[dict[str, Any]] = []
    with writer_lock(root):
        for v5 in inputs["v5"]:
            row_id = str(v5["row_id"])
            rejected = bool(v5["v5_rejected"])
            if not rejected:
                result = compose_prediction(
                    rejected=False,
                    v5_text=str(v5.get("v5_text") or ""),
                    firered_text="",
                    gate=False,
                    qwen_log_odds=None,
                )
            else:
                try:
                    case_id = case_by_row[row_id]
                    campp_rows = campp_by_case[case_id]
                    campp = {
                        "raw": [float(row["correct_raw"]) for row in campp_rows],
                        "asnorm": [float(row["correct_asnorm"]) for row in campp_rows],
                    }
                    rms = [float(row["window_rms"]) for row in window_by_case[case_id]]
                    log_odds = float(qwen_by_case[case_id]["log_odds"])
                    gate = decide(rule, campp, eres_by_case[case_id], log_odds, rms)
                    result = compose_prediction(
                        rejected=True,
                        v5_text=str(v5.get("v5_text") or ""),
                        firered_text=str(firered_by_id[row_id].get("text") or ""),
                        gate=gate,
                        qwen_log_odds=log_odds,
                    )
                except Exception as exc:
                    result = {
                        "selected_text": str(v5.get("v5_text") or ""),
                        "branch": "row_failure_v5_fallback",
                        "rescue_gate": False,
                        "guard_reasons": [f"runtime_failure:{type(exc).__name__}"],
                        "qwen_log_odds": None,
                    }
            output.append({"row_id": row_id, **result})
        if any(set(row) != SEALED_FIELDS for row in output):
            raise RuntimeError("sealed prediction schema mismatch")
        forbidden = {str(value).lower() for value in cfg["forbidden_prediction_fields"]}
        if any({str(key).lower() for key in row} & forbidden for row in output):
            raise RuntimeError("forbidden label field in sealed prediction")
        prediction_hash = write_jsonl_once(prediction_path, output)
        branches = Counter(str(row["branch"]) for row in output)
        receipt = {
            "schema_version": 1,
            "artifact_type": "V38B_A_SINGLE_CANDIDATE_PREDICTION_SEAL_RECEIPT",
            "protocol_id": PROTOCOL_ID,
            "status": "V38B_A_PREDICTIONS_SEALED_BEFORE_LABEL_JOIN",
            "created_at": utc_now(),
            "candidate_count": 1,
            "candidate_id": cfg["candidate"]["id"],
            "fixed_rule": rule,
            "accepted_branch": cfg["candidate"]["accepted_branch"],
            "prediction": {"path": str(prediction_path), "sha256": prediction_hash, "rows": len(output), "fields": sorted(SEALED_FIELDS)},
            "branch_counts": dict(sorted(branches.items())),
            "source_hashes": {
                "v5_neutral": sha256_file(boundary_path(cfg, "v5_neutral")),
                "firered_raw": sha256_file(boundary_path(cfg, "firered_raw")),
                "campp_raw": sha256_file(boundary_path(cfg, "campp_raw")),
                "qwen_scores": sha256_file(boundary_path(cfg, "qwen_scores")),
                "eres_receipt": sha256_file(eres_receipt_path),
            },
            "dataset_a_label_access": 0,
            "evaluation_key_read": False,
            "protocol_sha256": sha256_file(CONFIG_PATH),
            "runner_sha256": sha256_file(Path(__file__).resolve()),
            "protected_files": protected_hashes(cfg),
            "git": git_state(),
        }
        write_json_once(seal_path, receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


def _mcnemar(references: dict[str, str], base: dict[str, dict[str, Any]], candidate: dict[str, dict[str, Any]], ids: list[str]) -> dict[str, Any]:
    base_only = candidate_only = 0
    for row_id in ids:
        target = normalize_text(references[row_id])
        base_correct = normalize_text(str(base[row_id]["text"])) == target
        candidate_correct = normalize_text(str(candidate[row_id]["text"])) == target
        base_only += int(base_correct and not candidate_correct)
        candidate_only += int(candidate_correct and not base_correct)
    return {
        "v5_only_correct": base_only,
        "candidate_only_correct": candidate_only,
        "two_sided_exact_p": exact_mcnemar_p(base_only, candidate_only),
    }


def stage_evaluate_once(args: argparse.Namespace) -> None:
    cfg = config()
    verify_protocol(cfg)
    verify_prepare_identity(cfg)
    root = output_root(cfg)
    seal_path = root / "PREDICTION_SEAL_RECEIPT.json"
    receipt_path = root / "A_EVALUATION_RECEIPT.json"
    if receipt_path.exists():
        raise RuntimeError("V38b A labels have already been joined once")
    if not seal_path.is_file():
        raise RuntimeError("prediction seal required before label join")
    with writer_lock(root):
        seal = read_json(seal_path)
        prediction_path = Path(str(seal["prediction"]["path"]))
        require_expected_hash(prediction_path, str(seal["prediction"]["sha256"]), "V38b sealed prediction")
        predictions = read_jsonl(prediction_path)
        expected = int(cfg["data_boundary"]["expected_rows"])
        ids = validate_rows(predictions, expected, "V38b sealed prediction")
        if any(set(row) != SEALED_FIELDS for row in predictions):
            raise RuntimeError("sealed prediction schema changed")

        evaluation = cfg["evaluation"]
        key_path = resolve(str(evaluation["evaluation_key"]))
        cluster_path = resolve(str(evaluation["cluster_assignments"]))
        require_expected_hash(key_path, str(evaluation["evaluation_key_sha256"]), "Dataset A evaluation key")
        require_expected_hash(cluster_path, str(evaluation["cluster_assignments_sha256"]), "cluster assignments")
        key_rows = read_jsonl(key_path)
        if validate_rows(key_rows, expected, "Dataset A evaluation key", reject_label_fields=False) != ids:
            raise RuntimeError("prediction/evaluation key order mismatch")
        v5_rows = read_jsonl(boundary_path(cfg, "v5_neutral"))
        validate_rows(v5_rows, expected, "V5 neutral")
        key_by_id = {str(row["row_id"]): row for row in key_rows}
        v5_by_id = {str(row["row_id"]): row for row in v5_rows}
        prediction_by_id = {str(row["row_id"]): row for row in predictions}
        pos_ids = [row_id for row_id in ids if key_by_id[row_id].get("split") == "pos"]
        neg_ids = [row_id for row_id in ids if key_by_id[row_id].get("split") == "neg"]
        if len(pos_ids) != 1364 or len(neg_ids) != 474:
            raise RuntimeError("Dataset A split counts changed")

        base: dict[str, dict[str, Any]] = {}
        candidate: dict[str, dict[str, Any]] = {}
        details: list[dict[str, Any]] = []
        for row_id in ids:
            key = key_by_id[row_id]
            reference = str(key.get("reference_text") or "")
            v5_text = str(v5_by_id[row_id].get("v5_text") or "")
            candidate_text = str(prediction_by_id[row_id].get("selected_text") or "")
            if row_id in pos_ids:
                v5_errors, chars = cer_counts(reference, v5_text)
                candidate_errors = cer_counts(reference, candidate_text)[0]
            else:
                v5_errors = candidate_errors = chars = 0
            base[row_id] = {"text": v5_text, "errors": v5_errors, "chars": chars}
            candidate[row_id] = {"text": candidate_text, "errors": candidate_errors, "chars": chars}
            prediction = prediction_by_id[row_id]
            details.append({
                "row_id": row_id,
                "split": key["split"],
                "original_id": key.get("original_id", ""),
                "reference_text": reference if row_id in pos_ids else "",
                "v5_text": v5_text,
                "candidate_text": candidate_text,
                "v5_errors": v5_errors if row_id in pos_ids else "",
                "candidate_errors": candidate_errors if row_id in pos_ids else "",
                "delta_errors_candidate_minus_v5": candidate_errors - v5_errors if row_id in pos_ids else "",
                "branch": prediction["branch"],
                "rescue_gate": prediction["rescue_gate"],
                "qwen_log_odds": "" if prediction["qwen_log_odds"] is None else prediction["qwen_log_odds"],
                "guard_reasons": ";".join(prediction["guard_reasons"]),
            })

        metrics = {
            "v5": summarize_candidate(base, base, pos_ids, neg_ids),
            "v38b": summarize_candidate(base, candidate, pos_ids, neg_ids),
        }
        clusters, cluster_summary = load_clusters(cluster_path, ids)
        bootstrap = bootstrap_metrics(base, candidate, set(pos_ids), set(neg_ids), clusters, int(args.seed), int(args.replicates))
        references = {row_id: str(key_by_id[row_id].get("reference_text") or "") if row_id in pos_ids else "" for row_id in ids}
        mcnemar = _mcnemar(references, base, candidate, ids)
        quality = bootstrap["quality_delta_candidate_minus_v5"]
        metric = metrics["v38b"]
        new_false_accepts = int(metric["false_accepts"] - metric["baseline_false_accepts"])
        trade = math.inf if new_false_accepts <= 0 else float(metric["net_error_reduction"]) / new_false_accepts
        gates = {
            "cer_absolute_improvement_ge_0_03": float(metric["baseline_cer"] - metric["cer"]) >= float(evaluation["minimum_cer_absolute_improvement_vs_v5"]),
            "rr_ge_0_92": float(metric["rr"]) >= float(evaluation["minimum_rr"]),
            "quality_p_lt_0_05": float(quality["p_not_better"]) < float(evaluation["quality_p_value_max_exclusive"]),
            "quality_ci_positive": float(quality["ci95"][0]) > 0.0,
            "error_reduction_per_new_false_accept_ge_40_14": new_false_accepts <= 0 or trade >= float(evaluation["minimum_error_reduction_per_new_false_accept"]),
        }
        decision = "V38B_A_GO_ENGINEERING_REVIEW_ONLY" if all(gates.values()) else "V38B_A_NO_GO_KEEP_V5"
        detail_hash = write_csv_once(root / "a_evaluation_rows.csv", details, list(details[0]))
        eres_receipt = read_json(root / "ERES2NETV2_SCORE_RECEIPT.json")
        inherited_campp = read_json(resolve(str(cfg["data_boundary"]["campp_raw"]["receipt"])))
        inherited_qwen = read_json(resolve(str(cfg["data_boundary"]["qwen_scores"]["receipt"])))
        model_hashes = (
            f"CAM++={inherited_campp.get('inputs', {}).get('campp_checkpoint', {}).get('sha256', '3388CF5FD3493C9AC9C69851D8E7A8BADCFB4F3DC631020C4961371646D5ADA8')};"
            f"ERes2NetV2={cfg['eres2netv2']['checkpoint_sha256']};"
            "Qwen3.5-2B=AA33250C4FC64891DDFABA3A314FD9542EA371843C387178B425FBCC5ED680B1"
        )
        thresholds = ";".join(f"{key}={value}" for key, value in cfg["fixed_rule"].items())
        statistics = (
            f"quality_ci95={json.dumps(quality['ci95'])};p_not_better={quality['p_not_better']};"
            f"mcnemar_p={mcnemar['two_sided_exact_p']};bootstrap={args.replicates}"
        )
        runtime = (
            f"campp_inherited={inherited_campp.get('runtime', {}).get('inference_seconds', 'NA')};"
            f"eres={eres_receipt['runtime_seconds']};qwen_inherited={inherited_qwen.get('runtime', {}).get('wall_seconds', 'NA')}"
        )
        resource = (
            f"campp={inherited_campp.get('runtime', {}).get('cuda_peak_allocated_mb', 'NA')};"
            f"eres={eres_receipt['peak_vram_allocated_mb']};"
            f"qwen={inherited_qwen.get('runtime', {}).get('cuda_peak_allocated_mb', 'NA')}"
        )
        rss = f"campp={inherited_campp.get('runtime', {}).get('rss_mb', 'NA')};eres={eres_receipt['rss_mb']};qwen=NA"
        state = git_state()
        matrix_rows = []
        for name in ("v5", "v38b"):
            value = metrics[name]
            matrix_rows.append({
                "created_at": utc_now(),
                "experiment_id": name,
                "protocol_id": PROTOCOL_ID,
                "decision": decision if name == "v38b" else "REFERENCE",
                "git_commit": state["commit"],
                "git_dirty": state["dirty"],
                "seed": int(args.seed),
                "data_split": "Dataset A one-shot shadow; 1364 pos and 474 neg_new",
                "features": "V5 decision; CAM++ raw/AS-Norm; ERes2NetV2 raw; two-window temporal continuity; Qwen3.5-2B log-odds; guarded FireRed",
                "thresholds_or_regularization": thresholds,
                "model_hashes": model_hashes,
                "cer": value["cer"],
                "errors": value["errors"],
                "rr": value["rr"],
                "false_accepts": value["false_accepts"],
                "quality_equal": value["quality_equal"],
                "quality_weighted_80": value["quality_weighted_80"],
                "statistical_test": "REFERENCE" if name == "v5" else statistics,
                "runtime_seconds": "REFERENCE" if name == "v5" else runtime,
                "peak_vram_allocated_mb": "REFERENCE" if name == "v5" else resource,
                "peak_rss_mb": "REFERENCE" if name == "v5" else rss,
                "prediction_sha256": "" if name == "v5" else seal["prediction"]["sha256"],
            })
        matrix_hash = write_csv_once(root / "experiment_matrix.csv", matrix_rows, list(matrix_rows[0]))
        receipt = {
            "schema_version": 1,
            "artifact_type": "V38B_A_ONE_SHOT_EVALUATION_RECEIPT",
            "protocol_id": PROTOCOL_ID,
            "status": decision,
            "decision": decision,
            "created_at": utc_now(),
            "dataset_a_label_access_count": 1,
            "labels_joined_only_after_prediction_seal": True,
            "candidate_count": 1,
            "fixed_rule": cfg["fixed_rule"],
            "metrics": metrics,
            "delta_candidate_minus_v5": {
                "cer": float(metrics["v38b"]["cer"] - metrics["v5"]["cer"]),
                "errors": int(metrics["v38b"]["errors"] - metrics["v5"]["errors"]),
                "rr": float(metrics["v38b"]["rr"] - metrics["v5"]["rr"]),
                "false_accepts": int(metrics["v38b"]["false_accepts"] - metrics["v5"]["false_accepts"]),
                "quality_equal": float(metrics["v38b"]["quality_equal"] - metrics["v5"]["quality_equal"]),
            },
            "paired_cluster_assignment_bootstrap": bootstrap,
            "cluster_assignment_summary": cluster_summary,
            "mcnemar_exact": mcnemar,
            "gates": gates,
            "new_false_accepts_vs_v5": new_false_accepts,
            "error_reduction_per_new_false_accept": trade,
            "sealed_prediction": seal["prediction"],
            "evaluation_key": artifact(key_path, len(key_rows)),
            "detail_rows": {"path": str(root / "a_evaluation_rows.csv"), "sha256": detail_hash, "rows": len(details)},
            "experiment_matrix": {"path": str(root / "experiment_matrix.csv"), "sha256": matrix_hash, "rows": len(matrix_rows)},
            "efficiency_note": "Quality shadow only. Reused batched artifacts are not an official batch=1 L20 efficiency result.",
            "protected_files": protected_hashes(cfg),
            "git": state,
        }
        receipt_hash = write_json_once(receipt_path, receipt)
        marker = "V38B_A_GO_ENGINEERING_REVIEW_ONLY.json" if decision.startswith("V38B_A_GO") else "V38B_A_NO_GO_KEEP_V5.json"
        write_json_once(root / marker, {
            "decision": decision,
            "evaluation_receipt": str(receipt_path),
            "evaluation_receipt_sha256": receipt_hash,
            "created_at": utc_now(),
        })
        report = (
            "# V38b V5 拒绝分支双骨干救援 A shadow\n\n"
            f"- 裁决：`{decision}`\n"
            f"- V5：CER `{metrics['v5']['cer']:.10f}` ({metrics['v5']['errors']}/9512)，RR `{metrics['v5']['rr']:.10f}`，质量 `{metrics['v5']['quality_equal']:.10f}`。\n"
            f"- V38b：CER `{metrics['v38b']['cer']:.10f}` ({metrics['v38b']['errors']}/9512)，RR `{metrics['v38b']['rr']:.10f}`，质量 `{metrics['v38b']['quality_equal']:.10f}`。\n"
            f"- 相对 V5：错误字符 `{metrics['v38b']['errors'] - metrics['v5']['errors']:+d}`，新增误接受 `{new_false_accepts:+d}`，质量变化 `{metrics['v38b']['quality_equal'] - metrics['v5']['quality_equal']:+.10f}`。\n"
            f"- 每个新增误接受换回字符：`{trade}`；A 标签只在预测 seal 后关联 1 次。\n"
        )
        write_text_once(root / "REPORT.md", report)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("prepare-audit")
    sub.add_parser("score-eres")
    sub.add_parser("seal-predictions")
    evaluate = sub.add_parser("evaluate-once")
    evaluate.add_argument("--seed", type=int, default=int(config()["evaluation"]["bootstrap_seed"]))
    evaluate.add_argument("--replicates", type=int, default=int(config()["evaluation"]["bootstrap_replicates"]))
    args = parser.parse_args()
    {
        "prepare-audit": stage_prepare_audit,
        "score-eres": stage_score_eres,
        "seal-predictions": stage_seal_predictions,
        "evaluate-once": stage_evaluate_once,
    }[args.stage](args)


if __name__ == "__main__":
    main()
