"""V27g external-only symmetric AS-Norm CAM++ validation.

This candidate keeps the CAM++ model and the fixed external cohort, but
normalizes both enrollment-side and command-side scores before applying a
pre-registered presence and identity gate.  It does not import ``src.infer``,
does not read Dataset A, and does not alter the formal submission path.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

from .batched_speaker import FunASRBatchSpeakerScorer
from .v27e_external_campp_sliding_target_evidence import artifact
from .v27e_external_campp_sliding_target_evidence import atomic_json
from .v27e_external_campp_sliding_target_evidence import canonical_jsonl
from .v27e_external_campp_sliding_target_evidence import cluster_bootstrap
from .v27e_external_campp_sliding_target_evidence import load_frozen_embeddings
from .v27e_external_campp_sliding_target_evidence import memory_snapshot
from .v27e_external_campp_sliding_target_evidence import read_json
from .v27e_external_campp_sliding_target_evidence import read_jsonl
from .v27e_external_campp_sliding_target_evidence import sha256_file


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "v27g_external_campp_asnorm_protocol.json"
V27G_ROOT = Path(r"D:\XH-202615_V27g_external_campp_asnorm")
V27C_ROOT = Path(r"D:\XH-202615_V27c_external_pse")
V27D_ROOT = Path(r"D:\XH-202615_V27d_phase_consistent_pse")
V27E_ROOT = Path(r"D:\XH-202615_V27e_external_campp_sliding_target_evidence")
SOURCE_RECIPE = V27D_ROOT / "recipes" / "test.jsonl"
SOURCE_MANIFEST = V27D_ROOT / "test_source_manifest.jsonl"
WINDOW_MANIFEST = V27E_ROOT / "window_manifest.jsonl"
INFERENCE_KEY = V27E_ROOT / "inference_key.jsonl"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_config() -> dict[str, Any]:
    value = read_json(CONFIG)
    if value.get("protocol_id") != "XH-202615-V27g-external-campp-asnorm-v1":
        raise RuntimeError("unexpected V27g protocol id")
    return value


def validate_boundary(config: dict[str, Any]) -> None:
    boundary = config["dataset_boundary"]
    checks = [
        (SOURCE_RECIPE, boundary["source_recipe_sha256"]),
        (SOURCE_MANIFEST, boundary["source_manifest_sha256"]),
        (WINDOW_MANIFEST, boundary["window_manifest_sha256"]),
        (INFERENCE_KEY, boundary["inference_key_sha256"]),
        (V27C_ROOT / "embeddings.npz", config["base_embeddings"]["array_sha256"]),
        (V27C_ROOT / "embeddings_manifest.json", config["base_embeddings"]["manifest_sha256"]),
    ]
    for path, expected in checks:
        if sha256_file(path) != str(expected).upper():
            raise RuntimeError(f"V27g boundary hash mismatch: {path}")


def validate_cohort(config: dict[str, Any], recipes: list[dict[str, Any]], embeddings: dict[str, np.ndarray]) -> list[str]:
    cohort = list(config["fixed_cohort"]["keys"])
    if len(cohort) != 16 or len(set(cohort)) != 16:
        raise RuntimeError("V27g cohort must contain exactly 16 unique keys")
    if any(key not in embeddings for key in cohort):
        raise RuntimeError("V27g cohort key missing from frozen embeddings")
    if any("::train/" not in key for key in cohort):
        raise RuntimeError("V27g cohort contains a non-train embedding")
    test_speakers = {
        str(role_value["speaker_id"])
        for row in recipes
        for role in ("target", "enrollment", "wrong_enrollment")
        if (role_value := row.get(role))
    }
    cohort_speakers = {key.split("/", 3)[2] for key in cohort}
    overlap = test_speakers & cohort_speakers
    if overlap:
        raise RuntimeError(f"V27g cohort overlaps test recipe speakers: {sorted(overlap)}")
    return cohort


def embedding_stats(vector: np.ndarray, cohort: np.ndarray) -> dict[str, float]:
    scores = np.asarray(vector, dtype=np.float32) @ cohort.T
    ordered = np.sort(scores)[::-1]
    return {
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores)),
        "top4_mean": float(np.mean(ordered[:4])),
    }


def freeze(args: argparse.Namespace) -> None:
    config = load_config()
    validate_boundary(config)
    if V27G_ROOT.exists() and any(V27G_ROOT.iterdir()):
        raise FileExistsError(f"refusing to overwrite V27g root: {V27G_ROOT}")
    recipes = read_jsonl(SOURCE_RECIPE)
    inference_rows = read_jsonl(INFERENCE_KEY)
    embeddings = load_frozen_embeddings()
    cohort = validate_cohort(config, recipes, embeddings)
    inference_cases = {str(row["case_id"]): row for row in inference_rows}
    if len(recipes) != 192 or len(inference_cases) != 192:
        raise RuntimeError("unexpected V27g external case count")
    if any(case_id not in inference_cases for case_id in (f"case_{i:04d}" for i in range(len(recipes)))):
        raise RuntimeError("V27g inference key is incomplete")
    if any(
        row.get("correct_embedding_key") not in embeddings
        or row.get("wrong_embedding_key") not in embeddings
        for row in inference_rows
    ):
        raise RuntimeError("V27g inference key references missing embedding")
    V27G_ROOT.mkdir(parents=True, exist_ok=True)
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v27g_external_campp_asnorm_protocol_freeze",
        "status": "FROZEN_EXTERNAL_ASNORM_PROTOCOL",
        "created_at": utc_now(),
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "formal_submission_modified": False,
        "config": artifact(CONFIG),
        "source_recipe": artifact(SOURCE_RECIPE, rows=len(recipes)),
        "source_manifest": artifact(SOURCE_MANIFEST),
        "window_manifest": artifact(WINDOW_MANIFEST, rows=len(read_jsonl(WINDOW_MANIFEST))),
        "inference_key": artifact(INFERENCE_KEY, rows=len(inference_rows)),
        "base_embeddings": {
            "array": artifact(V27C_ROOT / "embeddings.npz"),
            "manifest": artifact(V27C_ROOT / "embeddings_manifest.json"),
        },
        "fixed_cohort": {"keys": cohort, "count": len(cohort), "test_speaker_overlap": []},
        "scoring": config["scoring"],
        "raw_labels_joined": False,
        "threshold_search": False,
    }
    atomic_json(V27G_ROOT / "protocol_freeze_receipt.json", receipt, refuse_existing=True)
    print(json.dumps({"status": receipt["status"], "cohort": len(cohort), "cases": len(recipes), "receipt": str(V27G_ROOT / "protocol_freeze_receipt.json")}, ensure_ascii=False, indent=2))


def smoke(args: argparse.Namespace) -> None:
    config = load_config()
    validate_boundary(config)
    freeze_receipt = V27G_ROOT / "protocol_freeze_receipt.json"
    output = V27G_ROOT / "smoke" / "asnorm_smoke_receipt.json"
    if not freeze_receipt.is_file():
        raise FileNotFoundError("V27g freeze must complete before smoke")
    if output.exists():
        raise FileExistsError(output)
    import torch

    embeddings = load_frozen_embeddings()
    recipes = read_jsonl(SOURCE_RECIPE)
    cohort_keys = validate_cohort(config, recipes, embeddings)
    cohort = np.stack([embeddings[key] for key in cohort_keys], axis=0)
    window_rows = read_jsonl(WINDOW_MANIFEST)[:4]
    paths = [Path(row["path"]) for row in window_rows]
    scorer = FunASRBatchSpeakerScorer(model="cam++", device=args.device, batch_input=True)
    first = scorer.embed_many(paths)
    scorer.cache.clear()
    second = scorer.embed_many(paths)
    diffs = []
    finite = []
    for path in paths:
        left = first[str(path.resolve())].detach().cpu().numpy()
        right = second[str(path.resolve())].detach().cpu().numpy()
        diffs.append(float(np.max(np.abs(left - right))))
        finite.append(bool(np.isfinite(left).all()) and bool(np.isfinite(embedding_stats(left, cohort)["mean"])))
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v27g_external_campp_asnorm_smoke",
        "status": "SMOKE_PASS" if diffs and max(diffs) == 0.0 and all(finite) else "SMOKE_FAIL",
        "created_at": utc_now(),
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "formal_submission_modified": False,
        "window_count": len(paths),
        "cohort_count": len(cohort),
        "max_abs_embedding_diff": max(diffs) if diffs else None,
        "cohort_statistics_finite": all(finite),
        "exact_repeat": bool(diffs and max(diffs) == 0.0),
        "batch_details": scorer.last_batch_details,
        "torch_cuda": bool(torch.cuda.is_available()),
    }
    atomic_json(output, receipt, refuse_existing=True)
    if receipt["status"] != "SMOKE_PASS":
        raise RuntimeError(json.dumps(receipt, ensure_ascii=False))
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


def raw(args: argparse.Namespace) -> None:
    config = load_config()
    validate_boundary(config)
    freeze_receipt_path = V27G_ROOT / "protocol_freeze_receipt.json"
    smoke_path = V27G_ROOT / "smoke" / "asnorm_smoke_receipt.json"
    if not freeze_receipt_path.is_file() or not smoke_path.is_file():
        raise FileNotFoundError("V27g freeze and smoke must pass before raw")
    if read_json(smoke_path).get("status") != "SMOKE_PASS":
        raise RuntimeError("V27g smoke did not pass")
    raw_root = V27G_ROOT / "raw"
    raw_path = raw_root / "asnorm_raw.jsonl"
    raw_receipt_path = raw_root / "asnorm_raw_receipt.json"
    if raw_path.exists() or raw_receipt_path.exists():
        raise FileExistsError("refusing to overwrite V27g raw artifacts")
    import psutil
    import torch

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["MODELSCOPE_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    embeddings = load_frozen_embeddings()
    recipes = read_jsonl(SOURCE_RECIPE)
    cohort_keys = validate_cohort(config, recipes, embeddings)
    cohort = np.stack([embeddings[key] for key in cohort_keys], axis=0)
    inference_key = {str(row["case_id"]): row for row in read_jsonl(INFERENCE_KEY)}
    window_rows = read_jsonl(WINDOW_MANIFEST)
    paths = [Path(row["path"]) for row in window_rows]
    enrollment_stats: dict[str, dict[str, dict[str, float]]] = {}
    for case_id, key_row in inference_key.items():
        enrollment_stats[case_id] = {
            "correct": embedding_stats(embeddings[key_row["correct_embedding_key"]], cohort),
            "wrong": embedding_stats(embeddings[key_row["wrong_embedding_key"]], cohort),
        }
    model_started = time.perf_counter()
    scorer = FunASRBatchSpeakerScorer(model="cam++", device=args.device, batch_input=True)
    model_load_seconds = time.perf_counter() - model_started
    batch_details: list[dict[str, Any]] = []
    raw_rows: list[dict[str, Any]] = []
    inference_started = time.perf_counter()
    for offset in range(0, len(paths), int(args.batch_size)):
        chunk_rows = window_rows[offset : offset + int(args.batch_size)]
        chunk = [Path(row["path"]) for row in chunk_rows]
        chunk_started = time.perf_counter()
        values = scorer.embed_many(chunk)
        batch_details.append({"offset": offset, "count": len(chunk), "elapsed_s": round(time.perf_counter() - chunk_started, 6), **scorer.last_batch_details})
        for window, path in zip(chunk_rows, chunk, strict=False):
            current = values[str(path.resolve())].detach().cpu().numpy().astype(np.float32, copy=False)
            case_id = str(window["case_id"])
            current_stats = embedding_stats(current, cohort)
            refs = enrollment_stats[case_id]
            raw_rows.append(
                {
                    "schema_version": 1,
                    "row_id": f"{case_id}/window_{int(window['window_index']):03d}",
                    "case_id": case_id,
                    "window_index": int(window["window_index"]),
                    "start_s": float(window["start_s"]),
                    "end_s": float(window["end_s"]),
                    "correct_score": float(np.dot(current, embeddings[inference_key[case_id]["correct_embedding_key"]])),
                    "wrong_score": float(np.dot(current, embeddings[inference_key[case_id]["wrong_embedding_key"]])),
                    "correct_enrollment_cohort_mean": refs["correct"]["mean"],
                    "correct_enrollment_cohort_std": refs["correct"]["std"],
                    "correct_enrollment_cohort_top4_mean": refs["correct"]["top4_mean"],
                    "wrong_enrollment_cohort_mean": refs["wrong"]["mean"],
                    "wrong_enrollment_cohort_std": refs["wrong"]["std"],
                    "wrong_enrollment_cohort_top4_mean": refs["wrong"]["top4_mean"],
                    "command_cohort_mean": current_stats["mean"],
                    "command_cohort_std": current_stats["std"],
                    "command_cohort_top4_mean": current_stats["top4_mean"],
                    "cohort_count": len(cohort),
                    "window_rms": float(window.get("rms") or 0.0),
                    "window_peak": float(window.get("peak") or 0.0),
                }
            )
        print(f"V27g CAM++ AS-Norm progress {min(offset + len(chunk), len(paths))}/{len(paths)}", flush=True)
    if not raw_rows or {"condition", "target_present", "recipe_id", "label", "speaker_id"} & set(raw_rows[0]):
        raise RuntimeError("V27g raw schema is invalid")
    raw_sha = canonical_jsonl(raw_path, raw_rows, refuse_existing=True)
    process = psutil.Process(os.getpid())
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v27g_external_campp_asnorm_raw",
        "status": "RAW_TEST_SEALED",
        "created_at": utc_now(),
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "formal_submission_modified": False,
        "config": artifact(CONFIG),
        "protocol_freeze_receipt": artifact(freeze_receipt_path),
        "raw_jsonl": {"path": str(raw_path), "sha256": raw_sha, "rows": len(raw_rows)},
        "raw_schema": {"forbidden_evaluation_fields_absent": True, "fields": list(raw_rows[0].keys())},
        "model": {"backend": "funasr_campp", "model": config["base_embeddings"]["model"], "revision": config["base_embeddings"]["revision"], "batch_size": int(args.batch_size)},
        "window_manifest": artifact(WINDOW_MANIFEST, rows=len(window_rows)),
        "inference_key": artifact(INFERENCE_KEY, rows=len(inference_key)),
        "fixed_cohort": {"keys": cohort_keys, "count": len(cohort_keys)},
        "runtime": {"python": sys.executable, "model_load_seconds": round(model_load_seconds, 6), "embedding_windows": len(paths), "raw_rows": len(raw_rows), "inference_seconds": round(time.perf_counter() - inference_started, 6), "batch_details": batch_details, "memory": memory_snapshot(process, torch)},
        "deterministic": {"smoke_exact_repeat": bool(read_json(smoke_path).get("exact_repeat")), "max_abs_embedding_diff": read_json(smoke_path).get("max_abs_embedding_diff")},
        "labels_joined": False,
        "notes": ["Raw rows contain opaque case/window IDs and score statistics only.", "External recipe conditions and references are joined only by the evaluator after raw sealing.", "No ASR, waveform synthesis, Dataset A, or formal submission path was used."],
    }
    atomic_json(raw_receipt_path, receipt, refuse_existing=True)
    print(json.dumps({"status": receipt["status"], "rows": len(raw_rows), "sha256": raw_sha, "receipt": str(raw_receipt_path)}, ensure_ascii=False, indent=2))


def asnorm_score(row: dict[str, Any], side: str, std_floor: float) -> float:
    if side == "correct":
        score = float(row["correct_score"])
        enrollment_mean = float(row["correct_enrollment_cohort_mean"])
        enrollment_std = float(row["correct_enrollment_cohort_std"])
    else:
        score = float(row["wrong_score"])
        enrollment_mean = float(row["wrong_enrollment_cohort_mean"])
        enrollment_std = float(row["wrong_enrollment_cohort_std"])
    command_mean = float(row["command_cohort_mean"])
    command_std = float(row["command_cohort_std"])
    return 0.5 * (
        (score - enrollment_mean) / max(enrollment_std, std_floor)
        + (score - command_mean) / max(command_std, std_floor)
    )


def evaluate(args: argparse.Namespace) -> None:
    config = load_config()
    validate_boundary(config)
    raw_receipt_path = V27G_ROOT / "raw" / "asnorm_raw_receipt.json"
    if not raw_receipt_path.is_file():
        raise FileNotFoundError("V27g raw receipt missing")
    raw_receipt = read_json(raw_receipt_path)
    raw_path = Path(raw_receipt["raw_jsonl"]["path"])
    if sha256_file(raw_path) != str(raw_receipt["raw_jsonl"]["sha256"]).upper():
        raise RuntimeError("V27g raw SHA256 mismatch")
    eval_root = V27G_ROOT / "evaluation"
    evaluated_path = eval_root / "evaluated_rows.jsonl"
    failure_path = eval_root / "failure_rows.jsonl"
    receipt_path = ROOT / "outputs" / "v27_campaign" / "v27g_external_campp_asnorm_receipt.json"
    report_path = ROOT / "docs" / "v27g_external_campp_asnorm_report_2026-08-10.md"
    if evaluated_path.exists() or failure_path.exists() or receipt_path.exists() or report_path.exists():
        raise FileExistsError("refusing to overwrite V27g evaluation artifacts")
    recipes = read_jsonl(SOURCE_RECIPE)
    raw_rows = read_jsonl(raw_path)
    by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in raw_rows:
        by_case[str(row["case_id"])].append(row)
    scoring = config["scoring"]
    std_floor = float(scoring["std_floor"])
    raw_floor = float(scoring["raw_score_floor"])
    asnorm_threshold = float(scoring["asnorm_presence_threshold"])
    identity_threshold = float(scoring["identity_margin_threshold"])
    evaluated: list[dict[str, Any]] = []
    for index, recipe in enumerate(recipes):
        case_id = f"case_{index:04d}"
        rows = sorted(by_case[case_id], key=lambda row: int(row["window_index"]))
        correct_norm = [asnorm_score(row, "correct", std_floor) for row in rows]
        wrong_norm = [asnorm_score(row, "wrong", std_floor) for row in rows]
        identity_gaps = [left - right for left, right in zip(correct_norm, wrong_norm, strict=False)]
        raw_correct = [float(row["correct_score"]) for row in rows]
        evaluated.append(
            {
                "case_id": case_id,
                "recipe_id": str(recipe["recipe_id"]),
                "condition": str(recipe["condition"]),
                "target_present": bool(recipe["target_present"]),
                "speaker_id": str(recipe["target"]["speaker_id"]) if recipe.get("target") else "",
                "overlap_percent": int(recipe.get("overlap_percent") or 0),
                "sir_db": recipe.get("sir_db"),
                "snr_db": recipe.get("snr_db"),
                "window_count": len(rows),
                "correct_asnorm_top1": max(correct_norm),
                "wrong_asnorm_top1": max(wrong_norm),
                "identity_gap": max(identity_gaps),
                "correct_raw_top1": max(raw_correct),
                "asnorm_presence": bool(max(correct_norm) >= asnorm_threshold and max(raw_correct) >= raw_floor),
                "identity_margin_pass": bool(max(identity_gaps) >= identity_threshold),
                "asnorm_presence_threshold": asnorm_threshold,
                "raw_score_floor": raw_floor,
                "identity_margin_threshold": identity_threshold,
            }
        )
    target_only = [row for row in evaluated if row["condition"] == "target_only"]
    target_present = [row for row in evaluated if row["target_present"]]
    target_absent = [row for row in evaluated if not row["target_present"]]
    bootstrap = cluster_bootstrap([{"cluster": row["speaker_id"], "gap": row["identity_gap"]} for row in target_present], int(args.bootstrap_seed), int(args.bootstrap_replicates))
    metrics = {
        "rows": {"all": len(evaluated), "target_only": len(target_only), "target_present": len(target_present), "target_absent": len(target_absent)},
        "target_only": {"asnorm_presence_rate": float(np.mean([row["asnorm_presence"] for row in target_only])) if target_only else 0.0},
        "target_present": {"identity_margin_accuracy": float(np.mean([row["identity_margin_pass"] for row in target_present])) if target_present else 0.0, "mean_identity_gap": float(np.mean([row["identity_gap"] for row in target_present])) if target_present else None, "mean_correct_asnorm": float(np.mean([row["correct_asnorm_top1"] for row in target_present])) if target_present else None},
        "target_absent": {"asnorm_nonempty_rate": float(np.mean([row["asnorm_presence"] for row in target_absent])) if target_absent else 1.0},
        "cluster_bootstrap": bootstrap,
        "deterministic_exact": bool(raw_receipt.get("deterministic", {}).get("smoke_exact_repeat")),
        "source_hashes_match": bool(sha256_file(SOURCE_RECIPE) == config["dataset_boundary"]["source_recipe_sha256"] and sha256_file(WINDOW_MANIFEST) == config["dataset_boundary"]["window_manifest_sha256"]),
    }
    gates = {
        "target_only_asnorm_presence_rate_ge_0_95": metrics["target_only"]["asnorm_presence_rate"] >= float(config["gates"]["target_only_asnorm_presence_rate_min"]),
        "target_absent_asnorm_nonempty_rate_le_0_01": metrics["target_absent"]["asnorm_nonempty_rate"] <= float(config["gates"]["target_absent_asnorm_nonempty_rate_max"]),
        "target_present_identity_accuracy_ge_0_90": metrics["target_present"]["identity_margin_accuracy"] >= float(config["gates"]["target_present_identity_accuracy_min"]),
        "target_present_asnorm_gap_ge_0_5": float(metrics["target_present"]["mean_identity_gap"] or -1.0) >= float(config["gates"]["target_present_asnorm_gap_min"]),
        "cluster_bootstrap_p_lt_0_05": float(bootstrap["p_value_gap_le_zero"]) < float(config["gates"]["cluster_bootstrap_p_max"]),
        "deterministic_exact": metrics["deterministic_exact"],
        "source_hashes_match": metrics["source_hashes_match"],
    }
    failures = []
    for row in evaluated:
        reasons = []
        if row["target_present"] and not row["identity_margin_pass"]:
            reasons.append("asnorm_identity_margin_failure")
        if not row["target_present"] and row["asnorm_presence"]:
            reasons.append("target_absent_asnorm_false_positive")
        if reasons:
            failures.append({**row, "failure_reasons": reasons})
    eval_sha = canonical_jsonl(evaluated_path, evaluated, refuse_existing=True)
    failure_sha = canonical_jsonl(failure_path, failures, refuse_existing=True)
    go = bool(all(gates.values()))
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v27g_external_campp_asnorm_gate",
        "candidate_id": "V27g_external_campp_asnorm",
        "status": "GO_TO_V27G_A_BLIND_SHADOW_PREP" if go else "NO_GO_V27G_ASNORM_KEEP_V5",
        "decision": "GO_TO_V27G_A_BLIND_SHADOW_PREP" if go else "NO_GO_V27G_ASNORM_KEEP_V5",
        "created_at": utc_now(),
        "external_only": True,
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "formal_submission_modified": False,
        "config": artifact(CONFIG),
        "protocol_freeze_receipt": artifact(V27G_ROOT / "protocol_freeze_receipt.json"),
        "raw_receipt": artifact(raw_receipt_path),
        "raw_jsonl": raw_receipt["raw_jsonl"],
        "evaluated_rows": {"path": str(evaluated_path), "sha256": eval_sha, "rows": len(evaluated)},
        "failure_rows": {"path": str(failure_path), "sha256": failure_sha, "rows": len(failures)},
        "fixed_cohort": config["fixed_cohort"],
        "scoring": config["scoring"],
        "metrics": metrics,
        "gates": {**gates, "decision_gate": go},
        "runtime": raw_receipt.get("runtime", {}),
        "notes": ["Raw score statistics were sealed before external recipe metadata was joined.", "No Dataset A, ASR, waveform synthesis, or formal submission path was used.", "V5 remains unchanged."],
    }
    atomic_json(receipt_path, receipt, refuse_existing=True)
    lines = [
        "# XH-202615 V27g 对称 AS-Norm CAM++ 外部门禁报告",
        "",
        "日期：2026-08-10  ",
        "候选：`V27g_external_campp_asnorm`  ",
        "默认提交：仍为 `run_final.ps1 -Profile v5_post_block`",
        "",
        "## 结论",
        "",
        "```text",
        receipt["status"],
        "```",
        "",
        "V27g 在固定 16 个 train-only CAM++ cohort 上使用预注册的对称 AS-Norm："
        "enrollment 侧与 command 侧分别计算 cohort 均值/总体标准差，标准差下限为 0.01。"
        "所有阈值在推理前固定，未访问 Dataset A。",
        "",
        "## 指标",
        "",
        "| 指标 | 结果 | 门禁 |",
        "| --- | ---: | --- |",
        f"| target-only AS-Norm presence rate | {metrics['target_only']['asnorm_presence_rate']:.6f} | >= 0.95 |",
        f"| target-absent AS-Norm 非空率 | {metrics['target_absent']['asnorm_nonempty_rate']:.6f} | <= 0.01 |",
        f"| target-present identity margin 区分率 | {metrics['target_present']['identity_margin_accuracy']:.6f} | >= 0.90 |",
        f"| target-present mean AS-Norm gap | {metrics['target_present']['mean_identity_gap']:.6f} | >= 0.50 |",
        f"| cluster bootstrap p | {metrics['cluster_bootstrap']['p_value_gap_le_zero']:.6f} | < 0.05 |",
        f"| cluster bootstrap 95% CI | [{metrics['cluster_bootstrap']['ci95']['lower']:.6f}, {metrics['cluster_bootstrap']['ci95']['upper']:.6f}] | 下界 > 0 |",
        f"| deterministic exact | {metrics['deterministic_exact']} | 必须为 true |",
        "",
        "## 逐条证据",
        "",
        f"- 评估：`{evaluated_path}`，共 `{len(evaluated)}` 条。",
        f"- 失败清单：`{failure_path}`，共 `{len(failures)}` 条。",
        "- raw 不含 condition、target、speaker、reference 或 label 字段。",
        "",
        "V27g 失败则保持 V5，不进入 Dataset A shadow，也不继续增加通用 ASR 候选。",
        "",
        f"- 权威 receipt：`{receipt_path}`",
        f"- raw receipt：`{raw_receipt_path}`",
        f"- protocol：`{V27G_ROOT / 'protocol_freeze_receipt.json'}`",
    ]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": receipt["status"], "gates": receipt["gates"], "receipt": str(receipt_path), "report": str(report_path)}, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze")
    smoke_parser = sub.add_parser("smoke")
    smoke_parser.add_argument("--device", default="cuda")
    raw_parser = sub.add_parser("raw")
    raw_parser.add_argument("--device", default="cuda")
    raw_parser.add_argument("--batch-size", type=int, default=32)
    evaluate_parser = sub.add_parser("evaluate")
    evaluate_parser.add_argument("--bootstrap-seed", type=int, default=20260810)
    evaluate_parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "freeze":
        freeze(args)
    elif args.command == "smoke":
        smoke(args)
    elif args.command == "raw":
        raw(args)
    elif args.command == "evaluate":
        evaluate(args)


if __name__ == "__main__":
    main()
