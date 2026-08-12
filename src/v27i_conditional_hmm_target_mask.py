"""V27i external-only enrollment-conditioned HMM target-mask preflight.

The raw evidence is frozen CAM++ window scoring.  A fixed two-state
Viterbi smoother is evaluated on a newly materialized external test that is
source-disjoint from V27g and V27h.  This is a target-mask preflight only; it
does not synthesize waveforms, run ASR, or touch the submission path.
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
from .v25b_phase1_data import AudioStore
from .v25b_phase1_data import read_recipes
from .v27e_external_campp_sliding_target_evidence import atomic_json
from .v27e_external_campp_sliding_target_evidence import cluster_bootstrap
from .v27e_external_campp_sliding_target_evidence import memory_snapshot
from .v27e_external_campp_sliding_target_evidence import sha256_file
from .v27h_external_fpr_calibrated_asnorm import artifact
from .v27h_external_fpr_calibrated_asnorm import blocked_keys
from .v27h_external_fpr_calibrated_asnorm import canonical_jsonl
from .v27h_external_fpr_calibrated_asnorm import embedding_stats
from .v27h_external_fpr_calibrated_asnorm import generate_disjoint_test_recipes
from .v27h_external_fpr_calibrated_asnorm import load_base_embeddings
from .v27h_external_fpr_calibrated_asnorm import materialize_split
from .v27h_external_fpr_calibrated_asnorm import read_json
from .v27h_external_fpr_calibrated_asnorm import read_jsonl
from .v27h_external_fpr_calibrated_asnorm import asnorm_score


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "v27i_conditional_hmm_target_mask_protocol.json"
V27I_ROOT = Path(r"D:\XH-202615_V27i_conditional_hmm_target_mask")
SOURCE_ROOT = Path(r"D:\XH-202615_V25b_external_data\phase1")
V27C_ROOT = Path(r"D:\XH-202615_V27c_external_pse")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_config() -> dict[str, Any]:
    value = read_json(CONFIG)
    if value.get("protocol_id") != "XH-202615-V27i-conditional-hmm-target-mask-v1":
        raise RuntimeError("unexpected V27i protocol id")
    return value


def resolve_config_path(value: str) -> Path:
    path = Path(value)
    return (ROOT / path).resolve() if not path.is_absolute() else path.resolve()


def validate_boundary(config: dict[str, Any]) -> None:
    boundary = config["dataset_boundary"]
    checks = [
        (resolve_config_path(boundary["speaker_split_manifest"]), boundary["speaker_split_manifest_sha256"]),
        (Path(boundary["blocked_v27g_recipe"]), boundary["blocked_v27g_recipe_sha256"]),
        (Path(boundary["blocked_v27h_recipe"]), boundary["blocked_v27h_recipe_sha256"]),
        (V27C_ROOT / "embeddings.npz", config["base_embeddings"]["array_sha256"]),
        (V27C_ROOT / "embeddings_manifest.json", config["base_embeddings"]["manifest_sha256"]),
    ]
    for path, expected in checks:
        if sha256_file(path) != str(expected).upper():
            raise RuntimeError(f"V27i boundary hash mismatch: {path}")
    source = SOURCE_ROOT.resolve()
    if "dataseta" in {part.lower() for part in source.parts}:
        raise RuntimeError(f"Dataset A path is forbidden: {source}")
    if not (source / "source_audio" / "aishell3_slr93").is_dir():
        raise FileNotFoundError(source / "source_audio" / "aishell3_slr93")


def freeze(args: argparse.Namespace) -> None:
    config = load_config()
    validate_boundary(config)
    if V27I_ROOT.exists() and any(V27I_ROOT.iterdir()):
        raise FileExistsError(f"refusing to overwrite V27i root: {V27I_ROOT}")
    boundary = config["dataset_boundary"]
    blocked = blocked_keys(Path(boundary["blocked_v27g_recipe"])) | blocked_keys(Path(boundary["blocked_v27h_recipe"]))
    recipes = generate_disjoint_test_recipes(config, blocked)
    cohort_speakers = {key.split("/", 3)[2] for key in config["fixed_cohort"]["keys"]}
    test_speakers = {
        str(payload["speaker_id"])
        for recipe in recipes
        for field in ("target", "enrollment", "wrong_enrollment", "non_target")
        if (payload := recipe.get(field)) is not None
    }
    if cohort_speakers & test_speakers:
        raise RuntimeError(f"V27i test speaker overlaps fixed cohort: {sorted(cohort_speakers & test_speakers)}")
    V27I_ROOT.mkdir(parents=True, exist_ok=True)
    (V27I_ROOT / "recipes").mkdir(parents=True, exist_ok=True)
    (V27I_ROOT / "manifests").mkdir(parents=True, exist_ok=True)
    canonical_jsonl(V27I_ROOT / "recipes" / "test.jsonl", recipes, refuse_existing=True)
    store = AudioStore(SOURCE_ROOT, cache_bytes=256 * 1024 * 1024)
    materialized = materialize_split("test", recipes, store, V27I_ROOT)
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v27i_conditional_hmm_target_mask_protocol_freeze",
        "status": "FROZEN_EXTERNAL_HMM_TARGET_MASK_PROTOCOL",
        "created_at": utc_now(),
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "formal_submission_modified": False,
        "config": artifact(CONFIG),
        "source_root": str(SOURCE_ROOT),
        "blocked_v27g_recipe": artifact(Path(boundary["blocked_v27g_recipe"]), rows=len(read_recipes(Path(boundary["blocked_v27g_recipe"]))),),
        "blocked_v27h_recipe": artifact(Path(boundary["blocked_v27h_recipe"]), rows=len(read_recipes(Path(boundary["blocked_v27h_recipe"]))),),
        "new_test_recipe": artifact(V27I_ROOT / "recipes" / "test.jsonl", rows=len(recipes)),
        "blocked_payload_keys": len(blocked),
        "new_test_payload_path_overlap": 0,
        "new_test_speaker_count": len(test_speakers),
        "fixed_cohort": {"keys": config["fixed_cohort"]["keys"], "count": len(config["fixed_cohort"]["keys"])},
        "materialized": {
            "window_manifest": artifact(materialized["window_path"], rows=len(materialized["window_rows"])),
            "inference_key": artifact(materialized["case_path"], rows=len(materialized["case_rows"])),
            "mixture_source_manifest": artifact(materialized["source_path"], rows=len(materialized["source_rows"])),
        },
        "windowing": config["windowing"],
        "scoring": config["scoring"],
        "hmm": config["hmm"],
        "threshold_search": False,
        "labels_joined": False,
        "notes": [
            "The new test uses fixed seed 20260814 and is source-path disjoint from both V27g and V27h test recipes.",
            "HMM parameters are fixed before CAM++ inference and are not fitted on external outcomes.",
            "No Dataset A, ASR, waveform extraction, or formal submission path was used.",
        ],
    }
    atomic_json(V27I_ROOT / "protocol_freeze_receipt.json", receipt, refuse_existing=True)
    print(json.dumps({"status": receipt["status"], "test_cases": len(recipes), "payload_overlap": 0, "receipt": str(V27I_ROOT / "protocol_freeze_receipt.json")}, ensure_ascii=False, indent=2))


def smoke(args: argparse.Namespace) -> None:
    config = load_config()
    validate_boundary(config)
    freeze_path = V27I_ROOT / "protocol_freeze_receipt.json"
    output = V27I_ROOT / "smoke" / "hmm_smoke_receipt.json"
    if not freeze_path.is_file():
        raise FileNotFoundError("V27i freeze must complete before smoke")
    if output.exists():
        raise FileExistsError(output)
    import torch

    paths = [Path(row["path"]) for row in read_jsonl(V27I_ROOT / "manifests" / "test_window_manifest.jsonl")[:4]]
    scorer = FunASRBatchSpeakerScorer(model="cam++", device=args.device, batch_input=True)
    first = scorer.embed_many(paths)
    scorer.cache.clear()
    second = scorer.embed_many(paths)
    diffs = []
    for path in paths:
        left = first[str(path.resolve())].detach().cpu().numpy()
        right = second[str(path.resolve())].detach().cpu().numpy()
        diffs.append(float(np.max(np.abs(left - right))))
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v27i_conditional_hmm_target_mask_smoke",
        "status": "SMOKE_PASS" if diffs and max(diffs) == 0.0 and torch.cuda.is_available() else "SMOKE_FAIL",
        "created_at": utc_now(),
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "formal_submission_modified": False,
        "window_count": len(paths),
        "exact_repeat": bool(diffs and max(diffs) == 0.0),
        "max_abs_embedding_diff": max(diffs) if diffs else None,
        "torch_cuda": bool(torch.cuda.is_available()),
        "batch_details": scorer.last_batch_details,
    }
    atomic_json(output, receipt, refuse_existing=True)
    if receipt["status"] != "SMOKE_PASS":
        raise RuntimeError(json.dumps(receipt, ensure_ascii=False))
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


def write_embedding_archive(path: Path, manifest_path: Path, embeddings: dict[str, np.ndarray], keys: list[str]) -> None:
    matrix = np.stack([np.asarray(embeddings[key], dtype=np.float32) for key in keys], axis=0)
    partial = path.with_name(f".{path.name}.{os.getpid()}.partial.npz")
    np.savez_compressed(partial, embeddings=matrix)
    os.replace(partial, path)
    atomic_json(
        manifest_path,
        {
            "schema_version": 1,
            "artifact_type": "v27i_enrollment_embedding_subset",
            "keys": keys,
            "dimension": int(matrix.shape[1]),
            "array_sha256": sha256_file(path),
            "dataset_a_accessed": False,
        },
        refuse_existing=True,
    )


def raw(args: argparse.Namespace) -> None:
    config = load_config()
    validate_boundary(config)
    freeze_path = V27I_ROOT / "protocol_freeze_receipt.json"
    smoke_path = V27I_ROOT / "smoke" / "hmm_smoke_receipt.json"
    if not freeze_path.is_file() or read_json(smoke_path).get("status") != "SMOKE_PASS":
        raise FileNotFoundError("V27i freeze and smoke must pass before raw")
    raw_root = V27I_ROOT / "raw"
    raw_path = raw_root / "hmm_raw.jsonl"
    receipt_path = raw_root / "hmm_raw_receipt.json"
    embedding_path = raw_root / "enrollment_embeddings.npz"
    embedding_manifest_path = raw_root / "enrollment_embeddings_manifest.json"
    if any(path.exists() for path in (raw_path, receipt_path, embedding_path, embedding_manifest_path)):
        raise FileExistsError("refusing to overwrite V27i raw artifacts")
    import psutil
    import torch

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["MODELSCOPE_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    recipes = read_recipes(V27I_ROOT / "recipes" / "test.jsonl")
    windows = read_jsonl(V27I_ROOT / "manifests" / "test_window_manifest.jsonl")
    inference_key = {str(row["case_id"]): row for row in read_jsonl(V27I_ROOT / "manifests" / "test_inference_key.jsonl")}
    embeddings = load_base_embeddings()
    required_keys = sorted({str(row[field]) for row in inference_key.values() for field in ("correct_embedding_key", "wrong_embedding_key")})
    missing = [key for key in required_keys if key not in embeddings]
    model_started = time.perf_counter()
    scorer = FunASRBatchSpeakerScorer(model="cam++", device=args.device, batch_input=True)
    model_load_seconds = time.perf_counter() - model_started
    embedding_batches: list[dict[str, Any]] = []
    if missing:
        store = AudioStore(SOURCE_ROOT, cache_bytes=256 * 1024 * 1024)
        for offset in range(0, len(missing), int(args.batch_size)):
            keys = missing[offset : offset + int(args.batch_size)]
            paths = [store.path(key.split("::", 1)[0], key.split("::", 1)[1]) for key in keys]
            started = time.perf_counter()
            values = scorer.embed_many(paths)
            embedding_batches.append({"offset": offset, "count": len(paths), "elapsed_s": round(time.perf_counter() - started, 6), **scorer.last_batch_details})
            for key, path in zip(keys, paths, strict=True):
                value = values[str(path.resolve())].detach().cpu().numpy().astype(np.float32, copy=False)
                embeddings[key] = value / max(float(np.linalg.norm(value)), 1e-8)
    cohort = np.stack([embeddings[key] for key in config["fixed_cohort"]["keys"]], axis=0)
    enrollment_stats = {
        case_id: {
            "correct": embedding_stats(embeddings[str(row["correct_embedding_key"])], cohort),
            "wrong": embedding_stats(embeddings[str(row["wrong_embedding_key"])], cohort),
        }
        for case_id, row in inference_key.items()
    }
    raw_rows: list[dict[str, Any]] = []
    window_batches: list[dict[str, Any]] = []
    paths = [Path(row["path"]) for row in windows]
    started_all = time.perf_counter()
    for offset in range(0, len(paths), int(args.batch_size)):
        chunk_rows = windows[offset : offset + int(args.batch_size)]
        chunk = [Path(row["path"]) for row in chunk_rows]
        started = time.perf_counter()
        values = scorer.embed_many(chunk)
        window_batches.append({"offset": offset, "count": len(chunk), "elapsed_s": round(time.perf_counter() - started, 6), **scorer.last_batch_details})
        for window, path in zip(chunk_rows, chunk, strict=True):
            current = values[str(path.resolve())].detach().cpu().numpy().astype(np.float32, copy=False)
            case_id = str(window["case_id"])
            current_stats = embedding_stats(current, cohort)
            refs = enrollment_stats[case_id]
            key_row = inference_key[case_id]
            raw_rows.append(
                {
                    "schema_version": 1,
                    "row_id": f"{case_id}/window_{int(window['window_index']):03d}",
                    "case_id": case_id,
                    "window_index": int(window["window_index"]),
                    "start_s": float(window["start_s"]),
                    "end_s": float(window["end_s"]),
                    "correct_score": float(np.dot(current, embeddings[str(key_row["correct_embedding_key"])])),
                    "wrong_score": float(np.dot(current, embeddings[str(key_row["wrong_embedding_key"])])),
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
        print(f"V27i HMM target-mask raw progress {min(offset + len(chunk), len(paths))}/{len(paths)}", flush=True)
    forbidden = {"condition", "target_present", "speaker_id", "recipe_id", "reference", "label", "target", "enrollment"}
    if not raw_rows or forbidden & set(raw_rows[0]):
        raise RuntimeError("V27i raw schema contains evaluation fields")
    raw_sha = canonical_jsonl(raw_path, raw_rows, refuse_existing=True)
    write_embedding_archive(embedding_path, embedding_manifest_path, embeddings, required_keys)
    process = psutil.Process(os.getpid())
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v27i_conditional_hmm_target_mask_raw",
        "status": "RAW_TEST_SEALED",
        "created_at": utc_now(),
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "formal_submission_modified": False,
        "config": artifact(CONFIG),
        "protocol_freeze_receipt": artifact(freeze_path),
        "window_manifest": artifact(V27I_ROOT / "manifests" / "test_window_manifest.jsonl", rows=len(windows)),
        "inference_key": artifact(V27I_ROOT / "manifests" / "test_inference_key.jsonl", rows=len(inference_key)),
        "raw_jsonl": {"path": str(raw_path), "sha256": raw_sha, "rows": len(raw_rows)},
        "enrollment_embeddings": {"array": artifact(embedding_path), "manifest": artifact(embedding_manifest_path, rows=len(required_keys)), "new_keys": len(missing)},
        "raw_schema": {"forbidden_evaluation_fields_absent": True, "fields": list(raw_rows[0].keys())},
        "model": {"backend": "funasr_campp", "model": config["base_embeddings"]["model"], "revision": config["base_embeddings"]["revision"], "batch_size": int(args.batch_size)},
        "runtime": {"python": sys.executable, "model_load_seconds": round(model_load_seconds, 6), "window_count": len(paths), "raw_rows": len(raw_rows), "inference_seconds": round(time.perf_counter() - started_all, 6), "embedding_batches": embedding_batches, "window_batches": window_batches, "memory": memory_snapshot(process, torch)},
        "deterministic": {"smoke_exact_repeat": bool(read_json(smoke_path).get("exact_repeat")), "max_abs_embedding_diff": read_json(smoke_path).get("max_abs_embedding_diff")},
        "labels_joined": False,
        "notes": ["Raw score rows contain no conditions, references, or labels.", "HMM parameters were frozen before raw inference.", "No Dataset A, ASR, waveform synthesis, or formal submission path was used."],
    }
    atomic_json(receipt_path, receipt, refuse_existing=True)
    print(json.dumps({"status": receipt["status"], "rows": len(raw_rows), "sha256": raw_sha, "receipt": str(receipt_path)}, ensure_ascii=False, indent=2))


def viterbi(scores: list[float], hmm: dict[str, Any], raw_scores: list[float], raw_floor: float) -> dict[str, Any]:
    stay = float(hmm["transition_stay_probability"])
    switch = float(hmm["transition_switch_probability"])
    if not (0.0 < stay < 1.0 and 0.0 < switch < 1.0 and abs(stay + switch - 1.0) < 1e-9):
        raise RuntimeError("invalid fixed HMM transition probabilities")
    emissions = []
    for score, raw_score in zip(scores, raw_scores, strict=True):
        llr = float(np.clip(score, -6.0, 6.0))
        if raw_score < raw_floor:
            llr = -6.0
        emissions.append(np.asarray([-0.5 * llr, 0.5 * llr], dtype=np.float64))
    if not emissions:
        raise RuntimeError("empty HMM sequence")
    log_transition = np.log(np.asarray([[stay, switch], [switch, stay]], dtype=np.float64))
    log_initial = np.log(np.asarray(hmm["initial_state_probability"], dtype=np.float64))
    delta = np.empty((len(emissions), 2), dtype=np.float64)
    back = np.zeros((len(emissions), 2), dtype=np.int64)
    delta[0] = log_initial + emissions[0]
    for index in range(1, len(emissions)):
        values = delta[index - 1][:, None] + log_transition
        back[index] = np.argmax(values, axis=0)
        delta[index] = emissions[index] + values[back[index], np.arange(2)]
    path = np.zeros(len(emissions), dtype=np.int64)
    path[-1] = int(np.argmax(delta[-1]))
    for index in range(len(path) - 1, 0, -1):
        path[index - 1] = back[index, path[index]]
    active = path == 1
    runs: list[int] = []
    current = 0
    for value in active:
        if value:
            current += 1
        elif current:
            runs.append(current)
            current = 0
    if current:
        runs.append(current)
    active_scores = [score for score, is_active in zip(scores, active, strict=True) if is_active]
    return {
        "path": path.tolist(),
        "target_windows": int(np.sum(active)),
        "target_ratio": float(np.mean(active)),
        "longest_target_run": max(runs) if runs else 0,
        "active_score_mean": float(np.mean(active_scores)) if active_scores else None,
        "viterbi_score": float(np.max(delta[-1])),
    }


def evaluate(args: argparse.Namespace) -> None:
    config = load_config()
    validate_boundary(config)
    raw_receipt_path = V27I_ROOT / "raw" / "hmm_raw_receipt.json"
    if not raw_receipt_path.is_file():
        raise FileNotFoundError("V27i raw receipt missing")
    eval_root = V27I_ROOT / "evaluation"
    evaluated_path = eval_root / "evaluated_rows.jsonl"
    failure_path = eval_root / "failure_rows.jsonl"
    receipt_path = ROOT / "outputs" / "v27_campaign" / "v27i_conditional_hmm_target_mask_receipt.json"
    report_path = ROOT / "docs" / "v27i_conditional_hmm_target_mask_report_2026-08-10.md"
    if any(path.exists() for path in (evaluated_path, failure_path, receipt_path, report_path)):
        raise FileExistsError("refusing to overwrite V27i evaluation artifacts")
    raw_receipt = read_json(raw_receipt_path)
    raw_path = Path(raw_receipt["raw_jsonl"]["path"])
    if sha256_file(raw_path) != str(raw_receipt["raw_jsonl"]["sha256"]).upper():
        raise RuntimeError("V27i raw SHA256 mismatch")
    recipes = read_recipes(V27I_ROOT / "recipes" / "test.jsonl")
    by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(raw_path):
        by_case[str(row["case_id"])].append(row)
    hmm = config["hmm"]
    scoring = config["scoring"]
    evaluated: list[dict[str, Any]] = []
    for index, recipe in enumerate(recipes):
        case_id = f"test_case_{index:04d}"
        rows = sorted(by_case.get(case_id, []), key=lambda row: int(row["window_index"]))
        if not rows:
            raise RuntimeError(f"missing V27i rows for {case_id}")
        correct_scores = [asnorm_score(row, "correct", float(scoring["std_floor"])) for row in rows]
        wrong_scores = [asnorm_score(row, "wrong", float(scoring["std_floor"])) for row in rows]
        correct_raw = [float(row["correct_score"]) for row in rows]
        wrong_raw = [float(row["wrong_score"]) for row in rows]
        correct_mask = viterbi(correct_scores, hmm, correct_raw, float(scoring["raw_score_floor"]))
        wrong_mask = viterbi(wrong_scores, hmm, wrong_raw, float(scoring["raw_score_floor"]))
        correct_presence = bool(
            correct_mask["target_windows"] >= int(hmm["min_target_windows"])
            and correct_mask["target_ratio"] >= float(hmm["min_target_ratio"])
            and correct_mask["longest_target_run"] >= int(hmm["min_longest_target_run"])
        )
        wrong_presence = bool(
            wrong_mask["target_windows"] >= int(hmm["min_target_windows"])
            and wrong_mask["target_ratio"] >= float(hmm["min_target_ratio"])
            and wrong_mask["longest_target_run"] >= int(hmm["min_longest_target_run"])
        )
        identity_gap = float(correct_mask["target_ratio"] - wrong_mask["target_ratio"])
        identity_score_gap = float(correct_mask["viterbi_score"] - wrong_mask["viterbi_score"])
        identity_pass = bool(identity_gap >= float(hmm["identity_ratio_margin"]) and correct_presence)
        evaluated.append(
            {
                "case_id": case_id,
                "recipe_id": str(recipe["recipe_id"]),
                "condition": str(recipe["condition"]),
                "target_present": bool(recipe["target_present"]),
                "speaker_id": str(recipe["target"]["speaker_id"]) if recipe.get("target") else "",
                "overlap_percent": int(recipe.get("overlap_percent") or 0),
                "snr_db": recipe.get("snr_db"),
                "sir_db": recipe.get("sir_db"),
                "window_count": len(rows),
                "correct_target_windows": correct_mask["target_windows"],
                "correct_target_ratio": correct_mask["target_ratio"],
                "correct_longest_target_run": correct_mask["longest_target_run"],
                "correct_active_score_mean": correct_mask["active_score_mean"],
                "wrong_target_windows": wrong_mask["target_windows"],
                "wrong_target_ratio": wrong_mask["target_ratio"],
                "wrong_longest_target_run": wrong_mask["longest_target_run"],
                "wrong_active_score_mean": wrong_mask["active_score_mean"],
                "correct_presence": correct_presence,
                "wrong_presence": wrong_presence,
                "identity_ratio_gap": identity_gap,
                "identity_viterbi_score_gap": identity_score_gap,
                "identity_margin_threshold": float(hmm["identity_ratio_margin"]),
                "identity_margin_pass": identity_pass,
                "hmm_parameters_fixed": True,
            }
        )
    target_only = [row for row in evaluated if row["condition"] == "target_only"]
    target_present = [row for row in evaluated if row["target_present"]]
    target_absent = [row for row in evaluated if not row["target_present"]]
    bootstrap = cluster_bootstrap([{"cluster": row["speaker_id"], "gap": row["identity_ratio_gap"]} for row in target_present], int(args.bootstrap_seed), int(args.bootstrap_replicates))
    metrics = {
        "rows": {"all": len(evaluated), "target_only": len(target_only), "target_present": len(target_present), "target_absent": len(target_absent)},
        "target_only": {"presence_rate": float(np.mean([row["correct_presence"] for row in target_only])) if target_only else 0.0},
        "target_present": {"identity_accuracy": float(np.mean([row["identity_margin_pass"] for row in target_present])) if target_present else 0.0, "mean_identity_ratio_gap": float(np.mean([row["identity_ratio_gap"] for row in target_present])) if target_present else None, "mean_identity_viterbi_score_gap": float(np.mean([row["identity_viterbi_score_gap"] for row in target_present])) if target_present else None},
        "target_absent": {"nonempty_rate": float(np.mean([row["correct_presence"] for row in target_absent])) if target_absent else 1.0},
        "cluster_bootstrap": bootstrap,
        "deterministic_exact": bool(raw_receipt.get("deterministic", {}).get("smoke_exact_repeat")),
        "source_hashes_match": True,
        "source_path_disjoint_from_v27g_v27h": bool(read_json(V27I_ROOT / "protocol_freeze_receipt.json").get("new_test_payload_path_overlap") == 0),
    }
    gates = {
        "target_only_presence_rate_ge_0_95": metrics["target_only"]["presence_rate"] >= float(config["gates"]["target_only_presence_rate_min"]),
        "target_absent_nonempty_rate_le_0_01": metrics["target_absent"]["nonempty_rate"] <= float(config["gates"]["target_absent_nonempty_rate_max"]),
        "target_present_identity_accuracy_ge_0_90": metrics["target_present"]["identity_accuracy"] >= float(config["gates"]["target_present_identity_accuracy_min"]),
        "target_present_identity_gap_ge_0_05": float(metrics["target_present"]["mean_identity_ratio_gap"] or -1.0) >= float(config["gates"]["target_present_identity_gap_min"]),
        "cluster_bootstrap_p_lt_0_05": float(bootstrap["p_value_gap_le_zero"]) < float(config["gates"]["cluster_bootstrap_p_max"]),
        "deterministic_exact": metrics["deterministic_exact"],
        "source_hashes_match": metrics["source_hashes_match"],
        "source_path_disjoint_from_v27g_v27h": metrics["source_path_disjoint_from_v27g_v27h"],
    }
    failures = []
    for row in evaluated:
        reasons = []
        if row["target_present"] and not row["identity_margin_pass"]:
            reasons.append("hmm_identity_margin_failure")
        if not row["target_present"] and row["correct_presence"]:
            reasons.append("hmm_target_absent_false_positive")
        if reasons:
            failures.append({**row, "failure_reasons": reasons})
    evaluated_sha = canonical_jsonl(evaluated_path, evaluated, refuse_existing=True)
    failure_sha = canonical_jsonl(failure_path, failures, refuse_existing=True)
    go = bool(all(gates.values()))
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v27i_conditional_hmm_target_mask_gate",
        "candidate_id": "V27i_conditional_hmm_target_mask",
        "status": "GO_TO_CONDITIONAL_TSE_A_BLIND_SHADOW_PREP" if go else "NO_GO_V27I_HMM_TARGET_MASK_KEEP_V5",
        "decision": "GO_TO_CONDITIONAL_TSE_A_BLIND_SHADOW_PREP" if go else "NO_GO_V27I_HMM_TARGET_MASK_KEEP_V5",
        "created_at": utc_now(),
        "external_only": True,
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "formal_submission_modified": False,
        "config": artifact(CONFIG),
        "protocol_freeze_receipt": artifact(V27I_ROOT / "protocol_freeze_receipt.json"),
        "raw_receipt": artifact(raw_receipt_path),
        "raw_jsonl": raw_receipt["raw_jsonl"],
        "evaluated_rows": {"path": str(evaluated_path), "sha256": evaluated_sha, "rows": len(evaluated)},
        "failure_rows": {"path": str(failure_path), "sha256": failure_sha, "rows": len(failures)},
        "fixed_cohort": config["fixed_cohort"],
        "scoring": config["scoring"],
        "hmm": config["hmm"],
        "metrics": metrics,
        "gates": {**gates, "decision_gate": go},
        "runtime": raw_receipt.get("runtime", {}),
        "notes": ["The HMM parameters were sealed before raw inference and were not fitted on any external outcome.", "This is a target-mask identity preflight, not a TSE waveform or ASR result.", "No Dataset A, ASR, or formal submission path was used; V5 remains unchanged."],
    }
    atomic_json(receipt_path, receipt, refuse_existing=True)
    ci = metrics["cluster_bootstrap"]["ci95"]
    report_lines = [
        "# XH-202615 V27i 条件式 HMM/Viterbi Target Mask 外部门禁报告",
        "",
        f"日期：{utc_now()}",
        "候选：`V27i_conditional_hmm_target_mask`",
        "正式提交保持：`run_final.ps1 -Profile v5_post_block`",
        "",
        "## 结论",
        "",
        "```text",
        receipt["status"],
        "```",
        "",
        "V27i 只验证固定参数的 enrollment-conditioned CAM++ 窗口证据经 HMM/Viterbi 平滑后的目标轨因果性。新 test 同时避开 V27g 和 V27h 的 payload 路径；没有运行 ASR、没有合成增强音频，也没有访问 Dataset A。",
        "",
        "## 指标",
        "",
        "| 指标 | 结果 | 门禁 |",
        "| --- | ---: | --- |",
        f"| target-only presence rate | {metrics['target_only']['presence_rate']:.6f} | >= 0.95 |",
        f"| target-absent nonempty rate | {metrics['target_absent']['nonempty_rate']:.6f} | <= 0.01 |",
        f"| target-present identity accuracy | {metrics['target_present']['identity_accuracy']:.6f} | >= 0.90 |",
        f"| target-present mean ratio gap | {metrics['target_present']['mean_identity_ratio_gap']:.6f} | >= 0.05 |",
        f"| cluster bootstrap p | {metrics['cluster_bootstrap']['p_value_gap_le_zero']:.6f} | < 0.05 |",
        f"| cluster bootstrap 95% CI | [{ci['lower']:.6f}, {ci['upper']:.6f}] | lower > 0 |",
        f"| deterministic exact | {metrics['deterministic_exact']} | true |",
        f"| source path disjoint | {metrics['source_path_disjoint_from_v27g_v27h']} | true |",
        "",
        "## 证据",
        "",
        f"- receipt：`{receipt_path}`",
        f"- protocol freeze：`{V27I_ROOT / 'protocol_freeze_receipt.json'}`",
        f"- raw receipt：`{raw_receipt_path}`",
        f"- evaluated rows：`{evaluated_path}`，共 `{len(evaluated)}` 条",
        f"- failure rows：`{failure_path}`，共 `{len(failures)}` 条",
        "",
        "若门禁失败，停止继续增加通用 ASR、普通分离或阈值变体；若门禁通过，也只进入条件式 TSE 的 A shadow 准备，不改变 V5 默认提交。",
    ]
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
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
    evaluate_parser.add_argument("--bootstrap-seed", type=int, default=20260814)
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
