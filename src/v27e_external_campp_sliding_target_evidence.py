"""V27e external-only CAM++ sliding-window target-speaker evidence audit.

The protocol deliberately stops before waveform synthesis and ASR.  It asks a
narrow causal question: can a frozen CAM++ enrollment distinguish target
windows from an unrelated enrollment and from target-absent mixtures?  Raw
rows contain only opaque case/window identifiers and scores.  External recipe
metadata is joined only by the independent evaluator after raw sealing.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any

import numpy as np

from .batched_speaker import FunASRBatchSpeakerScorer


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "v27e_external_campp_sliding_target_evidence_protocol.json"
V27D_ROOT = Path(r"D:\XH-202615_V27d_phase_consistent_pse")
V27C_ROOT = Path(r"D:\XH-202615_V27c_external_pse")
V27E_ROOT = Path(r"D:\XH-202615_V27e_external_campp_sliding_target_evidence")
SOURCE_RECIPE = V27D_ROOT / "recipes" / "test.jsonl"
SOURCE_MANIFEST = V27D_ROOT / "test_source_manifest.jsonl"
MIXTURE_ROOT = V27D_ROOT / "raw_test" / "mixtures"
SAMPLE_RATE = 16000


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def atomic_json(path: Path, value: Any, *, refuse_existing: bool = False) -> None:
    if refuse_existing and path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def canonical_jsonl(path: Path, rows: list[dict[str, Any]], *, refuse_existing: bool = False) -> str:
    if refuse_existing and path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(canonical_json(row) + "\n")
    os.replace(temporary, path)
    return sha256_file(path)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_config() -> dict[str, Any]:
    value = read_json(CONFIG)
    if value.get("protocol_id") != "XH-202615-V27e-external-campp-sliding-target-evidence-v1":
        raise RuntimeError("unexpected V27e protocol id")
    return value


def artifact(path: Path, *, rows: int | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {"path": str(path), "sha256": sha256_file(path)}
    if rows is not None:
        result["rows"] = rows
    return result


def load_audio(path: Path) -> np.ndarray:
    import soundfile as sf

    audio, sample_rate = sf.read(path, dtype="float32", always_2d=False)
    if int(sample_rate) != SAMPLE_RATE:
        raise RuntimeError(f"unexpected sample rate for {path}: {sample_rate}")
    value = np.asarray(audio, dtype=np.float32)
    if value.ndim == 2:
        value = value.mean(axis=1)
    return np.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)


def write_window(path: Path, audio: np.ndarray) -> None:
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.asarray(audio, dtype=np.float32), SAMPLE_RATE, subtype="PCM_16")


def fixed_window_starts(length: int, window_samples: int, hop_samples: int) -> list[int]:
    if length <= window_samples:
        return [0]
    starts = list(range(0, length - window_samples + 1, hop_samples))
    final_start = length - window_samples
    if starts[-1] != final_start:
        starts.append(final_start)
    return starts


def freeze(args: argparse.Namespace) -> None:
    config = load_config()
    if V27E_ROOT.exists() and any(V27E_ROOT.iterdir()):
        raise FileExistsError(f"refusing to overwrite existing V27e root: {V27E_ROOT}")
    if sha256_file(SOURCE_RECIPE) != config["dataset_boundary"]["source_recipe_sha256"]:
        raise RuntimeError("V27d test recipe SHA256 mismatch")
    if sha256_file(SOURCE_MANIFEST) != config["dataset_boundary"]["source_manifest_sha256"]:
        raise RuntimeError("V27d source manifest SHA256 mismatch")
    recipes = read_jsonl(SOURCE_RECIPE)
    window_samples = round(float(config["windowing"]["window_seconds"]) * SAMPLE_RATE)
    hop_samples = round(float(config["windowing"]["hop_seconds"]) * SAMPLE_RATE)
    if window_samples <= 0 or hop_samples <= 0:
        raise RuntimeError("invalid fixed window configuration")
    V27E_ROOT.mkdir(parents=True, exist_ok=True)
    windows_root = V27E_ROOT / "windows"
    window_rows: list[dict[str, Any]] = []
    case_rows: list[dict[str, Any]] = []
    source_rows: list[dict[str, Any]] = []
    for index, recipe in enumerate(recipes):
        case_id = f"case_{index:04d}"
        recipe_id = str(recipe["recipe_id"])
        mixture_path = MIXTURE_ROOT / f"{recipe_id}.wav"
        if not mixture_path.is_file():
            raise FileNotFoundError(mixture_path)
        audio = load_audio(mixture_path)
        starts = fixed_window_starts(int(audio.size), window_samples, hop_samples)
        case_dir = windows_root / case_id
        for window_index, start in enumerate(starts):
            stop = min(start + window_samples, int(audio.size))
            window = audio[start:stop]
            if window.size < window_samples:
                window = np.pad(window, (0, window_samples - window.size))
            window_path = case_dir / f"window_{window_index:03d}.wav"
            write_window(window_path, window)
            rms = float(np.sqrt(np.mean(np.square(window), dtype=np.float64))) if window.size else 0.0
            peak = float(np.max(np.abs(window))) if window.size else 0.0
            window_rows.append(
                {
                    "case_id": case_id,
                    "window_index": window_index,
                    "start_sample": int(start),
                    "end_sample": int(stop),
                    "start_s": round(start / SAMPLE_RATE, 6),
                    "end_s": round(stop / SAMPLE_RATE, 6),
                    "path": str(window_path),
                    "sha256": sha256_file(window_path),
                    "rms": round(rms, 10),
                    "peak": round(peak, 10),
                }
            )
        source_rows.append(
            {
                "case_id": case_id,
                "mixture_sha256": sha256_file(mixture_path),
                "mixture_samples": int(audio.size),
                "window_count": len(starts),
            }
        )
        enrollment = recipe["enrollment"]
        wrong = recipe["wrong_enrollment"]
        case_rows.append(
            {
                "case_id": case_id,
                "correct_embedding_key": f"{enrollment['dataset_id']}::{enrollment['path']}",
                "wrong_embedding_key": f"{wrong['dataset_id']}::{wrong['path']}",
            }
        )
    window_path = V27E_ROOT / "window_manifest.jsonl"
    case_path = V27E_ROOT / "inference_key.jsonl"
    source_path = V27E_ROOT / "mixture_source_manifest.jsonl"
    canonical_jsonl(window_path, window_rows, refuse_existing=True)
    canonical_jsonl(case_path, case_rows, refuse_existing=True)
    canonical_jsonl(source_path, source_rows, refuse_existing=True)
    protocol_receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v27e_external_sliding_evidence_protocol_freeze",
        "status": "FROZEN_EXTERNAL_WINDOW_PROTOCOL",
        "created_at": utc_now(),
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "formal_submission_modified": False,
        "config": artifact(CONFIG),
        "source_recipe": artifact(SOURCE_RECIPE, rows=len(recipes)),
        "source_manifest": artifact(SOURCE_MANIFEST),
        "base_embeddings": {
            "array": artifact(V27C_ROOT / "embeddings.npz"),
            "manifest": artifact(V27C_ROOT / "embeddings_manifest.json"),
        },
        "mixture_source_manifest": artifact(source_path, rows=len(source_rows)),
        "window_manifest": artifact(window_path, rows=len(window_rows)),
        "inference_key": artifact(case_path, rows=len(case_rows)),
        "windowing": config["windowing"],
        "scoring": config["scoring"],
        "raw_labels_joined": False,
    }
    atomic_json(V27E_ROOT / "protocol_freeze_receipt.json", protocol_receipt, refuse_existing=True)
    print(json.dumps({"status": protocol_receipt["status"], "cases": len(case_rows), "windows": len(window_rows), "receipt": str(V27E_ROOT / "protocol_freeze_receipt.json")}, ensure_ascii=False, indent=2))


def memory_snapshot(process: Any, torch: Any) -> dict[str, Any]:
    value: dict[str, Any] = {"rss_mb": round(process.memory_info().rss / (1024 * 1024), 3)}
    if torch.cuda.is_available():
        value.update(
            {
                "cuda_allocated_mb": round(torch.cuda.memory_allocated() / (1024 * 1024), 3),
                "cuda_reserved_mb": round(torch.cuda.memory_reserved() / (1024 * 1024), 3),
                "cuda_peak_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 3),
                "cuda_peak_reserved_mb": round(torch.cuda.max_memory_reserved() / (1024 * 1024), 3),
            }
        )
    return value


def load_frozen_embeddings() -> dict[str, np.ndarray]:
    manifest = read_json(V27C_ROOT / "embeddings_manifest.json")
    if manifest.get("embedding_count") != 218:
        raise RuntimeError("unexpected frozen embedding count")
    archive = np.load(V27C_ROOT / "embeddings.npz")
    matrix = np.asarray(archive["embeddings"], dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[1] != 192 or matrix.shape[0] != int(manifest["embedding_count"]):
        raise RuntimeError("frozen CAM++ embedding shape mismatch")
    return {str(key): matrix[int(index)] for key, index in manifest["key_to_index"].items()}


def run_scorer_smoke(args: argparse.Namespace) -> None:
    config = load_config()
    freeze_receipt = V27E_ROOT / "protocol_freeze_receipt.json"
    if not freeze_receipt.is_file():
        raise FileNotFoundError("freeze must complete before smoke")
    smoke_path = V27E_ROOT / "smoke" / "campp_sliding_smoke_receipt.json"
    if smoke_path.exists():
        raise FileExistsError(smoke_path)
    import torch

    windows = read_jsonl(V27E_ROOT / "window_manifest.jsonl")[:4]
    paths = [Path(row["path"]) for row in windows]
    scorer = FunASRBatchSpeakerScorer(model="cam++", device=args.device, batch_input=True)
    first = scorer.embed_many(paths)
    scorer.cache.clear()
    second = scorer.embed_many(paths)
    diffs = [float(np.max(np.abs(first[str(path.resolve())].detach().cpu().numpy() - second[str(path.resolve())].detach().cpu().numpy()))) for path in paths]
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v27e_external_campp_sliding_smoke",
        "status": "SMOKE_PASS" if diffs and max(diffs) == 0.0 else "SMOKE_FAIL",
        "created_at": utc_now(),
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "formal_submission_modified": False,
        "window_count": len(paths),
        "max_abs_embedding_diff": max(diffs) if diffs else None,
        "exact_repeat": bool(diffs and max(diffs) == 0.0),
        "batch_details_first": scorer.last_batch_details,
        "torch_cuda": bool(torch.cuda.is_available()),
    }
    atomic_json(smoke_path, receipt, refuse_existing=True)
    if receipt["status"] != "SMOKE_PASS":
        raise RuntimeError(json.dumps(receipt, ensure_ascii=False))
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


def raw(args: argparse.Namespace) -> None:
    config = load_config()
    freeze_receipt_path = V27E_ROOT / "protocol_freeze_receipt.json"
    smoke_path = V27E_ROOT / "smoke" / "campp_sliding_smoke_receipt.json"
    if not freeze_receipt_path.is_file() or not smoke_path.is_file():
        raise FileNotFoundError("V27e freeze and smoke must pass before raw inference")
    smoke = read_json(smoke_path)
    if smoke.get("status") != "SMOKE_PASS":
        raise RuntimeError("V27e CAM++ smoke is not passing")
    raw_root = V27E_ROOT / "raw"
    raw_path = raw_root / "campp_sliding_raw.jsonl"
    raw_receipt_path = raw_root / "campp_sliding_raw_receipt.json"
    if raw_path.exists() or raw_receipt_path.exists():
        raise FileExistsError("refusing to overwrite V27e raw artifacts")
    import psutil
    import torch

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["MODELSCOPE_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    window_rows = read_jsonl(V27E_ROOT / "window_manifest.jsonl")
    inference_keys = read_jsonl(V27E_ROOT / "inference_key.jsonl")
    embeddings = load_frozen_embeddings()
    path_by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in window_rows:
        path_by_case[str(row["case_id"])].append(row)
    model_started = time.perf_counter()
    scorer = FunASRBatchSpeakerScorer(model="cam++", device=args.device, batch_input=True)
    model_load_seconds = time.perf_counter() - model_started
    unique_paths = [Path(row["path"]) for row in window_rows]
    window_embeddings: dict[str, np.ndarray] = {}
    batch_details: list[dict[str, Any]] = []
    infer_started = time.perf_counter()
    for offset in range(0, len(unique_paths), int(args.batch_size)):
        chunk = unique_paths[offset : offset + int(args.batch_size)]
        chunk_started = time.perf_counter()
        values = scorer.embed_many(chunk)
        batch_details.append({"offset": offset, "count": len(chunk), "elapsed_s": round(time.perf_counter() - chunk_started, 6), **scorer.last_batch_details})
        for path in chunk:
            key = str(path.resolve())
            window_embeddings[key] = values[key].detach().cpu().numpy().astype(np.float32, copy=False)
        print(f"V27e CAM++ window progress {min(offset + len(chunk), len(unique_paths))}/{len(unique_paths)}", flush=True)
    process = psutil.Process(os.getpid())
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    raw_rows: list[dict[str, Any]] = []
    key_by_case = {str(row["case_id"]): row for row in inference_keys}
    for case_id in sorted(key_by_case):
        case = key_by_case[case_id]
        windows = sorted(path_by_case[case_id], key=lambda row: int(row["window_index"]))
        for kind, embedding_key in (("correct", case["correct_embedding_key"]), ("wrong", case["wrong_embedding_key"])):
            if embedding_key not in embeddings:
                raise KeyError(f"missing frozen enrollment embedding: {embedding_key}")
            enrollment = embeddings[embedding_key]
            for window in windows:
                window_embedding = window_embeddings[str(Path(window["path"]).resolve())]
                score = float(np.dot(window_embedding, enrollment))
                raw_rows.append(
                    {
                        "schema_version": 1,
                        "row_id": f"{case_id}/window_{int(window['window_index']):03d}/{kind}",
                        "case_id": case_id,
                        "window_index": int(window["window_index"]),
                        "start_s": float(window["start_s"]),
                        "end_s": float(window["end_s"]),
                        "enrollment_kind": kind,
                        "score": round(score, 10),
                        "window_rms": float(window["rms"]),
                        "window_peak": float(window["peak"]),
                        "elapsed_s": 0.0,
                    }
                )
    if any(key in raw_rows[0] for key in ("condition", "target_present", "speaker_id", "recipe_id", "reference", "label")):
        raise RuntimeError("V27e raw row contains forbidden evaluation metadata")
    raw_sha = canonical_jsonl(raw_path, raw_rows, refuse_existing=True)
    raw_receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v27e_external_campp_sliding_raw",
        "status": "RAW_TEST_SEALED",
        "created_at": utc_now(),
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "formal_submission_modified": False,
        "protocol_freeze_receipt": artifact(freeze_receipt_path),
        "raw_jsonl": {"path": str(raw_path), "sha256": raw_sha, "rows": len(raw_rows)},
        "raw_schema": {
            "forbidden_evaluation_fields_absent": True,
            "fields": list(raw_rows[0].keys()),
        },
        "model": {
            "backend": "funasr_campp",
            "model": config["base_embeddings"]["model"],
            "revision": config["base_embeddings"]["revision"],
            "batch_size": int(args.batch_size),
        },
        "window_manifest": artifact(V27E_ROOT / "window_manifest.jsonl", rows=len(window_rows)),
        "inference_key": artifact(V27E_ROOT / "inference_key.jsonl", rows=len(inference_keys)),
        "runtime": {
            "python": sys.executable,
            "model_load_seconds": round(model_load_seconds, 6),
            "embedding_windows": len(unique_paths),
            "raw_rows": len(raw_rows),
            "inference_seconds": round(time.perf_counter() - infer_started, 6),
            "batch_details": batch_details,
            "memory": memory_snapshot(process, torch),
        },
        "deterministic": {"smoke_exact_repeat": bool(smoke.get("exact_repeat")), "max_abs_embedding_diff": smoke.get("max_abs_embedding_diff")},
        "labels_joined": False,
        "notes": [
            "Raw rows contain only opaque case/window IDs, window metadata, enrollment kind, and CAM++ scores.",
            "Recipe conditions and speaker references are not present in the raw JSONL.",
            "No ASR, waveform synthesis, Dataset A, or formal submission path was used.",
        ],
    }
    atomic_json(raw_receipt_path, raw_receipt, refuse_existing=True)
    print(json.dumps({"status": raw_receipt["status"], "rows": len(raw_rows), "sha256": raw_sha, "receipt": str(raw_receipt_path)}, ensure_ascii=False, indent=2))


def summarize(scores: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    values = sorted((float(row["score"]) for row in scores), reverse=True)
    top_k = min(int(config["scoring"]["top_k"]), len(values))
    threshold = float(config["scoring"]["presence_threshold"])
    return {
        "top1": values[0] if values else None,
        "topk_mean": float(np.mean(values[:top_k])) if values else None,
        "presence_count": sum(value >= threshold for value in values),
        "window_count": len(values),
        "top_window_index": int(max(scores, key=lambda row: float(row["score"]))["window_index"]) if scores else None,
    }


def cluster_bootstrap(values: list[dict[str, Any]], seed: int, replicates: int) -> dict[str, Any]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in values:
        grouped[str(row["cluster"])].append(float(row["gap"]))
    clusters = sorted(grouped)
    observed = float(np.mean([float(row["gap"]) for row in values])) if values else None
    if not values or not clusters:
        return {"cluster_count": 0, "replicates": replicates, "seed": seed, "observed_gap": observed, "p_value_gap_le_zero": 1.0, "ci95": {"lower": None, "median": None, "upper": None}}
    rng = np.random.default_rng(seed)
    means: list[float] = []
    for _ in range(replicates):
        picked = rng.choice(clusters, size=len(clusters), replace=True)
        sample = [gap for cluster in picked for gap in grouped[str(cluster)]]
        means.append(float(np.mean(sample)))
    return {
        "cluster_count": len(clusters),
        "replicates": replicates,
        "seed": seed,
        "observed_gap": observed,
        "p_value_gap_le_zero": float(np.mean(np.asarray(means) <= 0.0)),
        "ci95": {"lower": float(np.quantile(means, 0.025)), "median": float(np.quantile(means, 0.5)), "upper": float(np.quantile(means, 0.975))},
    }


def evaluate(args: argparse.Namespace) -> None:
    config = load_config()
    raw_receipt_path = V27E_ROOT / "raw" / "campp_sliding_raw_receipt.json"
    if not raw_receipt_path.is_file():
        raise FileNotFoundError("V27e raw receipt is missing")
    raw_receipt = read_json(raw_receipt_path)
    raw_path = Path(raw_receipt["raw_jsonl"]["path"])
    if sha256_file(raw_path) != str(raw_receipt["raw_jsonl"]["sha256"]).upper():
        raise RuntimeError("V27e raw SHA256 mismatch")
    eval_root = V27E_ROOT / "evaluation"
    evaluated_path = eval_root / "evaluated_rows.jsonl"
    failure_path = eval_root / "failure_rows.jsonl"
    receipt_path = ROOT / "outputs" / "v27_campaign" / "v27e_external_campp_sliding_target_evidence_gate_receipt.json"
    report_path = ROOT / "docs" / "v27e_external_campp_sliding_target_evidence_gate_report_2026-08-10.md"
    if evaluated_path.exists() or failure_path.exists() or receipt_path.exists() or report_path.exists():
        raise FileExistsError("refusing to overwrite V27e evaluation artifacts")
    recipes = read_jsonl(SOURCE_RECIPE)
    raw_rows = read_jsonl(raw_path)
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in raw_rows:
        if set(row) & {"condition", "target_present", "speaker_id", "recipe_id", "reference", "label"}:
            raise RuntimeError("raw row contains evaluation metadata")
        grouped[(str(row["case_id"]), str(row["enrollment_kind"]))].append(row)
    threshold = float(config["scoring"]["presence_threshold"])
    margin_threshold = float(config["scoring"]["identity_margin_threshold"])
    evaluated: list[dict[str, Any]] = []
    for index, recipe in enumerate(recipes):
        case_id = f"case_{index:04d}"
        correct = summarize(grouped[(case_id, "correct")], config)
        wrong = summarize(grouped[(case_id, "wrong")], config)
        gap = float(correct["top1"] - wrong["top1"])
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
                "correct_top1": correct["top1"],
                "wrong_top1": wrong["top1"],
                "top1_gap": gap,
                "correct_topk_mean": correct["topk_mean"],
                "wrong_topk_mean": wrong["topk_mean"],
                "correct_presence_count": correct["presence_count"],
                "wrong_presence_count": wrong["presence_count"],
                "window_count": correct["window_count"],
                "correct_presence": bool(correct["presence_count"] >= int(config["scoring"]["min_presence_windows"])),
                "wrong_presence": bool(wrong["presence_count"] >= int(config["scoring"]["min_presence_windows"])),
                "identity_margin_pass": bool(gap >= margin_threshold),
                "threshold": threshold,
                "margin_threshold": margin_threshold,
            }
        )
    target_only = [row for row in evaluated if row["condition"] == "target_only"]
    target_present = [row for row in evaluated if row["target_present"]]
    target_absent = [row for row in evaluated if not row["target_present"]]
    mixture = [row for row in target_present if row["condition"] != "target_only"]
    bootstrap_rows = [{"cluster": row["speaker_id"], "gap": row["top1_gap"]} for row in target_present]
    bootstrap = cluster_bootstrap(bootstrap_rows, int(args.bootstrap_seed), int(args.bootstrap_replicates))
    target_only_presence_rate = float(np.mean([row["correct_presence"] for row in target_only])) if target_only else 0.0
    target_absent_nonempty_rate = float(np.mean([row["correct_presence"] for row in target_absent])) if target_absent else 1.0
    target_absent_any_enrollment_rate = float(np.mean([row["correct_presence"] or row["wrong_presence"] for row in target_absent])) if target_absent else 1.0
    identity_accuracy = float(np.mean([row["identity_margin_pass"] for row in target_present])) if target_present else 0.0
    metrics = {
        "rows": {"all": len(evaluated), "target_only": len(target_only), "target_present": len(target_present), "mixture": len(mixture), "target_absent": len(target_absent)},
        "target_only": {"correct_presence_rate": target_only_presence_rate, "mean_correct_top1": float(np.mean([row["correct_top1"] for row in target_only])) if target_only else None, "mean_wrong_top1": float(np.mean([row["wrong_top1"] for row in target_only])) if target_only else None},
        "target_present": {"identity_margin_accuracy": identity_accuracy, "mean_gap": float(np.mean([row["top1_gap"] for row in target_present])) if target_present else None, "mean_correct_top1": float(np.mean([row["correct_top1"] for row in target_present])) if target_present else None},
        "mixture": {"rows": len(mixture), "identity_margin_accuracy": float(np.mean([row["identity_margin_pass"] for row in mixture])) if mixture else None, "mean_gap": float(np.mean([row["top1_gap"] for row in mixture])) if mixture else None},
        "target_absent": {"correct_nonempty_rate": target_absent_nonempty_rate, "any_enrollment_nonempty_rate": target_absent_any_enrollment_rate, "wrong_nonempty_rate": float(np.mean([row["wrong_presence"] for row in target_absent])) if target_absent else 1.0},
        "cluster_bootstrap": bootstrap,
        "deterministic_exact": bool(raw_receipt.get("deterministic", {}).get("smoke_exact_repeat")),
        "source_hashes_match": bool(read_json(V27E_ROOT / "protocol_freeze_receipt.json")["source_recipe"]["sha256"] == config["dataset_boundary"]["source_recipe_sha256"]),
    }
    gates = {
        "target_only_presence_rate_ge_0_95": target_only_presence_rate >= float(config["gates"]["target_only_presence_rate_min"]),
        "target_absent_nonempty_rate_le_0_01": target_absent_nonempty_rate <= float(config["gates"]["target_absent_nonempty_rate_max"]),
        "correct_wrong_top1_gap_ge_0_05": float(metrics["target_present"]["mean_gap"] or -1.0) >= float(config["gates"]["correct_wrong_top1_gap_min"]),
        "cluster_bootstrap_p_lt_0_05": float(bootstrap["p_value_gap_le_zero"]) < float(config["gates"]["cluster_bootstrap_p_max"]),
        "target_present_identity_accuracy_ge_0_90": identity_accuracy >= float(config["gates"]["target_present_identity_accuracy_min"]),
        "deterministic_exact": metrics["deterministic_exact"],
        "source_hashes_match": metrics["source_hashes_match"],
    }
    failure_rows = []
    for row in evaluated:
        reasons = []
        if row["target_present"] and not row["identity_margin_pass"]:
            reasons.append("correct_enrollment_not_above_wrong_by_fixed_margin")
        if not row["target_present"] and (row["correct_presence"] or row["wrong_presence"]):
            reasons.append("target_absent_fixed_threshold_false_positive")
        if reasons:
            failure_rows.append({**row, "failure_reasons": reasons})
    eval_sha = canonical_jsonl(evaluated_path, evaluated, refuse_existing=True)
    failure_sha = canonical_jsonl(failure_path, failure_rows, refuse_existing=True)
    go = bool(all(gates.values()))
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v27e_external_campp_sliding_target_evidence_gate",
        "candidate_id": "V27e_external_campp_sliding_target_evidence",
        "status": "GO_TO_V27E_A_BLIND_SHADOW_PREP" if go else "NO_GO_V27E_CAMPP_SLIDING_EVIDENCE_KEEP_V5",
        "decision": "GO_TO_V27E_A_BLIND_SHADOW_PREP" if go else "NO_GO_V27E_CAMPP_SLIDING_EVIDENCE_KEEP_V5",
        "created_at": utc_now(),
        "external_only": True,
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "formal_submission_modified": False,
        "config": artifact(CONFIG),
        "protocol_freeze_receipt": artifact(V27E_ROOT / "protocol_freeze_receipt.json"),
        "raw_receipt": artifact(raw_receipt_path),
        "raw_jsonl": {**raw_receipt["raw_jsonl"]},
        "evaluated_rows": {"path": str(evaluated_path), "sha256": eval_sha, "rows": len(evaluated)},
        "failure_rows": {"path": str(failure_path), "sha256": failure_sha, "rows": len(failure_rows)},
        "metrics": metrics,
        "gates": {**gates, "decision_gate": go},
        "runtime": raw_receipt.get("runtime", {}),
        "notes": [
            "Raw CAM++ scores were sealed before external recipe conditions and speaker IDs were joined.",
            "This is evidence-only and does not synthesize target waveforms or call ASR.",
            "No Dataset A access occurred; V5 remains unchanged.",
        ],
    }
    atomic_json(receipt_path, receipt, refuse_existing=True)
    lines = [
        "# XH-202615 V27e CAM++ 滑窗目标人证据外部门禁报告",
        "",
        "日期：2026-08-10  ",
        "候选：`V27e_external_campp_sliding_target_evidence`  ",
        "默认提交：仍为 `run_final.ps1 -Profile v5_post_block`",
        "",
        "## 结论",
        "",
        "```text",
        receipt["status"],
        "```",
        "",
        "V27e 不做波形重建、不替换 ASR，只用冻结 CAM++ enrollment 对固定 0.8 秒窗口、",
        "0.4 秒步长的外部混合音频打分。raw 封存后才关联 recipe 条件和 speaker ID。",
        "",
        "## 指标",
        "",
        "| 指标 | 结果 | 门禁 |",
        "| --- | ---: | --- |",
        f"| target-only 正确 enrollment presence rate | {metrics['target_only']['correct_presence_rate']:.6f} | >= 0.95 |",
        f"| target-absent 正确 enrollment 非空率 | {metrics['target_absent']['correct_nonempty_rate']:.6f} | <= 0.01 |",
        f"| target-absent 任一 enrollment 非空率 | {metrics['target_absent']['any_enrollment_nonempty_rate']:.6f} | 诊断 |",
        f"| target-present correct-wrong top1 gap | {metrics['target_present']['mean_gap']:.6f} | >= 0.05 |",
        f"| target-present 固定 margin 区分率 | {metrics['target_present']['identity_margin_accuracy']:.6f} | >= 0.90 |",
        f"| cluster bootstrap p | {metrics['cluster_bootstrap']['p_value_gap_le_zero']:.6f} | < 0.05 |",
        f"| cluster bootstrap 95% CI | [{metrics['cluster_bootstrap']['ci95']['lower']:.6f}, {metrics['cluster_bootstrap']['ci95']['upper']:.6f}] | 下界 > 0 |",
        f"| deterministic exact | {metrics['deterministic_exact']} | 必须为 true |",
        f"| source hashes match | {metrics['source_hashes_match']} | 必须为 true |",
        "",
        "## 逐条证据",
        "",
        f"- 评估全量：`{evaluated_path}`，共 `{len(evaluated)}` 条。",
        f"- 失败明细：`{failure_path}`，共 `{len(failure_rows)}` 条。",
        "- `raw/campp_sliding_raw.jsonl` 不含 condition、target、speaker、reference 或 label 字段。",
        "",
        "## 处理决定",
        "",
        "若任一身份区分、target-absent 或确定性门禁失败，则不允许进入 Dataset A shadow，",
        "也不再增加通用 ASR 候选；V5 继续作为正式提交基线。",
        "",
        f"- 权威 receipt：`{receipt_path}`",
        f"- raw receipt：`{raw_receipt_path}`",
        f"- 协议冻结：`{V27E_ROOT / 'protocol_freeze_receipt.json'}`",
    ]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": receipt["status"], "gates": receipt["gates"], "receipt": str(receipt_path), "report": str(report_path)}, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze")
    smoke = sub.add_parser("smoke")
    smoke.add_argument("--device", default="cuda")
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
        run_scorer_smoke(args)
    elif args.command == "raw":
        raw(args)
    elif args.command == "evaluate":
        evaluate(args)
    else:
        raise SystemExit(f"unknown command: {args.command}")


if __name__ == "__main__":
    main()
