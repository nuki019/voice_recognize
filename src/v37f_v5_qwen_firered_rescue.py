"""V37f: V36 accepted text plus conservative Qwen-likelihood FireRed rescue.

Every stage before ``evaluate-once`` is label-free.  Dataset A labels are
opened exactly once, after the single candidate prediction has been sealed.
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

from .audio import read_wav_mono
from .batched_speaker import FunASRBatchSpeakerScorer
from .metrics import cer_counts, normalize_text
from .v35_qwen_constrained_selector import (
    ROOT,
    bootstrap_metrics,
    canonical_ids,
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
    write_jsonl_atomic,
    write_jsonl_once,
    writer_lock,
)
from .v37_qwen_acoustic_presence import acoustic_features
from . import v37c_qwen_acoustic_likelihood as v37c


CONFIG_PATH = ROOT / "configs" / "v37f_v5_qwen_firered_rescue_a_shadow.json"
PROTOCOL_ID = "XH-202615-V37f-V5-Qwen-FireRed-rescue-A-shadow-v1"
RAW_FIELDS = {
    "case_id", "correct_asnorm", "correct_raw", "schema_version",
    "window_index", "window_peak", "window_rms",
}
SEALED_FIELDS = {
    "row_id", "selected_text", "branch", "qwen_log_odds",
    "rescue_gate", "guard_reasons",
}


def config() -> dict[str, Any]:
    value = read_json(CONFIG_PATH)
    if value.get("protocol_id") != PROTOCOL_ID:
        raise RuntimeError("unexpected V37f protocol")
    if not bool(value.get("candidate", {}).get("only_candidate")):
        raise RuntimeError("V37f must contain exactly one candidate")
    return value


def resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def output_root(cfg: dict[str, Any]) -> Path:
    return resolve(str(cfg["output_root"]))


def input_path(cfg: dict[str, Any], key: str) -> Path:
    return resolve(str(cfg["data_boundary"][key]["path"]))


def artifact(path: Path, rows: int | None = None) -> dict[str, Any]:
    value: dict[str, Any] = {
        "path": str(path),
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
    }
    if rows is not None:
        value["rows"] = rows
    return value


def write_text_once(path: Path, value: str) -> str:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    temporary.write_text(value, encoding="utf-8")
    os.replace(temporary, path)
    return sha256_file(path)


def verify_common_inputs(cfg: dict[str, Any]) -> dict[str, Any]:
    checked: dict[str, Any] = {}
    boundary = cfg["data_boundary"]
    for key in ("paired_manifest", "v5_neutral", "firered_raw", "v36_predictions", "wake_embeddings", "fixed_cohort"):
        spec = boundary[key]
        path = resolve(str(spec["path"]))
        require_expected_hash(path, str(spec["sha256"]), key)
        checked[key] = artifact(path)
        for suffix in ("receipt", "metadata", "manifest"):
            if suffix in spec:
                side = resolve(str(spec[suffix]))
                require_expected_hash(side, str(spec[f"{suffix}_sha256"]), f"{key} {suffix}")
                checked[f"{key}_{suffix}"] = artifact(side)

    campp_manifest = resolve(str(cfg["campp"]["model_manifest"]))
    require_expected_hash(campp_manifest, str(cfg["campp"]["model_manifest_sha256"]), "CAM++ model manifest")
    campp = read_json(campp_manifest)
    checkpoint = Path(str(campp["cache_root"])) / str(campp["checkpoint_file"]["path"])
    require_expected_hash(checkpoint, str(cfg["campp"]["checkpoint_sha256"]), "CAM++ checkpoint")
    checked["campp_manifest"] = artifact(campp_manifest)
    checked["campp_checkpoint"] = artifact(checkpoint)

    qwen = cfg["qwen"]
    examples = resolve(str(qwen["calibration_examples"]["path"]))
    require_expected_hash(examples, str(qwen["calibration_examples"]["sha256"]), "Qwen calibration examples")
    receipt = resolve(str(qwen["model"]["verification_receipt"]))
    require_expected_hash(receipt, str(qwen["model"]["verification_receipt_sha256"]), "Qwen verification receipt")
    weight = resolve(str(qwen["model"]["local_dir"])) / str(qwen["model"]["weight_file"])
    require_expected_hash(weight, str(qwen["model"]["weight_sha256"]), "Qwen model weight")
    checked["qwen_examples"] = artifact(examples)
    checked["qwen_verification_receipt"] = artifact(receipt)
    checked["qwen_weight"] = artifact(weight)

    for relative, expected in cfg["protected_files"].items():
        require_expected_hash(ROOT / relative, str(expected), f"protected file {relative}")
    return checked


def load_neutral_inputs(cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    expected = int(cfg["data_boundary"]["expected_rows"])
    manifests = read_jsonl(input_path(cfg, "paired_manifest"))
    v5_rows = read_jsonl(input_path(cfg, "v5_neutral"))
    validate_rows(manifests, expected, "V37f paired manifest")
    validate_rows(v5_rows, expected, "V37f V5 neutral", reject_label_fields=False)
    manifest_fields = {
        "command_audio_path", "command_duration_s", "command_sha256", "row_id",
        "wake_audio_path", "wake_duration_s", "wake_sha256",
    }
    if any(set(row) != manifest_fields for row in manifests):
        raise RuntimeError("paired manifest schema mismatch")
    if any(set(row) != {"row_id", "v5_rejected", "v5_text"} for row in v5_rows):
        raise RuntimeError("V5 neutral schema mismatch")
    if [row["row_id"] for row in manifests] != [row["row_id"] for row in v5_rows]:
        raise RuntimeError("neutral input row order mismatch")
    rejected = sum(bool(row["v5_rejected"]) for row in v5_rows)
    if rejected != int(cfg["data_boundary"]["expected_v5_rejected"]):
        raise RuntimeError(f"V5 rejected count mismatch: {rejected}")
    return manifests, v5_rows


def stage_prepare_audit(_: argparse.Namespace) -> None:
    cfg = config()
    root = output_root(cfg)
    if root.exists():
        raise FileExistsError(f"V37f output already exists: {root}")
    root.mkdir(parents=True, exist_ok=False)
    with writer_lock(root):
        checked = verify_common_inputs(cfg)
        manifests, v5_rows = load_neutral_inputs(cfg)
        v36_receipt = read_json(resolve(str(cfg["data_boundary"]["v36_predictions"]["receipt"])))
        if str(v36_receipt.get("prediction", {}).get("sha256", "")).upper() != str(cfg["data_boundary"]["v36_predictions"]["sha256"]):
            raise RuntimeError("V36 receipt does not seal the configured prediction")
        case_rows = [
            {"case_id": f"case_{index:04d}", "row_id": row["row_id"]}
            for index, row in enumerate(v5_rows)
            if bool(row["v5_rejected"])
        ]
        case_path = root / "rejected_case_map.jsonl"
        case_hash = write_jsonl_once(case_path, case_rows)
        write_json_once(root / "prepare_receipt.json", {
            "artifact_type": "v37f_neutral_prepare_audit",
            "protocol_id": PROTOCOL_ID,
            "status": "V37F_NEUTRAL_INPUTS_FROZEN",
            "created_at": utc_now(),
            "dataset_a_access_count": 0,
            "dataset_a_labels_read": False,
            "evaluation_key_read": False,
            "config": artifact(CONFIG_PATH),
            "inputs": checked,
            "counts": {
                "rows": len(manifests),
                "v5_rejected": len(case_rows),
                "v5_accepted": len(manifests) - len(case_rows),
            },
            "rejected_case_map": {"path": str(case_path), "sha256": case_hash, "rows": len(case_rows)},
            "protected_files": protected_hashes(cfg),
            "git": git_state(),
        })


def fixed_starts(samples: int, window: int, hop: int) -> list[int]:
    if samples <= window:
        return [0]
    starts = list(range(0, samples - window + 1, hop))
    last = samples - window
    if starts[-1] != last:
        starts.append(last)
    return starts


def _write_or_verify_wav(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        observed, rate = read_wav_mono(path)
        if int(rate) != int(sample_rate) or observed.shape != audio.shape or not np.allclose(observed, audio, atol=1.0 / 32768.0):
            raise RuntimeError(f"partial window differs from deterministic source: {path}")
        return
    temporary = path.with_name(f".{path.stem}.{os.getpid()}.partial.wav")
    sf.write(temporary, audio, sample_rate, subtype="PCM_16")
    os.replace(temporary, path)


def stage_materialize_windows(_: argparse.Namespace) -> None:
    cfg = config()
    root = output_root(cfg)
    prepare = root / "prepare_receipt.json"
    receipt_path = root / "window_materialize_receipt.json"
    manifest_path = root / "window_manifest.jsonl"
    if not prepare.is_file() or receipt_path.exists() or manifest_path.exists():
        raise RuntimeError("prepare missing or window manifest already sealed")
    verify_common_inputs(cfg)
    manifests, v5_rows = load_neutral_inputs(cfg)
    case_rows = read_jsonl(root / "rejected_case_map.jsonl")
    case_by_row = {row["row_id"]: row["case_id"] for row in case_rows}
    blind_root = input_path(cfg, "paired_manifest").parent
    window_seconds = float(cfg["campp"]["window_seconds"])
    hop_seconds = float(cfg["campp"]["hop_seconds"])
    output: list[dict[str, Any]] = []
    with writer_lock(root):
        for manifest, v5 in zip(manifests, v5_rows, strict=True):
            if not bool(v5["v5_rejected"]):
                continue
            source = blind_root / str(manifest["command_audio_path"])
            require_expected_hash(source, str(manifest["command_sha256"]), f"command audio {manifest['row_id']}")
            audio, sample_rate = read_wav_mono(source)
            window = int(round(window_seconds * sample_rate))
            hop = int(round(hop_seconds * sample_rate))
            case_id = case_by_row[str(manifest["row_id"])]
            for index, start in enumerate(fixed_starts(len(audio), window, hop)):
                valid = min(window, max(0, len(audio) - start))
                values = np.asarray(audio[start : start + window], dtype=np.float32)
                if len(values) < window:
                    values = np.pad(values, (0, window - len(values)))
                relative = Path("windows") / case_id / f"window_{index:03d}.wav"
                path = root / relative
                _write_or_verify_wav(path, values, int(sample_rate))
                output.append({
                    "case_id": case_id,
                    "window_index": index,
                    "path": relative.as_posix(),
                    "sha256": sha256_file(path),
                    "sample_rate": int(sample_rate),
                    "start_sample": int(start),
                    "valid_samples": int(valid),
                    "window_rms": float(np.sqrt(np.mean(values * values))),
                    "window_peak": float(np.max(np.abs(values))),
                })
        expected = int(cfg["data_boundary"]["expected_rejected_windows"])
        if len(output) != expected:
            raise RuntimeError(f"rejected window count mismatch: {len(output)} != {expected}")
        manifest_hash = write_jsonl_once(manifest_path, output)
        write_json_once(receipt_path, {
            "artifact_type": "v37f_rejected_window_materialization",
            "protocol_id": PROTOCOL_ID,
            "status": "REJECTED_WINDOWS_SEALED",
            "created_at": utc_now(),
            "dataset_a_access_count": 0,
            "dataset_a_labels_read": False,
            "evaluation_key_read": False,
            "windows": {"path": str(manifest_path), "sha256": manifest_hash, "rows": len(output)},
            "source_manifest_sha256": sha256_file(input_path(cfg, "paired_manifest")),
            "case_map_sha256": sha256_file(root / "rejected_case_map.jsonl"),
            "protected_files": protected_hashes(cfg),
            "git": git_state(),
        })


def _embedding_stats(vector: np.ndarray, cohort: np.ndarray) -> tuple[float, float]:
    scores = vector @ cohort.T
    return float(scores.mean()), float(scores.std())


def _fixed_cohort(cfg: dict[str, Any]) -> np.ndarray:
    spec = cfg["data_boundary"]["fixed_cohort"]
    arrays = np.load(resolve(str(spec["path"])), allow_pickle=False)
    embeddings = np.asarray(arrays["embeddings"], dtype=np.float32)
    meta = read_json(resolve(str(spec["manifest"])))
    key_to_index = {str(key): int(value) for key, value in meta["key_to_index"].items()}
    keys = [f"aishell3_slr93::train/wav/{speaker}/{speaker}0001.wav" for speaker in spec["speakers"]]
    cohort = embeddings[[key_to_index[key] for key in keys]]
    return cohort / np.maximum(np.linalg.norm(cohort, axis=1, keepdims=True), 1e-8)


def _wake_by_case(cfg: dict[str, Any], case_rows: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    arrays = np.load(input_path(cfg, "wake_embeddings"), allow_pickle=False)
    row_ids = [str(value) for value in arrays["row_ids"].tolist()]
    embeddings = np.asarray(arrays["embeddings"], dtype=np.float32)
    if row_ids != canonical_ids(int(cfg["data_boundary"]["expected_rows"])):
        raise RuntimeError("wake embedding row order mismatch")
    by_row = {row_id: embeddings[index] for index, row_id in enumerate(row_ids)}
    output: dict[str, np.ndarray] = {}
    for row in case_rows:
        value = by_row[str(row["row_id"])]
        output[str(row["case_id"])] = value / max(float(np.linalg.norm(value)), 1e-8)
    return output


def stage_raw_acoustic(args: argparse.Namespace) -> None:
    cfg = config()
    root = output_root(cfg)
    material_receipt = root / "window_materialize_receipt.json"
    sealed = root / "acoustic_raw.jsonl"
    receipt_path = root / "acoustic_raw_receipt.json"
    partial = root / "acoustic_raw.partial.jsonl"
    if not material_receipt.is_file() or sealed.exists() or receipt_path.exists():
        raise RuntimeError("window receipt missing or acoustic raw already sealed")
    verify_common_inputs(cfg)
    window_receipt = read_json(material_receipt)
    window_manifest = Path(str(window_receipt["windows"]["path"]))
    require_expected_hash(window_manifest, str(window_receipt["windows"]["sha256"]), "window manifest")
    windows = read_jsonl(window_manifest)
    if len(windows) != int(cfg["data_boundary"]["expected_rejected_windows"]):
        raise RuntimeError("window manifest count mismatch")
    case_rows = read_jsonl(root / "rejected_case_map.jsonl")
    wake = _wake_by_case(cfg, case_rows)
    cohort = _fixed_cohort(cfg)
    enrollment_stats = {case_id: _embedding_stats(vector, cohort) for case_id, vector in wake.items()}
    rows = read_jsonl(partial) if partial.exists() else []
    if any(set(row) != RAW_FIELDS for row in rows):
        raise RuntimeError("acoustic partial schema mismatch")
    prefix = [(row["case_id"], int(row["window_index"])) for row in rows]
    expected_prefix = [(row["case_id"], int(row["window_index"])) for row in windows[: len(rows)]]
    if prefix != expected_prefix:
        raise RuntimeError("acoustic partial is not a canonical prefix")

    import psutil
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("V37f CAM++ raw requires CUDA")
    os.environ.update({"HF_HUB_OFFLINE": "1", "MODELSCOPE_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
    batch_size = int(args.batch_size or cfg["campp"]["batch_size"])
    process = psutil.Process(os.getpid())
    with writer_lock(root):
        torch.cuda.reset_peak_memory_stats()
        load_started = time.monotonic()
        scorer = FunASRBatchSpeakerScorer(model=str(cfg["campp"]["model_id"]), device=str(cfg["campp"]["device"]), batch_input=True)
        model_load_seconds = time.monotonic() - load_started
        started = time.monotonic()
        try:
            for offset in range(len(rows), len(windows), batch_size):
                batch = windows[offset : offset + batch_size]
                paths = [(root / str(row["path"])).resolve() for row in batch]
                for row, path in zip(batch, paths, strict=True):
                    require_expected_hash(path, str(row["sha256"]), f"window {row['case_id']}/{row['window_index']}")
                embedded = scorer.embed_many(paths)
                for window, path in zip(batch, paths, strict=True):
                    key: Any = str(path) if str(path) in embedded else path
                    if key not in embedded:
                        raise RuntimeError(f"CAM++ omitted a requested window: {path}")
                    value = embedded[key].detach().cpu().numpy().astype(np.float32)
                    query = value / max(float(np.linalg.norm(value)), 1e-8)
                    case_id = str(window["case_id"])
                    raw = float(wake[case_id] @ query)
                    query_stats = _embedding_stats(query, cohort)
                    enrollment = enrollment_stats[case_id]
                    floor = float(cfg["campp"]["std_floor"])
                    asnorm = 0.5 * (
                        (raw - enrollment[0]) / max(enrollment[1], floor)
                        + (raw - query_stats[0]) / max(query_stats[1], floor)
                    )
                    rows.append({
                        "case_id": case_id,
                        "correct_asnorm": float(asnorm),
                        "correct_raw": raw,
                        "schema_version": 1,
                        "window_index": int(window["window_index"]),
                        "window_peak": float(window["window_peak"]),
                        "window_rms": float(window["window_rms"]),
                    })
                write_jsonl_atomic(partial, rows)
                print(f"V37f CAM++ {len(rows)}/{len(windows)}", flush=True)
        finally:
            peak_allocated = float(torch.cuda.max_memory_allocated()) / (1024.0**2)
            peak_reserved = float(torch.cuda.max_memory_reserved()) / (1024.0**2)
            del scorer
            gc.collect()
            torch.cuda.empty_cache()
        raw_hash = write_jsonl_once(sealed, rows)
        partial.unlink(missing_ok=True)
        write_json_once(receipt_path, {
            "artifact_type": "v37f_rejected_acoustic_raw_unlabeled",
            "protocol_id": PROTOCOL_ID,
            "status": "REJECTED_ACOUSTIC_RAW_SEALED",
            "created_at": utc_now(),
            "dataset_a_access_count": 0,
            "dataset_a_labels_read": False,
            "evaluation_key_read": False,
            "raw": {"path": str(sealed), "sha256": raw_hash, "rows": len(rows)},
            "runtime": {
                "model_load_seconds": model_load_seconds,
                "inference_seconds": time.monotonic() - started,
                "batch_size": batch_size,
                "cuda_peak_allocated_mb": peak_allocated,
                "cuda_peak_reserved_mb": peak_reserved,
                "rss_mb": process.memory_info().rss / (1024.0**2),
            },
            "window_manifest_sha256": sha256_file(window_manifest),
            "wake_embeddings_sha256": sha256_file(input_path(cfg, "wake_embeddings")),
            "fixed_cohort_sha256": sha256_file(input_path(cfg, "fixed_cohort")),
            "protected_files": protected_hashes(cfg),
            "git": git_state(),
        })


def _features_from_raw(rows: list[dict[str, Any]], expected_case_ids: list[str]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if set(row) != RAW_FIELDS:
            raise RuntimeError("unexpected V37f acoustic raw schema")
        grouped[str(row["case_id"])].append(row)
    case_ids = [str(value) for value in expected_case_ids]
    if list(grouped) != case_ids or len(set(case_ids)) != len(case_ids):
        raise RuntimeError("V37f acoustic case IDs differ from the sealed rejected-case map")
    output: list[dict[str, Any]] = []
    for case_id in case_ids:
        values = sorted(grouped[case_id], key=lambda row: int(row["window_index"]))
        if [int(row["window_index"]) for row in values] != list(range(len(values))):
            raise RuntimeError(f"non-contiguous windows for {case_id}")
        output.append(acoustic_features(case_id, values))
    return output


def stage_prepare_qwen(_: argparse.Namespace) -> None:
    cfg = config()
    root = output_root(cfg)
    raw_receipt_path = root / "acoustic_raw_receipt.json"
    feature_path = root / "test_features_neutral.jsonl"
    threshold_path = root / "threshold_receipt.json"
    receipt_path = root / "qwen_prepare_receipt.json"
    if not raw_receipt_path.is_file() or feature_path.exists() or threshold_path.exists() or receipt_path.exists():
        raise RuntimeError("acoustic receipt missing or Qwen inputs already frozen")
    verify_common_inputs(cfg)
    with writer_lock(root):
        raw_receipt = read_json(raw_receipt_path)
        raw_path = Path(str(raw_receipt["raw"]["path"]))
        require_expected_hash(raw_path, str(raw_receipt["raw"]["sha256"]), "V37f acoustic raw")
        case_rows = read_jsonl(root / "rejected_case_map.jsonl")
        case_ids = [str(row["case_id"]) for row in case_rows]
        if len(case_ids) != int(cfg["data_boundary"]["expected_v5_rejected"]):
            raise RuntimeError("sealed rejected-case map count mismatch")
        features = _features_from_raw(read_jsonl(raw_path), case_ids)
        feature_hash = write_jsonl_once(feature_path, features)
        threshold = float(cfg["qwen"]["scoring"]["log_odds_threshold"])
        write_json_once(threshold_path, {
            "artifact_type": "v37f_external_frozen_qwen_threshold",
            "protocol_id": PROTOCOL_ID,
            "status": "THRESHOLD_COPIED_WITHOUT_A_TUNING",
            "created_at": utc_now(),
            "dataset_a_access_count": 0,
            "test_labels_read": False,
            "threshold": threshold,
            "source": cfg["qwen"]["scoring"]["threshold_source"],
        })
        write_json_once(receipt_path, {
            "artifact_type": "v37f_qwen_neutral_feature_prepare",
            "protocol_id": PROTOCOL_ID,
            "status": "QWEN_FEATURES_AND_THRESHOLD_FROZEN",
            "created_at": utc_now(),
            "dataset_a_access_count": 0,
            "dataset_a_labels_read": False,
            "evaluation_key_read": False,
            "features": {"path": str(feature_path), "sha256": feature_hash, "rows": len(features)},
            "threshold": {"path": str(threshold_path), "sha256": sha256_file(threshold_path), "value": threshold},
            "acoustic_raw_receipt_sha256": sha256_file(raw_receipt_path),
            "protected_files": protected_hashes(cfg),
            "git": git_state(),
        })


def _qwen_runtime_config(cfg: dict[str, Any]) -> dict[str, Any]:
    root = output_root(cfg)
    return {
        "protocol_id": PROTOCOL_ID,
        "output_root": str(root),
        "inputs": {
            "calibration_examples": cfg["qwen"]["calibration_examples"],
            "test_features_neutral": {
                "path": str(root / "test_features_neutral.jsonl"),
                "sha256": sha256_file(root / "test_features_neutral.jsonl"),
            },
        },
        "model": cfg["qwen"]["model"],
        "scoring": cfg["qwen"]["scoring"],
        "protected_files": cfg["protected_files"],
    }


def stage_score_qwen(_: argparse.Namespace) -> None:
    cfg = config()
    root = output_root(cfg)
    if not (root / "qwen_prepare_receipt.json").is_file():
        raise RuntimeError("Qwen prepare receipt required")
    old = v37c.cfg
    try:
        runtime = _qwen_runtime_config(cfg)
        v37c.cfg = lambda: runtime
        v37c.score_split("test")
    finally:
        v37c.cfg = old


def compose_prediction(
    *,
    rejected: bool,
    v5_text: str,
    v36_text: str,
    firered_text: str,
    log_odds: float | None,
    threshold: float,
) -> dict[str, Any]:
    if not rejected:
        return {
            "selected_text": str(v36_text or ""),
            "branch": "v36_qwen3_5_accepted",
            "qwen_log_odds": None,
            "rescue_gate": False,
            "guard_reasons": [],
        }
    if log_odds is None:
        raise RuntimeError("missing Qwen likelihood for a rejected row")
    safe, reasons = guard_text(firered_text)
    gate = float(log_odds) >= float(threshold)
    if gate and not reasons:
        text, branch = safe, "qwen_likelihood_firered_rescue"
    elif gate:
        text, branch = "", "guarded_rescue_fallback_v5_reject"
    else:
        text, branch = "", "v5_reject_preserved"
    return {
        "selected_text": text,
        "branch": branch,
        "qwen_log_odds": float(log_odds),
        "rescue_gate": gate,
        "guard_reasons": reasons,
    }


def stage_seal_predictions(_: argparse.Namespace) -> None:
    cfg = config()
    root = output_root(cfg)
    score_receipt_path = root / "test_score_receipt.json"
    destination = root / "predictions.jsonl"
    receipt_path = root / "seal_receipt.json"
    if not score_receipt_path.is_file() or destination.exists() or receipt_path.exists():
        raise RuntimeError("Qwen score receipt missing or prediction already sealed")
    verify_common_inputs(cfg)
    with writer_lock(root):
        score_receipt = read_json(score_receipt_path)
        score_path = Path(str(score_receipt["scores"]["path"]))
        require_expected_hash(score_path, str(score_receipt["scores"]["sha256"]), "Qwen likelihood scores")
        scores = read_jsonl(score_path)
        cases = read_jsonl(root / "rejected_case_map.jsonl")
        if [row["case_id"] for row in scores] != [row["case_id"] for row in cases]:
            raise RuntimeError("Qwen score/case order mismatch")
        score_by_row = {case["row_id"]: score for case, score in zip(cases, scores, strict=True)}

        _, v5_rows = load_neutral_inputs(cfg)
        v36_rows = read_jsonl(input_path(cfg, "v36_predictions"))
        firered_rows = read_jsonl(input_path(cfg, "firered_raw"))
        expected = int(cfg["data_boundary"]["expected_rows"])
        validate_rows(v36_rows, expected, "V36 sealed prediction")
        validate_rows(firered_rows, expected, "FireRed sealed raw")
        if any(set(row) != {"row_id", "qwen3_4b_smart_home_selector_text", "qwen3_5_2b_smart_home_selector_text"} for row in v36_rows):
            raise RuntimeError("V36 prediction schema mismatch")
        threshold = float(cfg["qwen"]["scoring"]["log_odds_threshold"])
        output: list[dict[str, Any]] = []
        for v5, v36, fire in zip(v5_rows, v36_rows, firered_rows, strict=True):
            row_id = str(v5["row_id"])
            score = score_by_row.get(row_id)
            result = compose_prediction(
                rejected=bool(v5["v5_rejected"]),
                v5_text=str(v5.get("v5_text") or ""),
                v36_text=str(v36.get("qwen3_5_2b_smart_home_selector_text") or ""),
                firered_text=str(fire.get("text") or ""),
                log_odds=None if score is None else float(score["log_odds"]),
                threshold=threshold,
            )
            output.append({"row_id": row_id, **result})
        if any(set(row) != SEALED_FIELDS for row in output):
            raise RuntimeError("V37f prediction schema mismatch")
        forbidden = {value.lower() for value in cfg["forbidden_prediction_fields"]}
        if any({key.lower() for key in row} & forbidden for row in output):
            raise RuntimeError("V37f prediction contains a forbidden field")
        digest = write_jsonl_once(destination, output)
        branches = Counter(str(row["branch"]) for row in output)
        write_json_once(receipt_path, {
            "artifact_type": "v37f_single_candidate_predictions_sealed_before_label_join",
            "protocol_id": PROTOCOL_ID,
            "status": "V37F_PREDICTIONS_SEALED",
            "created_at": utc_now(),
            "dataset_a_access_count": 0,
            "dataset_a_labels_read": False,
            "evaluation_key_read": False,
            "candidate_count": 1,
            "candidate_id": cfg["candidate"]["id"],
            "decision_rule": cfg["candidate"]["rejected_branch"],
            "threshold": threshold,
            "prediction": {"path": str(destination), "sha256": digest, "rows": len(output), "fields": sorted(SEALED_FIELDS)},
            "branch_counts": dict(sorted(branches.items())),
            "qwen_score_receipt_sha256": sha256_file(score_receipt_path),
            "v36_predictions_sha256": sha256_file(input_path(cfg, "v36_predictions")),
            "firered_raw_sha256": sha256_file(input_path(cfg, "firered_raw")),
            "v5_neutral_sha256": sha256_file(input_path(cfg, "v5_neutral")),
            "protected_files": protected_hashes(cfg),
            "git": git_state(),
        })


def _candidate_maps(
    key_rows: list[dict[str, Any]],
    v5_rows: list[dict[str, Any]],
    v36_rows: list[dict[str, Any]],
    v37_rows: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, dict[str, Any]]], list[str], list[str], list[dict[str, Any]]]:
    ids = [str(row["row_id"]) for row in key_rows]
    key_by_id = {str(row["row_id"]): row for row in key_rows}
    v5_by_id = {str(row["row_id"]): row for row in v5_rows}
    v36_by_id = {str(row["row_id"]): row for row in v36_rows}
    v37_by_id = {str(row["row_id"]): row for row in v37_rows}
    pos_ids = [row_id for row_id in ids if key_by_id[row_id].get("split") == "pos"]
    neg_ids = [row_id for row_id in ids if key_by_id[row_id].get("split") == "neg"]
    if len(pos_ids) != 1364 or len(neg_ids) != 474:
        raise RuntimeError("frozen Dataset A split counts changed")
    base: dict[str, dict[str, Any]] = {}
    candidates: dict[str, dict[str, dict[str, Any]]] = {"v36_qwen3_5": {}, "v37f": {}}
    details: list[dict[str, Any]] = []
    for row_id in ids:
        reference = str(key_by_id[row_id].get("reference_text") or "")
        texts = {
            "v5": str(v5_by_id[row_id].get("v5_text") or ""),
            "v36_qwen3_5": str(v36_by_id[row_id].get("qwen3_5_2b_smart_home_selector_text") or ""),
            "v37f": str(v37_by_id[row_id].get("selected_text") or ""),
        }
        chars = 0
        errors: dict[str, int] = {name: 0 for name in texts}
        if row_id in pos_ids:
            errors["v5"], chars = cer_counts(reference, texts["v5"])
            errors["v36_qwen3_5"] = cer_counts(reference, texts["v36_qwen3_5"])[0]
            errors["v37f"] = cer_counts(reference, texts["v37f"])[0]
        base[row_id] = {"text": texts["v5"], "errors": errors["v5"], "chars": chars}
        for name in candidates:
            candidates[name][row_id] = {"text": texts[name], "errors": errors[name], "chars": chars}
        gate_row = v37_by_id[row_id]
        details.append({
            "row_id": row_id,
            "split": key_by_id[row_id]["split"],
            "original_id": key_by_id[row_id].get("original_id", ""),
            "reference_text": reference if row_id in pos_ids else "",
            "v5_text": texts["v5"],
            "v36_text": texts["v36_qwen3_5"],
            "v37f_text": texts["v37f"],
            "v5_errors": errors["v5"] if row_id in pos_ids else "",
            "v36_errors": errors["v36_qwen3_5"] if row_id in pos_ids else "",
            "v37f_errors": errors["v37f"] if row_id in pos_ids else "",
            "v37f_delta_errors_vs_v5": errors["v37f"] - errors["v5"] if row_id in pos_ids else "",
            "v37f_delta_errors_vs_v36": errors["v37f"] - errors["v36_qwen3_5"] if row_id in pos_ids else "",
            "branch": gate_row["branch"],
            "qwen_log_odds": "" if gate_row["qwen_log_odds"] is None else gate_row["qwen_log_odds"],
            "rescue_gate": bool(gate_row["rescue_gate"]),
            "guard_reasons": ";".join(gate_row["guard_reasons"]),
        })
    return base, candidates, pos_ids, neg_ids, details


def _mcnemar(reference_by_id: dict[str, str], first: dict[str, dict[str, Any]], second: dict[str, dict[str, Any]], ids: list[str]) -> dict[str, Any]:
    first_only = second_only = 0
    for row_id in ids:
        target = normalize_text(reference_by_id[row_id])
        first_correct = normalize_text(str(first[row_id]["text"])) == target
        second_correct = normalize_text(str(second[row_id]["text"])) == target
        first_only += int(first_correct and not second_correct)
        second_only += int(second_correct and not first_correct)
    return {
        "first_only_correct": first_only,
        "second_only_correct": second_only,
        "two_sided_exact_p": exact_mcnemar_p(first_only, second_only),
    }


def stage_evaluate_once(args: argparse.Namespace) -> None:
    cfg = config()
    root = output_root(cfg)
    seal_path = root / "seal_receipt.json"
    receipt_path = root / "evaluation_receipt.json"
    if not seal_path.is_file() or receipt_path.exists():
        raise RuntimeError("V37f requires a seal and permits exactly one A label join")
    with writer_lock(root):
        seal = read_json(seal_path)
        prediction_path = Path(str(seal["prediction"]["path"]))
        require_expected_hash(prediction_path, str(seal["prediction"]["sha256"]), "V37f sealed prediction")
        v37_rows = read_jsonl(prediction_path)
        expected = int(cfg["data_boundary"]["expected_rows"])
        validate_rows(v37_rows, expected, "V37f sealed prediction")
        if any(set(row) != SEALED_FIELDS for row in v37_rows):
            raise RuntimeError("V37f sealed schema mismatch")

        evaluation = cfg["evaluation"]
        key_path = resolve(str(evaluation["evaluation_key"]))
        cluster_path = resolve(str(evaluation["cluster_assignments"]))
        require_expected_hash(key_path, str(evaluation["evaluation_key_sha256"]), "Dataset A evaluation key")
        require_expected_hash(cluster_path, str(evaluation["cluster_assignments_sha256"]), "cluster assignments")
        key_rows = read_jsonl(key_path)
        ids = validate_rows(key_rows, expected, "Dataset A evaluation key", reject_label_fields=False)
        if ids != [row["row_id"] for row in v37_rows]:
            raise RuntimeError("prediction/evaluation key order mismatch")
        v5_rows = read_jsonl(input_path(cfg, "v5_neutral"))
        v36_rows = read_jsonl(input_path(cfg, "v36_predictions"))
        base, candidates, pos_ids, neg_ids, details = _candidate_maps(key_rows, v5_rows, v36_rows, v37_rows)

        metrics = {"v5": summarize_candidate(base, base, pos_ids, neg_ids)}
        metrics.update({name: summarize_candidate(base, value, pos_ids, neg_ids) for name, value in candidates.items()})
        clusters, cluster_summary = load_clusters(cluster_path, ids)
        seed, replicates = int(args.seed), int(args.replicates)
        bootstrap = {
            name: bootstrap_metrics(base, value, set(pos_ids), set(neg_ids), clusters, seed, replicates)
            for name, value in candidates.items()
        }
        bootstrap["v37f_vs_v36"] = bootstrap_metrics(
            candidates["v36_qwen3_5"], candidates["v37f"], set(pos_ids), set(neg_ids), clusters, seed, replicates
        )
        references = {str(row["row_id"]): str(row.get("reference_text") or "") for row in key_rows}
        mcnemar = {
            "v5_vs_v36": _mcnemar(references, base, candidates["v36_qwen3_5"], ids),
            "v5_vs_v37f": _mcnemar(references, base, candidates["v37f"], ids),
            "v36_vs_v37f": _mcnemar(references, candidates["v36_qwen3_5"], candidates["v37f"], ids),
        }

        candidate = metrics["v37f"]
        quality = bootstrap["v37f"]["quality_delta_candidate_minus_v5"]
        new_false_accepts = int(candidate["false_accepts"] - candidate["baseline_false_accepts"])
        trade = math.inf if new_false_accepts <= 0 else float(candidate["net_error_reduction"]) / new_false_accepts
        gates = {
            "cer_absolute_improvement_ge_0_03": float(candidate["baseline_cer"] - candidate["cer"]) >= float(evaluation["minimum_cer_absolute_improvement_vs_v5"]),
            "rr_ge_0_92": float(candidate["rr"]) >= float(evaluation["minimum_rr"]),
            "quality_p_lt_0_05": float(quality["p_not_better"]) < float(evaluation["quality_p_value_max_exclusive"]),
            "quality_ci_positive": float(quality["ci95"][0]) > 0.0,
            "error_reduction_per_new_false_accept_ge_40_14": new_false_accepts <= 0 or trade >= float(evaluation["minimum_error_reduction_per_new_false_accept"]),
        }
        decision = "GO_TO_ENGINEERING_REVIEW_ONLY" if all(gates.values()) else "V37F_NO_GO_KEEP_V5"
        detail_hash = write_csv_once(root / "a_evaluation_rows.csv", details, list(details[0]))
        matrix_rows = []
        for name in ("v5", "v36_qwen3_5", "v37f"):
            metric = metrics[name]
            boot = None if name == "v5" else bootstrap[name]["quality_delta_candidate_minus_v5"]
            matrix_rows.append({
                "experiment_id": name,
                "protocol_id": PROTOCOL_ID,
                "decision": decision if name == "v37f" else "REFERENCE",
                "project_git_commit": git_state()["commit"],
                "seed": seed,
                "bootstrap_replicates": replicates,
                "cer": metric["cer"],
                "errors": metric["errors"],
                "rr": metric["rr"],
                "false_accepts": metric["false_accepts"],
                "quality_equal": metric["quality_equal"],
                "quality_weighted_80": metric["quality_weighted_80"],
                "net_error_reduction_vs_v5": metric["net_error_reduction"],
                "quality_delta_ci95_vs_v5": "" if boot is None else json.dumps(boot["ci95"]),
                "quality_p_not_better_vs_v5": "" if boot is None else boot["p_not_better"],
                "prediction_sha256": seal["prediction"]["sha256"] if name == "v37f" else "",
            })
        matrix_hash = write_csv_once(root / "experiment_matrix.csv", matrix_rows, list(matrix_rows[0]))
        delta_vs_v36 = {
            "cer": float(metrics["v37f"]["cer"] - metrics["v36_qwen3_5"]["cer"]),
            "errors": int(metrics["v37f"]["errors"] - metrics["v36_qwen3_5"]["errors"]),
            "rr": float(metrics["v37f"]["rr"] - metrics["v36_qwen3_5"]["rr"]),
            "false_accepts": int(metrics["v37f"]["false_accepts"] - metrics["v36_qwen3_5"]["false_accepts"]),
            "quality_equal": float(metrics["v37f"]["quality_equal"] - metrics["v36_qwen3_5"]["quality_equal"]),
        }
        receipt = {
            "artifact_type": "v37f_single_candidate_a_shadow_evaluation",
            "protocol_id": PROTOCOL_ID,
            "status": decision,
            "decision": decision,
            "created_at": utc_now(),
            "dataset_a_access_count": 1,
            "labels_joined_only_after_prediction_seal": True,
            "metrics": metrics,
            "delta_v37f_minus_v36": delta_vs_v36,
            "paired_speaker_cluster_bootstrap": bootstrap,
            "cluster_assignment_summary": cluster_summary,
            "mcnemar_exact": mcnemar,
            "gates": gates,
            "new_false_accepts_vs_v5": new_false_accepts,
            "error_reduction_per_new_false_accept": trade,
            "sealed_prediction": seal["prediction"],
            "evaluation_key": artifact(key_path, len(key_rows)),
            "detail_rows": {"path": str(root / "a_evaluation_rows.csv"), "sha256": detail_hash, "rows": len(details)},
            "experiment_matrix": {"path": str(root / "experiment_matrix.csv"), "sha256": matrix_hash, "rows": len(matrix_rows)},
            "efficiency_note": "Quality shadow only. No L20 batch=1 end-to-end efficiency claim is made.",
            "protected_files": protected_hashes(cfg),
            "git": git_state(),
        }
        receipt_hash = write_json_once(receipt_path, receipt)
        marker = "V37F_GO_ENGINEERING_REVIEW_ONLY.json" if decision.startswith("GO_") else "V37F_NO_GO_KEEP_V5.json"
        write_json_once(root / marker, {
            "decision": decision,
            "evaluation_receipt": str(receipt_path),
            "evaluation_receipt_sha256": receipt_hash,
            "created_at": utc_now(),
        })
        report = (
            "# V37f V5 + Qwen3.5 + FireRed 保守救援 A shadow\n\n"
            f"- 结论：`{decision}`\n"
            f"- V5：CER `{metrics['v5']['cer']:.10f}` ({metrics['v5']['errors']}/9512)，RR `{metrics['v5']['rr']:.10f}`。\n"
            f"- V36 Qwen3.5：CER `{metrics['v36_qwen3_5']['cer']:.10f}` ({metrics['v36_qwen3_5']['errors']}/9512)，RR `{metrics['v36_qwen3_5']['rr']:.10f}`。\n"
            f"- V37f：CER `{metrics['v37f']['cer']:.10f}` ({metrics['v37f']['errors']}/9512)，RR `{metrics['v37f']['rr']:.10f}`，等权质量 `{metrics['v37f']['quality_equal']:.10f}`。\n"
            f"- 相对 V36：错误字符 `{delta_vs_v36['errors']:+d}`，新增误接受 `{delta_vs_v36['false_accepts']:+d}`，质量变化 `{delta_vs_v36['quality_equal']:+.10f}`。\n"
            f"- 相对 V5 每个新增误接受换回字符：`{trade}`；Dataset A access=`1`，且只发生在预测封存后。\n"
        )
        write_text_once(root / "REPORT.md", report)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("prepare-audit")
    sub.add_parser("materialize-windows")
    raw = sub.add_parser("raw-acoustic")
    raw.add_argument("--batch-size", type=int, default=0)
    sub.add_parser("prepare-qwen")
    sub.add_parser("score-qwen")
    sub.add_parser("seal-predictions")
    evaluate = sub.add_parser("evaluate-once")
    evaluate.add_argument("--seed", type=int, default=int(config()["evaluation"]["bootstrap_seed"]))
    evaluate.add_argument("--replicates", type=int, default=int(config()["evaluation"]["bootstrap_replicates"]))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    stages = {
        "prepare-audit": stage_prepare_audit,
        "materialize-windows": stage_materialize_windows,
        "raw-acoustic": stage_raw_acoustic,
        "prepare-qwen": stage_prepare_qwen,
        "score-qwen": stage_score_qwen,
        "seal-predictions": stage_seal_predictions,
        "evaluate-once": stage_evaluate_once,
    }
    started = time.monotonic()
    stages[args.stage](args)
    print(f"V37f {args.stage} completed in {time.monotonic() - started:.3f}s", flush=True)


if __name__ == "__main__":
    main()
