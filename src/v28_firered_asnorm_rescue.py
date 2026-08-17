"""Isolated V28 FireRed plus externally frozen CAM++ AS-Norm experiment.

The four commands deliberately separate packaging, blind acoustic inference,
prediction sealing, and label-based evaluation.  The raw and seal commands
cannot read the Dataset A evaluation key.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import time
from typing import Any, Iterable
import unicodedata

import numpy as np

from .audio import duration_seconds, read_wav_mono
from .batched_speaker import FunASRBatchSpeakerScorer
from .metrics import cer_counts, normalize_text


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "v28_firered_asnorm_rescue_protocol.json"
BLIND_ROOT = ROOT / "work" / "v28_blind"
RAW_ROOT = ROOT / "outputs" / "v28_asnorm_a_shadow"
SEALED_ROOT = ROOT / "outputs" / "v28_sealed_predictions"
EVAL_ROOT = ROOT / "outputs" / "v28_evaluation"
WINDOW_ROOT = Path(r"D:\XH-202615_V28_a_shadow\windows")
CONTROL_TOKEN_RE = re.compile(r"<\|[^|]+\|>")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve_path(value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def sha256_file(path: Path, block_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest().upper()


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def write_json(path: Path, value: Any, *, refuse_existing: bool = True) -> None:
    if refuse_existing and path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]], *, refuse_existing: bool = True) -> tuple[str, int]:
    if refuse_existing and path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    digest = hashlib.sha256()
    count = 0
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            line = canonical_json(row) + "\n"
            handle.write(line)
            digest.update(line.encode("utf-8"))
            count += 1
    os.replace(temporary, path)
    return digest.hexdigest().upper(), count


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if path.exists():
        raise FileExistsError(path)
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_config() -> dict[str, Any]:
    config = read_json(CONFIG_PATH)
    if config.get("protocol_id") != "XH-202615-V28-FireRed-ASNorm-rescue-v1":
        raise RuntimeError("unexpected V28 protocol id")
    return config


def verify_frozen_inputs(config: dict[str, Any]) -> None:
    frozen = config["frozen_inputs"]
    checks = (
        (resolve_path(frozen["firered_raw"]), frozen["firered_raw_sha256"]),
        (resolve_path(frozen["v5_replay_rows"]), frozen["v5_replay_rows_sha256"]),
        (resolve_path(frozen["v5_replay_summary"]), frozen["v5_replay_summary_sha256"]),
    )
    for path, expected in checks:
        if not path.is_file() or sha256_file(path) != str(expected).upper():
            raise RuntimeError(f"frozen input hash mismatch: {path}")
    threshold_receipt = read_json(resolve_path(frozen["v27h_threshold_receipt"]))
    expected_threshold = float(config["speaker_gate"]["presence_threshold"])
    observed_threshold = float(threshold_receipt["calibration"]["presence_threshold"])
    if not math.isclose(expected_threshold, observed_threshold, rel_tol=0.0, abs_tol=1e-12):
        raise RuntimeError("V27h threshold differs from the V28 pre-registration")
    if not threshold_receipt.get("threshold_locked"):
        raise RuntimeError("V27h threshold receipt is not locked")


def git_state() -> dict[str, Any]:
    try:
        commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"], text=True).strip())
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def link_or_copy(source: Path, target: Path) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
        return "hardlink"
    except OSError:
        shutil.copy2(source, target)
        return "copy"


def parse_bool(value: Any) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def prepare_a(_: argparse.Namespace) -> None:
    config = load_config()
    verify_frozen_inputs(config)
    if BLIND_ROOT.exists():
        raise FileExistsError(f"refusing to overwrite V28 blind package: {BLIND_ROOT}")
    evaluation_key = read_jsonl(resolve_path(config["dataset_boundary"]["evaluation_key"]))
    neutral_command = read_jsonl(resolve_path(config["dataset_boundary"]["neutral_command_manifest"]))
    v5_rows = read_csv(resolve_path(config["frozen_inputs"]["v5_replay_rows"]))
    if len(evaluation_key) != 1838 or len(neutral_command) != 1838 or len(v5_rows) != 1838:
        raise RuntimeError("V28 expects exactly 1838 frozen A rows")
    row_ids = [str(row["row_id"]) for row in evaluation_key]
    if row_ids != [str(row["row_id"]) for row in neutral_command] or row_ids != [str(row["row_id"]) for row in v5_rows]:
        raise RuntimeError("V28 source row IDs/order differ")
    BLIND_ROOT.mkdir(parents=True, exist_ok=False)
    paired_rows: list[dict[str, Any]] = []
    v5_neutral_rows: list[dict[str, Any]] = []
    link_modes: dict[str, int] = defaultdict(int)
    for key, command, v5 in zip(evaluation_key, neutral_command, v5_rows, strict=True):
        row_id = str(key["row_id"])
        wake_source = Path(str(key["wake_source"])).resolve()
        command_source = (resolve_path(config["dataset_boundary"]["neutral_command_manifest"]).parent / str(command["audio_path"])).resolve()
        if not wake_source.is_file() or not command_source.is_file():
            raise FileNotFoundError(f"missing V28 paired audio for {row_id}")
        wake_target = BLIND_ROOT / "wake_audio" / f"{row_id}.wav"
        command_target = BLIND_ROOT / "command_audio" / f"{row_id}.wav"
        link_modes[link_or_copy(wake_source, wake_target)] += 1
        link_modes[link_or_copy(command_source, command_target)] += 1
        paired_rows.append(
            {
                "row_id": row_id,
                "wake_audio_path": str(wake_target.relative_to(BLIND_ROOT)).replace("\\", "/"),
                "command_audio_path": str(command_target.relative_to(BLIND_ROOT)).replace("\\", "/"),
                "wake_sha256": sha256_file(wake_target),
                "command_sha256": sha256_file(command_target),
                "wake_duration_s": round(duration_seconds(wake_target), 6),
                "command_duration_s": round(duration_seconds(command_target), 6),
            }
        )
        v5_neutral_rows.append(
            {
                "row_id": row_id,
                "v5_rejected": parse_bool(v5["baseline_rejected"]),
                "v5_text": str(v5.get("candidate_text") or ""),
            }
        )
    paired_path = BLIND_ROOT / "paired_manifest.jsonl"
    v5_path = BLIND_ROOT / "v5_neutral.jsonl"
    paired_sha, paired_count = write_jsonl(paired_path, paired_rows)
    v5_sha, v5_count = write_jsonl(v5_path, v5_neutral_rows)
    forbidden = {"split", "label", "reference_text", "cer", "pos", "neg", "original_id"}
    if forbidden & set(paired_rows[0]) or forbidden & set(v5_neutral_rows[0]):
        raise RuntimeError("V28 neutral package leaked evaluation fields")
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v28_neutral_a_pair_package",
        "status": "A_NEUTRAL_PAIR_PACKAGE_SEALED",
        "created_at": utc_now(),
        "evaluation_key_read_for_packaging": True,
        "labels_or_split_written_to_neutral_files": False,
        "threshold_or_feature_tuning": False,
        "paired_manifest": {"path": str(paired_path), "sha256": paired_sha, "rows": paired_count},
        "v5_neutral": {"path": str(v5_path), "sha256": v5_sha, "rows": v5_count},
        "link_modes": dict(link_modes),
        "config": {"path": str(CONFIG_PATH), "sha256": sha256_file(CONFIG_PATH)},
        "git": git_state(),
    }
    write_json(BLIND_ROOT / "prepare_receipt.json", receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


def fixed_window_starts(sample_count: int, window_samples: int, hop_samples: int) -> list[int]:
    if sample_count <= window_samples:
        return [0]
    starts = list(range(0, sample_count - window_samples + 1, hop_samples))
    last = sample_count - window_samples
    if starts[-1] != last:
        starts.append(last)
    return starts


def load_cohort(config: dict[str, Any]) -> np.ndarray:
    frozen = config["frozen_inputs"]
    manifest_path = resolve_path(frozen["cohort_manifest"])
    array_path = resolve_path(frozen["cohort_array"])
    manifest = read_json(manifest_path)
    matrix = np.asarray(np.load(array_path)["embeddings"], dtype=np.float32)
    key_to_index = {str(key): int(index) for key, index in manifest["key_to_index"].items()}
    keys = [str(key) for key in config["speaker_gate"]["fixed_cohort_keys"]]
    if len(keys) != 16 or len(set(keys)) != 16 or any(key not in key_to_index for key in keys):
        raise RuntimeError("invalid V28 fixed cohort")
    cohort = np.stack([matrix[key_to_index[key]] for key in keys], axis=0)
    norms = np.linalg.norm(cohort, axis=1, keepdims=True)
    return cohort / np.maximum(norms, 1e-8)


def embedding_stats(vector: np.ndarray, cohort: np.ndarray) -> tuple[float, float]:
    scores = np.asarray(vector, dtype=np.float32) @ cohort.T
    return float(np.mean(scores)), float(np.std(scores))


def asnorm(score: float, enrollment_stats: tuple[float, float], command_stats: tuple[float, float], std_floor: float) -> float:
    return 0.5 * (
        (score - enrollment_stats[0]) / max(enrollment_stats[1], std_floor)
        + (score - command_stats[0]) / max(command_stats[1], std_floor)
    )


def materialize_windows(rows: list[dict[str, Any]], gate: dict[str, Any]) -> tuple[list[dict[str, Any]], int]:
    if WINDOW_ROOT.exists():
        raise FileExistsError(f"refusing to overwrite V28 window root: {WINDOW_ROOT}")
    WINDOW_ROOT.mkdir(parents=True, exist_ok=False)
    window_s = float(gate["window_seconds"])
    hop_s = float(gate["hop_seconds"])
    manifest: list[dict[str, Any]] = []
    sample_rate_seen: int | None = None
    import soundfile as sf

    for index, row in enumerate(rows):
        command_path = (BLIND_ROOT / str(row["command_audio_path"])).resolve()
        audio, sample_rate = read_wav_mono(command_path)
        sample_rate_seen = int(sample_rate) if sample_rate_seen is None else sample_rate_seen
        if int(sample_rate) != sample_rate_seen:
            raise RuntimeError("V28 paired A audio has inconsistent sample rates")
        window_samples = max(1, round(window_s * sample_rate))
        hop_samples = max(1, round(hop_s * sample_rate))
        starts = fixed_window_starts(int(audio.size), window_samples, hop_samples)
        for window_index, start in enumerate(starts):
            value = np.asarray(audio[start : start + window_samples], dtype=np.float32)
            if value.size < window_samples:
                value = np.pad(value, (0, window_samples - value.size))
            path = WINDOW_ROOT / str(row["row_id"]) / f"window_{window_index:03d}.wav"
            path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(path, value, int(sample_rate), subtype="PCM_16")
            manifest.append({"row_id": str(row["row_id"]), "window_index": window_index, "path": str(path)})
        if (index + 1) % 200 == 0 or index + 1 == len(rows):
            print(f"V28 window materialization {index + 1}/{len(rows)}", flush=True)
    return manifest, int(sample_rate_seen or 0)


def raw_a(args: argparse.Namespace) -> None:
    config = load_config()
    verify_frozen_inputs(config)
    prepare_receipt_path = BLIND_ROOT / "prepare_receipt.json"
    if not prepare_receipt_path.is_file():
        raise FileNotFoundError("run V28 prepare-a before raw-a")
    if RAW_ROOT.exists():
        raise FileExistsError(f"refusing to overwrite V28 raw A root: {RAW_ROOT}")
    paired_path = BLIND_ROOT / "paired_manifest.jsonl"
    rows = read_jsonl(paired_path)
    expected_fields = {
        "row_id", "wake_audio_path", "command_audio_path", "wake_sha256", "command_sha256", "wake_duration_s", "command_duration_s"
    }
    if len(rows) != 1838 or any(set(row) != expected_fields for row in rows):
        raise RuntimeError("V28 paired manifest is not neutral or complete")
    for row in rows:
        for field, hash_field in (("wake_audio_path", "wake_sha256"), ("command_audio_path", "command_sha256")):
            path = (BLIND_ROOT / str(row[field])).resolve()
            if not path.is_file() or sha256_file(path) != str(row[hash_field]).upper():
                raise RuntimeError(f"V28 neutral audio hash mismatch: {path}")
    gate = config["speaker_gate"]
    window_rows, sample_rate = materialize_windows(rows, gate)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["MODELSCOPE_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import psutil
    import torch

    if not torch.cuda.is_available() and str(args.device).startswith("cuda"):
        raise RuntimeError("V28 raw A CAM++ inference requires CUDA")
    process = psutil.Process(os.getpid())
    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
    model_started = time.perf_counter()
    scorer = FunASRBatchSpeakerScorer(model=str(gate["model"]), device=str(args.device), batch_input=True)
    model_load_seconds = time.perf_counter() - model_started
    cohort = load_cohort(config)
    batch_size = int(args.batch_size or gate["batch_size"])
    wake_paths = [(BLIND_ROOT / str(row["wake_audio_path"])).resolve() for row in rows]
    all_paths = wake_paths + [Path(str(row["path"])) for row in window_rows]
    started = time.perf_counter()
    embeddings: dict[str, np.ndarray] = {}
    batch_details: list[dict[str, Any]] = []
    for offset in range(0, len(all_paths), batch_size):
        paths = all_paths[offset : offset + batch_size]
        batch_started = time.perf_counter()
        values = scorer.embed_many(paths)
        batch_details.append(
            {
                "offset": offset,
                "count": len(paths),
                "elapsed_s": round(time.perf_counter() - batch_started, 6),
                **scorer.last_batch_details,
            }
        )
        for path in paths:
            value = values[str(path.resolve())].detach().cpu().numpy().astype(np.float32, copy=False)
            embeddings[str(path.resolve())] = value / max(float(np.linalg.norm(value)), 1e-8)
        if min(offset + len(paths), len(all_paths)) % 512 < batch_size or offset + len(paths) == len(all_paths):
            print(f"V28 CAM++ embeddings {min(offset + len(paths), len(all_paths))}/{len(all_paths)}", flush=True)
    inference_seconds = time.perf_counter() - started
    windows_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in window_rows:
        windows_by_id[str(row["row_id"])].append(row)
    std_floor = float(gate["std_floor"])
    raw_floor = float(gate["raw_score_floor"])
    threshold = float(gate["presence_threshold"])
    raw_rows: list[dict[str, Any]] = []
    for row, wake_path in zip(rows, wake_paths, strict=True):
        enrollment = embeddings[str(wake_path.resolve())]
        enrollment_stats = embedding_stats(enrollment, cohort)
        normalized_scores: list[float] = []
        raw_scores: list[float] = []
        for window in sorted(windows_by_id[str(row["row_id"])], key=lambda value: int(value["window_index"])):
            command = embeddings[str(Path(str(window["path"])).resolve())]
            score = float(np.dot(enrollment, command))
            raw_scores.append(score)
            normalized_scores.append(asnorm(score, enrollment_stats, embedding_stats(command, cohort), std_floor))
        top_index = int(np.argmax(np.asarray(normalized_scores)))
        top_norm = float(normalized_scores[top_index])
        top_raw = float(max(raw_scores))
        raw_rows.append(
            {
                "row_id": str(row["row_id"]),
                "asnorm_top1": top_norm,
                "raw_top1": top_raw,
                "top_window_index": top_index,
                "window_count": len(normalized_scores),
                "presence": bool(top_norm >= threshold and top_raw >= raw_floor),
                "presence_threshold": threshold,
                "raw_score_floor": raw_floor,
            }
        )
    forbidden = {"split", "label", "reference", "cer", "pos", "neg", "original_id", "v5_rejected"}
    if forbidden & set(raw_rows[0]):
        raise RuntimeError("V28 raw A output leaked evaluation fields")
    RAW_ROOT.mkdir(parents=True, exist_ok=False)
    raw_path = RAW_ROOT / "asnorm_raw.jsonl"
    raw_sha, raw_count = write_jsonl(raw_path, raw_rows)
    runtime = {
        "model_load_seconds": round(model_load_seconds, 6),
        "inference_seconds": round(inference_seconds, 6),
        "sample_count": len(rows),
        "window_count": len(window_rows),
        "embedding_count": len(all_paths),
        "sample_rate": sample_rate,
        "batch_size": batch_size,
        "batch_supported_all": all(bool(row.get("batch_supported")) for row in batch_details),
        "rss_mb": round(process.memory_info().rss / (1024 * 1024), 3),
        "cuda_peak_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 3) if torch.cuda.is_available() else None,
        "cuda_peak_reserved_mb": round(torch.cuda.max_memory_reserved() / (1024 * 1024), 3) if torch.cuda.is_available() else None,
    }
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v28_blind_a_campp_asnorm_raw",
        "status": "A_ASNORM_RAW_SEALED",
        "created_at": utc_now(),
        "dataset_a_evaluation_key_read": False,
        "dataset_a_labels_read": False,
        "threshold_search": False,
        "threshold_source": gate["threshold_source"],
        "paired_manifest": {"path": str(paired_path), "sha256": sha256_file(paired_path), "rows": len(rows)},
        "raw": {"path": str(raw_path), "sha256": raw_sha, "rows": raw_count},
        "runtime": runtime,
        "config": {"path": str(CONFIG_PATH), "sha256": sha256_file(CONFIG_PATH)},
        "git": git_state(),
    }
    write_json(RAW_ROOT / "raw_receipt.json", receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


def guarded_text(value: str) -> tuple[str, list[str]]:
    text = CONTROL_TOKEN_RE.sub("", str(value or "")).strip()
    normalized = normalize_text(text)
    reasons: list[str] = []
    if not normalized:
        reasons.append("empty")
    if re.search(r"(.)\1{3,}", normalized) or re.search(r"(..)\1\1", normalized):
        reasons.append("repeated")
    invalid = 0
    for char in text:
        category = unicodedata.category(char)
        if char.isspace() or category[0] in {"P", "S"}:
            continue
        if not (char.isalnum() or "\u3400" <= char <= "\u9fff"):
            invalid += 1
    if invalid:
        reasons.append("invalid_characters")
    return text, reasons


def seal_a(_: argparse.Namespace) -> None:
    config = load_config()
    verify_frozen_inputs(config)
    if SEALED_ROOT.exists():
        raise FileExistsError(f"refusing to overwrite V28 sealed predictions: {SEALED_ROOT}")
    raw_receipt = read_json(RAW_ROOT / "raw_receipt.json")
    raw_path = Path(str(raw_receipt["raw"]["path"]))
    if sha256_file(raw_path) != str(raw_receipt["raw"]["sha256"]).upper():
        raise RuntimeError("V28 AS-Norm raw hash mismatch")
    scores = read_jsonl(raw_path)
    firered = read_jsonl(resolve_path(config["frozen_inputs"]["firered_raw"]))
    v5_rows = read_jsonl(resolve_path(config["dataset_boundary"]["neutral_v5"]))
    row_ids = [str(row["row_id"]) for row in scores]
    if len(row_ids) != 1838 or row_ids != [str(row["row_id"]) for row in firered] or row_ids != [str(row["row_id"]) for row in v5_rows]:
        raise RuntimeError("V28 seal inputs differ in row IDs/order")
    firered_by_id = {str(row["row_id"]): str(row.get("text") or "") for row in firered}
    v5_by_id = {str(row["row_id"]): row for row in v5_rows}
    sealed_rows: list[dict[str, Any]] = []
    for score in scores:
        row_id = str(score["row_id"])
        candidate, guard_reasons = guarded_text(firered_by_id[row_id])
        v5 = v5_by_id[row_id]
        v5_text = str(v5.get("v5_text") or "")
        safe_text = candidate if not guard_reasons else v5_text
        v5_rejected = bool(v5["v5_rejected"])
        presence = bool(score["presence"])
        accepted_guarded = safe_text if not v5_rejected else ""
        rescue_guarded = safe_text if (not v5_rejected or presence) else ""
        full_gate_guarded = safe_text if presence else ""
        sealed_rows.append(
            {
                "row_id": row_id,
                "presence": presence,
                "asnorm_top1": float(score["asnorm_top1"]),
                "raw_top1": float(score["raw_top1"]),
                "guard_reasons": guard_reasons,
                "v28_accepted_guarded": accepted_guarded,
                "v28_rescue_guarded": rescue_guarded,
                "v28_full_gate_guarded": full_gate_guarded,
            }
        )
    forbidden = {"split", "label", "reference", "cer", "pos", "neg", "original_id"}
    if forbidden & set(sealed_rows[0]):
        raise RuntimeError("V28 sealed predictions leaked evaluation fields")
    SEALED_ROOT.mkdir(parents=True, exist_ok=False)
    prediction_path = SEALED_ROOT / "predictions.jsonl"
    prediction_sha, count = write_jsonl(prediction_path, sealed_rows)
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v28_blind_a_predictions",
        "status": "A_PREDICTIONS_SEALED_BEFORE_LABEL_JOIN",
        "created_at": utc_now(),
        "dataset_a_evaluation_key_read": False,
        "dataset_a_labels_read": False,
        "threshold_search": False,
        "a_derived_lexicon_used": False,
        "prediction": {"path": str(prediction_path), "sha256": prediction_sha, "rows": count},
        "asnorm_raw_receipt": {"path": str(RAW_ROOT / "raw_receipt.json"), "sha256": sha256_file(RAW_ROOT / "raw_receipt.json")},
        "firered_raw_sha256": sha256_file(resolve_path(config["frozen_inputs"]["firered_raw"])),
        "v5_neutral_sha256": sha256_file(resolve_path(config["dataset_boundary"]["neutral_v5"])),
        "guard_counts": dict(
            sorted(
                {
                    reason: sum(reason in row["guard_reasons"] for row in sealed_rows)
                    for reason in {reason for row in sealed_rows for reason in row["guard_reasons"]}
                }.items()
            )
        ),
        "config": {"path": str(CONFIG_PATH), "sha256": sha256_file(CONFIG_PATH)},
        "git": git_state(),
    }
    write_json(SEALED_ROOT / "seal_receipt.json", receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


def load_clusters(path: Path, row_ids: list[str]) -> dict[str, str]:
    rows = read_jsonl(path)
    result: dict[str, str] = {}
    for row in rows:
        row_id = str(row.get("row_id") or row.get("id") or "")
        cluster = str(row.get("cluster_id") or row.get("cluster") or row_id)
        if row_id:
            result[row_id] = cluster
    return {row_id: result.get(row_id, row_id) for row_id in row_ids}


def profile_metrics(
    profile: str,
    positive_ids: list[str],
    negative_ids: list[str],
    references: dict[str, str],
    predictions: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    errors: dict[str, int] = {}
    ref_chars: dict[str, int] = {}
    exact: dict[str, bool] = {}
    for row_id in positive_ids:
        error, chars = cer_counts(references[row_id], str(predictions[row_id].get(profile) or ""))
        errors[row_id] = int(error)
        ref_chars[row_id] = int(chars)
        exact[row_id] = normalize_text(references[row_id]) == normalize_text(str(predictions[row_id].get(profile) or ""))
    rejected = {row_id: not bool(normalize_text(str(predictions[row_id].get(profile) or ""))) for row_id in negative_ids}
    total_errors = sum(errors.values())
    total_ref = sum(ref_chars.values())
    rr = sum(rejected.values()) / max(1, len(negative_ids))
    cer = total_errors / max(1, total_ref)
    return {
        "profile": profile,
        "cer": cer,
        "errors": total_errors,
        "ref_chars": total_ref,
        "rr": rr,
        "negative_rejected": sum(rejected.values()),
        "positive_exact_rate": sum(exact.values()) / max(1, len(exact)),
        "quality_equal": 0.5 * (1.0 - cer) + 0.5 * rr,
        "quality_weighted_80": 0.4 * (1.0 - cer) + 0.4 * rr,
        "errors_by_id": errors,
        "ref_chars_by_id": ref_chars,
        "negative_rejected_by_id": rejected,
    }


def paired_cluster_bootstrap(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    positive_ids: list[str],
    negative_ids: list[str],
    clusters: dict[str, str],
    seed: int,
    replicates: int,
) -> dict[str, Any]:
    grouped: dict[str, list[str]] = defaultdict(list)
    for row_id in positive_ids + negative_ids:
        grouped[clusters[row_id]].append(row_id)
    cluster_ids = sorted(grouped)
    positive_set = set(positive_ids)
    negative_set = set(negative_ids)
    rng = random.Random(seed)
    cer_deltas: list[float] = []
    rr_deltas: list[float] = []
    quality_deltas: list[float] = []
    for _ in range(replicates):
        sampled_clusters = [rng.choice(cluster_ids) for _ in cluster_ids]
        sampled = [row_id for cluster in sampled_clusters for row_id in grouped[cluster]]
        pos = [row_id for row_id in sampled if row_id in positive_set]
        neg = [row_id for row_id in sampled if row_id in negative_set]
        if not pos or not neg:
            continue
        base_ref = sum(baseline["ref_chars_by_id"][row_id] for row_id in pos)
        cand_ref = sum(candidate["ref_chars_by_id"][row_id] for row_id in pos)
        base_cer = sum(baseline["errors_by_id"][row_id] for row_id in pos) / max(1, base_ref)
        cand_cer = sum(candidate["errors_by_id"][row_id] for row_id in pos) / max(1, cand_ref)
        base_rr = sum(baseline["negative_rejected_by_id"][row_id] for row_id in neg) / len(neg)
        cand_rr = sum(candidate["negative_rejected_by_id"][row_id] for row_id in neg) / len(neg)
        cer_deltas.append(cand_cer - base_cer)
        rr_deltas.append(cand_rr - base_rr)
        quality_deltas.append((0.5 * (1 - cand_cer) + 0.5 * cand_rr) - (0.5 * (1 - base_cer) + 0.5 * base_rr))
    def summary(values: list[float], better: str) -> dict[str, Any]:
        array = np.asarray(values, dtype=np.float64)
        p = float(np.mean(array >= 0.0)) if better == "lower" else float(np.mean(array <= 0.0))
        return {
            "observed_direction": better,
            "replicates": len(values),
            "p_not_better": p,
            "ci95": [float(np.quantile(array, 0.025)), float(np.quantile(array, 0.975))],
            "median": float(np.median(array)),
        }
    return {
        "seed": seed,
        "cluster_count": len(cluster_ids),
        "cer_delta_candidate_minus_v5": summary(cer_deltas, "lower"),
        "rr_delta_candidate_minus_v5": summary(rr_deltas, "higher"),
        "quality_delta_candidate_minus_v5": summary(quality_deltas, "higher"),
    }


def evaluate_a(args: argparse.Namespace) -> None:
    config = load_config()
    verify_frozen_inputs(config)
    if EVAL_ROOT.exists():
        raise FileExistsError(f"refusing to overwrite V28 evaluation: {EVAL_ROOT}")
    seal_receipt = read_json(SEALED_ROOT / "seal_receipt.json")
    prediction_path = Path(str(seal_receipt["prediction"]["path"]))
    if sha256_file(prediction_path) != str(seal_receipt["prediction"]["sha256"]).upper():
        raise RuntimeError("V28 sealed prediction hash mismatch")
    sealed = read_jsonl(prediction_path)
    key_rows = read_jsonl(resolve_path(config["dataset_boundary"]["evaluation_key"]))
    v5_neutral = read_jsonl(resolve_path(config["dataset_boundary"]["neutral_v5"]))
    row_ids = [str(row["row_id"]) for row in key_rows]
    if row_ids != [str(row["row_id"]) for row in sealed] or row_ids != [str(row["row_id"]) for row in v5_neutral]:
        raise RuntimeError("V28 evaluation row IDs/order differ")
    key_by_id = {str(row["row_id"]): row for row in key_rows}
    predictions = {str(row["row_id"]): dict(row) for row in sealed}
    for row in v5_neutral:
        predictions[str(row["row_id"])]["v5"] = str(row.get("v5_text") or "")
    positive_ids = [row_id for row_id in row_ids if str(key_by_id[row_id]["split"]) == "pos"]
    negative_ids = [row_id for row_id in row_ids if str(key_by_id[row_id]["split"]) == "neg"]
    references = {row_id: str(key_by_id[row_id].get("reference_text") or "") for row_id in positive_ids}
    profile_names = ["v5"] + [str(row["id"]) for row in config["candidate_profiles"]]
    metrics = {profile: profile_metrics(profile, positive_ids, negative_ids, references, predictions) for profile in profile_names}
    clusters = load_clusters((ROOT / "outputs" / "v25a" / "evaluation" / "cluster_assignments.jsonl").resolve(), row_ids)
    bootstraps = {
        profile: paired_cluster_bootstrap(
            metrics["v5"], metrics[profile], positive_ids, negative_ids, clusters, int(args.bootstrap_seed), int(args.bootstrap_replicates)
        )
        for profile in profile_names
        if profile != "v5"
    }
    compact_metrics = {
        profile: {key: value for key, value in result.items() if not key.endswith("_by_id")}
        for profile, result in metrics.items()
    }
    detail_rows: list[dict[str, Any]] = []
    for row_id in row_ids:
        key = key_by_id[row_id]
        item: dict[str, Any] = {
            "row_id": row_id,
            "split": key["split"],
            "original_id": key["original_id"],
            "presence": predictions[row_id]["presence"],
            "asnorm_top1": predictions[row_id]["asnorm_top1"],
            "raw_top1": predictions[row_id]["raw_top1"],
            "guard_reasons": "|".join(predictions[row_id]["guard_reasons"]),
            "reference_text": references.get(row_id, ""),
        }
        for profile in profile_names:
            text = str(predictions[row_id].get(profile) or "")
            item[f"{profile}_text"] = text
            if row_id in references:
                item[f"{profile}_errors"] = cer_counts(references[row_id], text)[0]
            else:
                item[f"{profile}_rejected"] = not bool(normalize_text(text))
        detail_rows.append(item)
    EVAL_ROOT.mkdir(parents=True, exist_ok=False)
    detail_path = EVAL_ROOT / "v28_rows.csv"
    write_csv(detail_path, detail_rows)
    baseline = compact_metrics["v5"]
    acceptance = config["acceptance"]
    gates: dict[str, dict[str, bool]] = {}
    for profile in profile_names[1:]:
        result = compact_metrics[profile]
        bootstrap = bootstraps[profile]
        gates[profile] = {
            "cer_improvement_ge_min": result["cer"] <= baseline["cer"] - float(acceptance["minimum_absolute_cer_improvement_vs_v5"]),
            "rr_ge_min": result["rr"] >= float(acceptance["minimum_rr"]),
            "quality_improves": result["quality_equal"] > baseline["quality_equal"],
            "quality_bootstrap_p_lt_0_05": bootstrap["quality_delta_candidate_minus_v5"]["p_not_better"] < float(acceptance["paired_cluster_bootstrap_p_max"]),
            "external_expanded_validation_pending": False,
        }
    pareto: list[str] = []
    for left in profile_names:
        dominated = any(
            right != left
            and compact_metrics[right]["cer"] <= compact_metrics[left]["cer"]
            and compact_metrics[right]["rr"] >= compact_metrics[left]["rr"]
            and (
                compact_metrics[right]["cer"] < compact_metrics[left]["cer"]
                or compact_metrics[right]["rr"] > compact_metrics[left]["rr"]
            )
            for right in profile_names
        )
        if not dominated:
            pareto.append(left)
    best_quality = max(profile_names, key=lambda profile: compact_metrics[profile]["quality_equal"])
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v28_a_shadow_evaluation",
        "status": "A_SHADOW_EVALUATED_EXTERNAL_VALIDATION_PENDING",
        "created_at": utc_now(),
        "labels_joined_only_after_prediction_seal": True,
        "threshold_or_feature_tuning_on_a": False,
        "a_derived_lexicon_used": False,
        "metrics": compact_metrics,
        "paired_cluster_bootstrap": bootstraps,
        "gates": gates,
        "pareto_frontier": pareto,
        "best_a_quality_profile_diagnostic_only": best_quality,
        "promotion_blocker": "Expanded external target-absent validation is required; A is development-only and cannot authorize promotion.",
        "sealed_prediction": seal_receipt["prediction"],
        "detail_rows": {"path": str(detail_path), "sha256": sha256_file(detail_path), "rows": len(detail_rows)},
        "config": {"path": str(CONFIG_PATH), "sha256": sha256_file(CONFIG_PATH)},
        "git": git_state(),
    }
    receipt_path = EVAL_ROOT / "v28_evaluation_receipt.json"
    write_json(receipt_path, receipt)
    experiment_row = {
        "timestamp": utc_now(),
        "version": "V28",
        "protocol_id": config["protocol_id"],
        "git_commit": receipt["git"]["commit"],
        "random_seed": int(args.bootstrap_seed),
        "feature_set": "FireRed_raw+CAMPP_symmetric_ASNorm_0.8s",
        "regularization": "none",
        "threshold": config["speaker_gate"]["presence_threshold"],
        "best_profile_diagnostic_only": best_quality,
        "cer": compact_metrics[best_quality]["cer"],
        "rr": compact_metrics[best_quality]["rr"],
        "quality_equal": compact_metrics[best_quality]["quality_equal"],
        "decision": receipt["status"],
    }
    write_csv(EVAL_ROOT / "experiment_matrix.csv", [experiment_row])
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("prepare-a")
    raw_parser = subparsers.add_parser("raw-a")
    raw_parser.add_argument("--device", default="cuda")
    raw_parser.add_argument("--batch-size", type=int, default=None)
    subparsers.add_parser("seal-a")
    evaluate_parser = subparsers.add_parser("evaluate-a")
    evaluate_parser.add_argument("--bootstrap-seed", type=int, default=20260813)
    evaluate_parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "prepare-a":
        prepare_a(args)
    elif args.command == "raw-a":
        raw_a(args)
    elif args.command == "seal-a":
        seal_a(args)
    elif args.command == "evaluate-a":
        evaluate_a(args)
    else:
        raise RuntimeError(f"unknown V28 command: {args.command}")


if __name__ == "__main__":
    main()
