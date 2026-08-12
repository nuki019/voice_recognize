"""V27h external-only FPR-calibrated CAM++ AS-Norm validation.

V27h keeps the frozen V27g CAM++ cohort and score formula.  It derives one
presence threshold from an independent external dev recipe, seals that
threshold, and evaluates one newly materialized external test.  Dataset A,
``src.infer``, and the formal submission path are deliberately unreachable.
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
import sys
import time
from typing import Any, Iterable

import numpy as np

from .batched_speaker import FunASRBatchSpeakerScorer
from .v25b_phase1_data import AudioStore
from .v25b_phase1_data import render_recipe
from .v25b_phase1_data import read_json
from .v25b_phase1_data import read_recipes
from .v27c_external_pse import source_catalog
from .v27c_external_pse import split_speakers
from .v27c_external_pse import stable_int
from .v27e_external_campp_sliding_target_evidence import atomic_json
from .v27e_external_campp_sliding_target_evidence import cluster_bootstrap
from .v27e_external_campp_sliding_target_evidence import fixed_window_starts
from .v27e_external_campp_sliding_target_evidence import memory_snapshot
from .v27e_external_campp_sliding_target_evidence import sha256_file


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "v27h_external_fpr_calibrated_asnorm_protocol.json"
V27H_ROOT = Path(r"D:\XH-202615_V27h_external_fpr_calibrated_asnorm")
SOURCE_ROOT = Path(r"D:\XH-202615_V25b_external_data\phase1")
V27C_ROOT = Path(r"D:\XH-202615_V27c_external_pse")
V27D_ROOT = Path(r"D:\XH-202615_V27d_phase_consistent_pse")
SAMPLE_RATE = 16000


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def canonical_jsonl(path: Path, rows: Iterable[dict[str, Any]], *, refuse_existing: bool = False) -> str:
    if refuse_existing and path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    digest = hashlib.sha256()
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            line = canonical_json(row) + "\n"
            handle.write(line)
            digest.update(line.encode("utf-8"))
    os.replace(temporary, path)
    return digest.hexdigest().upper()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def artifact(path: Path, *, rows: int | None = None) -> dict[str, Any]:
    value: dict[str, Any] = {"path": str(path), "sha256": sha256_file(path)}
    if rows is not None:
        value["rows"] = rows
    return value


def load_config() -> dict[str, Any]:
    value = read_json(CONFIG)
    if value.get("protocol_id") != "XH-202615-V27h-external-fpr-calibrated-asnorm-v1":
        raise RuntimeError("unexpected V27h protocol id")
    return value


def resolve_config_path(value: str) -> Path:
    path = Path(value)
    return (ROOT / path).resolve() if not path.is_absolute() else path.resolve()


def load_base_embeddings() -> dict[str, np.ndarray]:
    manifest = read_json(V27C_ROOT / "embeddings_manifest.json")
    matrix = np.asarray(np.load(V27C_ROOT / "embeddings.npz")["embeddings"], dtype=np.float32)
    result = {
        str(key): matrix[int(index)]
        for key, index in manifest["key_to_index"].items()
    }
    if len(result) != matrix.shape[0]:
        raise RuntimeError("frozen CAM++ embedding manifest mismatch")
    return result


def payload_key(payload: dict[str, Any] | None) -> str | None:
    if not payload:
        return None
    return f"{payload['dataset_id']}::{payload['path']}"


def recipe_payload_keys(recipe: dict[str, Any]) -> set[str]:
    result: set[str] = set()
    for field in ("enrollment", "wrong_enrollment", "target", "non_target", "noise", "rir", "enrollment_noise"):
        key = payload_key(recipe.get(field))
        if key is not None:
            result.add(key)
    return result


def validate_boundary(config: dict[str, Any]) -> None:
    checks = [
        (resolve_config_path(config["dataset_boundary"]["speaker_split_manifest"]), config["dataset_boundary"]["speaker_split_manifest_sha256"]),
        (Path(config["dataset_boundary"]["calibration_recipe"]), config["dataset_boundary"]["calibration_recipe_sha256"]),
        (Path(config["dataset_boundary"]["blocked_test_recipe"]), config["dataset_boundary"]["blocked_test_recipe_sha256"]),
        (Path(config["dataset_boundary"]["blocked_test_source_manifest"]), config["dataset_boundary"]["blocked_test_source_manifest_sha256"]),
        (V27C_ROOT / "embeddings.npz", config["base_embeddings"]["array_sha256"]),
        (V27C_ROOT / "embeddings_manifest.json", config["base_embeddings"]["manifest_sha256"]),
    ]
    for path, expected in checks:
        if sha256_file(path) != str(expected).upper():
            raise RuntimeError(f"V27h boundary hash mismatch: {path}")
    source = SOURCE_ROOT.resolve()
    if "dataseta" in {part.lower() for part in source.parts}:
        raise RuntimeError(f"Dataset A path is forbidden: {source}")
    if not (source / "source_audio" / "aishell3_slr93").is_dir():
        raise FileNotFoundError(source / "source_audio" / "aishell3_slr93")


def cohort_keys(config: dict[str, Any], embeddings: dict[str, np.ndarray]) -> list[str]:
    keys = [str(value) for value in config["fixed_cohort"]["keys"]]
    if len(keys) != 16 or len(set(keys)) != 16:
        raise RuntimeError("V27h fixed cohort must contain 16 unique keys")
    if any(key not in embeddings for key in keys):
        raise RuntimeError("V27h fixed cohort key is absent from frozen embeddings")
    if any("::train/" not in key for key in keys):
        raise RuntimeError("V27h cohort is not train-only")
    return keys


def speech_speakers(recipes: list[dict[str, Any]]) -> set[str]:
    return {
        str(payload["speaker_id"])
        for recipe in recipes
        for field in ("target", "enrollment", "wrong_enrollment", "non_target")
        if (payload := recipe.get(field)) is not None and payload.get("speaker_id")
    }


def payload_from_record(record: Any | None) -> dict[str, str] | None:
    if record is None:
        return None
    return {
        "dataset_id": str(record.dataset_id),
        "speaker_id": str(record.speaker_id),
        "utterance_id": str(record.utterance_id),
        "path": str(record.path),
    }


def blocked_keys(path: Path) -> set[str]:
    recipes = read_recipes(path)
    return set().union(*(recipe_payload_keys(recipe) for recipe in recipes))


def choose_record(records: list[Any], blocked: set[str], rng: np.random.Generator, *, exclude: set[str] | None = None) -> Any:
    excluded = exclude or set()
    available = [record for record in records if f"{record.dataset_id}::{record.path}" not in blocked and f"{record.dataset_id}::{record.path}" not in excluded]
    if not available:
        raise RuntimeError("V27h cannot find a source-disjoint external utterance")
    return available[int(rng.integers(0, len(available)))]


def generate_disjoint_test_recipes(config: dict[str, Any], blocked: set[str]) -> list[dict[str, Any]]:
    split_manifest = read_json(resolve_config_path(config["dataset_boundary"]["speaker_split_manifest"]))
    split_speakers(split_manifest)
    catalog = source_catalog(split_manifest)
    split = str(config["test_materialization"]["split"])
    groups = sorted(group for group in catalog.eligible_groups(split) if group[0] == "aishell3_slr93")
    if len(groups) < 3:
        raise RuntimeError("V27h test split has too few AISHELL-3 speaker groups")
    conditions = tuple(str(item) for item in config["test_materialization"]["conditions"])
    count = int(config["test_materialization"]["count_per_condition"])
    durations = (1.0, 2.0, 4.0)
    enrollment_durations = (1.0, 2.0, 3.0)
    overlap_values = (0, 50, 100)
    snr_values = (-5.0, 0.0, 5.0, 10.0)
    sir_values = (-5.0, 0.0, 5.0, 10.0)
    rir_probabilities = (0.0, 0.5)
    seed_base = int(config["test_materialization"]["seed_base"])
    noise_candidates = [
        {"dataset_id": "musan_slr17", "path": str(path)}
        for path in catalog.noise[split]
        if f"musan_slr17::{path}" not in blocked
    ]
    rir_candidates = [
        {"dataset_id": "rirs_noises_slr28", "path": str(path)}
        for path in catalog.rir[split]
        if f"rirs_noises_slr28::{path}" not in blocked
    ]
    if not noise_candidates or not rir_candidates:
        raise RuntimeError("V27h has no source-disjoint noise or RIR candidates")

    def available(group: tuple[str, str]) -> list[Any]:
        return [record for record in catalog.records(split, group) if f"{record.dataset_id}::{record.path}" not in blocked]

    rows: list[dict[str, Any]] = []
    for condition in conditions:
        for ordinal in range(count):
            recipe_seed = stable_int(seed_base, "v27h", condition, ordinal)
            rng = np.random.default_rng(recipe_seed)
            target_needed = condition in {"target_only", "target_plus_non_target", "target_plus_noise", "target_plus_non_target_plus_noise"}
            enrollment_groups = [group for group in groups if len(available(group)) >= (2 if target_needed else 1)]
            if not enrollment_groups:
                raise RuntimeError(f"no disjoint enrollment group for condition={condition}")
            enrollment_group = enrollment_groups[int(rng.integers(0, len(enrollment_groups)))]
            enrollment_records = available(enrollment_group)
            enrollment = enrollment_records[int(rng.integers(0, len(enrollment_records)))]
            enrollment_key = f"{enrollment.dataset_id}::{enrollment.path}"
            target = None
            if target_needed:
                target = choose_record(enrollment_records, blocked, rng, exclude={enrollment_key})
            non_target = None
            if "non_target" in condition:
                non_groups = [group for group in groups if group != enrollment_group and available(group)]
                non_group = non_groups[int(rng.integers(0, len(non_groups)))]
                non_target = choose_record(available(non_group), blocked, rng)
            wrong_groups = [group for group in groups if group != enrollment_group and available(group)]
            wrong_group = wrong_groups[int(rng.integers(0, len(wrong_groups)))]
            wrong_enrollment = choose_record(available(wrong_group), blocked, rng)
            duration_s = float(durations[int(rng.integers(0, len(durations)))])
            enrollment_duration_s = float(enrollment_durations[int(rng.integers(0, len(enrollment_durations)))])
            overlap = int(overlap_values[int(rng.integers(0, len(overlap_values)))]) if non_target is not None else 0
            use_rir = bool(rng.random() < float(rir_probabilities[int(rng.integers(0, len(rir_probabilities)))]))
            noise = None
            if "noise" in condition:
                noise = noise_candidates[int(rng.integers(0, len(noise_candidates)))]
            rir = rir_candidates[int(rng.integers(0, len(rir_candidates)))] if use_rir else None
            rows.append(
                {
                    "schema_version": 1,
                    "recipe_id": f"v27h_test_{len(rows):07d}_{condition}",
                    "split": split,
                    "condition": condition,
                    "recipe_seed": int(recipe_seed),
                    "base_seed": seed_base,
                    "enrollment": payload_from_record(enrollment),
                    "wrong_enrollment": payload_from_record(wrong_enrollment),
                    "target": payload_from_record(target),
                    "non_target": payload_from_record(non_target),
                    "noise": noise,
                    "rir": rir,
                    "enrollment_noise": None,
                    "target_present": bool(target is not None),
                    "target_duration_s": duration_s,
                    "enrollment_duration_s": enrollment_duration_s,
                    "target_start_s": 0.0,
                    "non_target_start_s": round(duration_s * (1.0 - overlap / 100.0), 6) if non_target is not None else None,
                    "overlap_percent": overlap,
                    "snr_db": float(snr_values[int(rng.integers(0, len(snr_values)))]) if noise is not None and target is not None else None,
                    "sir_db": float(sir_values[int(rng.integers(0, len(sir_values)))]) if non_target is not None and target is not None else None,
                    "rir_probability": 1.0 if rir is not None else 0.0,
                    "label_method": "source_waveform_target_reference_external_only_v1",
                }
            )
    if len(rows) != len(conditions) * count:
        raise RuntimeError("unexpected V27h test recipe count")
    overlap = set().union(*(recipe_payload_keys(recipe) for recipe in rows)) & blocked
    if overlap:
        raise RuntimeError(f"V27h generated test reuses blocked source paths: {sorted(overlap)[:5]}")
    return rows


def load_audio(path: Path) -> np.ndarray:
    import soundfile as sf

    audio, sample_rate = sf.read(path, dtype="float32", always_2d=False)
    if int(sample_rate) != SAMPLE_RATE:
        raise RuntimeError(f"unexpected sample rate for {path}: {sample_rate}")
    value = np.asarray(audio, dtype=np.float32)
    if value.ndim == 2:
        value = value.mean(axis=1)
    return np.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)


def write_wav(path: Path, audio: np.ndarray) -> None:
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.asarray(audio, dtype=np.float32), SAMPLE_RATE, subtype="PCM_16")


def materialize_split(split: str, recipes: list[dict[str, Any]], store: AudioStore, root: Path) -> dict[str, Any]:
    window_samples = round(0.8 * SAMPLE_RATE)
    hop_samples = round(0.4 * SAMPLE_RATE)
    window_rows: list[dict[str, Any]] = []
    case_rows: list[dict[str, Any]] = []
    source_rows: list[dict[str, Any]] = []
    mixture_root = root / "materialized" / split / "mixtures"
    windows_root = root / "materialized" / split / "windows"
    for index, recipe in enumerate(recipes):
        case_id = f"{split}_case_{index:04d}"
        rendered = render_recipe(recipe, store)
        mixture = np.asarray(rendered["mixture"], dtype=np.float32)
        mixture_path = mixture_root / f"{case_id}.wav"
        write_wav(mixture_path, mixture)
        starts = fixed_window_starts(int(mixture.size), window_samples, hop_samples)
        for window_index, start in enumerate(starts):
            stop = min(start + window_samples, int(mixture.size))
            window = mixture[start:stop]
            if window.size < window_samples:
                window = np.pad(window, (0, window_samples - window.size))
            window_path = windows_root / case_id / f"window_{window_index:03d}.wav"
            write_wav(window_path, window)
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
                "mixture_samples": int(mixture.size),
                "window_count": len(starts),
            }
        )
        case_rows.append(
            {
                "case_id": case_id,
                "correct_embedding_key": payload_key(recipe["enrollment"]),
                "wrong_embedding_key": payload_key(recipe["wrong_enrollment"]),
            }
        )
    window_path = root / "manifests" / f"{split}_window_manifest.jsonl"
    case_path = root / "manifests" / f"{split}_inference_key.jsonl"
    source_path = root / "manifests" / f"{split}_mixture_source_manifest.jsonl"
    return {
        "window_path": window_path,
        "case_path": case_path,
        "source_path": source_path,
        "window_rows": window_rows,
        "case_rows": case_rows,
        "source_rows": source_rows,
        "window_sha256": canonical_jsonl(window_path, window_rows, refuse_existing=True),
        "case_sha256": canonical_jsonl(case_path, case_rows, refuse_existing=True),
        "source_sha256": canonical_jsonl(source_path, source_rows, refuse_existing=True),
    }


def freeze(args: argparse.Namespace) -> None:
    config = load_config()
    validate_boundary(config)
    if V27H_ROOT.exists() and any(V27H_ROOT.iterdir()):
        raise FileExistsError(f"refusing to overwrite V27h root: {V27H_ROOT}")
    calibration_path = Path(config["dataset_boundary"]["calibration_recipe"])
    calibration_recipes = read_recipes(calibration_path)
    if len(calibration_recipes) != int(config["dataset_boundary"]["calibration_recipe_rows"]):
        raise RuntimeError("unexpected V27h calibration recipe count")
    blocked_path = Path(config["dataset_boundary"]["blocked_test_recipe"])
    blocked = blocked_keys(blocked_path)
    test_recipes = generate_disjoint_test_recipes(config, blocked)
    test_speakers = speech_speakers(test_recipes)
    cohort_speakers = {key.split("/", 3)[2] for key in config["fixed_cohort"]["keys"]}
    if test_speakers & cohort_speakers:
        raise RuntimeError(f"V27h test speaker overlaps fixed cohort: {sorted(test_speakers & cohort_speakers)}")
    V27H_ROOT.mkdir(parents=True, exist_ok=True)
    (V27H_ROOT / "recipes").mkdir(parents=True, exist_ok=True)
    (V27H_ROOT / "manifests").mkdir(parents=True, exist_ok=True)
    (V27H_ROOT / "recipes" / "dev.jsonl").write_bytes(calibration_path.read_bytes())
    canonical_jsonl(V27H_ROOT / "recipes" / "test.jsonl", test_recipes, refuse_existing=True)
    store = AudioStore(SOURCE_ROOT, cache_bytes=256 * 1024 * 1024)
    materialized = {
        "dev": materialize_split("dev", calibration_recipes, store, V27H_ROOT),
        "test": materialize_split("test", test_recipes, store, V27H_ROOT),
    }
    freeze_receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v27h_external_fpr_calibrated_asnorm_protocol_freeze",
        "status": "FROZEN_EXTERNAL_FPR_CALIBRATION_PROTOCOL",
        "created_at": utc_now(),
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "formal_submission_modified": False,
        "config": artifact(CONFIG),
        "source_root": str(SOURCE_ROOT),
        "speaker_split_manifest": artifact(resolve_config_path(config["dataset_boundary"]["speaker_split_manifest"])),
        "calibration_recipe": artifact(calibration_path, rows=len(calibration_recipes)),
        "blocked_test_recipe": artifact(blocked_path, rows=len(read_recipes(blocked_path))),
        "new_test_recipe": artifact(V27H_ROOT / "recipes" / "test.jsonl", rows=len(test_recipes)),
        "blocked_source_keys": len(blocked),
        "new_test_source_disjoint": True,
        "new_test_speaker_count": len(test_speakers),
        "fixed_cohort": {"keys": config["fixed_cohort"]["keys"], "count": len(config["fixed_cohort"]["keys"])},
        "materialized": {
            split: {
                "window_manifest": artifact(value["window_path"], rows=len(value["window_rows"])),
                "inference_key": artifact(value["case_path"], rows=len(value["case_rows"])),
                "mixture_source_manifest": artifact(value["source_path"], rows=len(value["source_rows"])),
            }
            for split, value in materialized.items()
        },
        "windowing": config["windowing"],
        "scoring": config["scoring"],
        "calibration": config["calibration"],
        "labels_joined": False,
        "threshold_locked": False,
        "notes": [
            "The dev recipe is the pre-existing external V27c dev recipe and is the only calibration source.",
            "The test recipe is newly materialized with the fixed V27h seed and has zero payload-path overlap with V27g/V27d test.",
            "No Dataset A, ASR, or formal submission path is accessible to this protocol.",
        ],
    }
    atomic_json(V27H_ROOT / "protocol_freeze_receipt.json", freeze_receipt, refuse_existing=True)
    print(json.dumps({"status": freeze_receipt["status"], "dev_cases": len(calibration_recipes), "test_cases": len(test_recipes), "test_source_overlap": 0, "receipt": str(V27H_ROOT / "protocol_freeze_receipt.json")}, ensure_ascii=False, indent=2))


def smoke(args: argparse.Namespace) -> None:
    config = load_config()
    validate_boundary(config)
    freeze_path = V27H_ROOT / "protocol_freeze_receipt.json"
    output = V27H_ROOT / "smoke" / "asnorm_smoke_receipt.json"
    if not freeze_path.is_file():
        raise FileNotFoundError("V27h freeze must complete before smoke")
    if output.exists():
        raise FileExistsError(output)
    import torch

    window_manifest = read_jsonl(V27H_ROOT / "manifests" / "test_window_manifest.jsonl")
    paths = [Path(row["path"]) for row in window_manifest[:4]]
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
        finite.append(bool(np.isfinite(left).all()) and bool(np.isfinite(right).all()))
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v27h_external_campp_smoke",
        "status": "SMOKE_PASS" if diffs and max(diffs) == 0.0 and all(finite) and torch.cuda.is_available() else "SMOKE_FAIL",
        "created_at": utc_now(),
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "formal_submission_modified": False,
        "window_count": len(paths),
        "max_abs_embedding_diff": max(diffs) if diffs else None,
        "finite": all(finite),
        "exact_repeat": bool(diffs and max(diffs) == 0.0),
        "batch_details": scorer.last_batch_details,
        "torch_cuda": bool(torch.cuda.is_available()),
    }
    atomic_json(output, receipt, refuse_existing=True)
    if receipt["status"] != "SMOKE_PASS":
        raise RuntimeError(json.dumps(receipt, ensure_ascii=False))
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


def embedding_stats(vector: np.ndarray, cohort: np.ndarray) -> dict[str, float]:
    scores = np.asarray(vector, dtype=np.float32) @ cohort.T
    ordered = np.sort(scores)[::-1]
    return {"mean": float(np.mean(scores)), "std": float(np.std(scores)), "top4_mean": float(np.mean(ordered[:4]))}


def write_embedding_archive(path: Path, manifest_path: Path, embeddings: dict[str, np.ndarray], keys: list[str]) -> None:
    matrix = np.stack([np.asarray(embeddings[key], dtype=np.float32) for key in keys], axis=0)
    partial = path.with_name(f".{path.name}.{os.getpid()}.partial.npz")
    np.savez_compressed(partial, embeddings=matrix)
    os.replace(partial, path)
    manifest = {
        "schema_version": 1,
        "artifact_type": "v27h_enrollment_embedding_subset",
        "keys": keys,
        "dimension": int(matrix.shape[1]),
        "array_sha256": sha256_file(path),
        "dataset_a_accessed": False,
    }
    atomic_json(manifest_path, manifest, refuse_existing=True)


def raw(args: argparse.Namespace) -> None:
    config = load_config()
    validate_boundary(config)
    split = str(args.split)
    if split not in {"dev", "test"}:
        raise ValueError("split must be dev or test")
    freeze_path = V27H_ROOT / "protocol_freeze_receipt.json"
    smoke_path = V27H_ROOT / "smoke" / "asnorm_smoke_receipt.json"
    if not freeze_path.is_file() or read_json(smoke_path).get("status") != "SMOKE_PASS":
        raise FileNotFoundError("V27h freeze and smoke must pass before raw")
    if split == "test" and not (V27H_ROOT / "calibration" / "threshold_receipt.json").is_file():
        raise FileNotFoundError("V27h threshold must be calibrated and locked before test raw")
    raw_root = V27H_ROOT / "raw" / split
    raw_path = raw_root / "asnorm_raw.jsonl"
    receipt_path = raw_root / "asnorm_raw_receipt.json"
    embedding_path = raw_root / "enrollment_embeddings.npz"
    embedding_manifest_path = raw_root / "enrollment_embeddings_manifest.json"
    if any(path.exists() for path in (raw_path, receipt_path, embedding_path, embedding_manifest_path)):
        raise FileExistsError(f"refusing to overwrite V27h {split} raw artifacts")
    import psutil
    import torch

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["MODELSCOPE_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    recipes = read_recipes(V27H_ROOT / "recipes" / f"{split}.jsonl")
    window_rows = read_jsonl(V27H_ROOT / "manifests" / f"{split}_window_manifest.jsonl")
    inference_key = {str(row["case_id"]): row for row in read_jsonl(V27H_ROOT / "manifests" / f"{split}_inference_key.jsonl")}
    embeddings = load_base_embeddings()
    required_keys = sorted({str(row[field]) for row in inference_key.values() for field in ("correct_embedding_key", "wrong_embedding_key")})
    missing_keys = [key for key in required_keys if key not in embeddings]
    model_started = time.perf_counter()
    scorer = FunASRBatchSpeakerScorer(model="cam++", device=args.device, batch_input=True)
    model_load_seconds = time.perf_counter() - model_started
    embedding_batches: list[dict[str, Any]] = []
    if missing_keys:
        store = AudioStore(SOURCE_ROOT, cache_bytes=256 * 1024 * 1024)
        for offset in range(0, len(missing_keys), int(args.batch_size)):
            chunk_keys = missing_keys[offset : offset + int(args.batch_size)]
            paths = [store.path(key.split("::", 1)[0], key.split("::", 1)[1]) for key in chunk_keys]
            started = time.perf_counter()
            values = scorer.embed_many(paths)
            embedding_batches.append({"offset": offset, "count": len(paths), "elapsed_s": round(time.perf_counter() - started, 6), **scorer.last_batch_details})
            for key, path in zip(chunk_keys, paths, strict=True):
                value = values[str(path.resolve())].detach().cpu().numpy().astype(np.float32, copy=False)
                value = value / max(float(np.linalg.norm(value)), 1e-8)
                embeddings[key] = value
    cohort = np.stack([embeddings[key] for key in config["fixed_cohort"]["keys"]], axis=0)
    enrollment_stats = {}
    for case_id, key_row in inference_key.items():
        enrollment_stats[case_id] = {
            "correct": embedding_stats(embeddings[str(key_row["correct_embedding_key"])], cohort),
            "wrong": embedding_stats(embeddings[str(key_row["wrong_embedding_key"])], cohort),
        }
    raw_rows: list[dict[str, Any]] = []
    batch_details: list[dict[str, Any]] = []
    paths = [Path(row["path"]) for row in window_rows]
    inference_started = time.perf_counter()
    for offset in range(0, len(paths), int(args.batch_size)):
        chunk_rows = window_rows[offset : offset + int(args.batch_size)]
        chunk = [Path(row["path"]) for row in chunk_rows]
        started = time.perf_counter()
        values = scorer.embed_many(chunk)
        batch_details.append({"offset": offset, "count": len(chunk), "elapsed_s": round(time.perf_counter() - started, 6), **scorer.last_batch_details})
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
        print(f"V27h {split} CAM++ AS-Norm progress {min(offset + len(chunk), len(paths))}/{len(paths)}", flush=True)
    forbidden = {"condition", "target_present", "speaker_id", "recipe_id", "reference", "label", "target", "enrollment"}
    if not raw_rows or forbidden & set(raw_rows[0]):
        raise RuntimeError("V27h raw schema contains evaluation fields")
    raw_sha = canonical_jsonl(raw_path, raw_rows, refuse_existing=True)
    write_embedding_archive(embedding_path, embedding_manifest_path, embeddings, required_keys)
    process = psutil.Process(os.getpid())
    raw_receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v27h_external_campp_asnorm_raw",
        "status": f"RAW_{split.upper()}_SEALED",
        "created_at": utc_now(),
        "split": split,
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "formal_submission_modified": False,
        "config": artifact(CONFIG),
        "protocol_freeze_receipt": artifact(freeze_path),
        "window_manifest": artifact(V27H_ROOT / "manifests" / f"{split}_window_manifest.jsonl", rows=len(window_rows)),
        "inference_key": artifact(V27H_ROOT / "manifests" / f"{split}_inference_key.jsonl", rows=len(inference_key)),
        "raw_jsonl": {"path": str(raw_path), "sha256": raw_sha, "rows": len(raw_rows)},
        "enrollment_embeddings": {"array": artifact(embedding_path), "manifest": artifact(embedding_manifest_path, rows=len(required_keys)), "base_keys": len(required_keys) - len(missing_keys), "new_keys": len(missing_keys)},
        "raw_schema": {"forbidden_evaluation_fields_absent": True, "fields": list(raw_rows[0].keys())},
        "model": {"backend": "funasr_campp", "model": config["base_embeddings"]["model"], "revision": config["base_embeddings"]["revision"], "batch_size": int(args.batch_size)},
        "runtime": {"python": sys.executable, "model_load_seconds": round(model_load_seconds, 6), "missing_enrollment_embeddings": len(missing_keys), "window_count": len(paths), "raw_rows": len(raw_rows), "inference_seconds": round(time.perf_counter() - inference_started, 6), "embedding_batches": embedding_batches, "window_batches": batch_details, "memory": memory_snapshot(process, torch)},
        "deterministic": {"smoke_exact_repeat": bool(read_json(smoke_path).get("exact_repeat")), "max_abs_embedding_diff": read_json(smoke_path).get("max_abs_embedding_diff")},
        "labels_joined": False,
        "notes": ["Raw rows contain opaque IDs and score statistics only.", "References and conditions are joined only after this raw receipt is sealed.", "No Dataset A, ASR, or formal submission path was used."],
    }
    atomic_json(receipt_path, raw_receipt, refuse_existing=True)
    print(json.dumps({"status": raw_receipt["status"], "split": split, "rows": len(raw_rows), "sha256": raw_sha, "receipt": str(receipt_path)}, ensure_ascii=False, indent=2))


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
    return 0.5 * ((score - enrollment_mean) / max(enrollment_std, std_floor) + (score - command_mean) / max(command_std, std_floor))


def case_metrics(raw_path: Path, recipes: list[dict[str, Any]], threshold: float, raw_floor: float, std_floor: float) -> list[dict[str, Any]]:
    raw_rows = read_jsonl(raw_path)
    by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in raw_rows:
        by_case[str(row["case_id"])].append(row)
    evaluated: list[dict[str, Any]] = []
    for recipe_index, recipe in enumerate(recipes):
        case_id = f"{('dev' if 'dev_' in str(recipe['recipe_id']) else 'test')}_case_{recipe_index:04d}"
        rows = sorted(by_case.get(case_id, []), key=lambda row: int(row["window_index"]))
        if not rows:
            raise RuntimeError(f"missing raw rows for {case_id}")
        correct_norm = [asnorm_score(row, "correct", std_floor) for row in rows]
        wrong_norm = [asnorm_score(row, "wrong", std_floor) for row in rows]
        raw_correct = [float(row["correct_score"]) for row in rows]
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
                "correct_asnorm_top1": max(correct_norm),
                "wrong_asnorm_top1": max(wrong_norm),
                "identity_gap": max(left - right for left, right in zip(correct_norm, wrong_norm, strict=False)),
                "correct_raw_top1": max(raw_correct),
                "presence_threshold": float(threshold),
                "raw_score_floor": float(raw_floor),
                "identity_margin_threshold": 0.0,
                "presence": bool(max(correct_norm) >= threshold and max(raw_correct) >= raw_floor),
                "identity_margin_pass": bool(max(left - right for left, right in zip(correct_norm, wrong_norm, strict=False)) >= 0.0),
            }
        )
    return evaluated


def source_match(config: dict[str, Any]) -> bool:
    return (
        sha256_file(resolve_config_path(config["dataset_boundary"]["speaker_split_manifest"])) == config["dataset_boundary"]["speaker_split_manifest_sha256"]
        and sha256_file(Path(config["dataset_boundary"]["calibration_recipe"])) == config["dataset_boundary"]["calibration_recipe_sha256"]
        and sha256_file(Path(config["dataset_boundary"]["blocked_test_recipe"])) == config["dataset_boundary"]["blocked_test_recipe_sha256"]
    )


def calibrate(args: argparse.Namespace) -> None:
    config = load_config()
    validate_boundary(config)
    raw_receipt_path = V27H_ROOT / "raw" / "dev" / "asnorm_raw_receipt.json"
    if not raw_receipt_path.is_file():
        raise FileNotFoundError("V27h dev raw receipt missing")
    calibration_root = V27H_ROOT / "calibration"
    threshold_path = calibration_root / "threshold_receipt.json"
    evaluated_path = calibration_root / "dev_evaluated_rows.jsonl"
    if threshold_path.exists() or evaluated_path.exists():
        raise FileExistsError("refusing to overwrite V27h calibration artifacts")
    raw_receipt = read_json(raw_receipt_path)
    raw_path = Path(raw_receipt["raw_jsonl"]["path"])
    if sha256_file(raw_path) != str(raw_receipt["raw_jsonl"]["sha256"]).upper():
        raise RuntimeError("V27h dev raw SHA256 mismatch")
    recipes = read_recipes(V27H_ROOT / "recipes" / "dev.jsonl")
    scoring = config["scoring"]
    raw_floor = float(scoring["raw_score_floor"])
    std_floor = float(scoring["std_floor"])
    preliminary = case_metrics(raw_path, recipes, -math.inf, raw_floor, std_floor)
    absent_scores = sorted((float(row["correct_asnorm_top1"]) for row in preliminary if not row["target_present"]), reverse=True)
    if not absent_scores:
        raise RuntimeError("V27h calibration set contains no target-absent rows")
    target_fpr = float(config["calibration"]["target_absent_fpr"])
    allowed = int(math.floor(len(absent_scores) * target_fpr))
    rank_index = min(allowed, len(absent_scores) - 1)
    threshold = max(raw_floor, float(np.nextafter(absent_scores[rank_index], np.inf)))
    while sum(score >= threshold for score in absent_scores) > allowed:
        threshold = float(np.nextafter(threshold, np.inf))
    evaluated = case_metrics(raw_path, recipes, threshold, raw_floor, std_floor)
    absent = [row for row in evaluated if not row["target_present"]]
    target_only = [row for row in evaluated if row["condition"] == "target_only"]
    observed_fpr = float(np.mean([row["presence"] for row in absent])) if absent else 1.0
    target_only_presence = float(np.mean([row["presence"] for row in target_only])) if target_only else 0.0
    evaluated_sha = canonical_jsonl(evaluated_path, evaluated, refuse_existing=True)
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v27h_external_fpr_calibration",
        "status": "THRESHOLD_LOCKED" if observed_fpr <= target_fpr else "CALIBRATION_FAIL",
        "created_at": utc_now(),
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "formal_submission_modified": False,
        "config": artifact(CONFIG),
        "dev_raw_receipt": artifact(raw_receipt_path),
        "dev_raw_jsonl": raw_receipt["raw_jsonl"],
        "dev_evaluated_rows": {"path": str(evaluated_path), "sha256": evaluated_sha, "rows": len(evaluated)},
        "calibration": {
            "target_absent_fpr": target_fpr,
            "absent_rows": len(absent_scores),
            "allowed_false_accepts": allowed,
            "rank_index": rank_index,
            "max_absent_score": max(absent_scores),
            "presence_threshold": threshold,
            "raw_score_floor": raw_floor,
            "observed_fpr": observed_fpr,
            "target_only_presence": target_only_presence,
            "method": config["calibration"]["method"],
            "tie_policy": config["calibration"]["tie_policy"],
        },
        "threshold_locked": observed_fpr <= target_fpr,
        "labels_joined_after_raw_seal": True,
        "notes": ["This threshold is derived only from the frozen external dev recipe.", "No V27g test case, Dataset A row, or test outcome was read during calibration."],
    }
    atomic_json(threshold_path, receipt, refuse_existing=True)
    if receipt["status"] != "THRESHOLD_LOCKED":
        raise RuntimeError(json.dumps(receipt, ensure_ascii=False))
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


def evaluate(args: argparse.Namespace) -> None:
    config = load_config()
    validate_boundary(config)
    raw_receipt_path = V27H_ROOT / "raw" / "test" / "asnorm_raw_receipt.json"
    threshold_path = V27H_ROOT / "calibration" / "threshold_receipt.json"
    if not raw_receipt_path.is_file() or not threshold_path.is_file():
        raise FileNotFoundError("V27h locked threshold and test raw are required")
    eval_root = V27H_ROOT / "evaluation"
    evaluated_path = eval_root / "evaluated_rows.jsonl"
    failure_path = eval_root / "failure_rows.jsonl"
    receipt_path = ROOT / "outputs" / "v27_campaign" / "v27h_external_fpr_calibrated_asnorm_receipt.json"
    report_path = ROOT / "docs" / "v27h_external_fpr_calibrated_asnorm_report_2026-08-10.md"
    if any(path.exists() for path in (evaluated_path, failure_path, receipt_path, report_path)):
        raise FileExistsError("refusing to overwrite V27h evaluation artifacts")
    raw_receipt = read_json(raw_receipt_path)
    raw_path = Path(raw_receipt["raw_jsonl"]["path"])
    if sha256_file(raw_path) != str(raw_receipt["raw_jsonl"]["sha256"]).upper():
        raise RuntimeError("V27h test raw SHA256 mismatch")
    calibration = read_json(threshold_path)
    threshold = float(calibration["calibration"]["presence_threshold"])
    recipes = read_recipes(V27H_ROOT / "recipes" / "test.jsonl")
    scoring = config["scoring"]
    evaluated = case_metrics(raw_path, recipes, threshold, float(scoring["raw_score_floor"]), float(scoring["std_floor"]))
    target_only = [row for row in evaluated if row["condition"] == "target_only"]
    target_present = [row for row in evaluated if row["target_present"]]
    target_absent = [row for row in evaluated if not row["target_present"]]
    bootstrap = cluster_bootstrap([{"cluster": row["speaker_id"], "gap": row["identity_gap"]} for row in target_present], int(args.bootstrap_seed), int(args.bootstrap_replicates))
    metrics = {
        "rows": {"all": len(evaluated), "target_only": len(target_only), "target_present": len(target_present), "target_absent": len(target_absent)},
        "target_only": {"presence_rate": float(np.mean([row["presence"] for row in target_only])) if target_only else 0.0},
        "target_present": {"identity_accuracy": float(np.mean([row["identity_margin_pass"] for row in target_present])) if target_present else 0.0, "mean_identity_gap": float(np.mean([row["identity_gap"] for row in target_present])) if target_present else None},
        "target_absent": {"nonempty_rate": float(np.mean([row["presence"] for row in target_absent])) if target_absent else 1.0},
        "cluster_bootstrap": bootstrap,
        "calibration_observed_fpr": float(calibration["calibration"]["observed_fpr"]),
        "presence_threshold": threshold,
        "deterministic_exact": bool(raw_receipt.get("deterministic", {}).get("smoke_exact_repeat")),
        "source_hashes_match": source_match(config),
        "source_path_disjoint_from_v27g": bool(read_json(V27H_ROOT / "protocol_freeze_receipt.json").get("new_test_source_disjoint")),
    }
    gates = {
        "calibration_target_absent_fpr_le_target": metrics["calibration_observed_fpr"] <= float(config["calibration"]["target_absent_fpr"]),
        "test_target_only_presence_rate_ge_0_95": metrics["target_only"]["presence_rate"] >= float(config["gates"]["test_target_only_presence_rate_min"]),
        "test_target_absent_fpr_le_0_01": metrics["target_absent"]["nonempty_rate"] <= float(config["gates"]["test_target_absent_fpr_max"]),
        "test_target_present_identity_accuracy_ge_0_90": metrics["target_present"]["identity_accuracy"] >= float(config["gates"]["test_target_present_identity_accuracy_min"]),
        "test_target_present_asnorm_gap_ge_0_5": float(metrics["target_present"]["mean_identity_gap"] or -1.0) >= float(config["gates"]["test_target_present_asnorm_gap_min"]),
        "test_cluster_bootstrap_p_lt_0_05": float(bootstrap["p_value_gap_le_zero"]) < float(config["gates"]["test_cluster_bootstrap_p_max"]),
        "deterministic_exact": metrics["deterministic_exact"],
        "source_hashes_match": metrics["source_hashes_match"],
        "source_path_disjoint_from_v27g": metrics["source_path_disjoint_from_v27g"],
    }
    failures = []
    for row in evaluated:
        reasons = []
        if row["target_present"] and not row["identity_margin_pass"]:
            reasons.append("asnorm_identity_margin_failure")
        if not row["target_present"] and row["presence"]:
            reasons.append("target_absent_fpr_false_positive")
        if reasons:
            failures.append({**row, "failure_reasons": reasons})
    evaluated_sha = canonical_jsonl(evaluated_path, evaluated, refuse_existing=True)
    failure_sha = canonical_jsonl(failure_path, failures, refuse_existing=True)
    go = bool(all(gates.values()))
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v27h_external_fpr_calibrated_asnorm_gate",
        "candidate_id": "V27h_external_fpr_calibrated_asnorm",
        "status": "GO_TO_V27H_A_BLIND_SHADOW_PREP" if go else "NO_GO_V27H_FPR_CALIBRATED_ASNORM_KEEP_V5",
        "decision": "GO_TO_V27H_A_BLIND_SHADOW_PREP" if go else "NO_GO_V27H_FPR_CALIBRATED_ASNORM_KEEP_V5",
        "created_at": utc_now(),
        "external_only": True,
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "formal_submission_modified": False,
        "config": artifact(CONFIG),
        "protocol_freeze_receipt": artifact(V27H_ROOT / "protocol_freeze_receipt.json"),
        "calibration_receipt": artifact(threshold_path),
        "raw_receipt": artifact(raw_receipt_path),
        "raw_jsonl": raw_receipt["raw_jsonl"],
        "evaluated_rows": {"path": str(evaluated_path), "sha256": evaluated_sha, "rows": len(evaluated)},
        "failure_rows": {"path": str(failure_path), "sha256": failure_sha, "rows": len(failures)},
        "fixed_cohort": config["fixed_cohort"],
        "scoring": config["scoring"],
        "calibration": calibration["calibration"],
        "metrics": metrics,
        "gates": {**gates, "decision_gate": go},
        "runtime": raw_receipt.get("runtime", {}),
        "notes": ["The threshold was locked from dev before test raw inference.", "No V27g test outcome or Dataset A row was used.", "V5 remains the formal submission path."],
    }
    atomic_json(receipt_path, receipt, refuse_existing=True)
    ci = metrics["cluster_bootstrap"]["ci95"]
    lines = [
        "# XH-202615 V27h 外部 FPR 校准 AS-Norm 门禁报告",
        "",
        f"日期：{utc_now()}",
        "候选：`V27h_external_fpr_calibrated_asnorm`",
        "正式提交保持：`run_final.ps1 -Profile v5_post_block`",
        "",
        "## 结论",
        "",
        "```text",
        receipt["status"],
        "```",
        "",
        "V27h 只在外部 dev recipe 上按预注册 1% target-absent FPR 生成一个 presence threshold，并在阈值封存后对新物化的 external test 做一次验证。没有访问 Dataset A，也没有修改 ASR 或正式提交路径。",
        "",
        "## 指标",
        "",
        "| 指标 | 结果 | 门禁 |",
        "| --- | ---: | --- |",
        f"| calibration observed target-absent FPR | {metrics['calibration_observed_fpr']:.6f} | <= 0.010000 |",
        f"| locked AS-Norm presence threshold | {threshold:.9f} | dev 后锁死 |",
        f"| test target-only presence rate | {metrics['target_only']['presence_rate']:.6f} | >= 0.95 |",
        f"| test target-absent nonempty rate | {metrics['target_absent']['nonempty_rate']:.6f} | <= 0.01 |",
        f"| test target-present identity accuracy | {metrics['target_present']['identity_accuracy']:.6f} | >= 0.90 |",
        f"| test target-present mean AS-Norm gap | {metrics['target_present']['mean_identity_gap']:.6f} | >= 0.50 |",
        f"| cluster bootstrap p | {metrics['cluster_bootstrap']['p_value_gap_le_zero']:.6f} | < 0.05 |",
        f"| cluster bootstrap 95% CI | [{ci['lower']:.6f}, {ci['upper']:.6f}] | lower > 0 |",
        f"| deterministic exact | {metrics['deterministic_exact']} | true |",
        f"| test source path disjoint from V27g | {metrics['source_path_disjoint_from_v27g']} | true |",
        "",
        "## 证据",
        "",
        f"- V27h receipt：`{receipt_path}`",
        f"- protocol freeze：`{V27H_ROOT / 'protocol_freeze_receipt.json'}`",
        f"- calibration receipt：`{threshold_path}`",
        f"- test raw receipt：`{raw_receipt_path}`",
        f"- evaluated rows：`{evaluated_path}`，共 `{len(evaluated)}` 条",
        f"- failure rows：`{failure_path}`，共 `{len(failures)}` 条",
        "",
        "V27h 失败时保留 V5，不进入 Dataset A shadow，并转入条件式 enrollment-conditioned TSE/PSE 预研；V27h 通过时也只允许进入一次 A blind shadow 准备，不自动改变正式提交默认策略。",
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
    raw_parser.add_argument("--split", choices=("dev", "test"), required=True)
    raw_parser.add_argument("--device", default="cuda")
    raw_parser.add_argument("--batch-size", type=int, default=32)
    sub.add_parser("calibrate")
    evaluate_parser = sub.add_parser("evaluate")
    evaluate_parser.add_argument("--bootstrap-seed", type=int, default=20260813)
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
    elif args.command == "calibrate":
        calibrate(args)
    elif args.command == "evaluate":
        evaluate(args)


if __name__ == "__main__":
    main()
