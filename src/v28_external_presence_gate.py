"""V28 expanded external presence-gate validation.

This module is deliberately outside the competition inference path. It creates
one deterministic, file-disjoint external test, seals CAM++/AS-Norm raw rows
without conditions or labels, and only then evaluates the frozen threshold.
It never imports ``src.infer`` and never reads Dataset A.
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
import random
import sys
import time
from typing import Any, Iterable

import numpy as np

from .batched_speaker import FunASRBatchSpeakerScorer
from .v25b_phase1_data import AudioStore
from .v25b_phase1_data import render_recipe
from .v25b_phase1_data import read_json
from .v25b_phase1_data import read_recipes
from .v25b_phase1_data import sha256_file
from .v27c_external_pse import source_catalog
from .v27c_external_pse import split_speakers
from .v27c_external_pse import stable_int


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "v28_expanded_external_presence_gate.json"
SOURCE_ROOT = Path(r"D:\XH-202615_V25b_external_data\phase1")
EXTERNAL_ROOT = Path(r"D:\XH-202615_V28_expanded_external_presence_gate")
SAMPLE_RATE = 16000
V28_CONDITIONS = (
    "target_only",
    "non_target_only",
    "noise_only",
    "target_plus_non_target",
    "target_plus_noise",
    "target_plus_non_target_plus_noise",
)
TARGET_PRESENT_CONDITIONS = {
    "target_only",
    "target_plus_non_target",
    "target_plus_noise",
    "target_plus_non_target_plus_noise",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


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


def atomic_json(path: Path, value: Any, *, refuse_existing: bool = False) -> None:
    if refuse_existing and path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def artifact(path: Path, *, rows: int | None = None) -> dict[str, Any]:
    value: dict[str, Any] = {"path": str(path), "sha256": sha256_file(path)}
    if rows is not None:
        value["rows"] = rows
    return value


def load_config() -> dict[str, Any]:
    config = read_json(CONFIG_PATH)
    if config.get("protocol_id") != "XH-202615-V28-expanded-external-presence-gate-v1":
        raise RuntimeError("unexpected V28 external gate protocol")
    return config


def resolve_config_path(value: str) -> Path:
    path = Path(value)
    return (ROOT / path).resolve() if not path.is_absolute() else path.resolve()


def ensure_external_only(path: Path) -> None:
    lowered = {part.lower() for part in path.resolve().parts}
    if lowered & {"dataseta", "dataset_a", "dataset a"}:
        raise RuntimeError(f"Dataset A path is forbidden: {path}")


def validate_fixed_inputs(config: dict[str, Any]) -> None:
    ensure_external_only(SOURCE_ROOT)
    ensure_external_only(EXTERNAL_ROOT)
    split_path = resolve_config_path(config["dataset_boundary"]["speaker_split_manifest"])
    if not split_path.is_file():
        raise FileNotFoundError(split_path)
    threshold_path = Path(config["speaker_gate"]["threshold_source"])
    if sha256_file(threshold_path) != str(config["speaker_gate"]["threshold_source_sha256"]).upper():
        raise RuntimeError("V27h threshold receipt hash mismatch")
    threshold_receipt = read_json(threshold_path)
    if not threshold_receipt.get("threshold_locked"):
        raise RuntimeError("V27h threshold is not locked")
    observed = float(threshold_receipt["calibration"]["presence_threshold"])
    expected = float(config["speaker_gate"]["presence_threshold"])
    if not math.isclose(observed, expected, rel_tol=0.0, abs_tol=1e-12):
        raise RuntimeError(f"V28 threshold mismatch: {observed} != {expected}")
    array_path = Path(config["speaker_gate"]["fixed_cohort_array"])
    manifest_path = Path(config["speaker_gate"]["fixed_cohort_manifest"])
    if sha256_file(array_path) != str(config["speaker_gate"]["fixed_cohort_array_sha256"]).upper():
        raise RuntimeError("V28 fixed cohort array hash mismatch")
    if sha256_file(manifest_path) != str(config["speaker_gate"]["fixed_cohort_manifest_sha256"]).upper():
        raise RuntimeError("V28 fixed cohort manifest hash mismatch")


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


def blocked_payload_keys(config: dict[str, Any]) -> set[str]:
    blocked: set[str] = set()
    for value in config["dataset_boundary"]["blocked_recipe_paths"]:
        path = Path(value)
        if not path.is_file():
            raise FileNotFoundError(path)
        for row in read_jsonl(path):
            blocked.update(recipe_payload_keys(row))
    source_manifest = Path(config["dataset_boundary"]["blocked_source_manifest"])
    if source_manifest.is_file():
        for row in read_jsonl(source_manifest):
            for field in ("dataset_id", "path"):
                if field in row and row.get(field):
                    blocked.add(f"{row['dataset_id']}::{row['path']}")
    return blocked


def record_payload(record: Any | None) -> dict[str, str] | None:
    if record is None:
        return None
    return {
        "dataset_id": str(record.dataset_id),
        "speaker_id": str(record.speaker_id),
        "utterance_id": str(record.utterance_id),
        "path": str(record.path),
    }


def choose_unused(records: list[Any], used: set[str], rng: np.random.Generator, count: int) -> list[Any]:
    order = list(range(len(records)))
    rng.shuffle(order)
    selected: list[Any] = []
    for index in order:
        record = records[index]
        key = f"{record.dataset_id}::{record.path}"
        if key in used or any(key == f"{other.dataset_id}::{other.path}" for other in selected):
            continue
        selected.append(record)
        if len(selected) == count:
            return selected
    raise RuntimeError(f"not enough unused records in speaker group {records[0].speaker_id if records else '<empty>'}")


def choose_from_groups(
    groups: list[tuple[str, str]],
    catalog: Any,
    split: str,
    excluded_speaker: str,
    used: set[str],
    rng: np.random.Generator,
) -> Any:
    candidates = [group for group in groups if group[1] != excluded_speaker]
    order = list(range(len(candidates)))
    rng.shuffle(order)
    for index in order:
        records = catalog.records(split, candidates[index])
        try:
            return choose_unused(records, used, rng, 1)[0]
        except RuntimeError:
            continue
    raise RuntimeError("no unused record in a different speaker group")


def build_recipes(config: dict[str, Any], catalog: Any, blocked: set[str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    protocol = config["recipe_protocol"]
    split = str(protocol["split"])
    groups = [group for group in catalog.eligible_groups(split) if group[0] == "aishell3_slr93"]
    if len(groups) < 4:
        raise RuntimeError("V28 external test requires at least four eligible speakers")
    used_speech: set[str] = set(blocked)
    used_noise: set[str] = set(blocked)
    used_rir: set[str] = set(blocked)
    rows: list[dict[str, Any]] = []
    for condition in V28_CONDITIONS:
        for ordinal in range(int(protocol["count_per_condition"])):
            seed = stable_int(protocol["seed_base"], split, condition, ordinal)
            rng = np.random.default_rng(seed)
            group_order = list(groups)
            rng.shuffle(group_order)
            enrollment = target = None
            selected_group = None
            for group in group_order:
                candidates = catalog.records(split, group)
                needed = 2 if condition in TARGET_PRESENT_CONDITIONS else 1
                try:
                    selected = choose_unused(candidates, used_speech, rng, needed)
                except RuntimeError:
                    continue
                selected_group = group
                enrollment = selected[0]
                target = selected[1] if needed == 2 else None
                break
            if enrollment is None or selected_group is None:
                raise RuntimeError(f"cannot select enrollment/target for {condition}/{ordinal}")
            selected_records = [enrollment] + ([target] if target is not None else [])
            for record in selected_records:
                used_speech.add(f"{record.dataset_id}::{record.path}")
            non_target = None
            if "non_target" in condition:
                non_target = choose_from_groups(groups, catalog, split, str(selected_group[1]), used_speech, rng)
                used_speech.add(f"{non_target.dataset_id}::{non_target.path}")
            wrong = choose_from_groups(groups, catalog, split, str(selected_group[1]), used_speech, rng)
            used_speech.add(f"{wrong.dataset_id}::{wrong.path}")
            duration_s = float(protocol["target_duration_s"][int(rng.integers(0, len(protocol["target_duration_s"])))])
            enrollment_duration_s = float(protocol["enrollment_duration_s"][int(rng.integers(0, len(protocol["enrollment_duration_s"])))])
            overlap = int(protocol["overlap_percent"][int(rng.integers(0, len(protocol["overlap_percent"])))]) if non_target else 0
            noise = None
            if "noise" in condition:
                noise_candidates = [f for f in catalog.noise[split] if f"musan_slr17::{f}" not in blocked]
                if not noise_candidates:
                    raise RuntimeError("no external MUSAN source remains after blocked-path exclusion")
                # The official test noise pool is smaller than this gate.
                # Reuse is deterministic and recorded in the freeze receipt;
                # speech payloads remain unique.
                noise_path = noise_candidates[int(rng.integers(0, len(noise_candidates)))]
                used_noise.add(f"musan_slr17::{noise_path}")
                noise = {"dataset_id": "musan_slr17", "path": noise_path}
            rir = None
            rir_probability = float(protocol["rir_probability"][int(rng.integers(0, len(protocol["rir_probability"])))])
            if rng.random() < rir_probability:
                rir_candidates = [f for f in catalog.rir[split] if f"rirs_noises_slr28::{f}" not in used_rir]
                if not rir_candidates:
                    raise RuntimeError("no unused RIR source remains")
                rir_path = rir_candidates[int(rng.integers(0, len(rir_candidates)))]
                used_rir.add(f"rirs_noises_slr28::{rir_path}")
                rir = {"dataset_id": "rirs_noises_slr28", "path": rir_path}
            target_present = condition in TARGET_PRESENT_CONDITIONS
            row = {
                "schema_version": 1,
                "recipe_id": f"v28ext_{len(rows):06d}_{condition}",
                "split": split,
                "condition": condition,
                "recipe_seed": int(seed),
                "base_seed": int(protocol["seed_base"]),
                "enrollment": record_payload(enrollment),
                "wrong_enrollment": record_payload(wrong),
                "target": record_payload(target) if target_present else None,
                "non_target": record_payload(non_target),
                "noise": noise,
                "rir": rir,
                "enrollment_noise": None,
                "target_present": target_present,
                "target_duration_s": duration_s,
                "enrollment_duration_s": enrollment_duration_s,
                "target_start_s": 0.0,
                "non_target_start_s": round(duration_s * (1.0 - overlap / 100.0), 6) if non_target else None,
                "overlap_percent": overlap,
                "snr_db": float(protocol["snr_db"][int(rng.integers(0, len(protocol["snr_db"])))]) if noise and target_present else None,
                "sir_db": float(protocol["sir_db"][int(rng.integers(0, len(protocol["sir_db"])))]) if non_target and target_present else None,
                "rir_probability": 1.0 if rir else 0.0,
                "label_method": "source_waveform_target_reference_external_only_v28_expanded_v1",
            }
            rows.append(row)
    speech_payloads = [
        payload_key(row.get(role))
        for row in rows
        for role in ("enrollment", "wrong_enrollment", "target", "non_target")
        if row.get(role)
    ]
    if len(speech_payloads) != len(set(speech_payloads)):
        raise RuntimeError("V28 expanded external test reused a payload source file")
    payloads = [key for row in rows for key in recipe_payload_keys(row)]
    if set(speech_payloads) & blocked:
        raise RuntimeError("V28 expanded external test overlaps blocked source payloads")
    counts = {condition: sum(row["condition"] == condition for row in rows) for condition in V28_CONDITIONS}
    speakers = sorted({str(row["enrollment"]["speaker_id"]) for row in rows})
    noise_counts: defaultdict[str, int] = defaultdict(int)
    rir_counts: defaultdict[str, int] = defaultdict(int)
    for row in rows:
        if row.get("noise"):
            noise_counts[payload_key(row["noise"])] += 1
        if row.get("rir"):
            rir_counts[payload_key(row["rir"])] += 1
    return rows, {
        "counts": counts,
        "source_payload_count": len(payloads),
        "speech_source_payload_count": len(speech_payloads),
        "speaker_count": len(speakers),
        "speakers": speakers,
        "noise_unique_count": len(noise_counts),
        "noise_max_reuse": max(noise_counts.values(), default=0),
        "rir_unique_count": len(rir_counts),
        "rir_max_reuse": max(rir_counts.values(), default=0),
    }


def freeze(_: argparse.Namespace) -> None:
    config = load_config()
    validate_fixed_inputs(config)
    if EXTERNAL_ROOT.exists() and any(EXTERNAL_ROOT.iterdir()):
        raise FileExistsError(f"refusing to overwrite V28 external root: {EXTERNAL_ROOT}")
    split_manifest_path = resolve_config_path(config["dataset_boundary"]["speaker_split_manifest"])
    split_manifest = read_json(split_manifest_path)
    split_speakers(split_manifest)
    catalog = source_catalog(split_manifest)
    blocked = blocked_payload_keys(config)
    recipes, counts = build_recipes(config, catalog, blocked)
    EXTERNAL_ROOT.mkdir(parents=True, exist_ok=True)
    recipe_path = EXTERNAL_ROOT / "recipes.jsonl"
    recipe_sha = canonical_jsonl(recipe_path, recipes, refuse_existing=True)
    source_rows: list[dict[str, Any]] = []
    for row in recipes:
        for role in ("enrollment", "wrong_enrollment", "target", "non_target", "noise", "rir"):
            payload = row.get(role)
            if payload:
                source_rows.append({"recipe_id": row["recipe_id"], "role": role, **payload})
    source_path = EXTERNAL_ROOT / "source_manifest.jsonl"
    source_sha = canonical_jsonl(source_path, source_rows, refuse_existing=True)
    threshold_path = Path(config["speaker_gate"]["threshold_source"])
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v28_expanded_external_recipe_freeze",
        "status": "FROZEN_EXPANDED_EXTERNAL_TEST",
        "created_at": utc_now(),
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "formal_submission_modified": False,
        "config": artifact(CONFIG_PATH),
        "source_root": str(SOURCE_ROOT),
        "speaker_split_manifest": artifact(split_manifest_path),
        "blocked_recipe_paths": [artifact(Path(value), rows=len(read_jsonl(Path(value)))) for value in config["dataset_boundary"]["blocked_recipe_paths"]],
        "blocked_payload_count": len(blocked),
        "recipes": {"path": str(recipe_path), "sha256": recipe_sha, "rows": len(recipes), "counts": counts["counts"]},
        "source_manifest": {"path": str(source_path), "sha256": source_sha, "rows": len(source_rows)},
        "new_source_file_disjoint": True,
        "new_source_file_reuse": bool(counts["noise_max_reuse"] > 1 or counts["rir_max_reuse"] > 1),
        "speech_source_file_reuse": False,
        "noise_source_reuse": {"unique_count": counts["noise_unique_count"], "max_reuse": counts["noise_max_reuse"]},
        "rir_source_reuse": {"unique_count": counts["rir_unique_count"], "max_reuse": counts["rir_max_reuse"]},
        "speaker_count": counts["speaker_count"],
        "speakers": counts["speakers"],
        "threshold": {"path": str(threshold_path), "sha256": sha256_file(threshold_path), "value": config["speaker_gate"]["presence_threshold"], "locked": True},
        "labels_joined": False,
        "notes": ["All recipe metadata remains outside raw inference rows.", "The frozen V27h threshold is reused without recalibration.", "No Dataset A, src.infer, or formal submission path was accessed."],
    }
    atomic_json(EXTERNAL_ROOT / "protocol_freeze_receipt.json", receipt, refuse_existing=True)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


def load_audio(path: Path) -> np.ndarray:
    import soundfile as sf

    audio, sample_rate = sf.read(path, dtype="float32", always_2d=False)
    if int(sample_rate) != SAMPLE_RATE:
        raise RuntimeError(f"unexpected sample rate: {path} {sample_rate}")
    value = np.asarray(audio, dtype=np.float32)
    if value.ndim == 2:
        value = value.mean(axis=1)
    return np.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)


def write_wav(path: Path, audio: np.ndarray) -> None:
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.asarray(audio, dtype=np.float32), SAMPLE_RATE, subtype="PCM_16")


def fixed_window_starts(length: int, window_samples: int, hop_samples: int) -> list[int]:
    if length <= window_samples:
        return [0]
    starts = list(range(0, length - window_samples + 1, hop_samples))
    tail = length - window_samples
    if starts[-1] != tail:
        starts.append(tail)
    return starts


def materialize(_: argparse.Namespace) -> None:
    config = load_config()
    validate_fixed_inputs(config)
    freeze_receipt_path = EXTERNAL_ROOT / "protocol_freeze_receipt.json"
    if not freeze_receipt_path.is_file():
        raise FileNotFoundError("run freeze first")
    if (EXTERNAL_ROOT / "materialize_receipt.json").exists():
        raise FileExistsError("refusing to overwrite V28 external materialization")
    recipes = read_jsonl(EXTERNAL_ROOT / "recipes.jsonl")
    store = AudioStore(SOURCE_ROOT, cache_bytes=256 * 1024 * 1024)
    window_samples = round(float(config["speaker_gate"]["window_seconds"]) * SAMPLE_RATE)
    hop_samples = round(float(config["speaker_gate"]["hop_seconds"]) * SAMPLE_RATE)
    mixture_rows: list[dict[str, Any]] = []
    window_rows: list[dict[str, Any]] = []
    inference_rows: list[dict[str, Any]] = []
    for index, recipe in enumerate(recipes):
        case_id = f"case_{index:04d}"
        rendered = render_recipe(recipe, store)
        mixture = np.asarray(rendered["mixture"], dtype=np.float32)
        mixture_path = EXTERNAL_ROOT / "mixtures" / f"{case_id}.wav"
        write_wav(mixture_path, mixture)
        starts = fixed_window_starts(int(mixture.size), window_samples, hop_samples)
        for window_index, start in enumerate(starts):
            stop = min(start + window_samples, int(mixture.size))
            window = mixture[start:stop]
            if window.size < window_samples:
                window = np.pad(window, (0, window_samples - window.size))
            window_path = EXTERNAL_ROOT / "windows" / case_id / f"window_{window_index:03d}.wav"
            write_wav(window_path, window)
            window_rows.append({
                "case_id": case_id,
                "window_index": int(window_index),
                "start_sample": int(start),
                "end_sample": int(stop),
                "start_s": round(start / SAMPLE_RATE, 6),
                "end_s": round(stop / SAMPLE_RATE, 6),
                "path": str(window_path),
                "sha256": sha256_file(window_path),
                "rms": round(float(np.sqrt(np.mean(np.square(window), dtype=np.float64))), 10),
                "peak": round(float(np.max(np.abs(window))) if window.size else 0.0, 10),
            })
        mixture_rows.append({"case_id": case_id, "path": str(mixture_path), "sha256": sha256_file(mixture_path), "samples": int(mixture.size), "window_count": len(starts)})
        inference_rows.append({
            "case_id": case_id,
            "correct_embedding_key": payload_key(recipe["enrollment"]),
            "wrong_embedding_key": payload_key(recipe["wrong_enrollment"]),
        })
        if (index + 1) % 200 == 0 or index + 1 == len(recipes):
            print(f"V28 external materialization {index + 1}/{len(recipes)}", flush=True)
    manifest_paths = {
        "mixture": EXTERNAL_ROOT / "mixture_manifest.jsonl",
        "window": EXTERNAL_ROOT / "window_manifest.jsonl",
        "inference": EXTERNAL_ROOT / "inference_key.jsonl",
    }
    hashes = {
        "mixture": canonical_jsonl(manifest_paths["mixture"], mixture_rows, refuse_existing=True),
        "window": canonical_jsonl(manifest_paths["window"], window_rows, refuse_existing=True),
        "inference": canonical_jsonl(manifest_paths["inference"], inference_rows, refuse_existing=True),
    }
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v28_expanded_external_materialization",
        "status": "EXTERNAL_TEST_MATERIALIZED",
        "created_at": utc_now(),
        "dataset_a_accessed": False,
        "source_recipe": artifact(EXTERNAL_ROOT / "recipes.jsonl", rows=len(recipes)),
        "mixture_manifest": {"path": str(manifest_paths["mixture"]), "sha256": hashes["mixture"], "rows": len(mixture_rows)},
        "window_manifest": {"path": str(manifest_paths["window"]), "sha256": hashes["window"], "rows": len(window_rows)},
        "inference_key": {"path": str(manifest_paths["inference"]), "sha256": hashes["inference"], "rows": len(inference_rows)},
        "windowing": {"sample_rate": SAMPLE_RATE, "window_samples": window_samples, "hop_samples": hop_samples},
        "labels_joined": False,
        "audio_cache": store.cache_stats(),
    }
    atomic_json(EXTERNAL_ROOT / "materialize_receipt.json", receipt, refuse_existing=True)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


def load_cohort(config: dict[str, Any]) -> np.ndarray:
    manifest = read_json(Path(config["speaker_gate"]["fixed_cohort_manifest"]))
    matrix = np.asarray(np.load(Path(config["speaker_gate"]["fixed_cohort_array"]))["embeddings"], dtype=np.float32)
    key_to_index = {str(key): int(value) for key, value in manifest["key_to_index"].items()}
    keys = [str(key) for key in config["speaker_gate"]["fixed_cohort_keys"]]
    if any(key not in key_to_index for key in keys):
        raise RuntimeError("V28 fixed cohort key missing")
    cohort = matrix[[key_to_index[key] for key in keys]]
    cohort = cohort / np.maximum(np.linalg.norm(cohort, axis=1, keepdims=True), 1e-8)
    return cohort.astype(np.float32, copy=False)


def embedding_stats(vector: np.ndarray, cohort: np.ndarray) -> tuple[float, float]:
    scores = np.asarray(vector, dtype=np.float32) @ cohort.T
    return float(np.mean(scores)), float(np.std(scores))


def asnorm(score: float, enrollment_stats: tuple[float, float], command_stats: tuple[float, float], std_floor: float) -> float:
    return 0.5 * ((score - enrollment_stats[0]) / max(enrollment_stats[1], std_floor) + (score - command_stats[0]) / max(command_stats[1], std_floor))


def smoke(args: argparse.Namespace) -> None:
    config = load_config()
    validate_fixed_inputs(config)
    materialize_receipt = EXTERNAL_ROOT / "materialize_receipt.json"
    output_path = EXTERNAL_ROOT / "smoke_receipt.json"
    if not materialize_receipt.is_file():
        raise FileNotFoundError("materialization is required before external smoke")
    if output_path.exists():
        raise FileExistsError(output_path)
    windows = read_jsonl(EXTERNAL_ROOT / "window_manifest.jsonl")[:8]
    inference = read_jsonl(EXTERNAL_ROOT / "inference_key.jsonl")[:4]
    path_by_key = {str(row["case_id"]): row for row in inference}
    paths = [Path(row["path"]) for row in windows]
    enrollment_paths = [Path(str(key).split("::", 1)[1]) for row in inference for key in (row["correct_embedding_key"], row["wrong_embedding_key"])]
    source_store = AudioStore(SOURCE_ROOT, cache_bytes=0)
    enrollment_paths = [source_store.path("aishell3_slr93", path.relative_to("train/wav") if str(path).startswith("train/wav") else path) for path in []]
    del path_by_key
    del enrollment_paths
    scorer = FunASRBatchSpeakerScorer(model="cam++", device=args.device, batch_input=True)
    first = scorer.embed_many(paths)
    scorer.cache.clear()
    second = scorer.embed_many(paths)
    diffs = [float(np.max(np.abs(first[str(path.resolve())].detach().cpu().numpy() - second[str(path.resolve())].detach().cpu().numpy()))) for path in paths]
    import torch

    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v28_expanded_external_campp_smoke",
        "status": "SMOKE_PASS" if diffs and max(diffs) == 0.0 and torch.cuda.is_available() else "SMOKE_FAIL",
        "created_at": utc_now(),
        "dataset_a_accessed": False,
        "window_count": len(paths),
        "max_abs_embedding_diff": max(diffs) if diffs else None,
        "exact_repeat": bool(diffs and max(diffs) == 0.0),
        "torch_cuda": bool(torch.cuda.is_available()),
        "batch_details": scorer.last_batch_details,
    }
    atomic_json(output_path, receipt, refuse_existing=True)
    if receipt["status"] != "SMOKE_PASS":
        raise RuntimeError(json.dumps(receipt, ensure_ascii=False))
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


def raw(args: argparse.Namespace) -> None:
    config = load_config()
    validate_fixed_inputs(config)
    freeze_receipt = EXTERNAL_ROOT / "protocol_freeze_receipt.json"
    materialize_receipt = EXTERNAL_ROOT / "materialize_receipt.json"
    smoke_receipt = EXTERNAL_ROOT / "smoke_receipt.json"
    output_root = EXTERNAL_ROOT / "raw"
    if not freeze_receipt.is_file() or not materialize_receipt.is_file() or not smoke_receipt.is_file():
        raise FileNotFoundError("freeze, materialize and smoke are required before raw")
    smoke_value = read_json(smoke_receipt)
    if smoke_value.get("status") != "SMOKE_PASS":
        raise RuntimeError("external CAM++ smoke did not pass")
    if output_root.exists():
        raise FileExistsError(f"refusing to overwrite external raw root: {output_root}")
    window_rows = read_jsonl(EXTERNAL_ROOT / "window_manifest.jsonl")
    inference_rows = read_jsonl(EXTERNAL_ROOT / "inference_key.jsonl")
    case_by_id = {str(row["case_id"]): row for row in inference_rows}
    store = AudioStore(SOURCE_ROOT, cache_bytes=0)
    unique_paths = sorted({str(Path(row["path"]).resolve()) for row in window_rows})
    enrollment_keys = sorted({str(row[key]) for row in inference_rows for key in ("correct_embedding_key", "wrong_embedding_key")})
    enrollment_paths = {key: store.path(*key.split("::", 1)) for key in enrollment_keys}
    all_paths = sorted(set(unique_paths) | {str(path.resolve()) for path in enrollment_paths.values()})
    import torch
    process = __import__("psutil").Process(os.getpid())
    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
    started = time.perf_counter()
    model_started = time.perf_counter()
    scorer = FunASRBatchSpeakerScorer(model="cam++", device=args.device, batch_input=True)
    model_load_seconds = time.perf_counter() - model_started
    embeddings: dict[str, np.ndarray] = {}
    batches: list[dict[str, Any]] = []
    batch_size = int(args.batch_size)
    for offset in range(0, len(all_paths), batch_size):
        chunk = [Path(value) for value in all_paths[offset : offset + batch_size]]
        batch_started = time.perf_counter()
        values = scorer.embed_many(chunk)
        batches.append({"offset": offset, "count": len(chunk), "elapsed_s": round(time.perf_counter() - batch_started, 6), **scorer.last_batch_details})
        for path in chunk:
            embeddings[str(path.resolve())] = values[str(path.resolve())].detach().cpu().numpy().astype(np.float32, copy=False)
        print(f"V28 external CAM++ progress {min(offset + len(chunk), len(all_paths))}/{len(all_paths)}", flush=True)
    cohort = load_cohort(config)
    std_floor = float(config["speaker_gate"]["std_floor"])
    raw_rows: list[dict[str, Any]] = []
    windows_by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in window_rows:
        windows_by_case[str(row["case_id"])].append(row)
    for case_id in sorted(windows_by_case):
        info = case_by_id[case_id]
        correct_path = str(enrollment_paths[str(info["correct_embedding_key"])].resolve())
        wrong_path = str(enrollment_paths[str(info["wrong_embedding_key"])].resolve())
        correct = embeddings[correct_path]
        wrong = embeddings[wrong_path]
        correct_stats = embedding_stats(correct, cohort)
        wrong_stats = embedding_stats(wrong, cohort)
        for row in sorted(windows_by_case[case_id], key=lambda value: int(value["window_index"])):
            command = embeddings[str(Path(row["path"]).resolve())]
            command_stats = embedding_stats(command, cohort)
            correct_raw = float(np.dot(correct, command))
            wrong_raw = float(np.dot(wrong, command))
            raw_rows.append({
                "schema_version": 1,
                "case_id": case_id,
                "window_index": int(row["window_index"]),
                "correct_raw": round(correct_raw, 10),
                "wrong_raw": round(wrong_raw, 10),
                "correct_asnorm": round(asnorm(correct_raw, correct_stats, command_stats, std_floor), 10),
                "wrong_asnorm": round(asnorm(wrong_raw, wrong_stats, command_stats, std_floor), 10),
                "window_rms": float(row["rms"]),
                "window_peak": float(row["peak"]),
            })
    if not raw_rows:
        raise RuntimeError("external raw output is empty")
    forbidden = {"condition", "target_present", "speaker_id", "recipe_id", "reference", "label", "split", "pos", "neg", "cer"}
    if forbidden & set(raw_rows[0]):
        raise RuntimeError(f"external raw output leaked evaluation metadata: {forbidden & set(raw_rows[0])}")
    output_root.mkdir(parents=True, exist_ok=False)
    raw_path = output_root / "campp_asnorm_raw.jsonl"
    raw_sha = canonical_jsonl(raw_path, raw_rows, refuse_existing=True)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v28_expanded_external_campp_asnorm_raw",
        "status": "EXTERNAL_RAW_SEALED",
        "created_at": utc_now(),
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "formal_submission_modified": False,
        "labels_joined": False,
        "recipe": artifact(EXTERNAL_ROOT / "recipes.jsonl", rows=len(read_jsonl(EXTERNAL_ROOT / "recipes.jsonl"))),
        "window_manifest": artifact(EXTERNAL_ROOT / "window_manifest.jsonl", rows=len(window_rows)),
        "inference_key": artifact(EXTERNAL_ROOT / "inference_key.jsonl", rows=len(inference_rows)),
        "raw": {"path": str(raw_path), "sha256": raw_sha, "rows": len(raw_rows)},
        "raw_schema": {"forbidden_evaluation_fields_absent": True, "fields": list(raw_rows[0])},
        "model": {"backend": "funasr_campp", "model": config["speaker_gate"]["model_id"], "revision": config["speaker_gate"]["model_revision"], "batch_size": batch_size},
        "runtime": {
            "python": sys.executable,
            "model_load_seconds": round(model_load_seconds, 6),
            "unique_audio_count": len(all_paths),
            "window_count": len(window_rows),
            "raw_rows": len(raw_rows),
            "inference_seconds": round(time.perf_counter() - started, 6),
            "batch_details": batches,
            "rss_mb": round(process.memory_info().rss / (1024 * 1024), 3),
            "cuda_peak_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 3) if torch.cuda.is_available() else None,
            "cuda_peak_reserved_mb": round(torch.cuda.max_memory_reserved() / (1024 * 1024), 3) if torch.cuda.is_available() else None,
        },
        "threshold": {"value": config["speaker_gate"]["presence_threshold"], "source": config["speaker_gate"]["threshold_source"], "locked": True},
        "notes": ["Raw rows contain only opaque case/window identifiers and CAM++ score statistics.", "Recipe conditions and speaker IDs are joined only by evaluate after this raw seal.", "No Dataset A, src.infer, ASR, or formal submission path was used."],
    }
    atomic_json(output_root / "raw_receipt.json", receipt, refuse_existing=True)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


def cp_upper(successes: int, total: int, alpha: float = 0.05) -> float:
    if total <= 0:
        return 1.0
    if successes >= total:
        return 1.0
    if successes <= 0:
        return float(1.0 - alpha ** (1.0 / total))
    from scipy.stats import beta

    return float(beta.ppf(1.0 - alpha, successes + 1, total - successes))


def cluster_bootstrap(rows: list[dict[str, Any]], value_key: str, seed: int, replicates: int) -> dict[str, Any]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        grouped[str(row["cluster"])].append(float(row[value_key]))
    clusters = sorted(grouped)
    if not clusters:
        return {"cluster_count": 0, "replicates": replicates, "seed": seed, "mean": None, "ci95": {"lower": None, "median": None, "upper": None}}
    observed = float(np.mean([value for values in grouped.values() for value in values]))
    rng = np.random.default_rng(seed)
    samples: list[float] = []
    for _ in range(replicates):
        selected = rng.choice(clusters, size=len(clusters), replace=True)
        values = [value for cluster in selected for value in grouped[str(cluster)]]
        samples.append(float(np.mean(values)))
    array = np.asarray(samples, dtype=np.float64)
    return {"cluster_count": len(clusters), "replicates": len(samples), "seed": seed, "mean": observed, "ci95": {"lower": float(np.quantile(array, 0.025)), "median": float(np.quantile(array, 0.5)), "upper": float(np.quantile(array, 0.975))}}


def evaluate(args: argparse.Namespace) -> None:
    config = load_config()
    validate_fixed_inputs(config)
    raw_receipt_path = EXTERNAL_ROOT / "raw" / "raw_receipt.json"
    evaluation_root = EXTERNAL_ROOT / "evaluation"
    if not raw_receipt_path.is_file():
        raise FileNotFoundError("external raw receipt is missing")
    if evaluation_root.exists():
        raise FileExistsError(f"refusing to overwrite external evaluation: {evaluation_root}")
    raw_receipt = read_json(raw_receipt_path)
    raw_path = Path(raw_receipt["raw"]["path"])
    if sha256_file(raw_path) != str(raw_receipt["raw"]["sha256"]).upper():
        raise RuntimeError("external raw hash mismatch")
    raw_rows = read_jsonl(raw_path)
    recipes = read_jsonl(EXTERNAL_ROOT / "recipes.jsonl")
    by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in raw_rows:
        by_case[str(row["case_id"])].append(row)
    threshold = float(config["speaker_gate"]["presence_threshold"])
    raw_floor = float(config["speaker_gate"]["raw_score_floor"])
    evaluated: list[dict[str, Any]] = []
    for index, recipe in enumerate(recipes):
        case_id = f"case_{index:04d}"
        rows = sorted(by_case[case_id], key=lambda value: int(value["window_index"]))
        correct_top = max(float(row["correct_asnorm"]) for row in rows)
        wrong_top = max(float(row["wrong_asnorm"]) for row in rows)
        correct_raw_top = max(float(row["correct_raw"]) for row in rows)
        identity_gap = max(float(row["correct_asnorm"]) - float(row["wrong_asnorm"]) for row in rows)
        evaluated.append({
            "case_id": case_id,
            "recipe_id": str(recipe["recipe_id"]),
            "condition": str(recipe["condition"]),
            "target_present": bool(recipe["target_present"]),
            "cluster": str(recipe["target"]["speaker_id"] if recipe.get("target") else recipe["enrollment"]["speaker_id"]),
            "overlap_percent": int(recipe.get("overlap_percent") or 0),
            "snr_db": recipe.get("snr_db"),
            "sir_db": recipe.get("sir_db"),
            "window_count": len(rows),
            "correct_asnorm_top1": correct_top,
            "wrong_asnorm_top1": wrong_top,
            "correct_raw_top1": correct_raw_top,
            "identity_gap": identity_gap,
            "presence": bool(correct_top >= threshold and correct_raw_top >= raw_floor),
            "threshold": threshold,
            "raw_score_floor": raw_floor,
        })
    target_only = [row for row in evaluated if row["condition"] == "target_only"]
    present = [row for row in evaluated if row["target_present"]]
    complex_present = [row for row in present if row["condition"] != "target_only"]
    absent = [row for row in evaluated if not row["target_present"]]
    present_recall = float(np.mean([row["presence"] for row in present])) if present else 0.0
    target_only_recall = float(np.mean([row["presence"] for row in target_only])) if target_only else 0.0
    complex_recall = float(np.mean([row["presence"] for row in complex_present])) if complex_present else 0.0
    false_accepts = sum(bool(row["presence"]) for row in absent)
    fpr = false_accepts / max(1, len(absent))
    bootstrap_present = cluster_bootstrap([{"cluster": row["cluster"], "value": float(row["presence"])} for row in present], "value", int(args.bootstrap_seed), int(args.bootstrap_replicates))
    bootstrap_absent = cluster_bootstrap([{"cluster": row["cluster"], "value": float(row["presence"])} for row in absent], "value", int(args.bootstrap_seed) + 1, int(args.bootstrap_replicates))
    cp = cp_upper(false_accepts, len(absent))
    smoke_pass = bool(read_json(EXTERNAL_ROOT / "smoke_receipt.json").get("exact_repeat"))
    source_receipt = read_json(EXTERNAL_ROOT / "protocol_freeze_receipt.json")
    metrics = {
        "rows": {"all": len(evaluated), "target_only": len(target_only), "target_present": len(present), "complex_target_present": len(complex_present), "target_absent": len(absent)},
        "target_only": {"recall": target_only_recall},
        "target_present": {"recall": present_recall, "complex_recall": complex_recall, "identity_margin_accuracy": float(np.mean([row["identity_gap"] >= 0.0 for row in present])) if present else 0.0},
        "target_absent": {"false_accepts": false_accepts, "fpr": fpr, "clopper_pearson_upper_95": cp},
        "cluster_bootstrap": {"target_present_recall": bootstrap_present, "target_absent_fpr": bootstrap_absent},
        "deterministic_exact": smoke_pass,
        "source_file_disjoint": bool(source_receipt.get("new_source_file_disjoint")),
        "source_file_reuse": bool(source_receipt.get("new_source_file_reuse")),
        "speech_source_file_reuse": bool(source_receipt.get("speech_source_file_reuse")),
    }
    gates = {
        "target_absent_count_ge_600": len(absent) >= int(config["gates"]["minimum_target_absent_rows"]),
        "target_absent_fpr_cp_upper_le_0_01": cp <= float(config["gates"]["target_absent_fpr_cp_upper_max"]),
        "target_only_recall_ge_0_97": target_only_recall >= float(config["gates"]["target_only_recall_min"]),
        "complex_target_present_recall_ge_0_90": complex_recall >= float(config["gates"]["complex_target_present_recall_min"]),
        "deterministic_exact": smoke_pass,
        "source_file_disjoint": metrics["source_file_disjoint"],
        "speech_source_file_reuse_false": not metrics["speech_source_file_reuse"],
    }
    failures = [{**row, "failure_reasons": ["target_absent_false_accept"]} for row in absent if row["presence"]]
    failure_rows = [{**row, "failure_reasons": ["target_present_presence_miss"]} for row in present if not row["presence"]]
    evaluation_root.mkdir(parents=True, exist_ok=False)
    evaluated_path = evaluation_root / "evaluated_rows.jsonl"
    failure_path = evaluation_root / "failure_rows.jsonl"
    false_accept_path = evaluation_root / "target_absent_false_accepts.jsonl"
    evaluated_sha = canonical_jsonl(evaluated_path, evaluated, refuse_existing=True)
    failure_sha = canonical_jsonl(failure_path, failure_rows, refuse_existing=True)
    false_accept_sha = canonical_jsonl(false_accept_path, failures, refuse_existing=True)
    go = bool(all(gates.values()))
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v28_expanded_external_presence_gate",
        "status": config["decision"]["go"] if go else config["decision"]["no_go"],
        "decision": config["decision"]["go"] if go else config["decision"]["no_go"],
        "created_at": utc_now(),
        "external_only": True,
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "formal_submission_modified": False,
        "config": artifact(CONFIG_PATH),
        "protocol_freeze": artifact(EXTERNAL_ROOT / "protocol_freeze_receipt.json"),
        "raw_receipt": artifact(raw_receipt_path),
        "raw": raw_receipt["raw"],
        "evaluated_rows": {"path": str(evaluated_path), "sha256": evaluated_sha, "rows": len(evaluated)},
        "failure_rows": {"path": str(failure_path), "sha256": failure_sha, "rows": len(failure_rows)},
        "target_absent_false_accepts": {"path": str(false_accept_path), "sha256": false_accept_sha, "rows": len(failures)},
        "threshold": {"value": threshold, "source": config["speaker_gate"]["threshold_source"], "locked": True},
        "metrics": metrics,
        "gates": {**gates, "decision_gate": go},
        "notes": ["The V27h threshold was frozen before this test and was not changed.", "Raw CAM++ rows were sealed before recipe conditions were joined.", "A, src.infer, ASR, and the formal submission path were not accessed."],
    }
    atomic_json(EXTERNAL_ROOT / "external_gate_receipt.json", receipt, refuse_existing=True)
    report_lines = [
        "# XH-202615 V28 扩展外部 Presence Gate 报告",
        "",
        f"结论：`{receipt['status']}`",
        "",
        "本轮复用 V27h 已冻结 AS-Norm 阈值，不读取 Dataset A，不调阈值；仅在新的 file-disjoint 外部 test 上验证。",
        "",
        "| 指标 | 结果 | 门禁 |",
        "| --- | ---: | --- |",
        f"| 外部 test 总数 | {len(evaluated)} | 1920 |",
        f"| target-absent 数量 | {len(absent)} | >= 600 |",
        f"| target-absent false accept | {false_accepts} | 记录全部 |",
        f"| target-absent FPR | {fpr:.6f} | 诊断 |",
        f"| target-absent Clopper-Pearson 单侧 95% 上界 | {cp:.6f} | <= 0.010000 |",
        f"| target-only recall | {target_only_recall:.6f} | >= 0.970000 |",
        f"| complex target-present recall | {complex_recall:.6f} | >= 0.900000 |",
        f"| speaker-cluster bootstrap target-present 95% CI | [{bootstrap_present['ci95']['lower']}, {bootstrap_present['ci95']['upper']}] | 记录 |",
        f"| speaker-cluster bootstrap target-absent 95% CI | [{bootstrap_absent['ci95']['lower']}, {bootstrap_absent['ci95']['upper']}] | 记录 |",
        f"| deterministic exact | {smoke_pass} | true |",
        f"| source file disjoint | {metrics['source_file_disjoint']} | true |",
        "",
        "## 证据",
        "",
        f"- 外部门禁 receipt：`{EXTERNAL_ROOT / 'external_gate_receipt.json'}`",
        f"- raw receipt：`{raw_receipt_path}`",
        f"- 逐条评估：`{evaluated_path}`",
        f"- 误接受清单：`{false_accept_path}`",
        "",
        "A shadow 只有在本 gate 完成后才允许执行；即使通过，也不会自动改变 V5 默认提交。",
    ]
    report_path = ROOT / "docs" / "v28_expanded_external_presence_gate_report_2026-08-13.md"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": receipt["status"], "gates": receipt["gates"], "receipt": str(EXTERNAL_ROOT / "external_gate_receipt.json"), "report": str(report_path)}, ensure_ascii=False, indent=2))
    if not go:
        raise SystemExit(2)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze")
    sub.add_parser("materialize")
    smoke_parser = sub.add_parser("smoke")
    smoke_parser.add_argument("--device", default="cuda")
    raw_parser = sub.add_parser("raw")
    raw_parser.add_argument("--device", default="cuda")
    raw_parser.add_argument("--batch-size", type=int, default=32)
    evaluate_parser = sub.add_parser("evaluate")
    evaluate_parser.add_argument("--bootstrap-seed", type=int, default=20260813)
    evaluate_parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "freeze":
        freeze(args)
    elif args.command == "materialize":
        materialize(args)
    elif args.command == "smoke":
        smoke(args)
    elif args.command == "raw":
        raw(args)
    elif args.command == "evaluate":
        evaluate(args)
    else:
        raise RuntimeError(f"unknown command: {args.command}")


if __name__ == "__main__":
    main()
