"""V38: high-precision, external-only gate for the frozen V5 rejected branch.

The accepted V5 branch is deliberately outside this runner.  This module only
freezes and validates a presence decision that may later authorize guarded
FireRed text on V5 rejections.  Dataset A is never read here.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import psutil
import soundfile as sf
import torch
from scipy.stats import beta

from src.batched_speaker import FunASRBatchSpeakerScorer
from src.v25b_phase1_data import AudioStore, SourceCatalog, SourceRecord, render_recipe
from src.v30_waketrack_p0c_campp_temporal import embed_paths_true_batch, git_provenance
from src.v37_qwen_acoustic_presence import build_messages, feature_rows


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = ROOT / "configs" / "v38_v5_reject_dual_temporal_rescue.json"
V38_ID = "XH-202615-V38-V5-reject-dual-temporal-rescue-v1"
V38B_ID = "XH-202615-V38b-V5-reject-risk-budgeted-rescue-v1"
CONDITIONS = (
    "target_only",
    "target_plus_non_target",
    "non_target_only",
    "wrong_enrollment",
)
NEGATIVE_CONDITIONS = {"non_target_only", "wrong_enrollment"}
POSITIVE_CONDITIONS = {"target_only", "target_plus_non_target"}
RAW_FORBIDDEN = {"condition", "target_present", "speaker_id", "split", "label", "reference", "cer", "pos", "neg"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (ROOT / path).resolve()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def stable_int(*parts: object) -> int:
    value = ":".join(map(str, parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(value).digest()[:8], "big", signed=False)


def atomic_json(path: Path, value: Any, *, refuse_existing: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if refuse_existing and path.exists():
        raise FileExistsError(path)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_jsonl(path: Path, rows: Iterable[dict[str, Any]], *, refuse_existing: bool = True) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if refuse_existing and path.exists():
        raise FileExistsError(path)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    digest = hashlib.sha256()
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            line = json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
            handle.write(line)
            digest.update(line.encode("utf-8"))
    os.replace(temporary, path)
    return digest.hexdigest().upper()


@contextmanager
def writer_lock(root: Path, stage: str) -> Iterable[None]:
    root.mkdir(parents=True, exist_ok=True)
    lock = root / f"{stage}.WRITER.lock"
    if lock.exists():
        raise RuntimeError(f"single-writer lock exists: {lock}")
    lock.write_text(json.dumps({"pid": os.getpid(), "created_at": utc_now()}) + "\n", encoding="utf-8")
    try:
        yield
    finally:
        lock.unlink(missing_ok=True)


def append_matrix(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def require_hash(path: Path, expected: str, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"missing {label}: {path}")
    observed = sha256_file(path)
    if observed != expected.upper():
        raise RuntimeError(f"{label} hash mismatch: {observed} != {expected}")


def verify_protocol(path: Path) -> dict[str, Any]:
    path = path.resolve()
    requested = read_json(path)
    protocol_id = requested.get("protocol_id")
    if protocol_id == V38B_ID:
        base_spec = requested["base_protocol"]
        base_path = resolve(base_spec["path"])
        require_hash(base_path, base_spec["sha256"], "V38b base protocol")
        protocol = read_json(base_path)
        protocol["protocol_id"] = V38B_ID
        for key in ("status", "output", "external_gates", "boundaries", "successor", "successor_authorization"):
            protocol[key] = requested[key]
    elif protocol_id == V38_ID:
        protocol = requested
    else:
        raise RuntimeError("unexpected V38 protocol")
    boundary = protocol["boundaries"]
    for key in ("dataset_a_audio_access", "dataset_a_label_access"):
        if int(boundary[key]) != 0:
            raise RuntimeError(f"forbidden Dataset A access: {key}")
    if not bool(protocol["candidate"]["single_candidate"]):
        raise RuntimeError("V38 must remain a single candidate")
    amendment = protocol.get("pre_freeze_amendment")
    if amendment:
        require_hash(resolve(amendment["failure_receipt"]), amendment["failure_receipt_sha256"], "pre-freeze amendment receipt")
        if bool(amendment["decision_rule_changed"]) or int(amendment["dataset_a_access"]) != 0:
            raise RuntimeError("invalid pre-freeze capacity amendment")
    source = protocol["source"]
    require_hash(resolve(source["completion_receipt"]), source["completion_receipt_sha256"], "source receipt")
    require_hash(resolve(source["speaker_split_manifest"]), source["speaker_split_manifest_sha256"], "speaker split")
    for name in ("campp", "eres2netv2"):
        model = protocol["models"][name]
        require_hash(resolve(model["checkpoint"]), model["checkpoint_sha256"], name)
    cohort = protocol["models"]["campp_cohort"]
    require_hash(resolve(cohort["array"]), cohort["array_sha256"], "CAM++ cohort")
    require_hash(resolve(cohort["manifest"]), cohort["manifest_sha256"], "CAM++ cohort manifest")
    qwen = protocol["models"]["qwen"]
    require_hash(resolve(qwen["local_dir"]) / qwen["weight_file"], qwen["weight_sha256"], "Qwen weight")
    require_hash(resolve(qwen["verification_receipt"]), qwen["verification_receipt_sha256"], "Qwen receipt")
    require_hash(resolve(qwen["calibration_examples"]), qwen["calibration_examples_sha256"], "Qwen examples")
    for relative, expected in protocol["protected_files"].items():
        require_hash(ROOT / relative, expected, f"protected {relative}")
    if protocol_id == V38B_ID:
        successor = protocol["successor"]
        for key, hash_key, label in (
            ("v38_dev_invalidation_receipt", "v38_dev_invalidation_receipt_sha256", "V38 invalidation"),
            ("v38_dev_rule_matrix", "v38_dev_rule_matrix_sha256", "V38 dev matrix"),
            ("untouched_test_recipes", "untouched_test_recipes_sha256", "V38 untouched recipes"),
        ):
            require_hash(resolve(successor[key]), successor[hash_key], label)
        if int(successor["test_audio_reads_before_successor_freeze"]) != 0 or bool(successor["rule_or_threshold_change_after_test"]):
            raise RuntimeError("invalid V38b successor boundary")
    return protocol


def output_root(protocol: dict[str, Any]) -> Path:
    return resolve(protocol["output"]["root"])


def freeze_successor(protocol_path: Path) -> dict[str, Any]:
    protocol = verify_protocol(protocol_path)
    if protocol["protocol_id"] != V38B_ID:
        raise RuntimeError("freeze-successor requires V38b")
    root = output_root(protocol)
    receipt_path = root / "V38_PROTOCOL_FREEZE_RECEIPT.json"
    if receipt_path.exists():
        return read_json(receipt_path)
    source = resolve(protocol["successor"]["untouched_test_recipes"])
    rows = read_jsonl(source)
    if len(rows) != 2400 or Counter(row["condition"] for row in rows) != Counter({name: 600 for name in CONDITIONS}):
        raise RuntimeError("V38b inherited test recipe mismatch")
    with writer_lock(root, "freeze_successor"):
        destination = root / "recipes_test.jsonl"
        digest = atomic_jsonl(destination, rows)
        receipt = {
            "schema_version": 1, "artifact_type": "V38B_SUCCESSOR_FREEZE_RECEIPT", "created_at": utc_now(),
            "status": "V38B_FIXED_RULE_AND_TEST_INPUT_FROZEN", "decision": "GO_SCORE_UNTOUCHED_TEST",
            "protocol_id": protocol["protocol_id"], "fixed_rule": protocol["successor"]["fixed_rule"],
            "dev_metrics": protocol["successor"]["dev_metrics"],
            "test_recipes": {"path": str(destination), "sha256": digest, "rows": len(rows)},
            "test_audio_reads": 0, "test_labels_read": False,
            "dataset_a_audio_access": 0, "dataset_a_label_access": 0,
            "protocol_sha256": sha256_file(protocol_path.resolve()), "runner_sha256": sha256_file(Path(__file__).resolve()),
            "protected_files": {key: sha256_file(ROOT / key) for key in protocol["protected_files"]},
        }
        atomic_json(receipt_path, receipt)
        return receipt


def test_authorization(protocol_path: Path) -> dict[str, Any]:
    protocol = verify_protocol(protocol_path)
    if protocol["protocol_id"] == V38B_ID:
        receipt = output_root(protocol) / "V38_PROTOCOL_FREEZE_RECEIPT.json"
        if not receipt.is_file():
            raise RuntimeError("V38b successor freeze receipt missing")
        return read_json(receipt)
    return audit_dev_authorization(protocol_path)


def record_payload(record: SourceRecord) -> dict[str, str]:
    return {
        "dataset_id": record.dataset_id,
        "speaker_id": record.speaker_id,
        "utterance_id": record.utterance_id,
        "path": record.path,
    }


class BalancedRecordPool:
    def __init__(self, records: dict[str, list[SourceRecord]], seed: int) -> None:
        self.records = records
        self.seed = seed
        self.usage: Counter[str] = Counter()

    def choose(self, speaker: str, salt: str, excluded: set[str] | None = None) -> SourceRecord:
        blocked = excluded or set()
        values = [record for record in self.records[speaker] if record.path not in blocked]
        if not values:
            raise RuntimeError(f"no usable source for speaker {speaker}")
        values.sort(key=lambda row: (self.usage[row.path], stable_int(self.seed, salt, row.path), row.path))
        chosen = values[0]
        self.usage[chosen.path] += 1
        return chosen


def speaker_partition(catalog: SourceCatalog, protocol: dict[str, Any]) -> dict[str, list[str]]:
    dataset = str(protocol["source"]["speech_dataset"])
    speakers = sorted({speaker for split in ("train", "dev", "test") for ds, speaker in catalog.all_groups(split) if ds == dataset})
    expected = int(protocol["source"]["dev_speakers"]) + int(protocol["source"]["test_speakers"])
    if len(speakers) != expected:
        raise RuntimeError(f"expected {expected} dev-clean speakers, found {len(speakers)}")
    seed = int(protocol["source"]["external_split_seed"])
    speakers.sort(key=lambda speaker: (stable_int(seed, speaker), speaker))
    cut = int(protocol["source"]["dev_speakers"])
    return {"dev": speakers[:cut], "test": speakers[cut:]}


def source_records(catalog: SourceCatalog, protocol: dict[str, Any]) -> dict[str, list[SourceRecord]]:
    dataset = str(protocol["source"]["speech_dataset"])
    result: defaultdict[str, list[SourceRecord]] = defaultdict(list)
    for split in ("train", "dev", "test"):
        for ds, speaker in catalog.all_groups(split):
            if ds == dataset:
                result[speaker].extend(catalog.records(split, (ds, speaker)))
    for values in result.values():
        values.sort(key=lambda row: (row.utterance_id, row.path))
    return dict(result)


def ordered_speakers(speakers: list[str], seed: int, split: str, condition: str) -> list[str]:
    return sorted(speakers, key=lambda speaker: (stable_int(seed, split, condition, speaker), speaker))


def different(order: list[str], start: int, blocked: set[str]) -> str:
    for offset in range(len(order)):
        value = order[(start + offset) % len(order)]
        if value not in blocked:
            return value
    raise RuntimeError("not enough distinct speakers")


def make_recipe(
    protocol: dict[str, Any], split: str, condition: str, index: int, speakers: list[str],
    pool: BalancedRecordPool, noise: list[str], rir: list[str],
) -> dict[str, Any]:
    seed = int(protocol["source"]["external_split_seed"])
    order = ordered_speakers(speakers, seed, split, condition)
    enrolled = order[index % len(order)]
    other1 = different(order, index * 7 + 1, {enrolled})
    other2 = different(order, index * 11 + 3, {enrolled, other1})
    case_id = f"case_{index + CONDITIONS.index(condition) * int(protocol['recipes']['count_per_condition_per_split']):04d}"
    rng = np.random.default_rng(stable_int(seed, split, condition, index))
    enrollment = pool.choose(enrolled, f"{case_id}:enroll")
    used = {enrollment.path}
    target: SourceRecord | None = None
    non_target: SourceRecord | None = None
    target_present = condition in POSITIVE_CONDITIONS
    if condition == "target_only":
        target = pool.choose(enrolled, f"{case_id}:target", used)
    elif condition == "target_plus_non_target":
        target = pool.choose(enrolled, f"{case_id}:target", used)
        used.add(target.path)
        non_target = pool.choose(other1, f"{case_id}:other", used)
    elif condition == "non_target_only":
        non_target = pool.choose(other1, f"{case_id}:other", used)
    elif condition == "wrong_enrollment":
        target = pool.choose(other1, f"{case_id}:wrong_target", used)
        used.add(target.path)
        non_target = pool.choose(other2, f"{case_id}:wrong_other", used)
    else:
        raise ValueError(condition)
    cfg = protocol["recipes"]
    duration = float(rng.choice(cfg["target_duration_seconds"]))
    enrollment_duration = float(rng.choice(cfg["enrollment_duration_seconds"]))
    overlap = int(rng.choice(cfg["overlap_percent"])) if target is not None and non_target is not None else 100
    non_start = duration * (1.0 - overlap / 100.0) if non_target is not None else None
    use_noise = bool(noise and rng.random() < float(cfg["background_noise_probability"]))
    use_rir = bool(rir and rng.random() < float(cfg["rir_probability"]))
    return {
        "schema_version": 1,
        "case_id": case_id,
        "split": split,
        "condition": condition,
        "target_present": target_present,
        "cluster_id": enrolled,
        "recipe_seed": int(stable_int(seed, split, condition, index)),
        "enrollment": record_payload(enrollment),
        "target": record_payload(target) if target is not None else None,
        "non_target": record_payload(non_target) if non_target is not None else None,
        "noise": {"dataset_id": "musan_slr17", "path": noise[int(rng.integers(0, len(noise)))]} if use_noise else None,
        "rir": {"dataset_id": "rirs_noises_slr28", "path": rir[int(rng.integers(0, len(rir)))]} if use_rir else None,
        "enrollment_noise": None,
        "target_duration_s": duration,
        "enrollment_duration_s": enrollment_duration,
        "target_start_s": 0.0,
        "non_target_start_s": round(float(non_start), 6) if non_start is not None else None,
        "overlap_percent": overlap,
        "snr_db": float(rng.choice(cfg["snr_db"])) if use_noise else None,
        "sir_db": float(rng.choice(cfg["sir_db"])) if target is not None and non_target is not None else 0.0,
        "rir_probability": float(cfg["rir_probability"]),
        "enrollment_noise_snr_db": None,
        "label_method": "enrollment_speaker_presence_v1",
    }


def freeze(protocol_path: Path) -> dict[str, Any]:
    protocol = verify_protocol(protocol_path)
    root = output_root(protocol)
    receipt_path = root / "V38_PROTOCOL_FREEZE_RECEIPT.json"
    if receipt_path.exists():
        return read_json(receipt_path)
    manifest = read_json(resolve(protocol["source"]["speaker_split_manifest"]))
    catalog = SourceCatalog(manifest)
    partition = speaker_partition(catalog, protocol)
    records = source_records(catalog, protocol)
    count = int(protocol["recipes"]["count_per_condition_per_split"])
    with writer_lock(root, "freeze"):
        artifacts: dict[str, Any] = {}
        validation: dict[str, Any] = {}
        for split in ("dev", "test"):
            pool = BalancedRecordPool({speaker: records[speaker] for speaker in partition[split]}, int(protocol["source"]["external_split_seed"]))
            source_split = "dev" if split == "dev" else "test"
            rows = [
                make_recipe(protocol, split, condition, index, partition[split], pool, catalog.noise[source_split], catalog.rir[source_split])
                for condition in CONDITIONS for index in range(count)
            ]
            expected = Counter({condition: count for condition in CONDITIONS})
            observed = Counter(str(row["condition"]) for row in rows)
            if observed != expected or len({row["case_id"] for row in rows}) != len(rows):
                raise RuntimeError(f"recipe validation failed: {split}")
            unique_files = len(pool.usage)
            max_reuse = max(pool.usage.values())
            if unique_files < int(protocol["recipes"]["minimum_unique_speech_files_per_split"]):
                failure = root / "V38_FREEZE_CAPACITY_FAILURE_RECEIPT.json"
                if not failure.exists():
                    atomic_json(failure, {
                        "schema_version": 1, "artifact_type": "V38_FREEZE_CAPACITY_FAILURE_RECEIPT",
                        "created_at": utc_now(), "status": "V38_PRE_FREEZE_CAPACITY_FAILURE",
                        "reason": "minimum_unique_speech_files_per_split", "split": split,
                        "observed_unique_speech_files": unique_files,
                        "required_unique_speech_files": int(protocol["recipes"]["minimum_unique_speech_files_per_split"]),
                        "dataset_a_audio_access": 0, "dataset_a_label_access": 0,
                        "protocol_sha256": sha256_file(protocol_path.resolve()),
                        "runner_sha256": sha256_file(Path(__file__).resolve()),
                    })
                raise RuntimeError(f"insufficient unique speech files: {split}={unique_files}")
            if max_reuse > int(protocol["recipes"]["maximum_speech_file_reuse"]):
                failure = root / "V38_FREEZE_CAPACITY_FAILURE_RECEIPT.json"
                if not failure.exists():
                    atomic_json(failure, {
                        "schema_version": 1, "artifact_type": "V38_FREEZE_CAPACITY_FAILURE_RECEIPT",
                        "created_at": utc_now(), "status": "V38_PRE_FREEZE_CAPACITY_FAILURE",
                        "reason": "maximum_speech_file_reuse", "split": split,
                        "observed_unique_speech_files": unique_files, "observed_maximum_speech_file_reuse": max_reuse,
                        "allowed_maximum_speech_file_reuse": int(protocol["recipes"]["maximum_speech_file_reuse"]),
                        "dataset_a_audio_access": 0, "dataset_a_label_access": 0,
                        "protocol_sha256": sha256_file(protocol_path.resolve()),
                        "runner_sha256": sha256_file(Path(__file__).resolve()),
                    })
                raise RuntimeError(f"speech file reuse exceeded: {split}={max_reuse}")
            path = root / f"recipes_{split}.jsonl"
            if path.exists():
                if read_jsonl(path) != rows:
                    raise RuntimeError(f"partial frozen recipe drift: {path}")
                digest = sha256_file(path)
            else:
                digest = atomic_jsonl(path, rows)
            artifacts[split] = {"path": str(path), "sha256": digest, "rows": len(rows)}
            validation[split] = {
                "speakers": partition[split], "speaker_count": len(partition[split]),
                "unique_speech_files": unique_files, "maximum_speech_file_reuse": max_reuse,
                "condition_counts": dict(observed),
            }
        if set(partition["dev"]) & set(partition["test"]):
            raise RuntimeError("dev/test speaker overlap")
        receipt = {
            "schema_version": 1, "artifact_type": "V38_PROTOCOL_FREEZE_RECEIPT", "created_at": utc_now(),
            "status": "V38_EXTERNAL_RECIPES_FROZEN", "protocol_id": protocol["protocol_id"],
            "protocol_sha256": sha256_file(protocol_path.resolve()), "runner_sha256": sha256_file(Path(__file__).resolve()),
            "artifacts": artifacts, "validation": validation, "speaker_intersection": [],
            "dataset_a_audio_access": 0, "dataset_a_label_access": 0,
            "protected_files": {key: sha256_file(ROOT / key) for key in protocol["protected_files"]}, "git": git_provenance(),
        }
        atomic_json(receipt_path, receipt)
        return receipt


def window_starts(samples: int, window: int, hop: int) -> list[int]:
    if samples <= window:
        return [0]
    starts = list(range(0, samples - window + 1, hop))
    final = samples - window
    if starts[-1] != final:
        starts.append(final)
    return starts


def materialize(protocol_path: Path, split: str) -> dict[str, Any]:
    protocol = verify_protocol(protocol_path)
    root = output_root(protocol)
    freeze_receipt = root / "V38_PROTOCOL_FREEZE_RECEIPT.json"
    if not freeze_receipt.is_file():
        raise RuntimeError("freeze receipt required")
    if split == "test":
        authorization = test_authorization(protocol_path)
        if authorization.get("decision") != "GO_SCORE_UNTOUCHED_TEST":
            raise RuntimeError("validated dev gates did not authorize test materialization")
    receipt_path = root / split / "MATERIALIZE_RECEIPT.json"
    if receipt_path.exists():
        return read_json(receipt_path)
    recipes = read_jsonl(root / f"recipes_{split}.jsonl")
    store = AudioStore(resolve(protocol["source"]["root"]))
    sample_rate = int(protocol["windowing"]["sample_rate_hz"])
    window = int(round(float(protocol["windowing"]["window_seconds"]) * sample_rate))
    hop = int(round(float(protocol["windowing"]["hop_seconds"]) * sample_rate))
    stage = root / split
    rows: list[dict[str, Any]] = []
    window_rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    with writer_lock(stage, "materialize"):
        for index, recipe in enumerate(recipes):
            case_id = str(recipe["case_id"])
            enrollment_path = stage / "audio" / "enrollment" / f"{case_id}.wav"
            mixture_path = stage / "audio" / "mixture" / f"{case_id}.wav"
            windows_dir = stage / "audio" / "windows" / case_id
            if not enrollment_path.is_file() or not mixture_path.is_file():
                rendered = render_recipe(recipe, store)
                enrollment_path.parent.mkdir(parents=True, exist_ok=True)
                mixture_path.parent.mkdir(parents=True, exist_ok=True)
                sf.write(enrollment_path, rendered["enrollment"], sample_rate, subtype="PCM_16")
                sf.write(mixture_path, rendered["mixture"], sample_rate, subtype="PCM_16")
            mixture, observed_rate = sf.read(mixture_path, dtype="float32", always_2d=False)
            if observed_rate != sample_rate:
                raise RuntimeError("materialized sample-rate mismatch")
            mixture = np.asarray(mixture, dtype=np.float32).reshape(-1)
            starts = window_starts(len(mixture), window, hop)
            windows_dir.mkdir(parents=True, exist_ok=True)
            for window_index, start in enumerate(starts):
                clip = mixture[start:start + window]
                if len(clip) < window:
                    clip = np.pad(clip, (0, window - len(clip)))
                path = windows_dir / f"window_{window_index:03d}.wav"
                if not path.is_file():
                    sf.write(path, clip, sample_rate, subtype="PCM_16")
                window_rows.append({
                    "case_id": case_id, "window_index": window_index, "path": str(path),
                    "rms": float(np.sqrt(np.mean(np.square(clip), dtype=np.float64) + 1e-12)),
                    "peak": float(np.max(np.abs(clip))) if clip.size else 0.0,
                })
            rows.append({
                "case_id": case_id, "enrollment_path": str(enrollment_path), "mixture_path": str(mixture_path),
                "window_count": len(starts),
            })
            if (index + 1) % 100 == 0 or index + 1 == len(recipes):
                print(f"V38 {split} materialize {index + 1}/{len(recipes)}", flush=True)
        manifest_path = stage / "inference_manifest.jsonl"
        windows_path = stage / "window_manifest.jsonl"
        manifest_hash = atomic_jsonl(manifest_path, rows)
        windows_hash = atomic_jsonl(windows_path, window_rows)
        receipt = {
            "schema_version": 1, "artifact_type": "V38_MATERIALIZE_RECEIPT", "created_at": utc_now(),
            "status": "V38_EXTERNAL_MATERIALIZATION_COMPLETE", "split": split, "rows": len(rows),
            "windows": len(window_rows), "inference_manifest_sha256": manifest_hash,
            "window_manifest_sha256": windows_hash, "runtime_seconds": time.perf_counter() - started,
            "source_cache": store.cache_stats(), "dataset_a_audio_access": 0, "dataset_a_label_access": 0,
            "protocol_sha256": sha256_file(protocol_path.resolve()), "runner_sha256": sha256_file(Path(__file__).resolve()),
        }
        atomic_json(receipt_path, receipt)
        return receipt


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    values = np.asarray(matrix, dtype=np.float32)
    norm = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norm, 1e-8)


def asnorm_score(score: float, enrollment: np.ndarray, command: np.ndarray, cohort: np.ndarray, floor: float) -> float:
    enroll_scores = cohort @ enrollment
    command_scores = cohort @ command
    enroll_mean, enroll_std = float(enroll_scores.mean()), max(float(enroll_scores.std()), floor)
    command_mean, command_std = float(command_scores.mean()), max(float(command_scores.std()), floor)
    return 0.5 * ((score - enroll_mean) / enroll_std + (score - command_mean) / command_std)


def score_backbone(protocol_path: Path, split: str, backbone: str) -> dict[str, Any]:
    protocol = verify_protocol(protocol_path)
    root = output_root(protocol)
    stage = root / split
    if not (stage / "MATERIALIZE_RECEIPT.json").is_file():
        raise RuntimeError("materialization receipt required")
    if split == "test" and test_authorization(protocol_path).get("decision") != "GO_SCORE_UNTOUCHED_TEST":
        raise RuntimeError("validated dev gates did not authorize test scoring")
    receipt_path = stage / f"{backbone.upper()}_SCORE_RECEIPT.json"
    if receipt_path.exists():
        return read_json(receipt_path)
    cfg = protocol["models"][backbone]
    manifests = read_jsonl(stage / "inference_manifest.jsonl")
    windows = read_jsonl(stage / "window_manifest.jsonl")
    grouped: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in windows:
        grouped[str(row["case_id"])].append(row)
    shard_rows = int(protocol["windowing"]["shard_rows"])
    shard_root = stage / f"{backbone}_score_shards"
    shard_root.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    os.environ["MODELSCOPE_OFFLINE"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    with writer_lock(stage, f"score_{backbone}"):
        scorer = FunASRBatchSpeakerScorer(model=cfg["id"], device="cuda", batch_input=True)
        cohort = None
        floor = 0.01
        if backbone == "campp":
            cohort_cfg = protocol["models"]["campp_cohort"]
            cohort = normalize_rows(np.asarray(np.load(resolve(cohort_cfg["array"]))["embeddings"], dtype=np.float32))
            floor = float(cohort_cfg["std_floor"])
        for offset in range(0, len(manifests), shard_rows):
            end = min(offset + shard_rows, len(manifests))
            shard = shard_root / f"{offset:05d}_{end - 1:05d}.jsonl"
            if shard.exists():
                continue
            current = manifests[offset:end]
            paths: list[Path] = []
            enrollment_paths: list[Path] = []
            window_paths: list[list[Path]] = []
            for row in current:
                enrollment = Path(row["enrollment_path"])
                values = [Path(item["path"]) for item in sorted(grouped[str(row["case_id"])], key=lambda item: int(item["window_index"]))]
                enrollment_paths.append(enrollment); window_paths.append(values)
                paths.append(enrollment); paths.extend(values)
            embedded: dict[str, np.ndarray] = {}
            batch = int(cfg["batch_size"])
            for batch_start in range(0, len(paths), batch):
                batch_paths = paths[batch_start:batch_start + batch]
                embedded.update(embed_paths_true_batch(scorer, batch_paths, batch))
            shard_values = []
            for row, enrollment_path, case_windows in zip(current, enrollment_paths, window_paths, strict=True):
                enrollment = normalize_rows(np.asarray([embedded[str(enrollment_path.resolve())]]))[0]
                vectors = normalize_rows(np.stack([embedded[str(path.resolve())] for path in case_windows]))
                raw = vectors @ enrollment
                value: dict[str, Any] = {"case_id": row["case_id"], "raw": [round(float(item), 7) for item in raw]}
                if cohort is not None:
                    value["asnorm"] = [round(asnorm_score(float(score), enrollment, vector, cohort, floor), 7) for score, vector in zip(raw, vectors, strict=True)]
                if RAW_FORBIDDEN & set(value):
                    raise RuntimeError("forbidden label field in raw scores")
                shard_values.append(value)
            atomic_jsonl(shard, shard_values)
            print(f"V38 {split} {backbone} {end}/{len(manifests)}", flush=True)
        del scorer
        gc.collect(); torch.cuda.empty_cache()
        shards = sorted(shard_root.glob("*.jsonl"))
        rows = sum(len(read_jsonl(path)) for path in shards)
        receipt = {
            "schema_version": 1, "artifact_type": "V38_BACKBONE_SCORE_RECEIPT", "created_at": utc_now(),
            "status": "V38_LABEL_FREE_BACKBONE_SCORES_SEALED", "split": split, "backbone": backbone,
            "rows": rows, "shards": [{"path": str(path), "sha256": sha256_file(path)} for path in shards],
            "runtime_seconds": time.perf_counter() - started,
            "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / 1048576,
            "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / 1048576,
            "rss_mb": psutil.Process().memory_info().rss / 1048576,
            "dataset_a_audio_access": 0, "dataset_a_label_access": 0,
            "protocol_sha256": sha256_file(protocol_path.resolve()), "runner_sha256": sha256_file(Path(__file__).resolve()),
        }
        atomic_json(receipt_path, receipt)
        return receipt


def load_backbone_rows(root: Path, split: str, backbone: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted((root / split / f"{backbone}_score_shards").glob("*.jsonl")):
        rows.extend(read_jsonl(path))
    return rows


def prepare_qwen(protocol_path: Path, split: str) -> dict[str, Any]:
    protocol = verify_protocol(protocol_path)
    root = output_root(protocol)
    stage = root / split
    if not (stage / "CAMPP_SCORE_RECEIPT.json").is_file():
        raise RuntimeError("CAM++ score receipt required")
    receipt_path = stage / "QWEN_PREPARE_RECEIPT.json"
    if receipt_path.exists():
        return read_json(receipt_path)
    campp = load_backbone_rows(root, split, "campp")
    window_rows = read_jsonl(stage / "window_manifest.jsonl")
    grouped: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in window_rows:
        grouped[str(row["case_id"])].append(row)
    raw_rows: list[dict[str, Any]] = []
    for row in campp:
        metadata = sorted(grouped[str(row["case_id"])], key=lambda item: int(item["window_index"]))
        if len(metadata) != len(row["raw"]):
            raise RuntimeError("CAM++/window length mismatch")
        for index, (raw, z, meta) in enumerate(zip(row["raw"], row["asnorm"], metadata, strict=True)):
            raw_rows.append({
                "schema_version": 1, "case_id": row["case_id"], "window_index": index,
                "correct_raw": raw, "correct_asnorm": z, "wrong_raw": 0.0, "wrong_asnorm": 0.0,
                "window_rms": meta["rms"], "window_peak": meta["peak"],
            })
    raw_path = stage / "campp_qwen_raw.jsonl"
    raw_hash = atomic_jsonl(raw_path, raw_rows)
    features = feature_rows(raw_path)
    feature_path = stage / "qwen_features_neutral.jsonl"
    feature_hash = atomic_jsonl(feature_path, features)
    receipt = {
        "schema_version": 1, "artifact_type": "V38_QWEN_PREPARE_RECEIPT", "created_at": utc_now(),
        "status": "V38_LABEL_FREE_QWEN_FEATURES_SEALED", "split": split,
        "raw": {"path": str(raw_path), "sha256": raw_hash, "rows": len(raw_rows)},
        "features": {"path": str(feature_path), "sha256": feature_hash, "rows": len(features)},
        "dataset_a_audio_access": 0, "dataset_a_label_access": 0,
    }
    atomic_json(receipt_path, receipt)
    return receipt


def score_qwen(protocol_path: Path, split: str) -> dict[str, Any]:
    protocol = verify_protocol(protocol_path)
    root = output_root(protocol)
    stage = root / split
    if not (stage / "QWEN_PREPARE_RECEIPT.json").is_file():
        raise RuntimeError("Qwen prepare receipt required")
    if split == "test" and test_authorization(protocol_path).get("decision") != "GO_SCORE_UNTOUCHED_TEST":
        raise RuntimeError("validated dev gates did not authorize test Qwen scoring")
    sealed = stage / "qwen_scores.jsonl"
    receipt_path = stage / "QWEN_SCORE_RECEIPT.json"
    if receipt_path.exists():
        return read_json(receipt_path)
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    qwen = protocol["models"]["qwen"]
    examples = read_json(resolve(qwen["calibration_examples"]))["examples"]
    features = read_jsonl(stage / "qwen_features_neutral.jsonl")
    partial = stage / "qwen_scores.partial.jsonl"
    rows = read_jsonl(partial) if partial.exists() else []
    if [row["case_id"] for row in rows] != [row["case_id"] for row in features[:len(rows)]]:
        raise RuntimeError("Qwen partial prefix mismatch")
    with writer_lock(stage, "score_qwen"):
        tokenizer = AutoTokenizer.from_pretrained(resolve(qwen["local_dir"]), local_files_only=True, trust_remote_code=False)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForImageTextToText.from_pretrained(
            resolve(qwen["local_dir"]), torch_dtype=torch.bfloat16, local_files_only=True,
            trust_remote_code=False, low_cpu_mem_usage=True,
        ).to(str(qwen["device"])).eval()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        batch_size = int(qwen["batch_size"])
        try:
            for offset in range(len(rows), len(features), batch_size):
                current = features[offset:offset + batch_size]
                rendered = [
                    tokenizer.apply_chat_template(build_messages(examples, feature), tokenize=False, add_generation_prompt=True, enable_thinking=False)
                    + str(qwen["assistant_prefix"])
                    for feature in current
                ]
                encoded = tokenizer(rendered, return_tensors="pt", padding=True)
                tokens = [int(value) for value in encoded.attention_mask.sum(dim=1).tolist()]
                if max(tokens) > int(qwen["max_input_tokens"]):
                    raise RuntimeError("Qwen prompt exceeds token limit")
                batch_started = time.perf_counter()
                with torch.inference_mode():
                    output = model(**encoded.to(str(qwen["device"])), use_cache=False, logits_to_keep=1)
                latency = (time.perf_counter() - batch_started) * 1000.0 / len(current)
                logits = output.logits[:, -1, :]
                zero = logits[:, int(qwen["zero_token_id"])].detach().float().cpu().tolist()
                one = logits[:, int(qwen["one_token_id"])].detach().float().cpu().tolist()
                for feature, token_count, value0, value1 in zip(current, tokens, zero, one, strict=True):
                    rows.append({
                        "case_id": feature["case_id"], "logit0": round(float(value0), 7), "logit1": round(float(value1), 7),
                        "log_odds": round(float(value1 - value0), 7), "input_tokens": token_count,
                        "elapsed_ms": round(latency, 3),
                    })
                atomic_jsonl(partial, rows, refuse_existing=False)
                print(f"V38 {split} qwen {len(rows)}/{len(features)}", flush=True)
        finally:
            peak_allocated = torch.cuda.max_memory_allocated() / 1048576
            peak_reserved = torch.cuda.max_memory_reserved() / 1048576
            del model
            gc.collect(); torch.cuda.empty_cache()
        score_hash = atomic_jsonl(sealed, rows)
        partial.unlink(missing_ok=True)
        receipt = {
            "schema_version": 1, "artifact_type": "V38_QWEN_SCORE_RECEIPT", "created_at": utc_now(),
            "status": "V38_LABEL_FREE_QWEN_SCORES_SEALED", "split": split, "rows": len(rows),
            "scores_sha256": score_hash, "runtime_seconds": time.perf_counter() - started,
            "peak_vram_allocated_mb": peak_allocated, "peak_vram_reserved_mb": peak_reserved,
            "dataset_a_audio_access": 0, "dataset_a_label_access": 0,
        }
        atomic_json(receipt_path, receipt)
        return receipt


def max_run(values: np.ndarray) -> int:
    best = current = 0
    for value in values.astype(bool):
        current = current + 1 if value else 0
        best = max(best, current)
    return best


def decide(rule: dict[str, Any], campp: dict[str, Any], eres: dict[str, Any], qwen_log_odds: float, rms: list[float]) -> bool:
    raw = np.asarray(campp["raw"], dtype=np.float64)
    z = np.asarray(campp["asnorm"], dtype=np.float64)
    eraw = np.asarray(eres["raw"], dtype=np.float64)
    active = np.asarray(rms, dtype=np.float64) >= float(rule["minimum_active_window_rms"])
    if not (len(raw) == len(z) == len(eraw) == len(active)) or len(raw) == 0:
        raise RuntimeError("V38 feature length mismatch")
    good = active & (raw >= float(rule["campp_raw_threshold"])) & (z >= float(rule["campp_asnorm_threshold"])) & (eraw >= float(rule["eres_raw_threshold"]))
    peaks_aligned = abs(int(np.argmax(z)) - int(np.argmax(eraw))) <= int(rule["maximum_peak_index_distance"])
    return bool(
        qwen_log_odds >= float(rule["qwen_log_odds_threshold"])
        and peaks_aligned
        and max_run(good) >= int(rule["minimum_consecutive_windows"])
    )


def joined(protocol: dict[str, Any], split: str) -> list[dict[str, Any]]:
    root = output_root(protocol)
    recipes = read_jsonl(root / f"recipes_{split}.jsonl")
    campp = {row["case_id"]: row for row in load_backbone_rows(root, split, "campp")}
    eres = {row["case_id"]: row for row in load_backbone_rows(root, split, "eres2netv2")}
    qwen = {row["case_id"]: row for row in read_jsonl(root / split / "qwen_scores.jsonl")}
    windows: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(root / split / "window_manifest.jsonl"):
        windows[row["case_id"]].append(row)
    output = []
    for recipe in recipes:
        case_id = recipe["case_id"]
        metadata = sorted(windows[case_id], key=lambda item: int(item["window_index"]))
        output.append({
            "recipe": recipe, "campp": campp[case_id], "eres": eres[case_id], "qwen": qwen[case_id],
            "rms": [float(row["rms"]) for row in metadata],
        })
    return output


def metrics(rows: list[dict[str, Any]], rule: dict[str, Any]) -> dict[str, Any]:
    evaluated = []
    for row in rows:
        accepted = decide(rule, row["campp"], row["eres"], float(row["qwen"]["log_odds"]), row["rms"])
        evaluated.append({
            "case_id": row["recipe"]["case_id"], "condition": row["recipe"]["condition"],
            "target_present": bool(row["recipe"]["target_present"]), "cluster_id": row["recipe"]["cluster_id"],
            "accepted": accepted,
        })
    by_condition = {}
    for condition in CONDITIONS:
        subset = [row for row in evaluated if row["condition"] == condition]
        by_condition[condition] = {"rows": len(subset), "accepted": sum(int(row["accepted"]) for row in subset), "rate": float(np.mean([row["accepted"] for row in subset]))}
    absent = [row for row in evaluated if not row["target_present"]]
    present = [row for row in evaluated if row["target_present"]]
    false_accepts = sum(int(row["accepted"]) for row in absent)
    return {
        "rows": len(evaluated), "by_condition": by_condition,
        "target_absent_rows": len(absent), "false_accepts": false_accepts,
        "target_absent_fpr": false_accepts / len(absent),
        "target_only_recall": by_condition["target_only"]["rate"],
        "complex_target_present_recall": by_condition["target_plus_non_target"]["rate"],
        "overall_target_present_recall": float(np.mean([row["accepted"] for row in present])),
        "evaluated": evaluated,
    }


def rule_candidates(protocol: dict[str, Any]) -> list[dict[str, Any]]:
    cfg = protocol["rule_family"]
    qwen = float(protocol["models"]["qwen"]["frozen_log_odds_threshold"])
    return [
        {
            "campp_raw_threshold": raw, "campp_asnorm_threshold": z, "eres_raw_threshold": eres,
            "minimum_consecutive_windows": run, "maximum_peak_index_distance": distance,
            "minimum_active_window_rms": float(cfg["minimum_active_window_rms"]),
            "qwen_log_odds_threshold": qwen,
        }
        for raw in cfg["campp_raw_thresholds"] for z in cfg["campp_asnorm_thresholds"]
        for eres in cfg["eres_raw_thresholds"] for run in cfg["minimum_consecutive_windows"]
        for distance in cfg["maximum_peak_index_distance"]
    ]


def calibrate(protocol_path: Path) -> dict[str, Any]:
    protocol = verify_protocol(protocol_path)
    root = output_root(protocol)
    receipt_path = root / "V38_DEV_RULE_RECEIPT.json"
    if receipt_path.exists():
        return audit_dev_authorization(protocol_path)
    for name in ("CAMPP_SCORE_RECEIPT.json", "ERES2NETV2_SCORE_RECEIPT.json", "QWEN_SCORE_RECEIPT.json"):
        if not (root / "dev" / name).is_file():
            raise RuntimeError(f"missing dev receipt: {name}")
    rows = joined(protocol, "dev")
    results = []
    for rule in rule_candidates(protocol):
        value = metrics(rows, rule)
        value.pop("evaluated")
        results.append({"rule": rule, "metrics": value})
    eligible = [
        row for row in results
        if row["metrics"]["by_condition"]["non_target_only"]["accepted"] == 0
        and row["metrics"]["by_condition"]["wrong_enrollment"]["accepted"] == 0
    ]
    eligible.sort(key=lambda row: (
        row["metrics"]["complex_target_present_recall"], row["metrics"]["target_only_recall"],
        row["rule"]["minimum_consecutive_windows"], row["rule"]["campp_raw_threshold"],
        row["rule"]["campp_asnorm_threshold"], row["rule"]["eres_raw_threshold"],
        -row["rule"]["maximum_peak_index_distance"],
    ), reverse=True)
    chosen = eligible[0] if eligible else None
    decision = "GO_SCORE_UNTOUCHED_TEST" if chosen is not None and chosen["metrics"]["overall_target_present_recall"] > 0 else "NO_GO_NO_SAFE_DEV_RULE"
    matrix_path = root / "dev_rule_matrix.jsonl"
    matrix_hash = atomic_jsonl(matrix_path, results)
    receipt = {
        "schema_version": 1, "artifact_type": "V38_DEV_RULE_RECEIPT", "created_at": utc_now(),
        "status": "V38_DEV_RULE_FROZEN" if chosen else "V38_DEV_NO_GO", "decision": decision,
        "candidate_rules": len(results), "zero_negative_rules": len(eligible), "chosen": chosen,
        "matrix": {"path": str(matrix_path), "sha256": matrix_hash, "rows": len(results)},
        "test_audio_reads": 0, "test_labels_read": False,
        "dataset_a_audio_access": 0, "dataset_a_label_access": 0,
        "protocol_sha256": sha256_file(protocol_path.resolve()), "runner_sha256": sha256_file(Path(__file__).resolve()),
    }
    atomic_json(receipt_path, receipt)
    append_matrix(root / protocol["output"]["experiment_matrix"], {
        "created_at": receipt["created_at"], "stage": "dev_calibration", "decision": decision,
        "candidate_rules": len(results), "eligible_rules": len(eligible),
    })
    return audit_dev_authorization(protocol_path)


def audit_dev_authorization(protocol_path: Path) -> dict[str, Any]:
    """Validate the immutable dev selection receipt against every preregistered gate.

    The first V38 runner version checked only positive coverage > 0.  This audit
    is append-only: it never rewrites that receipt and blocks test access when
    any full gate is missing.
    """
    protocol = verify_protocol(protocol_path)
    root = output_root(protocol)
    selection_path = root / "V38_DEV_RULE_RECEIPT.json"
    if not selection_path.is_file():
        raise RuntimeError("dev selection receipt missing")
    audit_path = root / "V38_DEV_AUTHORIZATION_AUDIT_RECEIPT.json"
    if audit_path.exists():
        return read_json(audit_path)
    selection = read_json(selection_path)
    chosen = selection.get("chosen")
    gates = protocol["external_gates"]
    if chosen is None:
        checks = {"safe_rule_exists": False}
    else:
        value = chosen["metrics"]
        checks = {
            "safe_rule_exists": True,
            "non_target_only_false_accepts": value["by_condition"]["non_target_only"]["accepted"] == int(gates["non_target_only_false_accepts_eq"]),
            "wrong_enrollment_false_accepts": value["by_condition"]["wrong_enrollment"]["accepted"] == int(gates["wrong_enrollment_false_accepts_eq"]),
            "target_only_recall": value["target_only_recall"] >= float(gates["target_only_recall_min"]),
            "complex_target_present_recall": value["complex_target_present_recall"] >= float(gates["complex_target_present_recall_min"]),
            "overall_target_present_recall": value["overall_target_present_recall"] >= float(gates["overall_target_present_recall_min"]),
        }
    passed = all(checks.values())
    receipt = {
        "schema_version": 1, "artifact_type": "V38_DEV_AUTHORIZATION_AUDIT_RECEIPT", "created_at": utc_now(),
        "status": "V38_DEV_AUTHORIZATION_VALID" if passed else "V38_DEV_AUTHORIZATION_INVALIDATED",
        "decision": "GO_SCORE_UNTOUCHED_TEST" if passed else "NO_GO_STOP_BEFORE_TEST",
        "gate_checks": checks, "chosen": chosen,
        "invalidation_reason": None if passed else "The original runner authorized test on coverage > 0 instead of enforcing the preregistered 0.10/0.10/0.15 rescue coverage gates.",
        "selection_receipt": str(selection_path), "selection_receipt_sha256": sha256_file(selection_path),
        "test_audio_reads": 0, "test_labels_read": False,
        "dataset_a_audio_access": 0, "dataset_a_label_access": 0, "formal_v5_modified": False,
        "protocol_sha256": sha256_file(protocol_path.resolve()), "runner_sha256": sha256_file(Path(__file__).resolve()),
    }
    atomic_json(audit_path, receipt)
    append_matrix(root / protocol["output"]["experiment_matrix"], {
        "created_at": receipt["created_at"], "stage": "dev_authorization_audit", "decision": receipt["decision"],
        "candidate_rules": selection.get("candidate_rules", 0), "eligible_rules": selection.get("zero_negative_rules", 0),
    })
    return receipt


def cp_upper(false_accepts: int, total: int, alpha: float = 0.05) -> float:
    if total <= 0:
        return 1.0
    if false_accepts >= total:
        return 1.0
    return float(beta.ppf(1.0 - alpha, false_accepts + 1, total - false_accepts))


def cluster_bootstrap(evaluated: list[dict[str, Any]], iterations: int, seed: int) -> dict[str, Any]:
    groups: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in evaluated:
        groups[str(row["cluster_id"])].append(row)
    keys = sorted(groups)
    rng = np.random.default_rng(seed)
    recalls = []
    fprs = []
    for _ in range(iterations):
        sample = rng.choice(keys, size=len(keys), replace=True)
        rows = [row for key in sample for row in groups[str(key)]]
        present = [row for row in rows if row["target_present"]]
        absent = [row for row in rows if not row["target_present"]]
        recalls.append(float(np.mean([row["accepted"] for row in present])))
        fprs.append(float(np.mean([row["accepted"] for row in absent])))
    return {
        "iterations": iterations, "seed": seed, "clusters": len(keys),
        "target_present_recall_ci95": [float(np.quantile(recalls, 0.025)), float(np.quantile(recalls, 0.975))],
        "target_absent_fpr_ci95": [float(np.quantile(fprs, 0.025)), float(np.quantile(fprs, 0.975))],
    }


def evaluate(protocol_path: Path) -> dict[str, Any]:
    protocol = verify_protocol(protocol_path)
    root = output_root(protocol)
    receipt_path = root / "V38_EXTERNAL_TEST_RECEIPT.json"
    if receipt_path.exists():
        return read_json(receipt_path)
    authorization = test_authorization(protocol_path)
    if authorization.get("decision") != "GO_SCORE_UNTOUCHED_TEST":
        raise RuntimeError("dev did not authorize test")
    for name in ("CAMPP_SCORE_RECEIPT.json", "ERES2NETV2_SCORE_RECEIPT.json", "QWEN_SCORE_RECEIPT.json"):
        if not (root / "test" / name).is_file():
            raise RuntimeError(f"missing test receipt: {name}")
    rule = protocol["successor"]["fixed_rule"] if protocol["protocol_id"] == V38B_ID else authorization["chosen"]["rule"]
    result = metrics(joined(protocol, "test"), rule)
    evaluated = result.pop("evaluated")
    result["target_absent_cp_upper_95_one_sided"] = cp_upper(result["false_accepts"], result["target_absent_rows"])
    gates = protocol["external_gates"]
    checks = {
        "minimum_target_absent_rows": result["target_absent_rows"] >= int(gates["minimum_target_absent_rows"]),
        "target_absent_cp_upper": result["target_absent_cp_upper_95_one_sided"] <= float(gates["target_absent_cp_upper_95_max"]),
        "non_target_only_false_accepts": result["by_condition"]["non_target_only"]["accepted"] <= int(gates.get("non_target_only_false_accepts_max", gates.get("non_target_only_false_accepts_eq", 0))),
        "wrong_enrollment_false_accepts": result["by_condition"]["wrong_enrollment"]["accepted"] <= int(gates.get("wrong_enrollment_false_accepts_max", gates.get("wrong_enrollment_false_accepts_eq", 0))),
        "target_only_recall": result["target_only_recall"] >= float(gates["target_only_recall_min"]),
        "complex_target_present_recall": result["complex_target_present_recall"] >= float(gates["complex_target_present_recall_min"]),
        "overall_target_present_recall": result["overall_target_present_recall"] >= float(gates["overall_target_present_recall_min"]),
    }
    passed = all(checks.values())
    bootstrap = cluster_bootstrap(evaluated, int(gates["cluster_bootstrap_replicates"]), int(protocol["source"]["external_split_seed"]))
    receipt = {
        "schema_version": 1, "artifact_type": "V38_EXTERNAL_TEST_RECEIPT", "created_at": utc_now(),
        "status": f"{'V38B' if protocol['protocol_id'] == V38B_ID else 'V38'}_EXTERNAL_TEST_{'PASS' if passed else 'NO_GO'}",
        "decision": "GO_PRE_REGISTER_UNLABELED_A_SEAL" if passed else "NO_GO_KEEP_V5",
        "frozen_rule": rule, "metrics": result, "gate_checks": checks, "speaker_cluster_bootstrap": bootstrap,
        "dataset_a_audio_access": 0, "dataset_a_label_access": 0, "formal_v5_modified": False,
        "protected_files": {key: sha256_file(ROOT / key) for key in protocol["protected_files"]},
        "protocol_sha256": sha256_file(protocol_path.resolve()), "runner_sha256": sha256_file(Path(__file__).resolve()),
        "git": git_provenance(),
    }
    atomic_json(receipt_path, receipt)
    append_matrix(root / protocol["output"]["experiment_matrix"], {
        "created_at": receipt["created_at"], "stage": "external_test", "decision": receipt["decision"],
        "false_accepts": result["false_accepts"], "target_absent_cp_upper": result["target_absent_cp_upper_95_one_sided"],
        "target_only_recall": result["target_only_recall"], "complex_recall": result["complex_target_present_recall"],
    })
    return receipt


def run_all(protocol_path: Path) -> dict[str, Any]:
    requested = read_json(protocol_path.resolve())
    if requested.get("protocol_id") == V38B_ID:
        freeze_successor(protocol_path)
        materialize(protocol_path, "test")
        score_backbone(protocol_path, "test", "campp")
        score_backbone(protocol_path, "test", "eres2netv2")
        prepare_qwen(protocol_path, "test")
        score_qwen(protocol_path, "test")
        return evaluate(protocol_path)
    freeze(protocol_path)
    materialize(protocol_path, "dev")
    score_backbone(protocol_path, "dev", "campp")
    score_backbone(protocol_path, "dev", "eres2netv2")
    prepare_qwen(protocol_path, "dev")
    score_qwen(protocol_path, "dev")
    authorization = calibrate(protocol_path)
    if authorization["decision"] != "GO_SCORE_UNTOUCHED_TEST":
        return authorization
    materialize(protocol_path, "test")
    score_backbone(protocol_path, "test", "campp")
    score_backbone(protocol_path, "test", "eres2netv2")
    prepare_qwen(protocol_path, "test")
    score_qwen(protocol_path, "test")
    return evaluate(protocol_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(
        "freeze", "freeze-successor", "materialize-dev", "score-dev-campp", "score-dev-eres", "prepare-dev-qwen", "score-dev-qwen", "calibrate",
        "audit-dev", "materialize-test", "score-test-campp", "score-test-eres", "prepare-test-qwen", "score-test-qwen", "evaluate", "run-all",
    ))
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    args = parser.parse_args()
    mapping = {
        "freeze": lambda: freeze(args.protocol),
        "freeze-successor": lambda: freeze_successor(args.protocol),
        "materialize-dev": lambda: materialize(args.protocol, "dev"),
        "score-dev-campp": lambda: score_backbone(args.protocol, "dev", "campp"),
        "score-dev-eres": lambda: score_backbone(args.protocol, "dev", "eres2netv2"),
        "prepare-dev-qwen": lambda: prepare_qwen(args.protocol, "dev"),
        "score-dev-qwen": lambda: score_qwen(args.protocol, "dev"),
        "calibrate": lambda: calibrate(args.protocol),
        "audit-dev": lambda: audit_dev_authorization(args.protocol),
        "materialize-test": lambda: materialize(args.protocol, "test"),
        "score-test-campp": lambda: score_backbone(args.protocol, "test", "campp"),
        "score-test-eres": lambda: score_backbone(args.protocol, "test", "eres2netv2"),
        "prepare-test-qwen": lambda: prepare_qwen(args.protocol, "test"),
        "score-test-qwen": lambda: score_qwen(args.protocol, "test"),
        "evaluate": lambda: evaluate(args.protocol),
        "run-all": lambda: run_all(args.protocol),
    }
    print(json.dumps(mapping[args.stage](), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
