"""Execute the frozen V28 external presence-rule-family protocol.

The protocol is deliberately outside the competition inference path.  It has
separate, append-only stages for recipe freezing, materialization, raw CAM++
inference, dev rule selection, rule sealing, and one-shot external test
verification.  Dataset A, ``src.infer``, and the formal submission are never
loaded by this module.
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
import subprocess
import sys
import time
from typing import Any, Iterable

import numpy as np

from .batched_speaker import FunASRBatchSpeakerScorer
from .v25b_phase1_data import AudioStore, render_recipe
from .v25b_phase1_data import SourceCatalog


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "v28_rule_family_external_protocol.json"
SOURCE_ROOT = Path(r"D:\XH-202615_V25b_external_data\phase1")
EXTERNAL_ROOT = Path(r"D:\XH-202615_V28_rule_family_external")
SAMPLE_RATE = 16000
PROTOCOL_ID = "XH-202615-V28-rule-family-external-v1"
RAW_FORBIDDEN = {
    "condition",
    "target_present",
    "speaker_id",
    "recipe_id",
    "reference",
    "label",
    "split",
    "pos",
    "neg",
    "cer",
}
CONDITIONS = (
    "target_only",
    "non_target_only",
    "noise_only",
    "target_plus_non_target",
    "target_plus_noise",
    "target_plus_non_target_plus_noise",
)
TARGET_PRESENT = {
    "target_only",
    "target_plus_non_target",
    "target_plus_noise",
    "target_plus_non_target_plus_noise",
}
NOISE_CONDITIONS = {
    "noise_only",
    "target_plus_noise",
    "target_plus_non_target_plus_noise",
}
NON_TARGET_CONDITIONS = {
    "non_target_only",
    "target_plus_non_target",
    "target_plus_non_target_plus_noise",
}
PROTECTED_FILES = (
    ROOT / "src" / "infer.py",
    ROOT / "run_final.ps1",
    ROOT / "configs" / "speaker_aware_v5_post_block.yaml",
)

# These are fixed historical external artifacts, not inputs to the rule
# search.  Their payload files are excluded before the new manifest is built.
PRIOR_ARTIFACTS = (
    Path(r"D:\XH-202615_V27c_external_pse\recipes\train.jsonl"),
    Path(r"D:\XH-202615_V27c_external_pse\recipes\dev.jsonl"),
    Path(r"D:\XH-202615_V27c_external_pse\recipes\test.jsonl"),
    Path(r"D:\XH-202615_V27d_phase_consistent_pse\recipes\test.jsonl"),
    Path(r"D:\XH-202615_V27d_phase_consistent_pse\test_source_manifest.jsonl"),
    Path(r"D:\XH-202615_V27h_external_fpr_calibrated_asnorm\recipes\dev.jsonl"),
    Path(r"D:\XH-202615_V27h_external_fpr_calibrated_asnorm\recipes\test.jsonl"),
    Path(r"D:\XH-202615_V27h_external_fpr_calibrated_asnorm\manifests\dev_mixture_source_manifest.jsonl"),
    Path(r"D:\XH-202615_V27h_external_fpr_calibrated_asnorm\manifests\test_mixture_source_manifest.jsonl"),
    Path(r"D:\XH-202615_V28_expanded_external_presence_gate\recipes.jsonl"),
    Path(r"D:\XH-202615_V28_expanded_external_presence_gate\source_manifest.jsonl"),
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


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


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest().upper()


def write_json(path: Path, value: Any, *, refuse_existing: bool = True) -> None:
    if refuse_existing and path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.{os.getpid()}.partial")
    partial.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(partial, path)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]], *, refuse_existing: bool = True) -> tuple[str, int]:
    if refuse_existing and path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.{os.getpid()}.partial")
    digest = hashlib.sha256()
    count = 0
    with partial.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            line = canonical_json(row) + "\n"
            handle.write(line)
            digest.update(line.encode("utf-8"))
            count += 1
    os.replace(partial, path)
    return digest.hexdigest().upper(), count


def artifact(path: Path, rows: int | None = None) -> dict[str, Any]:
    value: dict[str, Any] = {
        "path": str(path),
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
    }
    if rows is not None:
        value["rows"] = rows
    return value


def stable_int(*parts: object) -> int:
    value = ":".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(value).digest()[:8], "big", signed=False)


def protected_hashes() -> dict[str, Any]:
    result: dict[str, Any] = {}
    for path in PROTECTED_FILES:
        result[str(path)] = {
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }
    return result


def git_state() -> dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=False
        ).stdout.strip()

    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("branch", "--show-current"),
        "status_porcelain": run("status", "--porcelain"),
        "diff_stat": run("diff", "--stat"),
    }


def load_config() -> dict[str, Any]:
    config = read_json(CONFIG_PATH)
    if config.get("protocol_id") != PROTOCOL_ID:
        raise RuntimeError(f"unexpected protocol id: {config.get('protocol_id')}")
    return config


def ensure_external_path(path: Path) -> None:
    blocked = {"dataseta", "dataset_a", "dataset a"}
    if any(part.lower() in blocked for part in path.resolve().parts):
        raise RuntimeError(f"Dataset A path is forbidden: {path}")


def split_manifest_path(config: dict[str, Any]) -> Path:
    path = ROOT / str(config["speaker_split_manifest"])
    if not path.is_file():
        raise FileNotFoundError(path)
    expected = str(config["speaker_split_manifest_sha256"]).upper()
    observed = sha256_file(path)
    if observed != expected:
        raise RuntimeError(f"speaker split manifest hash mismatch: {observed} != {expected}")
    return path


def fixed_cohort_info(config: dict[str, Any]) -> dict[str, Any]:
    info = config["fixed_cohort"]
    for key in ("array", "manifest"):
        path = Path(info[key])
        if not path.is_file():
            raise FileNotFoundError(path)
        expected = str(info[f"{key}_sha256"]).upper()
        observed = sha256_file(path)
        if observed != expected:
            raise RuntimeError(f"fixed cohort {key} hash mismatch")
    return {
        "array": artifact(Path(info["array"])),
        "manifest": artifact(Path(info["manifest"])),
        "speakers": list(info["speakers"]),
    }


def validate_fixed_inputs(config: dict[str, Any]) -> dict[str, Any]:
    ensure_external_path(SOURCE_ROOT)
    ensure_external_path(EXTERNAL_ROOT)
    if not (SOURCE_ROOT / "source_audio").is_dir():
        raise FileNotFoundError(SOURCE_ROOT / "source_audio")
    split_path = split_manifest_path(config)
    cohort = fixed_cohort_info(config)
    prior = []
    for path in PRIOR_ARTIFACTS:
        if path.is_file():
            prior.append(artifact(path))
    return {
        "config": artifact(CONFIG_PATH),
        "speaker_split_manifest": artifact(split_path),
        "fixed_cohort": cohort,
        "prior_artifacts": prior,
        "protected_files": protected_hashes(),
        "git": git_state(),
    }


def payload_key(payload: dict[str, Any] | None) -> str | None:
    if not payload:
        return None
    return f"{payload['dataset_id']}::{payload['path']}"


def payloads_from_row(row: dict[str, Any]) -> list[str]:
    values: list[str] = []
    for key in ("enrollment", "wrong_enrollment", "target", "non_target", "noise", "rir", "enrollment_noise"):
        value = row.get(key)
        if isinstance(value, dict) and value.get("dataset_id") and value.get("path"):
            values.append(f"{value['dataset_id']}::{value['path']}")
    if row.get("dataset_id") and row.get("path"):
        values.append(f"{row['dataset_id']}::{row['path']}")
    return values


def blocked_payload_keys() -> set[str]:
    blocked: set[str] = set()
    for path in PRIOR_ARTIFACTS:
        if not path.is_file() or path.suffix.lower() != ".jsonl":
            continue
        for row in read_jsonl(path):
            blocked.update(payloads_from_row(row))
    return blocked


def source_payload(record: Any) -> dict[str, str]:
    return {
        "dataset_id": str(record.dataset_id),
        "speaker_id": str(record.speaker_id),
        "utterance_id": str(record.utterance_id),
        "path": str(record.path),
    }


def speaker_groups(catalog: SourceCatalog, split: str, fixed: set[str]) -> dict[str, list[Any]]:
    result: dict[str, list[Any]] = {}
    for dataset_id, speaker_id in catalog.eligible_groups(split):
        if dataset_id != "aishell3_slr93" or speaker_id in fixed:
            continue
        result[speaker_id] = list(catalog.records(split, (dataset_id, speaker_id)))
    return result


def choose_record(
    records: list[Any], used: set[str], blocked: set[str], rng: np.random.Generator
) -> Any:
    order = list(range(len(records)))
    rng.shuffle(order)
    for index in order:
        record = records[index]
        key = f"{record.dataset_id}::{record.path}"
        if key not in used and key not in blocked:
            used.add(key)
            return record
    raise RuntimeError(f"no unused source record for speaker {records[0].speaker_id if records else '<empty>'}")


def choose_other_record(
    groups: dict[str, list[Any]],
    excluded: str,
    used: set[str],
    blocked: set[str],
    rng: np.random.Generator,
) -> Any:
    speakers = [speaker for speaker in groups if speaker != excluded]
    order = list(range(len(speakers)))
    rng.shuffle(order)
    for index in order:
        try:
            return choose_record(groups[speakers[index]], used, blocked, rng)
        except RuntimeError:
            continue
    raise RuntimeError(f"no unused non-target source for excluded speaker {excluded}")


def allocate_speakers(groups: dict[str, list[Any]], config: dict[str, Any]) -> dict[str, list[str]]:
    required = int(config["recipe"]["dev_speaker_count"]) + int(config["recipe"]["test_speaker_count"])
    candidates = sorted(groups)
    if len(candidates) < required:
        raise RuntimeError(f"not enough eligible speakers: need {required}, got {len(candidates)}")
    rng = np.random.default_rng(int(config["recipe"]["speaker_selection_seed"]))
    rng.shuffle(candidates)
    return {
        "dev": sorted(candidates[: int(config["recipe"]["dev_speaker_count"])]),
        "test": sorted(candidates[int(config["recipe"]["dev_speaker_count"]):required]),
    }


def choose_unique_file(pool: list[str], used: set[str], blocked: set[str], rng: np.random.Generator) -> str:
    order = list(range(len(pool)))
    rng.shuffle(order)
    for index in order:
        value = str(pool[index])
        key = f"{value}"
        if key not in used and f"musan_slr17::{value}" not in blocked and f"rirs_noises_slr28::{value}" not in blocked:
            used.add(key)
            return value
    raise RuntimeError("external source file pool exhausted")


def build_split_recipes(
    split: str,
    speakers: list[str],
    groups: dict[str, list[Any]],
    catalog: SourceCatalog,
    config: dict[str, Any],
    blocked: set[str],
    used_speech: set[str],
    used_noise: set[str],
    used_rir: set[str],
    ordinal_offset: int,
) -> list[dict[str, Any]]:
    recipe_config = config["recipe"]
    count = int(recipe_config["count_per_condition"])
    rows: list[dict[str, Any]] = []
    for condition in CONDITIONS:
        for ordinal in range(count):
            seed = stable_int(int(recipe_config["seed_base"]), split, condition, ordinal)
            rng = np.random.default_rng(seed)
            target_speaker = speakers[(ordinal + int(rng.integers(0, len(speakers)))) % len(speakers)]
            enrollment = choose_record(groups[target_speaker], used_speech, blocked, rng)
            target = None
            if condition in TARGET_PRESENT:
                target = choose_record(groups[target_speaker], used_speech, blocked, rng)
            wrong = choose_other_record(groups, target_speaker, used_speech, blocked, rng)
            non_target = None
            if condition in NON_TARGET_CONDITIONS:
                non_target = choose_other_record(groups, target_speaker, used_speech, blocked, rng)
            duration_s = float(recipe_config["target_duration_s"][int(rng.integers(0, len(recipe_config["target_duration_s"])))] )
            enrollment_duration_s = float(recipe_config["enrollment_duration_s"][int(rng.integers(0, len(recipe_config["enrollment_duration_s"])))] )
            overlap = int(recipe_config["overlap_percent"][int(rng.integers(0, len(recipe_config["overlap_percent"])))] ) if non_target else 0
            noise = None
            if condition in NOISE_CONDITIONS:
                path = choose_unique_file(list(catalog.noise["train"]), used_noise, blocked, rng)
                noise = {"dataset_id": "musan_slr17", "path": path}
            rir = None
            rir_probability = float(recipe_config["rir_probability"][int(rng.integers(0, len(recipe_config["rir_probability"])))] )
            if float(rng.random()) < rir_probability:
                path = choose_unique_file(list(catalog.rir["train"]), used_rir, blocked, rng)
                rir = {"dataset_id": "rirs_noises_slr28", "path": path}
            target_present = condition in TARGET_PRESENT
            rows.append(
                {
                    "schema_version": 1,
                    "recipe_id": f"{split}_{ordinal_offset + len(rows):06d}_{condition}",
                    "split": split,
                    "condition": condition,
                    "recipe_seed": int(seed),
                    "enrollment": source_payload(enrollment),
                    "wrong_enrollment": source_payload(wrong),
                    "target": source_payload(target) if target is not None else None,
                    "non_target": source_payload(non_target) if non_target is not None else None,
                    "noise": noise,
                    "rir": rir,
                    "enrollment_noise": None,
                    "target_present": bool(target_present),
                    "target_speaker_id": target_speaker,
                    "target_duration_s": duration_s,
                    "enrollment_duration_s": enrollment_duration_s,
                    "target_start_s": 0.0,
                    "non_target_start_s": round(duration_s * (1.0 - overlap / 100.0), 6) if non_target else None,
                    "overlap_percent": overlap,
                    "snr_db": float(recipe_config["snr_db"][int(rng.integers(0, len(recipe_config["snr_db"])))] ) if noise else None,
                    "sir_db": float(recipe_config["sir_db"][int(rng.integers(0, len(recipe_config["sir_db"])))] ) if non_target else None,
                    "rir_probability": 1.0 if rir else 0.0,
                    "label_method": "external_source_waveform_v28_rule_family_v1",
                }
            )
    return rows


def source_manifest_rows(recipes: list[dict[str, Any]], store: AudioStore) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for recipe in recipes:
        for role in ("enrollment", "wrong_enrollment", "target", "non_target", "noise", "rir"):
            payload = recipe.get(role)
            if not payload:
                continue
            key = payload_key(payload)
            if key in seen:
                continue
            seen.add(str(key))
            path = store.path(str(payload["dataset_id"]), str(payload["path"]))
            rows.append({
                "dataset_id": str(payload["dataset_id"]),
                "path": str(payload["path"]),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            })
    return rows


def capacity_audit(
    catalog: SourceCatalog,
    groups: dict[str, list[Any]],
    speakers: dict[str, list[str]],
    blocked: set[str],
    config: dict[str, Any],
) -> dict[str, Any]:
    count = int(config["recipe"]["count_per_condition"])
    split_count = len(speakers["dev"]) + len(speakers["test"])
    noise_required = count * len(NOISE_CONDITIONS) * 2
    noise_available = sum(
        f"musan_slr17::{path}" not in blocked for path in catalog.noise["train"]
    )
    rir_required_upper = count * len(CONDITIONS) * 2
    rir_available = sum(
        f"rirs_noises_slr28::{path}" not in blocked for path in catalog.rir["train"]
    )
    speech_required_per_split = count * (
        2 * len(CONDITIONS) + len(TARGET_PRESENT) + len(NON_TARGET_CONDITIONS)
    )
    speech_available = sum(
        sum(
            f"aishell3_slr93::{record.path}" not in blocked
            for record in records
        )
        for records in groups.values()
    )
    checks = {
        "selected_speaker_count": split_count == int(config["recipe"]["dev_speaker_count"]) + int(config["recipe"]["test_speaker_count"]),
        "noise_unique_capacity": noise_available >= noise_required,
        "rir_unique_capacity_upper_bound": rir_available >= rir_required_upper,
        "speech_unique_capacity": speech_available >= speech_required_per_split * 2,
    }
    return {
        "status": "PASS" if all(checks.values()) else "BLOCKED",
        "checks": checks,
        "noise": {"required": noise_required, "available_after_block": noise_available, "source_split": "train"},
        "rir": {"upper_bound_required": rir_required_upper, "available_after_block": rir_available, "source_split": "train"},
        "speech": {"approx_required": speech_required_per_split * 2, "available_after_block": speech_available, "selected_speakers": split_count},
        "blocked_payload_count": len(blocked),
    }


def freeze(_: argparse.Namespace) -> None:
    config = load_config()
    fixed = validate_fixed_inputs(config)
    if EXTERNAL_ROOT.exists() and any(EXTERNAL_ROOT.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty root: {EXTERNAL_ROOT}")
    manifest = read_json(split_manifest_path(config))
    catalog = SourceCatalog(manifest)
    fixed_speakers = set(str(value) for value in config["fixed_cohort"]["speakers"])
    groups = speaker_groups(catalog, "train", fixed_speakers)
    speaker_split = allocate_speakers(groups, config)
    blocked = blocked_payload_keys()
    capacity = capacity_audit(catalog, groups, speaker_split, blocked, config)
    EXTERNAL_ROOT.mkdir(parents=True, exist_ok=True)
    write_json(EXTERNAL_ROOT / "capacity_audit.json", capacity)
    if capacity["status"] != "PASS":
        receipt = {
            "schema_version": 1,
            "protocol_id": PROTOCOL_ID,
            "artifact_type": "v28_rule_family_external_freeze_blocker",
            "status": "NO_GO_PROTOCOL_INFEASIBLE",
            "stage": "freeze",
            "created_at": utc_now(),
            "dataset_a_accessed": False,
            "src_infer_imported": False,
            "formal_submission_modified": False,
            "reason": "Frozen no-reuse source policy cannot be materialized with the configured sample counts.",
            "capacity": capacity,
            "speaker_split": speaker_split,
            "fixed_inputs": fixed,
            "next_action": "Do not run raw inference. Revise the external protocol explicitly or stop this route; do not silently reuse noise files.",
            "protected_files": protected_hashes(),
            "git": git_state(),
        }
        write_json(EXTERNAL_ROOT / "protocol_freeze_receipt.json", receipt)
        print(json.dumps(receipt, ensure_ascii=False, indent=2))
        raise SystemExit(2)
    used_speech: set[str] = set()
    used_noise: set[str] = set()
    used_rir: set[str] = set()
    dev_recipes = build_split_recipes("dev", speaker_split["dev"], groups, catalog, config, blocked, used_speech, used_noise, used_rir, 0)
    test_recipes = build_split_recipes("test", speaker_split["test"], groups, catalog, config, blocked, used_speech, used_noise, used_rir, len(dev_recipes))
    all_recipes = dev_recipes + test_recipes
    store = AudioStore(SOURCE_ROOT, cache_bytes=0)
    recipe_dev = EXTERNAL_ROOT / "recipes_dev.jsonl"
    recipe_test = EXTERNAL_ROOT / "recipes_test.jsonl"
    source_path = EXTERNAL_ROOT / "source_manifest.jsonl"
    dev_sha, dev_count = write_jsonl(recipe_dev, dev_recipes)
    test_sha, test_count = write_jsonl(recipe_test, test_recipes)
    source_sha, source_count = write_jsonl(source_path, source_manifest_rows(all_recipes, store))
    receipt = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "artifact_type": "v28_rule_family_external_recipe_freeze",
        "status": "FROZEN_EXTERNAL_RULE_FAMILY",
        "created_at": utc_now(),
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "formal_submission_modified": False,
        "fixed_inputs": fixed,
        "capacity": capacity,
        "speaker_split": {"dev": speaker_split["dev"], "test": speaker_split["test"], "speaker_overlap": False},
        "blocked_payload_count": len(blocked),
        "recipes": {
            "dev": {"path": str(recipe_dev), "sha256": dev_sha, "rows": dev_count},
            "test": {"path": str(recipe_test), "sha256": test_sha, "rows": test_count},
        },
        "source_manifest": {"path": str(source_path), "sha256": source_sha, "rows": source_count},
        "no_speech_file_reuse": len(used_speech) == len({key for key in used_speech}),
        "noise_file_reuse": len(used_noise) == len({key for key in used_noise}),
        "rir_file_reuse": len(used_rir) == len({key for key in used_rir}),
        "labels_joined": False,
        "protected_files": protected_hashes(),
        "git": git_state(),
    }
    write_json(EXTERNAL_ROOT / "protocol_freeze_receipt.json", receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


def finalize_protocol_blocked(_: argparse.Namespace) -> None:
    """Seal a protocol-level No-Go without fabricating dev/test inference."""

    config = load_config()
    validate_fixed_inputs(config)
    freeze_path = EXTERNAL_ROOT / "protocol_freeze_receipt.json"
    capacity_path = EXTERNAL_ROOT / "capacity_audit.json"
    output_path = EXTERNAL_ROOT / "no_go_receipt.json"
    matrix_path = EXTERNAL_ROOT / "experiment_matrix.csv"
    if output_path.exists() or matrix_path.exists():
        raise FileExistsError("protocol No-Go artifacts already exist")
    freeze = read_json(freeze_path)
    capacity = read_json(capacity_path)
    if freeze.get("status") != "NO_GO_PROTOCOL_INFEASIBLE" or capacity.get("status") != "BLOCKED":
        raise RuntimeError("protocol freeze is not a capacity blocker")
    import csv

    row = {
        "timestamp_utc": freeze["created_at"],
        "experiment_id": PROTOCOL_ID,
        "stage": "freeze",
        "git_commit": freeze["fixed_inputs"]["git"]["commit"],
        "random_seed": config["recipe"]["seed_base"],
        "data_split": "external_train_source_capacity_audit",
        "data_boundary": "AISHELL-3 train + MUSAN train + RIRS_NOISES train; prior external payloads blocked; Dataset A forbidden",
        "candidate_family": ";".join(config["candidate_rules"]),
        "target_absent_rows": "not_run",
        "target_present_rows": "not_run",
        "target_absent_cp_upper_95": "not_run",
        "complex_recall": "not_run",
        "raw_inference_seconds": "not_run",
        "cuda_peak_allocated_mb": "not_run",
        "cuda_peak_reserved_mb": "not_run",
        "rss_mb": "not_run",
        "decision": "NO_GO_PROTOCOL_INFEASIBLE",
    }
    matrix_path.parent.mkdir(parents=True, exist_ok=True)
    with matrix_path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    receipt = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "artifact_type": "v28_rule_family_external_protocol_no_go",
        "status": "V28_RULE_FAMILY_PROTOCOL_NO_GO_WITH_COMPLETE_EVIDENCE",
        "decision": "NO_GO_V28_RULE_FAMILY_KEEP_V5_PIVOT_TO_CONDITIONAL_TSE_PREFLIGHT",
        "created_at": utc_now(),
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "formal_submission_modified": False,
        "dev_rule_selection": "NOT_RUN",
        "test_verification": "NOT_RUN",
        "raw_inference": "NOT_RUN",
        "reason": "The frozen no-reuse protocol cannot be materialized with the available external noise pool after prior-source exclusion.",
        "capacity": capacity,
        "freeze_receipt": artifact(freeze_path),
        "capacity_audit": artifact(capacity_path),
        "experiment_matrix": artifact(matrix_path),
        "gates": {
            "speaker_split_capacity": bool(capacity["checks"]["selected_speaker_count"]),
            "speech_file_capacity": bool(capacity["checks"]["speech_unique_capacity"]),
            "noise_file_capacity": bool(capacity["checks"]["noise_unique_capacity"]),
            "rir_file_capacity": bool(capacity["checks"]["rir_unique_capacity_upper_bound"]),
            "protocol_materializable": False,
        },
        "next_action": "Do not run raw inference or external test. Keep V5 and only start a separately frozen conditional enrollment-conditioned TSE/PSE preflight, or explicitly revise the source-count protocol before any new run.",
        "protected_files": protected_hashes(),
        "git": git_state(),
        "notes": [
            "This is a protocol feasibility No-Go, not a model-quality result.",
            "No dev/test raw scores, rule thresholds, or Dataset A labels were read.",
            "Existing V28 expanded Presence Gate receipts remain immutable and are not replaced by this receipt.",
        ],
    }
    write_json(output_path, receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


def fixed_window_starts(length: int, window: int, hop: int) -> list[int]:
    if length <= window:
        return [0]
    starts = list(range(0, length - window + 1, hop))
    tail = length - window
    if starts[-1] != tail:
        starts.append(tail)
    return starts


def write_wav(path: Path, audio: np.ndarray) -> None:
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.asarray(audio, dtype=np.float32), SAMPLE_RATE, subtype="PCM_16")


def materialize(_: argparse.Namespace) -> None:
    config = load_config()
    validate_fixed_inputs(config)
    freeze_path = EXTERNAL_ROOT / "protocol_freeze_receipt.json"
    freeze = read_json(freeze_path)
    if freeze.get("status") != "FROZEN_EXTERNAL_RULE_FAMILY":
        raise RuntimeError(f"freeze is not executable: {freeze.get('status')}")
    if (EXTERNAL_ROOT / "materialize_receipt.json").exists():
        raise FileExistsError(EXTERNAL_ROOT / "materialize_receipt.json")
    store = AudioStore(SOURCE_ROOT, cache_bytes=256 * 1024 * 1024)
    window = int(round(float(config["speaker_gate"]["window_seconds"]) * SAMPLE_RATE))
    hop = int(round(float(config["speaker_gate"]["hop_seconds"]) * SAMPLE_RATE))
    manifests: dict[str, list[dict[str, Any]]] = {"dev": [], "test": []}
    windows: dict[str, list[dict[str, Any]]] = {"dev": [], "test": []}
    inference: dict[str, list[dict[str, Any]]] = {"dev": [], "test": []}
    for split in ("dev", "test"):
        recipes = read_jsonl(EXTERNAL_ROOT / f"recipes_{split}.jsonl")
        for index, recipe in enumerate(recipes):
            case_id = f"{split}_case_{index:04d}"
            rendered = render_recipe(recipe, store)
            mixture = np.asarray(rendered["mixture"], dtype=np.float32)
            mixture_path = EXTERNAL_ROOT / "materialized" / split / "mixtures" / f"{case_id}.wav"
            write_wav(mixture_path, mixture)
            starts = fixed_window_starts(int(mixture.size), window, hop)
            for window_index, start in enumerate(starts):
                stop = min(start + window, int(mixture.size))
                value = mixture[start:stop]
                if value.size < window:
                    value = np.pad(value, (0, window - value.size))
                window_path = EXTERNAL_ROOT / "materialized" / split / "windows" / case_id / f"window_{window_index:03d}.wav"
                write_wav(window_path, value)
                windows[split].append({
                    "case_id": case_id,
                    "window_index": int(window_index),
                    "path": str(window_path),
                    "sha256": sha256_file(window_path),
                    "start_sample": int(start),
                    "end_sample": int(stop),
                    "rms": float(np.sqrt(np.mean(np.square(value), dtype=np.float64))),
                    "peak": float(np.max(np.abs(value))) if value.size else 0.0,
                })
            manifests[split].append({
                "case_id": case_id,
                "path": str(mixture_path),
                "sha256": sha256_file(mixture_path),
                "samples": int(mixture.size),
                "window_count": len(starts),
            })
            inference[split].append({
                "case_id": case_id,
                "correct_embedding_key": payload_key(recipe["enrollment"]),
            })
            if (index + 1) % 320 == 0 or index + 1 == len(recipes):
                print(f"V28 rule-family materialize {split}: {index + 1}/{len(recipes)}", flush=True)
    manifest_hashes: dict[str, Any] = {}
    for split in ("dev", "test"):
        for name, rows in (("mixture_manifest", manifests[split]), ("window_manifest", windows[split]), ("inference_key", inference[split])):
            path = EXTERNAL_ROOT / "manifests" / split / f"{name}.jsonl"
            digest, count = write_jsonl(path, rows)
            manifest_hashes[f"{split}_{name}"] = {"path": str(path), "sha256": digest, "rows": count}
    receipt = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "artifact_type": "v28_rule_family_external_materialization",
        "status": "EXTERNAL_DEV_TEST_MATERIALIZED",
        "created_at": utc_now(),
        "dataset_a_accessed": False,
        "source_recipe": {
            "dev": artifact(EXTERNAL_ROOT / "recipes_dev.jsonl"),
            "test": artifact(EXTERNAL_ROOT / "recipes_test.jsonl"),
        },
        "manifests": manifest_hashes,
        "windowing": {"sample_rate": SAMPLE_RATE, "window_samples": window, "hop_samples": hop},
        "labels_joined": False,
        "audio_cache": store.cache_stats(),
        "protected_files": protected_hashes(),
        "git": git_state(),
    }
    write_json(EXTERNAL_ROOT / "materialize_receipt.json", receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


def load_cohort(config: dict[str, Any]) -> np.ndarray:
    info = config["fixed_cohort"]
    manifest = read_json(Path(info["manifest"]))
    matrix = np.asarray(np.load(Path(info["array"]))["embeddings"], dtype=np.float32)
    key_to_index = {str(key): int(value) for key, value in manifest["key_to_index"].items()}
    keys = [f"aishell3_slr93::train/wav/{speaker}/{speaker}0001.wav" for speaker in info["speakers"]]
    if any(key not in key_to_index for key in keys):
        raise RuntimeError("fixed cohort key missing")
    cohort = matrix[[key_to_index[key] for key in keys]]
    cohort = cohort / np.maximum(np.linalg.norm(cohort, axis=1, keepdims=True), 1e-8)
    return cohort.astype(np.float32, copy=False)


def embedding_stats(vector: np.ndarray, cohort: np.ndarray) -> tuple[float, float]:
    values = np.asarray(vector, dtype=np.float32) @ cohort.T
    return float(np.mean(values)), float(np.std(values))


def asnorm(score: float, enrollment_stats: tuple[float, float], command_stats: tuple[float, float]) -> float:
    floor = 0.01
    return 0.5 * (
        (score - enrollment_stats[0]) / max(enrollment_stats[1], floor)
        + (score - command_stats[0]) / max(command_stats[1], floor)
    )


def run_smoke(_: argparse.Namespace) -> None:
    config = load_config()
    validate_fixed_inputs(config)
    if not (EXTERNAL_ROOT / "materialize_receipt.json").is_file():
        raise FileNotFoundError("materialize_receipt.json")
    path = EXTERNAL_ROOT / "smoke_receipt.json"
    if path.exists():
        raise FileExistsError(path)
    windows = read_jsonl(EXTERNAL_ROOT / "manifests" / "dev" / "window_manifest.jsonl")[:8]
    paths = [Path(row["path"]) for row in windows]
    import torch

    scorer = FunASRBatchSpeakerScorer(model="cam++", device=str(config["speaker_gate"]["device"]), batch_input=True)
    first = scorer.embed_many(paths)
    scorer.cache.clear()
    second = scorer.embed_many(paths)
    diffs = [
        float(np.max(np.abs(first[str(path.resolve())].detach().cpu().numpy() - second[str(path.resolve())].detach().cpu().numpy())))
        for path in paths
    ]
    receipt = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "artifact_type": "v28_rule_family_external_campp_smoke",
        "status": "SMOKE_PASS" if diffs and max(diffs) == 0.0 and torch.cuda.is_available() else "SMOKE_FAIL",
        "created_at": utc_now(),
        "dataset_a_accessed": False,
        "window_count": len(paths),
        "max_abs_embedding_diff": max(diffs) if diffs else None,
        "exact_repeat": bool(diffs and max(diffs) == 0.0),
        "torch_cuda": bool(torch.cuda.is_available()),
        "batch_details": scorer.last_batch_details,
        "protected_files": protected_hashes(),
        "git": git_state(),
    }
    write_json(path, receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))
    if receipt["status"] != "SMOKE_PASS":
        raise SystemExit(2)


def raw_split(split: str, args: argparse.Namespace) -> None:
    config = load_config()
    validate_fixed_inputs(config)
    if read_json(EXTERNAL_ROOT / "protocol_freeze_receipt.json").get("status") != "FROZEN_EXTERNAL_RULE_FAMILY":
        raise RuntimeError("raw is not allowed before a successful freeze")
    if read_json(EXTERNAL_ROOT / "smoke_receipt.json").get("status") != "SMOKE_PASS":
        raise RuntimeError("raw is not allowed before a successful smoke")
    split_root = EXTERNAL_ROOT / "raw" / split
    if split_root.exists():
        raise FileExistsError(split_root)
    window_rows = read_jsonl(EXTERNAL_ROOT / "manifests" / split / "window_manifest.jsonl")
    inference_rows = read_jsonl(EXTERNAL_ROOT / "manifests" / split / "inference_key.jsonl")
    by_case = {str(row["case_id"]): row for row in inference_rows}
    store = AudioStore(SOURCE_ROOT, cache_bytes=0)
    enrollment_keys = sorted(str(row["correct_embedding_key"]) for row in inference_rows)
    enrollment_paths = {key: store.path(*key.split("::", 1)) for key in enrollment_keys}
    all_paths = sorted({str(Path(row["path"]).resolve()) for row in window_rows} | {str(path.resolve()) for path in enrollment_paths.values()})
    import torch
    import psutil

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    load_started = time.perf_counter()
    scorer = FunASRBatchSpeakerScorer(model="cam++", device=str(config["speaker_gate"]["device"]), batch_input=True)
    model_load_seconds = time.perf_counter() - load_started
    embeddings: dict[str, np.ndarray] = {}
    batches: list[dict[str, Any]] = []
    batch_size = int(args.batch_size)
    for offset in range(0, len(all_paths), batch_size):
        chunk = [Path(value) for value in all_paths[offset : offset + batch_size]]
        batch_started = time.perf_counter()
        values = scorer.embed_many(chunk)
        batches.append({
            "offset": offset,
            "count": len(chunk),
            "elapsed_s": round(time.perf_counter() - batch_started, 6),
            **scorer.last_batch_details,
        })
        for path in chunk:
            embeddings[str(path.resolve())] = values[str(path.resolve())].detach().cpu().numpy().astype(np.float32, copy=False)
        print(f"V28 rule-family raw {split}: {min(offset + len(chunk), len(all_paths))}/{len(all_paths)}", flush=True)
    cohort = load_cohort(config)
    by_case_windows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in window_rows:
        by_case_windows[str(row["case_id"])].append(row)
    raw_rows: list[dict[str, Any]] = []
    for case_index, case_id in enumerate(sorted(by_case_windows)):
        raw_case_id = f"case_{case_index:04d}"
        enrollment = embeddings[str(enrollment_paths[by_case[case_id]["correct_embedding_key"]].resolve())]
        enrollment_stats = embedding_stats(enrollment, cohort)
        for window_row in sorted(by_case_windows[case_id], key=lambda value: int(value["window_index"])):
            command = embeddings[str(Path(window_row["path"]).resolve())]
            command_stats = embedding_stats(command, cohort)
            score = float(np.dot(enrollment, command))
            raw_rows.append({
                "schema_version": 1,
                "case_id": raw_case_id,
                "window_index": int(window_row["window_index"]),
                "correct_raw": round(score, 10),
                "correct_asnorm": round(asnorm(score, enrollment_stats, command_stats), 10),
                "window_rms": float(window_row["rms"]),
                "window_peak": float(window_row["peak"]),
            })
    if not raw_rows or RAW_FORBIDDEN & set(raw_rows[0]):
        raise RuntimeError("raw schema is empty or contains evaluation fields")
    split_root.mkdir(parents=True, exist_ok=False)
    raw_path = split_root / "campp_asnorm_raw.jsonl"
    raw_sha, raw_count = write_jsonl(raw_path, raw_rows)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    process = psutil.Process(os.getpid())
    receipt = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "artifact_type": f"v28_rule_family_external_{split}_raw",
        "status": "EXTERNAL_RAW_SEALED",
        "created_at": utc_now(),
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "formal_submission_modified": False,
        "raw": {"path": str(raw_path), "sha256": raw_sha, "rows": raw_count},
        "raw_schema": {"forbidden_evaluation_fields_absent": True, "fields": list(raw_rows[0])},
        "model": {
            "backend": "funasr_campp",
            "model": str(config["speaker_gate"]["model"]),
            "revision": str(config["speaker_gate"]["revision"]),
            "batch_size": batch_size,
        },
        "runtime": {
            "model_load_seconds": round(model_load_seconds, 6),
            "unique_audio_count": len(all_paths),
            "window_count": len(window_rows),
            "inference_seconds": round(time.perf_counter() - started, 6),
            "batch_details": batches,
            "rss_mb": round(process.memory_info().rss / (1024 * 1024), 3),
            "cuda_peak_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 3) if torch.cuda.is_available() else None,
            "cuda_peak_reserved_mb": round(torch.cuda.max_memory_reserved() / (1024 * 1024), 3) if torch.cuda.is_available() else None,
        },
        "labels_joined": False,
        "protected_files": protected_hashes(),
        "git": git_state(),
    }
    write_json(split_root / "raw_receipt.json", receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


def cp_upper(successes: int, total: int, alpha: float = 0.05) -> float:
    if total <= 0:
        return 1.0
    if successes <= 0:
        return float(1.0 - alpha ** (1.0 / total))
    if successes >= total:
        return 1.0
    from scipy.stats import beta

    return float(beta.ppf(1.0 - alpha, successes + 1, total - successes))


def cluster_bootstrap(rows: list[dict[str, Any]], value_key: str, seed: int, replicates: int) -> dict[str, Any]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        grouped[str(row["cluster"])].append(float(row[value_key]))
    clusters = sorted(grouped)
    if not clusters:
        return {"clusters": 0, "replicates": 0, "mean": None, "ci95": [None, None]}
    observed = float(np.mean([value for values in grouped.values() for value in values]))
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(replicates):
        selected = rng.choice(clusters, size=len(clusters), replace=True)
        values = [value for cluster in selected for value in grouped[str(cluster)]]
        samples.append(float(np.mean(values)))
    values = np.asarray(samples, dtype=np.float64)
    return {
        "clusters": len(clusters),
        "replicates": replicates,
        "mean": observed,
        "ci95": [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))],
    }


def load_raw_split(split: str) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, Any]]:
    raw_root = EXTERNAL_ROOT / "raw" / split
    receipt = read_json(raw_root / "raw_receipt.json")
    raw_path = Path(receipt["raw"]["path"])
    if sha256_file(raw_path) != str(receipt["raw"]["sha256"]).upper():
        raise RuntimeError(f"raw hash mismatch for {split}")
    rows = read_jsonl(raw_path)
    if rows and RAW_FORBIDDEN & set(rows[0]):
        raise RuntimeError(f"raw contains forbidden fields for {split}")
    by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_case[str(row["case_id"])].append(row)
    return rows, by_case, receipt


def rule_evidence(rows: list[dict[str, Any]], rule: str, coefficient: float) -> float:
    scores = np.asarray([float(row["correct_asnorm"]) for row in rows], dtype=np.float64)
    ordered = np.sort(scores)
    if rule == "max_raw":
        return float(np.max(scores))
    if rule == "top2_mean":
        return float(np.mean(ordered[-min(2, len(ordered)) :]))
    if rule == "top3_mean":
        return float(np.mean(ordered[-min(3, len(ordered)) :]))
    if rule == "two_adjacent":
        values = sorted((int(row["window_index"]), float(row["correct_asnorm"])) for row in rows)
        return float(max((min(left[1], right[1]) for left, right in zip(values, values[1:])), default=-np.inf))
    if rule == "window_count_adjusted_max":
        return float(np.max(scores) - coefficient * math.log(max(1, len(scores))))
    raise ValueError(rule)


def rule_presence(rows: list[dict[str, Any]], rule: str, threshold: float, raw_floor: float, coefficient: float) -> bool:
    evidence = rule_evidence(rows, rule, coefficient)
    raw_max = max(float(row["correct_raw"]) for row in rows)
    return bool(evidence >= threshold and raw_max >= raw_floor)


def evaluate_rule(
    recipes: list[dict[str, Any]],
    by_case: dict[str, list[dict[str, Any]]],
    rule: str,
    threshold: float,
    raw_floor: float,
    coefficient: float,
    seed: int,
    replicates: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for index, recipe in enumerate(recipes):
        case_id = f"case_{index:04d}"
        rows = sorted(by_case[case_id], key=lambda value: int(value["window_index"]))
        output.append({
            "case_id": case_id,
            "recipe_id": str(recipe["recipe_id"]),
            "condition": str(recipe["condition"]),
            "target_present": bool(recipe["target_present"]),
            "cluster": str(recipe["target_speaker_id"]),
            "window_count": len(rows),
            "evidence": rule_evidence(rows, rule, coefficient),
            "raw_max": max(float(row["correct_raw"]) for row in rows),
            "presence": rule_presence(rows, rule, threshold, raw_floor, coefficient),
            "rule": rule,
            "threshold": threshold,
            "raw_floor": raw_floor,
            "coefficient": coefficient,
        })
    present = [row for row in output if row["target_present"]]
    target_only = [row for row in output if row["condition"] == "target_only"]
    complex_present = [row for row in present if row["condition"] != "target_only"]
    absent = [row for row in output if not row["target_present"]]
    false_accepts = sum(bool(row["presence"]) for row in absent)
    metrics = {
        "rows": len(output),
        "target_present": len(present),
        "target_absent": len(absent),
        "target_only_recall": float(np.mean([row["presence"] for row in target_only])) if target_only else 0.0,
        "complex_recall": float(np.mean([row["presence"] for row in complex_present])) if complex_present else 0.0,
        "target_present_recall": float(np.mean([row["presence"] for row in present])) if present else 0.0,
        "false_accepts": false_accepts,
        "fpr": false_accepts / max(1, len(absent)),
        "cp_upper_95": cp_upper(false_accepts, len(absent)),
        "bootstrap_present": cluster_bootstrap(
            [{"cluster": row["cluster"], "value": float(row["presence"])} for row in present],
            "value", seed, replicates,
        ),
        "bootstrap_absent": cluster_bootstrap(
            [{"cluster": row["cluster"], "value": float(row["presence"])} for row in absent],
            "value", seed + 1, replicates,
        ),
    }
    return output, metrics


def select_threshold(
    recipes: list[dict[str, Any]],
    by_case: dict[str, list[dict[str, Any]]],
    rule: str,
    reference: float,
    raw_floor: float,
    coefficient: float,
) -> float:
    absent_evidence: list[float] = []
    for index, recipe in enumerate(recipes):
        if bool(recipe["target_present"]):
            continue
        case_id = f"case_{index:04d}"
        rows = by_case[case_id]
        absent_evidence.append(rule_evidence(rows, rule, coefficient))
    if not absent_evidence:
        raise RuntimeError("dev has no target-absent rows")
    return float(max(reference, np.nextafter(max(absent_evidence), np.inf)))


def evaluate_dev(_: argparse.Namespace) -> None:
    config = load_config()
    validate_fixed_inputs(config)
    output_root = EXTERNAL_ROOT / "rule_audit"
    if (output_root / "dev_evaluation_receipt.json").exists():
        raise FileExistsError(output_root / "dev_evaluation_receipt.json")
    recipes = read_jsonl(EXTERNAL_ROOT / "recipes_dev.jsonl")
    _, by_case, raw_receipt = load_raw_split("dev")
    reference = float(config["speaker_gate"]["reference_threshold"])
    raw_floor = float(config["speaker_gate"]["raw_score_floor"])
    coefficient = float(config["speaker_gate"]["adjusted_max_coefficient"])
    replicates = int(config["gates"]["cluster_bootstrap_replicates"])
    details: dict[str, Any] = {}
    all_rows: list[dict[str, Any]] = []
    for rule in ("max_raw", "top2_mean", "top3_mean", "two_adjacent", "window_count_adjusted_max"):
        threshold = select_threshold(recipes, by_case, rule, reference, raw_floor, coefficient)
        rows, metrics = evaluate_rule(recipes, by_case, rule, threshold, raw_floor, coefficient, 20260814, replicates)
        details[rule] = {"threshold": threshold, "raw_floor": raw_floor, "coefficient": coefficient, "metrics": metrics}
        all_rows.extend({"candidate": rule, **row} for row in rows)
    output_root.mkdir(parents=True, exist_ok=False)
    rows_path = output_root / "dev_candidate_rows.jsonl"
    rows_sha, rows_count = write_jsonl(rows_path, all_rows)
    receipt = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "artifact_type": "v28_rule_family_external_dev_evaluation",
        "status": "DEV_RULE_CANDIDATES_EVALUATED",
        "created_at": utc_now(),
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "formal_submission_modified": False,
        "test_accessed": False,
        "candidate_family": list(details),
        "selection_order": ["cp_upper_95_le_0.01", "complex_target_present_recall_desc", "target_only_recall_desc"],
        "candidate_details": details,
        "dev_inputs": {
            "recipes": artifact(EXTERNAL_ROOT / "recipes_dev.jsonl", len(recipes)),
            "raw": raw_receipt["raw"],
            "raw_receipt": artifact(EXTERNAL_ROOT / "raw" / "dev" / "raw_receipt.json"),
        },
        "candidate_rows": {"path": str(rows_path), "sha256": rows_sha, "rows": rows_count},
        "protected_files": protected_hashes(),
        "git": git_state(),
    }
    write_json(output_root / "dev_evaluation_receipt.json", receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


def seal_rule(_: argparse.Namespace) -> None:
    config = load_config()
    validate_fixed_inputs(config)
    evaluation_path = EXTERNAL_ROOT / "rule_audit" / "dev_evaluation_receipt.json"
    if not evaluation_path.is_file():
        raise FileNotFoundError(evaluation_path)
    output_path = EXTERNAL_ROOT / "rule_audit" / "rule_freeze_receipt.json"
    if output_path.exists():
        raise FileExistsError(output_path)
    evaluation = read_json(evaluation_path)
    candidates = evaluation["candidate_details"]
    eligible = [
        (name, details)
        for name, details in candidates.items()
        if float(details["metrics"]["cp_upper_95"]) <= float(config["selection"]["target_absent_fpr"])
    ]
    selected = None
    if eligible:
        selected = max(
            eligible,
            key=lambda item: (
                float(item[1]["metrics"]["complex_recall"]),
                float(item[1]["metrics"]["target_only_recall"]),
            ),
        )[0]
    selected_metrics = candidates[selected]["metrics"] if selected else None
    gates = {
        "selected_rule_exists": selected is not None,
        "target_absent_cp_upper_le_0_01": bool(selected_metrics and selected_metrics["cp_upper_95"] <= 0.01),
        "target_only_recall_ge_0_97": bool(selected_metrics and selected_metrics["target_only_recall"] >= 0.97),
        "complex_target_present_recall_ge_0_90": bool(selected_metrics and selected_metrics["complex_recall"] >= 0.90),
    }
    go = all(gates.values())
    receipt = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "artifact_type": "v28_rule_family_external_dev_rule_freeze",
        "status": "DEV_RULE_LOCKED" if go else "NO_GO_DEV_RULE_FAMILY",
        "decision": "GO_TO_V28_EXTERNAL_TEST" if go else "NO_GO_V28_RULE_FAMILY_KEEP_V5_PIVOT_TO_CONDITIONAL_TSE_PREFLIGHT",
        "created_at": utc_now(),
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "formal_submission_modified": False,
        "test_accessed": False,
        "selected_rule": selected,
        "selected_params": candidates[selected] if selected else None,
        "gates": gates,
        "dev_evaluation": artifact(evaluation_path),
        "protected_files": protected_hashes(),
        "git": git_state(),
    }
    write_json(output_path, receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))
    if not go:
        raise SystemExit(2)


def raw_test(args: argparse.Namespace) -> None:
    rule_receipt = read_json(EXTERNAL_ROOT / "rule_audit" / "rule_freeze_receipt.json")
    if rule_receipt.get("status") != "DEV_RULE_LOCKED":
        raise RuntimeError("test raw is forbidden because dev rule did not pass")
    raw_split("test", args)


def evaluate_test(_: argparse.Namespace) -> None:
    config = load_config()
    validate_fixed_inputs(config)
    rule_receipt_path = EXTERNAL_ROOT / "rule_audit" / "rule_freeze_receipt.json"
    rule_receipt = read_json(rule_receipt_path)
    if rule_receipt.get("status") != "DEV_RULE_LOCKED":
        raise RuntimeError("test evaluation is forbidden without a locked dev rule")
    output_path = EXTERNAL_ROOT / "rule_audit" / "test_evaluation_receipt.json"
    if output_path.exists():
        raise FileExistsError(output_path)
    recipes = read_jsonl(EXTERNAL_ROOT / "recipes_test.jsonl")
    _, by_case, raw_receipt = load_raw_split("test")
    selected = str(rule_receipt["selected_rule"])
    params = rule_receipt["selected_params"]
    rows, metrics = evaluate_rule(
        recipes,
        by_case,
        selected,
        float(params["threshold"]),
        float(params["raw_floor"]),
        float(params["coefficient"]),
        20260815,
        int(config["gates"]["cluster_bootstrap_replicates"]),
    )
    rows_path = EXTERNAL_ROOT / "rule_audit" / "test_selected_rows.jsonl"
    rows_sha, rows_count = write_jsonl(rows_path, rows)
    gates = {
        "target_absent_count_ge_600": metrics["target_absent"] >= int(config["gates"]["minimum_target_absent_rows"]),
        "target_absent_cp_upper_le_0_01": metrics["cp_upper_95"] <= float(config["gates"]["target_absent_cp_upper_max"]),
        "target_only_recall_ge_0_97": metrics["target_only_recall"] >= float(config["gates"]["target_only_recall_min"]),
        "complex_target_present_recall_ge_0_90": metrics["complex_recall"] >= float(config["gates"]["complex_target_present_recall_min"]),
    }
    go = all(gates.values())
    receipt = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "artifact_type": "v28_rule_family_external_test_evaluation",
        "status": "EXTERNAL_RULE_FAMILY_GO" if go else "NO_GO_V28_RULE_FAMILY_KEEP_V5_PIVOT_TO_CONDITIONAL_TSE_PREFLIGHT",
        "decision": "GO_TO_V28_A_PROFILE_SHADOW_PREP" if go else "NO_GO_V28_RULE_FAMILY_KEEP_V5_PIVOT_TO_CONDITIONAL_TSE_PREFLIGHT",
        "created_at": utc_now(),
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "formal_submission_modified": False,
        "test_accessed_once_after_dev_freeze": True,
        "selected_rule": selected,
        "params": params,
        "metrics": metrics,
        "gates": {**gates, "decision_gate": go},
        "test_inputs": {
            "recipes": artifact(EXTERNAL_ROOT / "recipes_test.jsonl", len(recipes)),
            "raw": raw_receipt["raw"],
            "raw_receipt": artifact(EXTERNAL_ROOT / "raw" / "test" / "raw_receipt.json"),
        },
        "rows": {"path": str(rows_path), "sha256": rows_sha, "rows": rows_count},
        "protected_files": protected_hashes(),
        "git": git_state(),
    }
    write_json(output_path, receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))
    if not go:
        raise SystemExit(2)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze")
    sub.add_parser("finalize-protocol-blocked")
    sub.add_parser("materialize")
    sub.add_parser("smoke")
    raw_dev = sub.add_parser("raw-dev")
    raw_dev.add_argument("--batch-size", type=int, default=32)
    sub.add_parser("evaluate-dev")
    sub.add_parser("seal-rule")
    raw_test_parser = sub.add_parser("raw-test")
    raw_test_parser.add_argument("--batch-size", type=int, default=32)
    sub.add_parser("evaluate-test")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "freeze":
        freeze(args)
    elif args.command == "finalize-protocol-blocked":
        finalize_protocol_blocked(args)
    elif args.command == "materialize":
        materialize(args)
    elif args.command == "smoke":
        run_smoke(args)
    elif args.command == "raw-dev":
        raw_split("dev", args)
    elif args.command == "evaluate-dev":
        evaluate_dev(args)
    elif args.command == "seal-rule":
        seal_rule(args)
    elif args.command == "raw-test":
        raw_test(args)
    elif args.command == "evaluate-test":
        evaluate_test(args)
    else:
        raise RuntimeError(args.command)


if __name__ == "__main__":
    main()
