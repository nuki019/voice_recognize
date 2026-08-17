"""Execute the frozen V28r external target-speaker rule-family protocol.

This module is intentionally isolated from the competition inference path.  It
never imports ``src.infer`` and refuses Dataset A paths.  The protocol has
append-only stages:

    freeze -> materialize -> smoke -> raw-dev -> evaluate-dev
    -> raw-test -> evaluate-test

The test waveform model run happens exactly once.  Rule replay and deterministic
checks after the raw seal do not call the speaker model again.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Iterable

import numpy as np

from .batched_speaker import FunASRBatchSpeakerScorer
from .v25b_phase1_data import AudioStore, SourceCatalog, render_recipe


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "v28r_external_rule_family_protocol.json"
SAMPLE_RATE = 16000
PROTOCOL_ID = "XH-202615-V28r-external-rule-family-v1"
RAW_FORBIDDEN = {
    "condition",
    "target_present",
    "speaker_id",
    "target_speaker_id",
    "noise_id",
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
NON_TARGET_CONDITIONS = {
    "non_target_only",
    "target_plus_non_target",
    "target_plus_non_target_plus_noise",
}
NOISE_CONDITIONS = {
    "noise_only",
    "target_plus_noise",
    "target_plus_non_target_plus_noise",
}
PROTECTED_FILES = (
    ROOT / "src" / "infer.py",
    ROOT / "run_final.ps1",
    ROOT / "configs" / "speaker_aware_v5_post_block.yaml",
)
EXPECTED_PROTECTED_HASHES = {
    "src/infer.py": "09AB7A48B7E90666A9A97391F907117B559F5EF68E11B7859D704B52E1C3B87B",
    "run_final.ps1": "1C4B364CE5A6E84974E4D6D91971A6715FBD4A293FDF4F04AFC63462339E524F",
    "configs/speaker_aware_v5_post_block.yaml": "D2F84522D7646B3F2907B005243C69D29C908B6E6641963A4CCB075C2692C82B",
}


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


def write_sha256_sidecar(path: Path) -> Path:
    sidecar = path.with_name(path.name + ".sha256")
    if sidecar.exists():
        raise FileExistsError(sidecar)
    sidecar.write_text(
        f"{sha256_file(path)}  {path.name}\n",
        encoding="utf-8",
        newline="\n",
    )
    return sidecar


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
    payload = ":".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big", signed=False)


def protected_hashes() -> dict[str, Any]:
    result: dict[str, Any] = {}
    for path in PROTECTED_FILES:
        if not path.is_file():
            raise FileNotFoundError(path)
        rel = str(path.relative_to(ROOT)).replace("\\", "/")
        observed = sha256_file(path)
        expected = EXPECTED_PROTECTED_HASHES.get(rel)
        if expected and observed != expected:
            raise RuntimeError(f"protected file changed: {rel}: {observed} != {expected}")
        result[rel] = {"sha256": observed, "bytes": path.stat().st_size}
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
    lowered = [part.lower() for part in path.resolve().parts]
    forbidden = {"dataseta", "dataset_a", "dataset a"}
    if any(part in forbidden for part in lowered):
        raise RuntimeError(f"Dataset A path is forbidden: {path}")


def source_root(config: dict[str, Any]) -> Path:
    path = Path(str(config["source_root"]))
    ensure_external_path(path)
    if not (path / "source_audio").is_dir():
        raise FileNotFoundError(path / "source_audio")
    return path


def external_root(config: dict[str, Any]) -> Path:
    path = Path(str(config["external_root"]))
    ensure_external_path(path)
    if path.resolve() == ROOT.resolve() or ROOT.resolve() in path.resolve().parents:
        raise RuntimeError(f"external output must not be inside repository: {path}")
    return path


def split_manifest_path(config: dict[str, Any]) -> Path:
    path = ROOT / str(config["speaker_split_manifest"])
    if not path.is_file():
        raise FileNotFoundError(path)
    observed = sha256_file(path)
    expected = str(config["speaker_split_manifest_sha256"]).upper()
    if observed != expected:
        raise RuntimeError(f"split manifest hash mismatch: {observed} != {expected}")
    return path


def fixed_cohort_info(config: dict[str, Any]) -> dict[str, Any]:
    info = config["fixed_cohort"]
    values: dict[str, Any] = {"speakers": list(info["speakers"])}
    for key in ("array", "manifest"):
        path = Path(str(info[key]))
        ensure_external_path(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        observed = sha256_file(path)
        expected = str(info[f"{key}_sha256"]).upper()
        if observed != expected:
            raise RuntimeError(f"fixed cohort {key} hash mismatch")
        values[key] = artifact(path)
    return values


def model_artifact_info(config: dict[str, Any]) -> dict[str, Any]:
    info = config["model_artifact"]
    manifest_path = Path(str(info["manifest"]))
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    if sha256_file(manifest_path) != str(info["manifest_sha256"]).upper():
        raise RuntimeError("CAM++ model manifest hash mismatch")
    manifest = read_json(manifest_path)
    checkpoint = manifest.get("checkpoint_file", {})
    if str(checkpoint.get("sha256", "")).upper() != str(info["checkpoint_sha256"]).upper():
        raise RuntimeError("CAM++ checkpoint hash mismatch in model manifest")
    checkpoint_path = Path(str(manifest.get("cache_root", ""))) / str(checkpoint.get("path", ""))
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    if sha256_file(checkpoint_path) != str(info["checkpoint_sha256"]).upper():
        raise RuntimeError("CAM++ checkpoint file hash mismatch")
    return {
        "manifest": artifact(manifest_path),
        "checkpoint": artifact(checkpoint_path),
        "model_id": str(manifest.get("model_id")),
        "revision": str(manifest.get("model_revision")),
        "license": manifest.get("license"),
    }


def validate_fixed_inputs(config: dict[str, Any]) -> dict[str, Any]:
    root = source_root(config)
    split_path = split_manifest_path(config)
    fixed = fixed_cohort_info(config)
    model = model_artifact_info(config)
    protected = protected_hashes()
    return {
        "config": artifact(CONFIG_PATH),
        "source_root": str(root),
        "speaker_split_manifest": artifact(split_path),
        "fixed_cohort": fixed,
        "model": model,
        "protected_files": protected,
        "git": git_state(),
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "formal_submission_modified": False,
    }


def payload_key(payload: dict[str, Any] | None) -> str | None:
    if not payload or not payload.get("dataset_id") or not payload.get("path"):
        return None
    return f"{payload['dataset_id']}::{payload['path']}"


def add_payload_from_dict(value: dict[str, Any], output: set[str]) -> None:
    dataset_id = value.get("dataset_id")
    for path_key in ("path", "member"):
        path = value.get(path_key)
        if dataset_id and isinstance(path, str) and not Path(path).is_absolute():
            output.add(f"{dataset_id}::{path}")


def collect_payloads(value: Any, output: set[str]) -> None:
    if isinstance(value, dict):
        add_payload_from_dict(value, output)
        for child in value.values():
            collect_payloads(child, output)
    elif isinstance(value, list):
        for child in value:
            collect_payloads(child, output)


def prior_roots(config: dict[str, Any]) -> list[Path]:
    import glob

    roots: list[Path] = []
    for pattern in config.get("prior_artifact_roots", []):
        for value in sorted(glob.glob(str(pattern))):
            path = Path(value)
            if path.is_dir() and path.resolve() != external_root(config).resolve():
                roots.append(path)
    return sorted(set(roots), key=str)


def blocked_payload_keys(config: dict[str, Any], catalog: SourceCatalog) -> tuple[set[str], dict[str, int]]:
    blocked: set[str] = set()
    counts: Counter[str] = Counter()
    for root in prior_roots(config):
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in {".json", ".jsonl"}:
                continue
            try:
                if path.suffix.lower() == ".jsonl":
                    for line in path.read_text(encoding="utf-8").splitlines():
                        if line.strip():
                            value = json.loads(line)
                            before = len(blocked)
                            collect_payloads(value, blocked)
                            counts["prior_files"] += len(blocked) - before
                else:
                    before = len(blocked)
                    collect_payloads(read_json(path), blocked)
                    counts["prior_files"] += len(blocked) - before
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
    fixed_speakers = {str(value) for value in config["fixed_cohort"]["speakers"]}
    fixed_count = 0
    for record in catalog.speech["train"]:
        if record.speaker_id in fixed_speakers:
            key = f"{record.dataset_id}::{record.path}"
            if key not in blocked:
                blocked.add(key)
                fixed_count += 1
    counts["fixed_cohort_speaker_files"] = fixed_count
    return blocked, dict(counts)


def source_payload(record: Any) -> dict[str, str]:
    return {
        "dataset_id": str(record.dataset_id),
        "speaker_id": str(record.speaker_id),
        "utterance_id": str(record.utterance_id),
        "path": str(record.path),
    }


def speaker_groups(catalog: SourceCatalog, blocked: set[str], fixed: set[str]) -> dict[str, list[Any]]:
    result: dict[str, list[Any]] = {}
    for dataset_id, speaker_id in catalog.eligible_groups("train"):
        if dataset_id != "aishell3_slr93" or speaker_id in fixed:
            continue
        records = [
            record
            for record in catalog.records("train", (dataset_id, speaker_id))
            if f"{record.dataset_id}::{record.path}" not in blocked
        ]
        if len(records) >= 2:
            result[speaker_id] = records
    return result


def choose_record(records: list[Any], used: set[str], blocked: set[str], rng: np.random.Generator) -> Any:
    order = np.arange(len(records))
    rng.shuffle(order)
    for index in order:
        record = records[int(index)]
        key = f"{record.dataset_id}::{record.path}"
        if key not in blocked and key not in used:
            used.add(key)
            return record
    raise RuntimeError(f"no unused speech file for speaker {records[0].speaker_id if records else '<empty>'}")


def choose_other_record(
    groups: dict[str, list[Any]],
    excluded: str,
    used: set[str],
    blocked: set[str],
    rng: np.random.Generator,
) -> Any:
    speakers = [speaker for speaker in groups if speaker != excluded]
    rng.shuffle(speakers)
    for speaker in speakers:
        try:
            return choose_record(groups[speaker], used, blocked, rng)
        except RuntimeError:
            continue
    raise RuntimeError(f"no unused non-target file for excluded speaker {excluded}")


def allocate_speakers(groups: dict[str, list[Any]], config: dict[str, Any]) -> dict[str, list[str]]:
    recipe = config["recipe"]
    need = int(recipe["dev_speaker_count"]) + int(recipe["test_speaker_count"])
    candidates = sorted(groups)
    if len(candidates) < need:
        raise RuntimeError(f"not enough eligible speakers: {len(candidates)} < {need}")
    rng = np.random.default_rng(int(recipe["speaker_selection_seed"]))
    rng.shuffle(candidates)
    return {
        "dev": sorted(candidates[: int(recipe["dev_speaker_count"])]),
        "test": sorted(candidates[int(recipe["dev_speaker_count"]):need]),
    }


def allocate_noise(
    catalog: SourceCatalog,
    config: dict[str, Any],
    blocked: set[str],
) -> tuple[dict[tuple[str, str], list[str]], dict[str, Any]]:
    recipe = config["recipe"]
    per_condition = int(recipe["noise_unique_per_condition"])
    max_reuse = int(recipe["noise_max_reuse"])
    available = [
        str(value)
        for value in catalog.noise["train"]
        if f"musan_slr17::{value}" not in blocked
    ]
    required = per_condition * len(NOISE_CONDITIONS) * 2
    if len(available) < required:
        raise RuntimeError(f"MUSAN capacity insufficient: {len(available)} < {required}")
    used: set[str] = set()
    assignments: dict[tuple[str, str], list[str]] = {}
    split_stats: dict[str, Any] = {}
    for split in ("dev", "test"):
        split_unique: set[str] = set()
        condition_stats: dict[str, Any] = {}
        for condition in sorted(NOISE_CONDITIONS):
            rng = np.random.default_rng(stable_int(recipe["seed_base"], "noise", split, condition))
            candidates = [value for value in available if value not in used]
            rng.shuffle(candidates)
            selected = candidates[:per_condition]
            if len(selected) != per_condition:
                raise RuntimeError("MUSAN allocation exhausted before completing split")
            used.update(selected)
            split_unique.update(selected)
            values = [selected[index // max_reuse] for index in range(int(recipe["count_per_condition"]))]
            assignments[(split, condition)] = values
            condition_stats[condition] = {
                "case_count": len(values),
                "unique_count": len(set(values)),
                "max_reuse": max(Counter(values).values()),
                "min_reuse": min(Counter(values).values()),
            }
        split_stats[split] = {
            "unique_count": len(split_unique),
            "case_count": sum(len(assignments[(split, condition)]) for condition in NOISE_CONDITIONS),
            "condition_stats": condition_stats,
        }
    if len(set(assignments[("dev", condition)][0] for condition in NOISE_CONDITIONS)) == 0:
        raise RuntimeError("empty noise assignment")
    return assignments, {
        "available_after_block": len(available),
        "required_unique_total": required,
        "selected_unique_total": len(used),
        "dev_test_pool_disjoint": all(
            set(assignments[("dev", condition)]).isdisjoint(set(assignments[("test", other)]))
            for condition in NOISE_CONDITIONS
            for other in NOISE_CONDITIONS
        ),
        "splits": split_stats,
    }


def build_split_recipes(
    split: str,
    speakers: list[str],
    groups: dict[str, list[Any]],
    catalog: SourceCatalog,
    config: dict[str, Any],
    blocked: set[str],
    used_speech: set[str],
    used_rir: set[str],
    noise_assignments: dict[tuple[str, str], list[str]],
    ordinal_offset: int,
) -> list[dict[str, Any]]:
    recipe_config = config["recipe"]
    count = int(recipe_config["count_per_condition"])
    # All enrollment and interferer speakers stay inside the split.  This
    # keeps dev/test speaker-disjoint beyond the target-speaker label alone.
    split_groups = {speaker: groups[speaker] for speaker in speakers}
    rows: list[dict[str, Any]] = []
    for condition in CONDITIONS:
        for ordinal in range(count):
            seed = stable_int(int(recipe_config["seed_base"]), split, condition, ordinal)
            rng = np.random.default_rng(seed)
            target_speaker = speakers[int(rng.integers(0, len(speakers)))]
            enrollment = choose_record(groups[target_speaker], used_speech, blocked, rng)
            target = None
            if condition in TARGET_PRESENT:
                target = choose_record(groups[target_speaker], used_speech, blocked, rng)
            wrong = choose_other_record(split_groups, target_speaker, used_speech, blocked, rng)
            non_target = None
            if condition in NON_TARGET_CONDITIONS:
                non_target = choose_other_record(split_groups, target_speaker, used_speech, blocked, rng)
            duration = float(recipe_config["target_duration_s"][int(rng.integers(0, len(recipe_config["target_duration_s"])) )])
            enrollment_duration = float(recipe_config["enrollment_duration_s"][int(rng.integers(0, len(recipe_config["enrollment_duration_s"])) )])
            overlap = int(recipe_config["overlap_percent"][int(rng.integers(0, len(recipe_config["overlap_percent"])))]) if non_target else 0
            rir = None
            rir_probability = float(recipe_config["rir_probability"][int(rng.integers(0, len(recipe_config["rir_probability"])))])
            if float(rng.random()) < rir_probability:
                candidates = list(catalog.rir["train"])
                rng.shuffle(candidates)
                for value in candidates:
                    key = f"rirs_noises_slr28::{value}"
                    if key not in blocked and key not in used_rir:
                        used_rir.add(key)
                        rir = {"dataset_id": "rirs_noises_slr28", "path": str(value)}
                        break
                if rir is None:
                    raise RuntimeError("RIRS_NOISES pool exhausted")
            noise = None
            if condition in NOISE_CONDITIONS:
                noise = {"dataset_id": "musan_slr17", "path": noise_assignments[(split, condition)][ordinal]}
            target_present = condition in TARGET_PRESENT
            rows.append({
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
                "target_duration_s": duration,
                "enrollment_duration_s": enrollment_duration,
                "target_start_s": 0.0,
                "non_target_start_s": round(duration * (1.0 - overlap / 100.0), 6) if non_target else None,
                "overlap_percent": overlap,
                "snr_db": float(recipe_config["snr_db"][int(rng.integers(0, len(recipe_config["snr_db"])))]) if noise else None,
                "sir_db": float(recipe_config["sir_db"][int(rng.integers(0, len(recipe_config["sir_db"])))]) if non_target else None,
                "rir_probability": 1.0 if rir else 0.0,
                "label_method": "external_source_waveform_v28r_rule_family_v1",
            })
    return rows


def recipe_payloads(recipe: dict[str, Any]) -> Iterable[tuple[str, dict[str, Any]]]:
    for role in ("enrollment", "wrong_enrollment", "target", "non_target", "noise", "rir", "enrollment_noise"):
        payload = recipe.get(role)
        if isinstance(payload, dict):
            yield role, payload


def source_manifest_rows(recipes: list[dict[str, Any]], store: AudioStore) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for recipe in recipes:
        for role, payload in recipe_payloads(recipe):
            key = payload_key(payload)
            if not key or key in seen:
                continue
            seen.add(key)
            path = store.path(str(payload["dataset_id"]), str(payload["path"]))
            rows.append({
                "dataset_id": str(payload["dataset_id"]),
                "path": str(payload["path"]),
                "role_first_seen": role,
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            })
    return rows


def capacity_audit(
    catalog: SourceCatalog,
    groups: dict[str, list[Any]],
    split_speakers: dict[str, list[str]],
    blocked: set[str],
    blocked_counts: dict[str, int],
    config: dict[str, Any],
) -> dict[str, Any]:
    recipe = config["recipe"]
    count = int(recipe["count_per_condition"])
    cases_per_split = count * len(CONDITIONS)
    noise_unique_required_per_split = int(recipe["noise_unique_per_condition"]) * len(NOISE_CONDITIONS)
    noise_available = sum(
        f"musan_slr17::{path}" not in blocked for path in catalog.noise["train"]
    )
    rir_available = sum(
        f"rirs_noises_slr28::{path}" not in blocked for path in catalog.rir["train"]
    )
    speech_required_per_split = cases_per_split * 2 + count * len(TARGET_PRESENT) + count * len(NON_TARGET_CONDITIONS)
    selected_speech_available = sum(
        sum(f"aishell3_slr93::{record.path}" not in blocked for record in groups[speaker])
        for speaker in split_speakers["dev"] + split_speakers["test"]
    )
    checks = {
        "selected_speaker_count": len(split_speakers["dev"]) == int(recipe["dev_speaker_count"]) and len(split_speakers["test"]) == int(recipe["test_speaker_count"]),
        "speaker_disjoint": set(split_speakers["dev"]).isdisjoint(split_speakers["test"]),
        "noise_unique_capacity": noise_available >= noise_unique_required_per_split * 2,
        "rir_capacity_upper_bound": rir_available >= cases_per_split * 2,
        "speech_unique_capacity": selected_speech_available >= speech_required_per_split * 2,
    }
    return {
        "status": "PASS" if all(checks.values()) else "BLOCKED",
        "checks": checks,
        "cases_per_split": cases_per_split,
        "speech": {
            "required_per_split": speech_required_per_split,
            "required_total": speech_required_per_split * 2,
            "selected_available": selected_speech_available,
        },
        "noise": {
            "unique_required_per_split": noise_unique_required_per_split,
            "unique_required_total": noise_unique_required_per_split * 2,
            "available_after_block": noise_available,
            "max_reuse": int(recipe["noise_max_reuse"]),
        },
        "rir": {
            "upper_bound_required_total": cases_per_split * 2,
            "available_after_block": rir_available,
        },
        "selected_speakers": {key: len(value) for key, value in split_speakers.items()},
        "blocked_payload_count": len(blocked),
        "blocked_counts": blocked_counts,
    }


def freeze(_: argparse.Namespace) -> None:
    config = load_config()
    fixed = validate_fixed_inputs(config)
    output = external_root(config)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty root: {output}")
    manifest = read_json(split_manifest_path(config))
    catalog = SourceCatalog(manifest)
    blocked, blocked_counts = blocked_payload_keys(config, catalog)
    groups = speaker_groups(catalog, blocked, set(config["fixed_cohort"]["speakers"]))
    split_speakers = allocate_speakers(groups, config)
    capacity = capacity_audit(catalog, groups, split_speakers, blocked, blocked_counts, config)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "capacity_audit.json", capacity)
    if capacity["status"] != "PASS":
        receipt = {
            "schema_version": 1,
            "protocol_id": PROTOCOL_ID,
            "artifact_type": "v28r_external_protocol_freeze_blocked",
            "status": "V28R_RULE_FAMILY_NO_GO_WITH_COMPLETE_EVIDENCE",
            "decision": "V28R_RULE_FAMILY_NO_GO_WITH_COMPLETE_EVIDENCE",
            "stage": "freeze_capacity",
            "created_at": utc_now(),
            "dataset_a_accessed": False,
            "src_infer_imported": False,
            "formal_submission_modified": False,
            "capacity": capacity,
            "fixed_inputs": fixed,
            "protected_files": protected_hashes(),
            "git": git_state(),
            "next_action": "Do not run raw inference; revise V28r source capacity explicitly or stop this route.",
        }
        write_json(output / "protocol_freeze_receipt.json", receipt)
        raise SystemExit(2)
    noise_assignments, noise_capacity = allocate_noise(catalog, config, blocked)
    used_speech: set[str] = set()
    used_rir: set[str] = set()
    dev_recipes = build_split_recipes(
        "dev", split_speakers["dev"], groups, catalog, config, blocked,
        used_speech, used_rir, noise_assignments, 0,
    )
    test_recipes = build_split_recipes(
        "test", split_speakers["test"], groups, catalog, config, blocked,
        used_speech, used_rir, noise_assignments, len(dev_recipes),
    )
    store = AudioStore(source_root(config), cache_bytes=0)
    dev_path = output / "recipes_dev.jsonl"
    test_path = output / "recipes_test.jsonl"
    source_path = output / "source_manifest.jsonl"
    dev_sha, dev_count = write_jsonl(dev_path, dev_recipes)
    test_sha, test_count = write_jsonl(test_path, test_recipes)
    dev_source_path = output / "source_manifest_dev.jsonl"
    test_source_path = output / "source_manifest_test.jsonl"
    dev_source_sha, dev_source_count = write_jsonl(dev_source_path, source_manifest_rows(dev_recipes, store))
    test_source_sha, test_source_count = write_jsonl(test_source_path, source_manifest_rows(test_recipes, store))
    source_sha, source_count = write_jsonl(source_path, source_manifest_rows(dev_recipes + test_recipes, store))
    receipt = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "artifact_type": "v28r_external_recipe_freeze",
        "status": "FROZEN_EXTERNAL_RULE_FAMILY",
        "created_at": utc_now(),
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "formal_submission_modified": False,
        "fixed_inputs": fixed,
        "capacity": capacity,
        "noise_capacity": noise_capacity,
        "speaker_split": {
            "dev": split_speakers["dev"],
            "test": split_speakers["test"],
            "speaker_overlap": False,
        },
        "speech_file_reuse": len(used_speech) == len(set(used_speech)),
        "rir_file_reuse": len(used_rir) == len(set(used_rir)),
        "labels_joined": False,
        "recipes": {
            "dev": {"path": str(dev_path), "sha256": dev_sha, "rows": dev_count},
            "test": {"path": str(test_path), "sha256": test_sha, "rows": test_count},
        },
        "source_manifest": {"path": str(source_path), "sha256": source_sha, "rows": source_count},
        "source_manifests_by_split": {
            "dev": {"path": str(dev_source_path), "sha256": dev_source_sha, "rows": dev_source_count},
            "test": {"path": str(test_source_path), "sha256": test_source_sha, "rows": test_source_count},
        },
        "protected_files": protected_hashes(),
        "git": git_state(),
    }
    write_json(output / "protocol_freeze_receipt.json", receipt)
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
    output = external_root(config)
    freeze_path = output / "protocol_freeze_receipt.json"
    if read_json(freeze_path).get("status") != "FROZEN_EXTERNAL_RULE_FAMILY":
        raise RuntimeError("V28r freeze is not executable")
    receipt_path = output / "materialize_receipt.json"
    if receipt_path.exists():
        raise FileExistsError(receipt_path)
    store = AudioStore(source_root(config), cache_bytes=256 * 1024 * 1024)
    window = int(round(float(config["speaker_gate"]["window_seconds"]) * SAMPLE_RATE))
    hop = int(round(float(config["speaker_gate"]["hop_seconds"]) * SAMPLE_RATE))
    split_manifests: dict[str, list[dict[str, Any]]] = {"dev": [], "test": []}
    split_windows: dict[str, list[dict[str, Any]]] = {"dev": [], "test": []}
    split_inference: dict[str, list[dict[str, Any]]] = {"dev": [], "test": []}
    for split in ("dev", "test"):
        recipes = read_jsonl(output / f"recipes_{split}.jsonl")
        for index, recipe in enumerate(recipes):
            case_id = f"{split}_case_{index:04d}"
            raw_case_id = f"case_{index:04d}"
            rendered = render_recipe(recipe, store)
            mixture = np.asarray(rendered["mixture"], dtype=np.float32)
            mixture_path = output / "materialized" / split / "mixtures" / f"{case_id}.wav"
            write_wav(mixture_path, mixture)
            starts = fixed_window_starts(int(mixture.size), window, hop)
            for window_index, start in enumerate(starts):
                stop = min(start + window, int(mixture.size))
                value = mixture[start:stop]
                if value.size < window:
                    value = np.pad(value, (0, window - value.size))
                window_path = output / "materialized" / split / "windows" / case_id / f"window_{window_index:03d}.wav"
                write_wav(window_path, value)
                split_windows[split].append({
                    "case_id": case_id,
                    "window_index": int(window_index),
                    "path": str(window_path),
                    "sha256": sha256_file(window_path),
                    "start_sample": int(start),
                    "end_sample": int(stop),
                    "rms": float(np.sqrt(np.mean(np.square(value), dtype=np.float64))),
                    "peak": float(np.max(np.abs(value))) if value.size else 0.0,
                })
            split_manifests[split].append({
                "case_id": case_id,
                "path": str(mixture_path),
                "sha256": sha256_file(mixture_path),
                "samples": int(mixture.size),
                "window_count": len(starts),
            })
            split_inference[split].append({
                "case_id": case_id,
                "raw_case_id": raw_case_id,
                "correct_embedding_key": payload_key(recipe["enrollment"]),
                "wrong_embedding_key": payload_key(recipe["wrong_enrollment"]),
            })
            if (index + 1) % 320 == 0 or index + 1 == len(recipes):
                print(f"V28r materialize {split}: {index + 1}/{len(recipes)}", flush=True)
    manifest_artifacts: dict[str, Any] = {}
    for split in ("dev", "test"):
        for name, rows in (
            ("mixture_manifest", split_manifests[split]),
            ("window_manifest", split_windows[split]),
            ("inference_manifest", split_inference[split]),
        ):
            path = output / "manifests" / split / f"{name}.jsonl"
            digest, count = write_jsonl(path, rows)
            manifest_artifacts[f"{split}_{name}"] = {"path": str(path), "sha256": digest, "rows": count}
    receipt = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "artifact_type": "v28r_external_materialization",
        "status": "EXTERNAL_DEV_TEST_MATERIALIZED",
        "created_at": utc_now(),
        "dataset_a_accessed": False,
        "source_recipe": {
            "dev": artifact(output / "recipes_dev.jsonl"),
            "test": artifact(output / "recipes_test.jsonl"),
        },
        "manifests": manifest_artifacts,
        "windowing": {"sample_rate": SAMPLE_RATE, "window_samples": window, "hop_samples": hop},
        "labels_joined": False,
        "audio_cache": store.cache_stats(),
        "protected_files": protected_hashes(),
        "git": git_state(),
    }
    write_json(receipt_path, receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


def load_cohort(config: dict[str, Any]) -> np.ndarray:
    info = config["fixed_cohort"]
    manifest = read_json(Path(str(info["manifest"])))
    matrix = np.asarray(np.load(Path(str(info["array"])))["embeddings"], dtype=np.float32)
    key_to_index = {str(key): int(value) for key, value in manifest["key_to_index"].items()}
    speakers = list(info["speakers"])
    keys = [f"aishell3_slr93::train/wav/{speaker}/{speaker}0001.wav" for speaker in speakers]
    if any(key not in key_to_index for key in keys):
        raise RuntimeError("fixed cohort embedding key missing")
    cohort = matrix[[key_to_index[key] for key in keys]]
    cohort = cohort / np.maximum(np.linalg.norm(cohort, axis=1, keepdims=True), 1e-8)
    return cohort.astype(np.float32, copy=False)


def embedding_stats(vector: Any, cohort: np.ndarray) -> tuple[float, float]:
    values = np.asarray(vector, dtype=np.float32) @ cohort.T
    return float(np.mean(values)), float(np.std(values))


def asnorm(score: float, enrollment_stats: tuple[float, float], command_stats: tuple[float, float], floor: float = 0.01) -> float:
    return 0.5 * (
        (score - enrollment_stats[0]) / max(enrollment_stats[1], floor)
        + (score - command_stats[0]) / max(command_stats[1], floor)
    )


def run_smoke(_: argparse.Namespace) -> None:
    config = load_config()
    validate_fixed_inputs(config)
    output = external_root(config)
    if not (output / "materialize_receipt.json").is_file():
        raise FileNotFoundError("materialize_receipt.json")
    receipt_path = output / "smoke_receipt.json"
    if receipt_path.exists():
        raise FileExistsError(receipt_path)
    windows = read_jsonl(output / "manifests" / "dev" / "window_manifest.jsonl")[:8]
    paths = [Path(row["path"]) for row in windows]
    import torch

    scorer = FunASRBatchSpeakerScorer(model="cam++", device=str(config["speaker_gate"]["device"]), batch_input=True)
    first = scorer.embed_many(paths)
    scorer.cache.clear()
    second = scorer.embed_many(paths)
    first_values = [first[str(path.resolve())].detach().cpu().numpy() for path in paths]
    second_values = [second[str(path.resolve())].detach().cpu().numpy() for path in paths]
    exact = bool(first_values and all(np.array_equal(a, b) for a, b in zip(first_values, second_values, strict=False)))
    diffs = [float(np.max(np.abs(a - b))) for a, b in zip(first_values, second_values, strict=False)]
    receipt = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "artifact_type": "v28r_external_campp_smoke",
        "status": "SMOKE_PASS" if exact and bool(torch.cuda.is_available()) else "SMOKE_FAIL",
        "created_at": utc_now(),
        "dataset_a_accessed": False,
        "window_count": len(paths),
        "max_abs_embedding_diff": max(diffs) if diffs else None,
        "exact_repeat": exact,
        "torch_cuda": bool(torch.cuda.is_available()),
        "batch_details": scorer.last_batch_details,
        "model": model_artifact_info(config),
        "protected_files": protected_hashes(),
        "git": git_state(),
    }
    write_json(receipt_path, receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))
    if receipt["status"] != "SMOKE_PASS":
        raise SystemExit(2)


def parse_key(key: str, store: AudioStore) -> Path:
    dataset_id, member = key.split("::", 1)
    return store.path(dataset_id, member)


def raw_split(split: str, args: argparse.Namespace) -> None:
    config = load_config()
    validate_fixed_inputs(config)
    output = external_root(config)
    if read_json(output / "protocol_freeze_receipt.json").get("status") != "FROZEN_EXTERNAL_RULE_FAMILY":
        raise RuntimeError("raw is not allowed before a successful freeze")
    if read_json(output / "smoke_receipt.json").get("status") != "SMOKE_PASS":
        raise RuntimeError("raw is not allowed before a successful smoke")
    if split == "test" and read_json(output / "selection_receipt.json").get("status") != "DEV_RULE_LOCKED":
        raise RuntimeError("test raw is not allowed before dev selection receipt")
    split_root = output / "raw" / split
    if split_root.exists():
        raise FileExistsError(split_root)
    window_rows = read_jsonl(output / "manifests" / split / "window_manifest.jsonl")
    inference_rows = read_jsonl(output / "manifests" / split / "inference_manifest.jsonl")
    store = AudioStore(source_root(config), cache_bytes=0)
    enrollment_keys = sorted({
        str(row[key])
        for row in inference_rows
        for key in ("correct_embedding_key", "wrong_embedding_key")
    })
    enrollment_paths = {key: parse_key(key, store) for key in enrollment_keys}
    all_paths = sorted({
        str(Path(row["path"]).resolve()) for row in window_rows
    } | {str(path.resolve()) for path in enrollment_paths.values()})
    import psutil
    import torch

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
        chunk = [Path(value) for value in all_paths[offset:offset + batch_size]]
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
        print(f"V28r raw {split}: {min(offset + len(chunk), len(all_paths))}/{len(all_paths)}", flush=True)
    cohort = load_cohort(config)
    inference_by_case = {str(row["case_id"]): row for row in inference_rows}
    window_by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in window_rows:
        window_by_case[str(row["case_id"])].append(row)
    raw_rows: list[dict[str, Any]] = []
    for case_id in sorted(window_by_case):
        inference = inference_by_case[case_id]
        correct = embeddings[str(enrollment_paths[str(inference["correct_embedding_key"])].resolve())]
        wrong = embeddings[str(enrollment_paths[str(inference["wrong_embedding_key"])].resolve())]
        correct_stats = embedding_stats(correct, cohort)
        wrong_stats = embedding_stats(wrong, cohort)
        for window_row in sorted(window_by_case[case_id], key=lambda value: int(value["window_index"])):
            command = embeddings[str(Path(window_row["path"]).resolve())]
            command_stats = embedding_stats(command, cohort)
            correct_raw = float(np.dot(correct, command))
            wrong_raw = float(np.dot(wrong, command))
            raw_rows.append({
                "schema_version": 1,
                "case_id": str(inference["raw_case_id"]),
                "window_index": int(window_row["window_index"]),
                "correct_raw": round(correct_raw, 10),
                "correct_asnorm": round(asnorm(correct_raw, correct_stats, command_stats), 10),
                "wrong_raw": round(wrong_raw, 10),
                "wrong_asnorm": round(asnorm(wrong_raw, wrong_stats, command_stats), 10),
                "window_rms": float(window_row["rms"]),
                "window_peak": float(window_row["peak"]),
            })
    if not raw_rows or RAW_FORBIDDEN & set(raw_rows[0]):
        raise RuntimeError("raw schema is empty or contains evaluation fields")
    split_root.mkdir(parents=True, exist_ok=False)
    raw_path = split_root / "campp_rule_family_raw.jsonl"
    raw_sha, raw_count = write_jsonl(raw_path, raw_rows)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    process = psutil.Process(os.getpid())
    receipt = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "artifact_type": f"v28r_external_{split}_raw",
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
            "artifact": model_artifact_info(config),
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


def two_way_cluster_bootstrap(
    rows: list[dict[str, Any]], value_key: str, seed: int, replicates: int,
) -> dict[str, Any]:
    if not rows:
        return {"speaker_clusters": 0, "noise_clusters": 0, "replicates": 0, "mean": None, "ci95": [None, None]}
    speakers = sorted({str(row["cluster_speaker"]) for row in rows})
    noises = sorted({str(row["cluster_noise"]) for row in rows})
    speaker_index = {value: index for index, value in enumerate(speakers)}
    noise_index = {value: index for index, value in enumerate(noises)}
    values = np.asarray([float(row[value_key]) for row in rows], dtype=np.float64)
    row_speaker = np.asarray([speaker_index[str(row["cluster_speaker"])] for row in rows], dtype=np.int64)
    row_noise = np.asarray([noise_index[str(row["cluster_noise"])] for row in rows], dtype=np.int64)
    rng = np.random.default_rng(seed)
    samples = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        selected_speaker = rng.integers(0, len(speakers), size=len(speakers))
        selected_noise = rng.integers(0, len(noises), size=len(noises))
        speaker_weights = np.bincount(selected_speaker, minlength=len(speakers))
        noise_weights = np.bincount(selected_noise, minlength=len(noises))
        weights = speaker_weights[row_speaker] * noise_weights[row_noise]
        denominator = float(np.sum(weights))
        samples[index] = float(np.sum(values * weights) / denominator) if denominator else float(np.mean(values))
    return {
        "speaker_clusters": len(speakers),
        "noise_clusters": len(noises),
        "replicates": replicates,
        "mean": float(np.mean(values)),
        "ci95": [float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))],
    }


def load_raw(split: str, config: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, Any]]:
    root = external_root(config) / "raw" / split
    receipt = read_json(root / "raw_receipt.json")
    raw_path = Path(receipt["raw"]["path"])
    if sha256_file(raw_path) != str(receipt["raw"]["sha256"]).upper():
        raise RuntimeError(f"raw hash mismatch: {split}")
    rows = read_jsonl(raw_path)
    if rows and RAW_FORBIDDEN & set(rows[0]):
        raise RuntimeError(f"raw contains forbidden fields: {split}")
    by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_case[str(row["case_id"])].append(row)
    return rows, by_case, receipt


def rule_evidence(rows: list[dict[str, Any]], rule: str, coefficient: float) -> float:
    scores = np.asarray([float(row["correct_asnorm"]) for row in rows], dtype=np.float64)
    ordered = np.sort(scores)
    if rule == "max_window_asnorm":
        return float(np.max(scores))
    if rule == "top2_mean":
        return float(np.mean(ordered[-min(2, len(ordered)):]))
    if rule == "top3_mean":
        return float(np.mean(ordered[-min(3, len(ordered)):]))
    if rule == "adjacent_min":
        values = sorted((int(row["window_index"]), float(row["correct_asnorm"])) for row in rows)
        return float(max((min(left[1], right[1]) for left, right in zip(values, values[1:], strict=False)), default=-np.inf))
    if rule == "length_corrected_max":
        return float(np.max(scores) - coefficient * math.log(max(1, len(scores))))
    raise ValueError(rule)


def rule_presence(rows: list[dict[str, Any]], rule: str, threshold: float, raw_floor: float, coefficient: float) -> bool:
    evidence = rule_evidence(rows, rule, coefficient)
    raw_max = max(float(row["correct_raw"]) for row in rows)
    return bool(evidence >= threshold and raw_max >= raw_floor)


def condition_metadata(recipe: dict[str, Any]) -> tuple[str, bool, str, str]:
    noise = recipe.get("noise")
    noise_id = payload_key(noise) if isinstance(noise, dict) else "none"
    return (
        str(recipe["condition"]),
        bool(recipe["target_present"]),
        str(recipe["target_speaker_id"]),
        str(noise_id),
    )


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
        raw_case_id = f"case_{index:04d}"
        rows = sorted(by_case[raw_case_id], key=lambda value: int(value["window_index"]))
        condition, target_present, speaker, noise = condition_metadata(recipe)
        correct_raw_max = max(float(row["correct_raw"]) for row in rows)
        wrong_raw_max = max(float(row["wrong_raw"]) for row in rows)
        evidence = rule_evidence(rows, rule, coefficient)
        presence = bool(evidence >= threshold and correct_raw_max >= raw_floor)
        output.append({
            "case_id": raw_case_id,
            "recipe_id": str(recipe["recipe_id"]),
            "condition": condition,
            "target_present": target_present,
            "cluster_speaker": speaker,
            "cluster_noise": noise,
            "window_count": len(rows),
            "evidence": evidence,
            "raw_max": correct_raw_max,
            "wrong_raw_max": wrong_raw_max,
            "identity_correct": bool(correct_raw_max > wrong_raw_max),
            "presence": presence,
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
    condition_metrics: dict[str, Any] = {}
    for condition in CONDITIONS:
        subset = [row for row in output if row["condition"] == condition]
        accepted = sum(bool(row["presence"]) for row in subset)
        condition_metrics[condition] = {
            "rows": len(subset),
            "target_present": bool(condition in TARGET_PRESENT),
            "presence_rate": accepted / max(1, len(subset)),
            "identity_accuracy": float(np.mean([row["identity_correct"] for row in subset])) if subset and condition in TARGET_PRESENT else None,
            "false_accepts": accepted if condition not in TARGET_PRESENT else None,
        }
    metrics = {
        "rows": len(output),
        "target_present": len(present),
        "target_absent": len(absent),
        "target_only_recall": float(np.mean([row["presence"] for row in target_only])) if target_only else 0.0,
        "complex_recall": float(np.mean([row["presence"] for row in complex_present])) if complex_present else 0.0,
        "target_present_recall": float(np.mean([row["presence"] for row in present])) if present else 0.0,
        "target_identity_accuracy": float(np.mean([row["identity_correct"] for row in present])) if present else 0.0,
        "false_accepts": false_accepts,
        "fpr": false_accepts / max(1, len(absent)),
        "cp_upper_95": cp_upper(false_accepts, len(absent)),
        "condition_metrics": condition_metrics,
        "bootstrap_present": two_way_cluster_bootstrap(present, "presence", seed, replicates),
        "bootstrap_complex": two_way_cluster_bootstrap(complex_present, "presence", seed + 1, replicates),
        "bootstrap_absent": two_way_cluster_bootstrap(absent, "presence", seed + 2, replicates),
        "bootstrap_identity": two_way_cluster_bootstrap(present, "identity_correct", seed + 3, replicates),
    }
    return output, metrics


def select_threshold(
    recipes: list[dict[str, Any]],
    by_case: dict[str, list[dict[str, Any]]],
    rule: str,
    raw_floor: float,
    coefficient: float,
    max_cp: float,
) -> tuple[float, dict[str, Any]]:
    absent_rows: list[list[dict[str, Any]]] = []
    evidence_values: list[float] = []
    for index, recipe in enumerate(recipes):
        if bool(recipe["target_present"]):
            continue
        rows = by_case[f"case_{index:04d}"]
        absent_rows.append(rows)
        evidence_values.append(rule_evidence(rows, rule, coefficient))
    if not absent_rows:
        raise RuntimeError("dev has no target-absent rows")
    candidates = sorted(set(float(value) for value in evidence_values if math.isfinite(value)))
    candidates.append(float(np.nextafter(max(candidates), np.inf)))
    selected = None
    for threshold in candidates:
        false_accepts = sum(
            rule_presence(rows, rule, threshold, raw_floor, coefficient)
            for rows in absent_rows
        )
        cp = cp_upper(false_accepts, len(absent_rows))
        if cp <= max_cp:
            selected = (threshold, false_accepts, cp)
            break
    if selected is None:
        raise RuntimeError(f"no feasible threshold for {rule}")
    threshold, false_accepts, cp = selected
    return threshold, {
        "threshold_search_candidates": len(candidates),
        "target_absent_rows": len(absent_rows),
        "false_accepts_at_threshold": false_accepts,
        "cp_upper_95_at_threshold": cp,
        "minimum_feasible_threshold": True,
    }


def evaluate_dev(_: argparse.Namespace) -> None:
    config = load_config()
    fixed = validate_fixed_inputs(config)
    output = external_root(config)
    receipt_path = output / "selection_receipt.json"
    if receipt_path.exists():
        raise FileExistsError(receipt_path)
    recipes = read_jsonl(output / "recipes_dev.jsonl")
    _, by_case, raw_receipt = load_raw("dev", config)
    raw_floor = float(config["speaker_gate"]["raw_score_floor"])
    coefficient = float(config["speaker_gate"]["length_coefficient"])
    max_cp = float(config["selection"]["target_absent_cp_upper_max"])
    replicates = int(config["gates"]["cluster_bootstrap_replicates"])
    candidates: dict[str, Any] = {}
    candidate_rows: list[dict[str, Any]] = []
    for rule in config["candidate_rules"]:
        threshold, threshold_info = select_threshold(recipes, by_case, str(rule), raw_floor, coefficient, max_cp)
        rows, metrics = evaluate_rule(recipes, by_case, str(rule), threshold, raw_floor, coefficient, 20260814, replicates)
        candidates[str(rule)] = {
            "threshold": threshold,
            "raw_floor": raw_floor,
            "coefficient": coefficient,
            "threshold_info": threshold_info,
            "metrics": metrics,
        }
        candidate_rows.extend({"candidate": str(rule), **row} for row in rows)
    eligible = [
        (name, details)
        for name, details in candidates.items()
        if float(details["metrics"]["cp_upper_95"]) <= max_cp
    ]
    if not eligible:
        raise RuntimeError("dev produced no CP-feasible rule")
    selected_rule, selected_details = max(
        eligible,
        key=lambda item: (
            float(item[1]["metrics"]["complex_recall"]),
            float(item[1]["metrics"]["target_only_recall"]),
        ),
    )
    audit_dir = output / "rule_audit"
    audit_dir.mkdir(parents=True, exist_ok=False)
    rows_path = audit_dir / "dev_candidate_rows.jsonl"
    rows_sha, rows_count = write_jsonl(rows_path, candidate_rows)
    candidate_metrics_path = audit_dir / "dev_candidate_metrics.json"
    write_json(candidate_metrics_path, candidates)
    selection = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "artifact_type": "v28r_external_dev_rule_selection",
        "status": "DEV_RULE_LOCKED",
        "decision": "GO_TO_V28R_EXTERNAL_TEST",
        "created_at": utc_now(),
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "formal_submission_modified": False,
        "test_accessed": False,
        "candidate_family": list(config["candidate_rules"]),
        "selection_order": list(config["selection"]["selection_order"]),
        "selected_rule": selected_rule,
        "selected_params": {
            "threshold": selected_details["threshold"],
            "raw_floor": selected_details["raw_floor"],
            "coefficient": selected_details["coefficient"],
        },
        "selected_dev_metrics": selected_details["metrics"],
        "candidate_metrics": candidates,
        "inputs": {
            "recipes": artifact(output / "recipes_dev.jsonl", len(recipes)),
            "raw": raw_receipt["raw"],
            "raw_receipt": artifact(output / "raw" / "dev" / "raw_receipt.json"),
        },
        "candidate_rows": {"path": str(rows_path), "sha256": rows_sha, "rows": rows_count},
        "candidate_metrics_artifact": artifact(candidate_metrics_path),
        "fixed_inputs": fixed,
        "protected_files": protected_hashes(),
        "git": git_state(),
    }
    write_json(receipt_path, selection)
    write_sha256_sidecar(receipt_path)
    print(json.dumps(selection, ensure_ascii=False, indent=2))


def source_isolation_audit(dev_recipes: list[dict[str, Any]], test_recipes: list[dict[str, Any]]) -> dict[str, Any]:
    def collect(recipes: list[dict[str, Any]], dataset: str | None = None, roles: tuple[str, ...] = ()) -> set[str]:
        values: set[str] = set()
        for recipe in recipes:
            for role, payload in recipe_payloads(recipe):
                if roles and role not in roles:
                    continue
                if dataset and payload.get("dataset_id") != dataset:
                    continue
                key = payload_key(payload)
                if key:
                    values.add(key)
        return values
    dev_speakers = {str(row["target_speaker_id"]) for row in dev_recipes}
    test_speakers = {str(row["target_speaker_id"]) for row in test_recipes}
    dev_speech = collect(dev_recipes, "aishell3_slr93")
    test_speech = collect(test_recipes, "aishell3_slr93")
    dev_noise = collect(dev_recipes, "musan_slr17")
    test_noise = collect(test_recipes, "musan_slr17")
    dev_rir = collect(dev_recipes, "rirs_noises_slr28")
    test_rir = collect(test_recipes, "rirs_noises_slr28")
    noise_counts = Counter(
        key for recipe in dev_recipes for role, payload in recipe_payloads(recipe)
        if role == "noise" for key in [payload_key(payload)] if key
    )
    noise_counts_test = Counter(
        key for recipe in test_recipes for role, payload in recipe_payloads(recipe)
        if role == "noise" for key in [payload_key(payload)] if key
    )
    return {
        "speaker_disjoint": dev_speakers.isdisjoint(test_speakers),
        "speech_file_disjoint": dev_speech.isdisjoint(test_speech),
        "noise_pool_disjoint": dev_noise.isdisjoint(test_noise),
        "rir_file_disjoint": dev_rir.isdisjoint(test_rir),
        "dev_noise_unique": len(dev_noise),
        "test_noise_unique": len(test_noise),
        "dev_noise_max_reuse": max(noise_counts.values(), default=0),
        "test_noise_max_reuse": max(noise_counts_test.values(), default=0),
        "dev_speaker_count": len(dev_speakers),
        "test_speaker_count": len(test_speakers),
        "dev_speech_file_count": len(dev_speech),
        "test_speech_file_count": len(test_speech),
        "dev_rir_file_count": len(dev_rir),
        "test_rir_file_count": len(test_rir),
    }


def raw_test(args: argparse.Namespace) -> None:
    config = load_config()
    output = external_root(config)
    selection = read_json(output / "selection_receipt.json")
    if selection.get("status") != "DEV_RULE_LOCKED":
        raise RuntimeError("test raw is forbidden without locked dev selection")
    raw_split("test", args)


def write_experiment_matrix(output: Path, config: dict[str, Any], test_candidates: dict[str, Any], selected: str, runtime: dict[str, Any]) -> dict[str, Any]:
    path = output / "experiment_matrix.csv"
    if path.exists():
        raise FileExistsError(path)
    fields = [
        "timestamp_utc", "protocol_id", "git_commit", "stage", "candidate_rule", "threshold",
        "raw_floor", "coefficient", "target_absent_rows", "false_accepts", "fpr", "cp_upper_95",
        "target_only_recall", "complex_recall", "target_identity_accuracy", "decision",
        "raw_inference_seconds", "model_load_seconds", "cuda_peak_allocated_mb", "cuda_peak_reserved_mb", "rss_mb",
    ]
    rows: list[dict[str, Any]] = []
    for rule, details in test_candidates.items():
        metrics = details["metrics"]
        rows.append({
            "timestamp_utc": utc_now(),
            "protocol_id": PROTOCOL_ID,
            "git_commit": git_state()["commit"],
            "stage": "external_test_evaluation",
            "candidate_rule": rule,
            "threshold": details["threshold"],
            "raw_floor": details["raw_floor"],
            "coefficient": details["coefficient"],
            "target_absent_rows": metrics["target_absent"],
            "false_accepts": metrics["false_accepts"],
            "fpr": metrics["fpr"],
            "cp_upper_95": metrics["cp_upper_95"],
            "target_only_recall": metrics["target_only_recall"],
            "complex_recall": metrics["complex_recall"],
            "target_identity_accuracy": metrics["target_identity_accuracy"],
            "decision": "selected" if rule == selected else "ablation_only",
            **runtime,
        })
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return artifact(path, len(rows))


def write_final_report(
    output: Path,
    receipt: dict[str, Any],
    pareto: list[dict[str, Any]],
    selected_rows: list[dict[str, Any]],
) -> Path:
    report_path = ROOT / "docs" / "v28r_external_rule_family_report_2026-08-13.md"
    if report_path.exists():
        raise FileExistsError(report_path)
    metrics = receipt["selected_metrics"]
    gates = receipt["gates"]
    isolation = receipt["isolation"]
    failures = sum(
        1
        for row in selected_rows
        if (
            row["target_present"]
            and (not row["presence"] or not row["identity_correct"])
        )
        or (not row["target_present"] and row["presence"])
    )
    lines = [
        "# XH-202615 V28r 外部规则族验证报告",
        "",
        "> 本报告只记录 AISHELL-3/MUSAN/RIRS_NOISES 外部协议结果，不访问 Dataset A，不修改正式 V5 提交链路。",
        "",
        "## 最终结论",
        "",
        f"- 状态：{receipt['status']}",
        f"- 选择规则：{receipt['selected_rule']}",
        f"- Git commit：{receipt['git']['commit']}",
        f"- test raw 仅运行一次：{receipt['test_accessed_once_after_dev_lock']}",
        "",
        "## 选定规则 test 指标",
        "",
        "| 指标 | 结果 | 门槛 |",
        "| --- | ---: | ---: |",
        f"| target-absent 样本数 | {metrics['target_absent']} | >= 640 |",
        f"| false accept | {metrics['false_accepts']} | 记录 |",
        f"| FPR | {metrics['fpr']:.6f} | 记录 |",
        f"| 单侧 CP 95% 上界 | {metrics['cp_upper_95']:.6f} | <= 0.010000 |",
        f"| target-only recall | {metrics['target_only_recall']:.6f} | >= 0.970000 |",
        f"| complex target-present recall | {metrics['complex_recall']:.6f} | >= 0.900000 |",
        f"| target identity accuracy | {metrics['target_identity_accuracy']:.6f} | >= 0.950000 |",
        f"| failure rows | {failures} | 记录 |",
        "",
        "## 门禁结果",
        "",
        "| 门禁 | 结果 |",
        "| --- | --- |",
    ]
    lines.extend(f"| {key} | {value} |" for key, value in gates.items())
    lines.extend(
        [
            "",
            "## dev/test 隔离",
            "",
            "| 项目 | 结果 | 数量 |",
            "| --- | --- | ---: |",
            f"| speaker disjoint | {isolation['speaker_disjoint']} | dev={isolation['dev_speaker_count']}, test={isolation['test_speaker_count']} |",
            f"| speech file disjoint | {isolation['speech_file_disjoint']} | dev={isolation['dev_speech_file_count']}, test={isolation['test_speech_file_count']} |",
            f"| noise pool disjoint | {isolation['noise_pool_disjoint']} | dev={isolation['dev_noise_unique']}, test={isolation['test_noise_unique']} |",
            f"| RIR file disjoint | {isolation['rir_file_disjoint']} | dev={isolation['dev_rir_file_count']}, test={isolation['test_rir_file_count']} |",
            f"| noise max reuse | {isolation['dev_noise_max_reuse']}/{isolation['test_noise_max_reuse']} | <= 2 |",
            "",
            "## 规则 Pareto 与逐条件统计",
            "",
            "| 规则 | 阈值 | FPR | CP 上界 | target-only recall | complex recall | identity accuracy |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in pareto:
        lines.append(
            f"| {row['rule']} | {row['threshold']:.6f} | {row['fpr']:.6f} | {row['cp_upper_95']:.6f} | {row['target_only_recall']:.6f} | {row['complex_recall']:.6f} | {row['target_identity_accuracy']:.6f} |"
        )
    lines.extend(
        [
            "",
            "### 选定规则逐条件统计",
            "",
            "| 条件 | 样本数 | target present | presence rate | identity accuracy | false accepts |",
            "| --- | ---: | --- | ---: | ---: | ---: |",
        ]
    )
    for condition, details in metrics["condition_metrics"].items():
        identity = "-" if details["identity_accuracy"] is None else f"{details['identity_accuracy']:.6f}"
        false_accepts = "-" if details["false_accepts"] is None else str(details["false_accepts"])
        lines.append(
            f"| {condition} | {details['rows']} | {details['target_present']} | {details['presence_rate']:.6f} | {identity} | {false_accepts} |"
        )
    lines.extend(
        [
            "",
            "## 统计与资源",
            "",
            f"- speaker/noise 双维 cluster bootstrap：{metrics['bootstrap_present']['replicates']} 次；target-present CI={metrics['bootstrap_present']['ci95']}，complex CI={metrics['bootstrap_complex']['ci95']}，target-absent CI={metrics['bootstrap_absent']['ci95']}。",
            f"- test raw 推理时间：{receipt['runtime']['raw_inference_seconds']} s；模型加载：{receipt['runtime']['model_load_seconds']} s。",
            f"- CUDA peak allocated/reserved：{receipt['runtime']['cuda_peak_allocated_mb']} / {receipt['runtime']['cuda_peak_reserved_mb']} MB；RSS：{receipt['runtime']['rss_mb']} MB。",
            "",
            "## 封存产物",
            "",
            "- D:/XH-202615_V28r_external_rule_family/selection_receipt.json 与 sidecar SHA256",
            "- D:/XH-202615_V28r_external_rule_family/raw/dev/raw_receipt.json",
            "- D:/XH-202615_V28r_external_rule_family/raw/test/raw_receipt.json",
            "- D:/XH-202615_V28r_external_rule_family/rule_audit/test_selected_rows.jsonl",
            "- D:/XH-202615_V28r_external_rule_family/rule_audit/test_failure_samples.jsonl",
            "- D:/XH-202615_V28r_external_rule_family/rule_audit/test_pareto.json",
            "- D:/XH-202615_V28r_external_rule_family/experiment_matrix.csv",
            "",
            "正式提交仍保持：",
            "",
            "    .\\run_final.ps1 -Profile v5_post_block",
        ]
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return report_path


def evaluate_test(_: argparse.Namespace) -> None:
    config = load_config()
    fixed = validate_fixed_inputs(config)
    output = external_root(config)
    receipt_path = output / "external_test_gate_receipt.json"
    if receipt_path.exists():
        raise FileExistsError(receipt_path)
    selection_path = output / "selection_receipt.json"
    selection = read_json(selection_path)
    if selection.get("status") != "DEV_RULE_LOCKED":
        raise RuntimeError("test evaluation requires locked dev selection")
    recipes = read_jsonl(output / "recipes_test.jsonl")
    _, by_case, raw_receipt = load_raw("test", config)
    dev_recipes = read_jsonl(output / "recipes_dev.jsonl")
    isolation = source_isolation_audit(dev_recipes, recipes)
    test_candidates: dict[str, Any] = {}
    selected_rows: list[dict[str, Any]] | None = None
    selected_rule = str(selection["selected_rule"])
    replicates = int(config["gates"]["cluster_bootstrap_replicates"])
    for index, rule in enumerate(config["candidate_rules"]):
        dev_details = selection["candidate_metrics"][str(rule)]
        rows, metrics = evaluate_rule(
            recipes,
            by_case,
            str(rule),
            float(dev_details["threshold"]),
            float(dev_details["raw_floor"]),
            float(dev_details["coefficient"]),
            20260815 + index * 100,
            replicates,
        )
        test_candidates[str(rule)] = {
            "threshold": dev_details["threshold"],
            "raw_floor": dev_details["raw_floor"],
            "coefficient": dev_details["coefficient"],
            "metrics": metrics,
        }
        if str(rule) == selected_rule:
            selected_rows = rows
    if selected_rows is None:
        raise RuntimeError("selected rule absent from candidate family")
    selected_metrics = test_candidates[selected_rule]["metrics"]
    rows_path = output / "rule_audit" / "test_selected_rows.jsonl"
    rows_sha, rows_count = write_jsonl(rows_path, selected_rows)
    failure_rows = [
        row for row in selected_rows
        if (row["target_present"] and (not row["presence"] or not row["identity_correct"]))
        or (not row["target_present"] and row["presence"])
    ]
    failure_path = output / "rule_audit" / "test_failure_samples.jsonl"
    failure_sha, failure_count = write_jsonl(failure_path, failure_rows)
    first_eval = canonical_json(selected_rows)
    second_rows, second_metrics = evaluate_rule(
        recipes,
        by_case,
        selected_rule,
        float(test_candidates[selected_rule]["threshold"]),
        float(test_candidates[selected_rule]["raw_floor"]),
        float(test_candidates[selected_rule]["coefficient"]),
        20260815,
        replicates,
    )
    deterministic = first_eval == canonical_json(second_rows) and canonical_json(selected_metrics) == canonical_json(second_metrics)
    gates = {
        "target_absent_count_ge_640": selected_metrics["target_absent"] >= int(config["gates"]["minimum_target_absent_rows"]),
        "target_absent_cp_upper_le_0_01": selected_metrics["cp_upper_95"] <= float(config["gates"]["target_absent_cp_upper_max"]),
        "target_only_recall_ge_0_97": selected_metrics["target_only_recall"] >= float(config["gates"]["target_only_recall_min"]),
        "complex_target_present_recall_ge_0_90": selected_metrics["complex_recall"] >= float(config["gates"]["complex_target_present_recall_min"]),
        "target_identity_accuracy_ge_0_95": selected_metrics["target_identity_accuracy"] >= float(config["gates"]["target_identity_accuracy_min"]),
        "deterministic_repeat_exact": deterministic,
        "speaker_file_noise_isolation": all(bool(isolation[key]) for key in ("speaker_disjoint", "speech_file_disjoint", "noise_pool_disjoint", "rir_file_disjoint")),
        "noise_max_reuse_le_2": isolation["dev_noise_max_reuse"] <= 2 and isolation["test_noise_max_reuse"] <= 2,
    }
    go = all(gates.values())
    test_metrics_path = output / "rule_audit" / "test_candidate_metrics.json"
    write_json(test_metrics_path, test_candidates)
    pareto_path = output / "rule_audit" / "test_pareto.json"
    pareto = [
        {
            "rule": rule,
            "threshold": details["threshold"],
            "fpr": details["metrics"]["fpr"],
            "cp_upper_95": details["metrics"]["cp_upper_95"],
            "target_only_recall": details["metrics"]["target_only_recall"],
            "complex_recall": details["metrics"]["complex_recall"],
            "target_identity_accuracy": details["metrics"]["target_identity_accuracy"],
            "selected": rule == selected_rule,
        }
        for rule, details in test_candidates.items()
    ]
    write_json(pareto_path, pareto)
    runtime = {
        "raw_inference_seconds": read_json(output / "raw" / "test" / "raw_receipt.json")["runtime"]["inference_seconds"],
        "model_load_seconds": read_json(output / "raw" / "test" / "raw_receipt.json")["runtime"]["model_load_seconds"],
        "cuda_peak_allocated_mb": read_json(output / "raw" / "test" / "raw_receipt.json")["runtime"]["cuda_peak_allocated_mb"],
        "cuda_peak_reserved_mb": read_json(output / "raw" / "test" / "raw_receipt.json")["runtime"]["cuda_peak_reserved_mb"],
        "rss_mb": read_json(output / "raw" / "test" / "raw_receipt.json")["runtime"]["rss_mb"],
    }
    matrix = write_experiment_matrix(output, config, test_candidates, selected_rule, runtime)
    receipt = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "artifact_type": "v28r_external_test_gate",
        "status": "GO_TO_V28_A_PROFILE_SHADOW_PREP" if go else "V28R_RULE_FAMILY_NO_GO_WITH_COMPLETE_EVIDENCE",
        "decision": "GO_TO_V28_A_PROFILE_SHADOW_PREP" if go else "V28R_RULE_FAMILY_NO_GO_WITH_COMPLETE_EVIDENCE",
        "created_at": utc_now(),
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "formal_submission_modified": False,
        "test_accessed_once_after_dev_lock": True,
        "selected_rule": selected_rule,
        "selected_params": test_candidates[selected_rule],
        "selected_metrics": selected_metrics,
        "candidate_test_metrics": test_candidates,
        "gates": {**gates, "decision_gate": go},
        "isolation": isolation,
        "deterministic_check": {
            "raw_rerun": False,
            "evaluation_replay_twice": True,
            "exact": deterministic,
        },
        "inputs": {
            "selection_receipt": artifact(selection_path),
            "recipes": artifact(output / "recipes_test.jsonl", len(recipes)),
            "raw": raw_receipt["raw"],
            "raw_receipt": artifact(output / "raw" / "test" / "raw_receipt.json"),
        },
        "outputs": {
            "selected_rows": {"path": str(rows_path), "sha256": rows_sha, "rows": rows_count},
            "failure_samples": {"path": str(failure_path), "sha256": failure_sha, "rows": failure_count},
            "test_candidate_metrics": artifact(test_metrics_path),
            "pareto": artifact(pareto_path),
            "experiment_matrix": matrix,
        },
        "runtime": runtime,
        "fixed_inputs": fixed,
        "protected_files": protected_hashes(),
        "git": git_state(),
        "next_action": "Do not access Dataset A in this protocol stage; keep V5 unless a separately approved shadow protocol is created." if not go else "Prepare a separately frozen V28r A shadow; do not change formal submission automatically.",
    }
    report_path = write_final_report(output, receipt, pareto, selected_rows)
    receipt["outputs"]["final_report"] = artifact(report_path)
    write_json(receipt_path, receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))
    if not go:
        raise SystemExit(2)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze")
    sub.add_parser("materialize")
    sub.add_parser("smoke")
    for name in ("raw-dev", "raw-test"):
        command = sub.add_parser(name)
        command.add_argument("--batch-size", type=int, default=32)
    sub.add_parser("evaluate-dev")
    sub.add_parser("evaluate-test")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "freeze":
        freeze(args)
    elif args.command == "materialize":
        materialize(args)
    elif args.command == "smoke":
        run_smoke(args)
    elif args.command == "raw-dev":
        raw_split("dev", args)
    elif args.command == "evaluate-dev":
        evaluate_dev(args)
    elif args.command == "raw-test":
        raw_test(args)
    elif args.command == "evaluate-test":
        evaluate_test(args)
    else:
        raise RuntimeError(args.command)


if __name__ == "__main__":
    main()
