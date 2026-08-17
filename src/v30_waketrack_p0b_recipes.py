"""Freeze deterministic P0b mixture recipes from the capacity split."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = REPO_ROOT / "configs" / "v30_waketrack_p0b_mixture_protocol.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def rng_for(seed: str, *parts: object) -> random.Random:
    payload = ":".join([seed, *(str(value) for value in parts)])
    integer = int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16], 16)
    return random.Random(integer)


def choose_distinct_speakers(
    speakers: list[str], count: int, seed: str, *parts: object
) -> list[str]:
    if len(speakers) < count:
        raise ValueError(f"need {count} distinct speakers, found {len(speakers)}")
    values = list(speakers)
    rng_for(seed, *parts).shuffle(values)
    return values[:count]


def choose_member(
    members: list[str], seed: str, split: str, condition: str, index: int, role: str
) -> str:
    if not members:
        raise ValueError("speaker has no archive members")
    rng = rng_for(seed, split, condition, index, role)
    return members[rng.randrange(len(members))]


def choose_different_member(
    members: list[str], excluded: str, seed: str, *parts: object
) -> str:
    available = [value for value in members if value != excluded]
    if not available:
        raise ValueError("speaker needs two distinct utterances")
    rng = rng_for(seed, *parts)
    return available[rng.randrange(len(available))]


def fractional_value(rng: random.Random, bounds: list[float]) -> float:
    low, high = (float(bounds[0]), float(bounds[1]))
    return low + (high - low) * rng.random()


def build_recipe(
    protocol: dict[str, Any],
    split: str,
    condition: str,
    index: int,
    speaker_members: dict[str, list[str]],
) -> dict[str, Any]:
    seed = str(protocol["seed"])
    speakers = sorted(speaker_members, key=int)
    selected = choose_distinct_speakers(speakers, 3, seed, split, condition, index)
    first, second, third = selected
    rng = rng_for(seed, split, condition, index, "mix")
    target: str | None = None
    interferer: str | None = None
    if condition == "clean_target_present":
        enrolled = intended = first
        command_speakers = [first]
        target = choose_member(speaker_members[first], seed, split, condition, index, "target")
        enrollment = choose_different_member(
            speaker_members[first], target, seed, split, condition, index, "enrollment"
        )
        overlap_fraction = 0.0
        sequential_gap_seconds = 0.0
    elif condition in {"sequential_two_speaker", "partial_overlap", "strong_overlap"}:
        enrolled = intended = first
        command_speakers = [first, second]
        target = choose_member(speaker_members[first], seed, split, condition, index, "target")
        enrollment = choose_different_member(
            speaker_members[first], target, seed, split, condition, index, "enrollment"
        )
        interferer = choose_member(
            speaker_members[second], seed, split, condition, index, "interferer"
        )
        if condition == "sequential_two_speaker":
            overlap_fraction = 0.0
            sequential_gap_seconds = fractional_value(
                rng, protocol["mixing"]["sequential_gap_seconds_range"]
            )
        elif condition == "partial_overlap":
            overlap_fraction = fractional_value(
                rng, protocol["mixing"]["partial_overlap_fraction_range"]
            )
            sequential_gap_seconds = 0.0
        else:
            overlap_fraction = fractional_value(
                rng, protocol["mixing"]["strong_overlap_fraction_range"]
            )
            sequential_gap_seconds = 0.0
    elif condition == "target_absent":
        enrolled = intended = first
        command_speakers = [second]
        enrollment = choose_member(
            speaker_members[first], seed, split, condition, index, "enrollment"
        )
        interferer = choose_member(
            speaker_members[second], seed, split, condition, index, "command_only"
        )
        overlap_fraction = 0.0
        sequential_gap_seconds = 0.0
    elif condition == "wrong_enrollment":
        intended, enrolled = first, second
        command_speakers = [first, third]
        enrollment = choose_member(
            speaker_members[second], seed, split, condition, index, "wrong_enrollment"
        )
        target = choose_member(
            speaker_members[first], seed, split, condition, index, "intended_target"
        )
        interferer = choose_member(
            speaker_members[third], seed, split, condition, index, "interferer"
        )
        overlap_fraction = fractional_value(
            rng, protocol["mixing"]["partial_overlap_fraction_range"]
        )
        sequential_gap_seconds = 0.0
    else:
        raise ValueError(f"unsupported condition: {condition}")

    present = enrolled in command_speakers
    sir_choices = [float(value) for value in protocol["mixing"]["sir_db_choices"]]
    return {
        "recipe_id": f"{split}_{condition}_{index:04d}",
        "split": split,
        "condition": condition,
        "enrolled_speaker_id": enrolled,
        "intended_target_speaker_id": intended,
        "command_speaker_ids": command_speakers,
        "enrollment_archive_member": enrollment,
        "target_archive_member": target,
        "interferer_archive_member": interferer,
        "enrolled_speaker_present": present,
        "sir_db": sir_choices[rng.randrange(len(sir_choices))] if interferer else None,
        "overlap_fraction": overlap_fraction,
        "sequential_gap_seconds": sequential_gap_seconds,
        "sample_rate_hz": int(protocol["mixing"]["sample_rate_hz"]),
        "loudness_normalization": protocol["mixing"]["loudness_normalization"],
        "peak_limit": float(protocol["mixing"]["peak_limit"]),
        "materialization_status": "archive_members_frozen_audio_not_extracted",
    }


def validate_recipes(
    recipes: list[dict[str, Any]], protocol: dict[str, Any], split_manifest: dict[str, Any]
) -> dict[str, Any]:
    expected_per_cell = int(protocol["recipes_per_condition_per_split"])
    counts = Counter((row["split"], row["condition"]) for row in recipes)
    expected = {
        (split, condition): expected_per_cell
        for split in split_manifest["splits"]
        for condition in protocol["conditions"]
    }
    if counts != Counter(expected):
        raise RuntimeError(f"condition count mismatch: {counts} != {expected}")
    recipe_ids = [row["recipe_id"] for row in recipes]
    if len(set(recipe_ids)) != len(recipe_ids):
        raise RuntimeError("duplicate recipe ids")

    split_speakers = {
        split: {row["speaker_id"] for row in rows}
        for split, rows in split_manifest["splits"].items()
    }
    role_errors: list[str] = []
    for row in recipes:
        allowed = split_speakers[row["split"]]
        role_speakers = {
            row["enrolled_speaker_id"],
            row["intended_target_speaker_id"],
            *row["command_speaker_ids"],
        }
        if not role_speakers <= allowed:
            role_errors.append(row["recipe_id"] + ":cross_split_speaker")
        expected_presence = row["enrolled_speaker_id"] in row["command_speaker_ids"]
        if row["enrolled_speaker_present"] is not expected_presence:
            role_errors.append(row["recipe_id"] + ":presence_label")
        if row["condition"] == "wrong_enrollment":
            if row["enrolled_speaker_id"] in row["command_speaker_ids"]:
                role_errors.append(row["recipe_id"] + ":wrong_enrollment_present")
            if row["intended_target_speaker_id"] not in row["command_speaker_ids"]:
                role_errors.append(row["recipe_id"] + ":intended_target_missing")
            if len(set(row["command_speaker_ids"] + [row["enrolled_speaker_id"]])) != 3:
                role_errors.append(row["recipe_id"] + ":wrong_roles_not_distinct")
        if row["condition"] == "target_absent" and row["enrolled_speaker_present"]:
            role_errors.append(row["recipe_id"] + ":target_absent_present")
    if role_errors:
        raise RuntimeError(f"role validation failed: {role_errors[:10]}")
    return {
        "recipe_count": len(recipes),
        "unique_recipe_ids": len(set(recipe_ids)),
        "condition_counts": {
            f"{split}:{condition}": count
            for (split, condition), count in sorted(counts.items())
        },
        "role_error_count": 0,
    }


def run(protocol_path: Path) -> dict[str, Any]:
    protocol_path = protocol_path.resolve()
    protocol = read_json(protocol_path)
    capacity_path = (REPO_ROOT / protocol["parent"]["capacity_receipt"]).resolve()
    split_path = (REPO_ROOT / protocol["parent"]["speaker_split_manifest"]).resolve()
    if sha256_file(capacity_path) != protocol["parent"]["capacity_receipt_sha256"]:
        raise RuntimeError("capacity receipt SHA256 mismatch")
    if sha256_file(split_path) != protocol["parent"]["speaker_split_manifest_sha256"]:
        raise RuntimeError("speaker split manifest SHA256 mismatch")
    capacity = read_json(capacity_path)
    if capacity.get("status") != "V30_P0B_DATA_CAPACITY_PASS":
        raise RuntimeError("capacity receipt is not a pass")
    split_manifest = read_json(split_path)

    output_root = (REPO_ROOT / protocol["output"]["root"]).resolve()
    recipe_path = output_root / protocol["output"]["recipes"]
    receipt_path = output_root / protocol["output"]["receipt"]
    if recipe_path.exists() or receipt_path.exists():
        raise FileExistsError("recipe freeze output exists; refusing to overwrite")
    output_root.mkdir(parents=True, exist_ok=True)

    recipes: list[dict[str, Any]] = []
    for split, speaker_rows in split_manifest["splits"].items():
        speaker_members = {
            row["speaker_id"]: list(row["archive_members"]) for row in speaker_rows
        }
        for condition in protocol["conditions"]:
            for index in range(int(protocol["recipes_per_condition_per_split"])):
                recipes.append(
                    build_recipe(protocol, split, condition, index, speaker_members)
                )
    validation = validate_recipes(recipes, protocol, split_manifest)
    temporary = recipe_path.with_name(recipe_path.name + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in recipes:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(temporary, recipe_path)
    receipt = {
        "schema_version": 1,
        "artifact_type": "V30_P0B_RECIPE_FREEZE_RECEIPT",
        "protocol_id": protocol["protocol_id"],
        "created_at": utc_now(),
        "status": "V30_P0B_MIXTURE_RECIPES_FROZEN",
        "decision": "GO_TO_REFERENCED_AUDIO_MATERIALIZATION_ONLY",
        "dataset_a_audio_passes": 0,
        "dataset_a_label_joins": 0,
        "audio_extracted": False,
        "audio_decoded": False,
        "model_loaded": False,
        "protocol_sha256": sha256_file(protocol_path),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "capacity_receipt_sha256": sha256_file(capacity_path),
        "speaker_split_manifest_sha256": sha256_file(split_path),
        "recipes": {"path": str(recipe_path), "sha256": sha256_file(recipe_path)},
        "validation": validation,
        "authorization": protocol["authorization_if_pass"],
    }
    atomic_write_json(receipt_path, receipt)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    args = parser.parse_args()
    print(json.dumps(run(args.protocol), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
