"""Freeze balanced, coverage-complete successor recipes for V30 P0b."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.v30_waketrack_p0b_recipes import fractional_value, rng_for


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = REPO_ROOT / "configs" / "v30_waketrack_p0b_mixture_protocol_v2.json"
ROLE_FIELDS = ("enrollment_archive_member", "target_archive_member", "interferer_archive_member")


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


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def stable_order(speakers: list[str], seed: str, split: str, condition: str) -> list[str]:
    values = list(speakers)
    rng_for(seed, split, condition, "speaker_order").shuffle(values)
    return values


def speaker_roles(order: list[str], index: int, condition: str) -> tuple[str, str, str | None]:
    count = len(order)
    position = index % count
    cycle = index // count
    first = order[position]
    shift_one = 1 + (cycle % (count - 1))
    second = order[(position + shift_one) % count]
    shift_two = 1 + ((cycle + count // 3) % (count - 1))
    if shift_two == shift_one:
        shift_two = 1 + (shift_two % (count - 1))
    third = order[(position + shift_two) % count]
    if condition == "clean_target_present":
        return first, first, None
    if condition in {"sequential_two_speaker", "partial_overlap", "strong_overlap"}:
        return first, first, second
    if condition == "target_absent":
        return first, first, second
    if condition == "wrong_enrollment":
        return second, first, third
    raise ValueError(condition)


def ranked_members(members: list[str], usage: Counter[str], seed: str, salt: str) -> list[str]:
    return sorted(
        members,
        key=lambda member: (
            usage[member],
            hashlib.sha256(f"{seed}:{salt}:{member}".encode("utf-8")).hexdigest(),
        ),
    )


def select_files(
    condition: str,
    enrolled: str,
    intended: str,
    third: str | None,
    members: dict[str, list[str]],
    usage: Counter[str],
    seed: str,
    recipe_id: str,
    seen_tuples: set[tuple[str | None, str | None, str | None]],
) -> tuple[str, str | None, str | None]:
    for attempt in range(128):
        enroll_ranked = ranked_members(members[enrolled], usage, seed, f"{recipe_id}:enroll:{attempt}")
        enrollment = enroll_ranked[attempt % min(len(enroll_ranked), 32)]
        target: str | None = None
        interferer: str | None = None
        if condition in {"clean_target_present", "sequential_two_speaker", "partial_overlap", "strong_overlap"}:
            target_ranked = [value for value in ranked_members(members[intended], usage, seed, f"{recipe_id}:target:{attempt}") if value != enrollment]
            target = target_ranked[attempt % min(len(target_ranked), 32)]
        elif condition == "wrong_enrollment":
            target_ranked = ranked_members(members[intended], usage, seed, f"{recipe_id}:target:{attempt}")
            target = target_ranked[attempt % min(len(target_ranked), 32)]
        if condition in {"sequential_two_speaker", "partial_overlap", "strong_overlap", "target_absent", "wrong_enrollment"}:
            assert third is not None
            interferer_ranked = ranked_members(members[third], usage, seed, f"{recipe_id}:interferer:{attempt}")
            interferer = interferer_ranked[attempt % min(len(interferer_ranked), 32)]
        candidate = (enrollment, target, interferer)
        if candidate not in seen_tuples and len({value for value in candidate if value}) == sum(value is not None for value in candidate):
            seen_tuples.add(candidate)
            for value in candidate:
                if value:
                    usage[value] += 1
            return candidate
    raise RuntimeError(f"cannot find unique balanced member tuple: {recipe_id}")


def build_recipe(
    protocol: dict[str, Any],
    split: str,
    condition: str,
    index: int,
    order: list[str],
    members: dict[str, list[str]],
    usage: Counter[str],
    seen_tuples: set[tuple[str | None, str | None, str | None]],
) -> dict[str, Any]:
    enrolled, intended, third = speaker_roles(order, index, condition)
    recipe_id = f"{split}_{condition}_{index:04d}"
    enrollment_file, target_file, interferer_file = select_files(
        condition, enrolled, intended, third, members, usage, protocol["seed"], recipe_id, seen_tuples
    )
    rng = rng_for(protocol["seed"], recipe_id, "mix")
    if condition == "clean_target_present":
        command_speakers = [intended]
        overlap = 0.0
        gap = 0.0
    elif condition == "sequential_two_speaker":
        assert third is not None
        command_speakers = [intended, third]
        overlap = 0.0
        gap = fractional_value(rng, protocol["mixing"]["sequential_gap_seconds_range"])
    elif condition in {"partial_overlap", "strong_overlap"}:
        assert third is not None
        command_speakers = [intended, third]
        key = "partial_overlap_fraction_range" if condition == "partial_overlap" else "strong_overlap_fraction_range"
        overlap = fractional_value(rng, protocol["mixing"][key])
        gap = 0.0
    elif condition == "target_absent":
        assert third is not None
        command_speakers = [third]
        overlap = 0.0
        gap = 0.0
    else:
        assert condition == "wrong_enrollment" and third is not None
        command_speakers = [intended, third]
        overlap = fractional_value(rng, protocol["mixing"]["partial_overlap_fraction_range"])
        gap = 0.0
    sir = protocol["mixing"]["sir_db_choices"]
    return {
        "recipe_id": recipe_id,
        "split": split,
        "condition": condition,
        "enrolled_speaker_id": enrolled,
        "intended_target_speaker_id": intended,
        "command_speaker_ids": command_speakers,
        "enrollment_archive_member": enrollment_file,
        "target_archive_member": target_file,
        "interferer_archive_member": interferer_file,
        "enrolled_speaker_present": enrolled in command_speakers,
        "sir_db": float(sir[rng.randrange(len(sir))]) if interferer_file else None,
        "overlap_fraction": overlap,
        "sequential_gap_seconds": gap,
        "sample_rate_hz": int(protocol["mixing"]["sample_rate_hz"]),
        "loudness_normalization": protocol["mixing"]["loudness_normalization"],
        "peak_limit": float(protocol["mixing"]["peak_limit"]),
        "materialization_status": "all_referenced_sources_hashed_and_materialized",
    }


def validate(
    rows: list[dict[str, Any]],
    protocol: dict[str, Any],
    source_rows: list[dict[str, Any]],
    split_speakers: dict[str, set[str]],
) -> dict[str, Any]:
    source = {row["archive_member"]: row for row in source_rows}
    expected_per_cell = int(protocol["recipes_per_condition_per_split"])
    counts = Counter((row["split"], row["condition"]) for row in rows)
    expected = Counter({(split, condition): expected_per_cell for split in split_speakers for condition in protocol["conditions"]})
    if counts != expected:
        raise RuntimeError("cell count mismatch")
    if len({row["recipe_id"] for row in rows}) != len(rows):
        raise RuntimeError("duplicate recipe id")
    global_usage: dict[str, Counter[str]] = defaultdict(Counter)
    cell_usage: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    tuple_seen: dict[tuple[str, str], set[tuple[str | None, str | None, str | None]]] = defaultdict(set)
    role_coverage: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    role_occurrences_by_speaker: Counter[tuple[str, str]] = Counter()
    for row in rows:
        split, condition = row["split"], row["condition"]
        allowed = split_speakers[split]
        if not set(row["command_speaker_ids"] + [row["enrolled_speaker_id"], row["intended_target_speaker_id"]]) <= allowed:
            raise RuntimeError(f"cross-split role: {row['recipe_id']}")
        expected_presence = row["enrolled_speaker_id"] in row["command_speaker_ids"]
        if row["enrolled_speaker_present"] is not expected_presence:
            raise RuntimeError(f"presence mismatch: {row['recipe_id']}")
        role_coverage[(split, condition, "enrolled")].add(row["enrolled_speaker_id"])
        role_coverage[(split, condition, "intended")].add(row["intended_target_speaker_id"])
        role_occurrences_by_speaker[(split, row["enrolled_speaker_id"])] += 1
        if row["target_archive_member"]:
            role_occurrences_by_speaker[(split, row["intended_target_speaker_id"])] += 1
        if row["interferer_archive_member"]:
            interferer_speaker = next(value for value in row["command_speaker_ids"] if value != row["intended_target_speaker_id"]) if condition != "target_absent" else row["command_speaker_ids"][0]
            role_coverage[(split, condition, "interferer")].add(interferer_speaker)
            role_occurrences_by_speaker[(split, interferer_speaker)] += 1
        values = tuple(row[field] for field in ROLE_FIELDS)
        key = (split, condition)
        if values in tuple_seen[key]:
            raise RuntimeError(f"duplicate exact member tuple: {row['recipe_id']}")
        tuple_seen[key].add(values)
        if len({value for value in values if value}) != sum(value is not None for value in values):
            raise RuntimeError(f"same member reused inside recipe: {row['recipe_id']}")
        role_speakers = {
            "enrollment_archive_member": row["enrolled_speaker_id"],
            "target_archive_member": row["intended_target_speaker_id"],
        }
        for field in ROLE_FIELDS:
            member = row[field]
            if not member:
                continue
            if member not in source or source[member]["split"] != split:
                raise RuntimeError(f"member missing or wrong split: {row['recipe_id']}:{field}")
            path_speaker = str(source[member]["speaker_id"])
            if field in role_speakers and path_speaker != role_speakers[field]:
                raise RuntimeError(f"member role speaker mismatch: {row['recipe_id']}:{field}")
            if field == "interferer_archive_member" and path_speaker not in row["command_speaker_ids"]:
                raise RuntimeError(f"interferer path speaker mismatch: {row['recipe_id']}")
            global_usage[split][member] += 1
            cell_usage[key][member] += 1
    for (split, condition, role), covered in role_coverage.items():
        if covered != split_speakers[split]:
            missing = sorted(split_speakers[split] - covered, key=int)
            raise RuntimeError(f"role coverage missing {split}/{condition}/{role}: {missing}")
    per_cell_limit = int(protocol["assignment"]["per_cell_member_reuse_max"])
    if max(max(counter.values()) for counter in cell_usage.values()) > per_cell_limit:
        raise RuntimeError("per-cell member reuse cap exceeded")
    available_by_speaker = Counter((row["split"], str(row["speaker_id"])) for row in source_rows)
    slack = int(protocol["assignment"]["per_speaker_global_reuse_slack_above_theoretical_minimum"])
    speaker_max_usage: dict[str, int] = {}
    for split, counter in global_usage.items():
        by_speaker: dict[str, list[int]] = defaultdict(list)
        for member, count in counter.items():
            by_speaker[str(source[member]["speaker_id"])].append(count)
        for speaker, values in by_speaker.items():
            theoretical = math.ceil(role_occurrences_by_speaker[(split, speaker)] / available_by_speaker[(split, speaker)])
            if max(values) > theoretical + slack:
                raise RuntimeError(f"speaker file reuse imbalance: {split}/{speaker}: {max(values)} > {theoretical}+{slack}")
            speaker_max_usage[f"{split}:{speaker}"] = max(values)
    return {
        "recipe_count": len(rows),
        "unique_recipe_ids": len(rows),
        "cell_count": len(counts),
        "each_cell_count": expected_per_cell,
        "role_coverage_failures": 0,
        "exact_tuple_duplicates": 0,
        "cross_split_member_errors": 0,
        "path_role_binding_errors": 0,
        "maximum_per_cell_member_reuse": max(max(counter.values()) for counter in cell_usage.values()),
        "maximum_global_member_reuse": {split: max(counter.values()) for split, counter in global_usage.items()},
        "maximum_speaker_balanced_reuse": max(speaker_max_usage.values()),
    }


def run(protocol_path: Path) -> dict[str, Any]:
    protocol_path = protocol_path.resolve()
    protocol = read_json(protocol_path)
    audit_path = (REPO_ROOT / protocol["supersedes"]["audit_no_go"]).resolve()
    split_path = (REPO_ROOT / protocol["parents"]["speaker_split_manifest"]).resolve()
    source_path = Path(protocol["parents"]["materialized_source_manifest"]).resolve()
    for path, expected in {
        audit_path: protocol["supersedes"]["audit_no_go_sha256"],
        split_path: protocol["parents"]["speaker_split_manifest_sha256"],
        source_path: protocol["parents"]["materialized_source_manifest_sha256"],
    }.items():
        actual = sha256_file(path)
        if actual != expected:
            raise RuntimeError(f"parent hash mismatch: {path}: {actual} != {expected}")
    split_manifest = read_json(split_path)
    source_rows = read_jsonl(source_path)
    split_speakers = {split: {str(row["speaker_id"]) for row in values} for split, values in split_manifest["splits"].items()}
    members: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for row in source_rows:
        members[row["split"]][str(row["speaker_id"])].append(row["archive_member"])
    for split in members:
        for speaker in members[split]:
            members[split][speaker].sort()
    output_root = (REPO_ROOT / protocol["output"]["root"]).resolve()
    recipe_path = output_root / protocol["output"]["recipes"]
    receipt_path = output_root / protocol["output"]["receipt"]
    if recipe_path.exists() or receipt_path.exists():
        raise FileExistsError("balanced successor outputs exist; refusing overwrite")
    output_root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    usage: Counter[str] = Counter()
    for split in sorted(split_speakers):
        if set(members[split]) != split_speakers[split]:
            raise RuntimeError(f"materialized speakers incomplete: {split}")
        for condition in protocol["conditions"]:
            order = stable_order(sorted(split_speakers[split], key=int), protocol["seed"], split, condition)
            seen: set[tuple[str | None, str | None, str | None]] = set()
            for index in range(int(protocol["recipes_per_condition_per_split"])):
                rows.append(build_recipe(protocol, split, condition, index, order, members[split], usage, seen))
    validation = validate(rows, protocol, source_rows, split_speakers)
    temporary = recipe_path.with_name(recipe_path.name + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(temporary, recipe_path)
    receipt = {
        "schema_version": 1,
        "artifact_type": "V30_P0B_BALANCED_RECIPE_FREEZE_RECEIPT",
        "protocol_id": protocol["protocol_id"],
        "created_at": utc_now(),
        "status": "V30_P0B_BALANCED_MIXTURE_RECIPES_FROZEN",
        "decision": "GO_TO_TRAIN_DEV_EMBEDDING_AND_TRACK_HEAD_TRAINING",
        "superseded_v1_audit_no_go_sha256": sha256_file(audit_path),
        "dataset_a_audio_passes": 0,
        "dataset_a_label_joins": 0,
        "evaluation_audio_decodes": 0,
        "model_loaded": False,
        "protocol_sha256": sha256_file(protocol_path),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "source_manifest_sha256": sha256_file(source_path),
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
