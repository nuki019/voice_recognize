"""Freeze the V25b v0.2 label overlay and successor mixture recipes.

This module has no PyTorch or model import.  It is intentionally run before
any v0.1c/v0.2 checkpoint is loaded against successor audio.  It only reads
the frozen Phase 1R audit, the frozen successor archive/manifest, and the
Phase 0 train-only noise/RIR file lists.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
import shutil
import tarfile
from typing import Any, Iterable


PHASE0_SPLIT_MANIFEST = "configs/v25b_phase0_speaker_split_manifest.json"
PHASE0_CONFIG = "configs/v25b_phase0_experiment.json"
PHASE2_CONFIG = "configs/v25b_phase2_v02_experiment.json"
DEFAULT_EXTERNAL_ROOT = Path(r"D:\XH-202615_V25b_external_data\phase1")
DEFAULT_PHASE1R_ROOT = Path(r"D:\XH-202615_V25b_external_data\phase1r")
DEFAULT_SUCCESSOR_ROOT = Path(r"D:\XH-202615_V25b_successor_holdout")
SUCCESSOR_DATASET_ID = "librispeech_slr12_train_clean_100"
ARCHIVE_PREFIX = "LibriSpeech/train-clean-100/"
EXPECTED_PATCH_COUNT = 57
EXPECTED_SUCCESSOR_ARCHIVE_SHA256 = (
    "D4DDD1D5A6AB303066F14971D768EE43278A5F2A0AA43DC716B0E64ECBBBF6E2"
)
SUCCESSOR_CONDITIONS = (
    "target_only",
    "non_target_only",
    "noise_only",
    "target_plus_non_target",
    "target_plus_noise",
    "target_plus_non_target_plus_noise",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, value: Any) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def stable_int(*parts: object) -> int:
    payload = ":".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big", signed=False)


def as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes"}


def safe_relative(path: str) -> Path:
    relative = PurePosixPath(path.replace("\\", "/"))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"unsafe relative path: {path}")
    return Path(*relative.parts)


def canonical_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            line = json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
            handle.write(line)
            digest.update(line.encode("utf-8"))
    return digest.hexdigest().upper()


def recipe_map(recipe_paths: Iterable[Path]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for path in recipe_paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            recipe_id = str(row["recipe_id"])
            if recipe_id in result:
                raise ValueError(f"duplicate recipe id: {recipe_id}")
            result[recipe_id] = row
    return result


def build_label_patch(
    audit_csv: Path,
    train_recipe: Path,
    dev_recipe: Path,
    output: Path,
) -> dict[str, Any]:
    source_sha256 = sha256_file(audit_csv)
    recipes = recipe_map((train_recipe, dev_recipe))
    rows: list[dict[str, Any]] = []
    with audit_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        for audit in csv.DictReader(handle):
            if not as_bool(audit.get("target_presence_mismatch")):
                continue
            recipe_id = str(audit["recipe_id"])
            recipe = recipes.get(recipe_id)
            if recipe is None:
                raise ValueError(f"patch recipe is not in train/dev recipes: {recipe_id}")
            if not as_bool(audit.get("target_field_present")):
                raise ValueError(f"patch row is not target-present: {recipe_id}")
            if as_bool(audit.get("label_target_present")):
                raise ValueError(f"patch row is already target-present: {recipe_id}")
            target = recipe.get("target") or recipe.get("enrollment")
            rows.append(
                {
                    "recipe_id": recipe_id,
                    "split": str(audit["split"]),
                    "condition": str(audit["condition"]),
                    "target_speaker_id": str(target["speaker_id"]),
                    "original_target_field_present": True,
                    "original_label_target_present": False,
                    "patched_target_present": True,
                    "frame_labels_unchanged": True,
                    "reason": "phase1r target-present semantic mismatch; energy frame labels retained",
                    "source_label_alignment_sha256": source_sha256,
                }
            )
    rows.sort(key=lambda row: str(row["recipe_id"]))
    if len(rows) != EXPECTED_PATCH_COUNT:
        raise RuntimeError(f"expected exactly {EXPECTED_PATCH_COUNT} label patches, got {len(rows)}")
    if len({row["recipe_id"] for row in rows}) != len(rows):
        raise RuntimeError("label patch recipe IDs are not unique")
    if {row["split"] for row in rows} - {"train", "dev"}:
        raise RuntimeError("label patch contains a split outside train/dev")
    payload = {
        "schema_version": 1,
        "protocol_id": "XH-202615-V25b-Phase2-v0.2",
        "artifact_type": "target_present_semantic_label_overlay",
        "status": "FROZEN_57_ROW_PATCH",
        "created_at": utc_now(),
        "source": {
            "audit_csv": str(audit_csv),
            "audit_csv_sha256": source_sha256,
            "train_recipe": str(train_recipe),
            "train_recipe_sha256": sha256_file(train_recipe),
            "dev_recipe": str(dev_recipe),
            "dev_recipe_sha256": sha256_file(dev_recipe),
        },
        "rule": {
            "selector": "target_presence_mismatch == True",
            "expected_count": EXPECTED_PATCH_COUNT,
            "patched_field": "target_present",
            "frame_labels_changed": False,
            "source_audio_changed": False,
        },
        "patch_count": len(rows),
        "rows": rows,
    }
    write_json(output, payload)
    payload["canonical_content_sha256"] = sha256_file(output)
    write_json(output, payload)
    return payload


def load_successor_rows(successor_root: Path) -> list[dict[str, Any]]:
    path = successor_root / "source_file_manifest.jsonl"
    if not path.is_file():
        raise FileNotFoundError(path)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise RuntimeError("successor source manifest is empty")
    speakers = {str(row["speaker_id"]) for row in rows}
    if len(speakers) != 32 or len(rows) != 3613:
        raise RuntimeError(f"unexpected successor holdout size: speakers={len(speakers)} audio={len(rows)}")
    return rows


def verify_archive(archive_path: Path, expected_sha256: str) -> None:
    if not archive_path.is_file():
        raise FileNotFoundError(archive_path)
    actual = sha256_file(archive_path)
    if actual != expected_sha256:
        raise RuntimeError(f"successor archive SHA256 mismatch: {actual} != {expected_sha256}")


def extract_successor_audio(
    archive_path: Path,
    source_rows: list[dict[str, Any]],
    output_root: Path,
) -> dict[str, Any]:
    selected_names = {str(row["archive_member"]): int(row["member_bytes"]) for row in source_rows}
    output_audio_root = output_root / "source_audio" / SUCCESSOR_DATASET_ID
    expected_bytes = sum(selected_names.values())
    usage = shutil.disk_usage(output_root.anchor or str(output_root))
    if usage.free < expected_bytes:
        raise RuntimeError(f"insufficient free space for successor extraction: {usage.free} < {expected_bytes}")
    extracted = 0
    extracted_bytes = 0
    seen: set[str] = set()
    # gzip tar is not randomly seekable.  Iterate once so extracting 3613
    # selected members does not restart decompression for every file.
    with tarfile.open(archive_path, mode="r:gz") as archive:
        for member in archive:
            member_name = member.name.replace("\\", "/")
            if member_name not in selected_names:
                continue
            if not member.isfile() or not member_name.startswith(ARCHIVE_PREFIX):
                raise RuntimeError(f"unexpected successor archive member: {member_name}")
            relative = member_name[len(ARCHIVE_PREFIX) :]
            target = output_audio_root / safe_relative(relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.is_file() and target.stat().st_size == int(member.size):
                extracted += 1
                extracted_bytes += int(member.size)
                seen.add(member_name)
                continue
            stream = archive.extractfile(member)
            if stream is None:
                raise RuntimeError(f"cannot extract successor member: {member_name}")
            with stream, target.open("wb") as handle:
                shutil.copyfileobj(stream, handle, length=4 * 1024 * 1024)
            if target.stat().st_size != int(member.size):
                raise RuntimeError(f"extracted size mismatch: {member_name}")
            extracted += 1
            extracted_bytes += int(member.size)
            seen.add(member_name)
    if seen != set(selected_names):
        raise RuntimeError("successor extracted member set mismatch")
    return {
        "archive_path": str(archive_path),
        "archive_sha256": EXPECTED_SUCCESSOR_ARCHIVE_SHA256,
        "selected_member_count": len(selected_names),
        "selected_member_bytes": expected_bytes,
        "extracted_member_count": extracted,
        "extracted_bytes": extracted_bytes,
        "source_audio_root": str(output_audio_root),
        "mixture_waveforms_written": False,
    }


def phase0_train_noise_rir_paths(split_manifest: dict[str, Any]) -> tuple[list[str], list[str]]:
    noise: list[str] = []
    rir: list[str] = []
    for source in split_manifest.get("source_manifests", []):
        dataset_id = str(source.get("dataset_id"))
        files = source.get("files", {}).get("train", [])
        if dataset_id == "musan_slr17":
            noise.extend(str(value) for value in files)
        elif dataset_id == "rirs_noises_slr28":
            rir.extend(str(value) for value in files)
    if not noise or not rir:
        raise RuntimeError("Phase 0 train-only noise/RIR file lists are incomplete")
    return sorted(noise), sorted(rir)


def _payload(row: dict[str, Any], relative_path: str) -> dict[str, str]:
    return {
        "dataset_id": SUCCESSOR_DATASET_ID,
        "speaker_id": str(row["speaker_id"]),
        "utterance_id": str(row["utterance_id"]),
        "path": relative_path,
    }


def generate_successor_recipes(
    source_rows: list[dict[str, Any]],
    noise_paths: list[str],
    rir_paths: list[str],
    phase0_config: dict[str, Any],
    count_per_condition: int,
    recipe_seed_base: str,
) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in source_rows:
        groups.setdefault(str(row["speaker_id"]), []).append(row)
    for rows in groups.values():
        rows.sort(key=lambda row: str(row["archive_member"]))
    speakers = sorted(groups, key=lambda value: int(value))
    protocol = phase0_config["synthetic_mixture"]
    duration_choices = [float(value) for value in protocol["target_command_duration_s"]]
    enrollment_choices = [float(value) for value in protocol["enrollment_duration_s"]]
    overlap_choices = [int(value) for value in protocol["overlap_percent"]]
    snr_choices = [float(value) for value in protocol["snr_db"]]
    sir_choices = [float(value) for value in protocol["sir_db"]]
    rir_probability = [float(value) for value in protocol["rir_probability"]]
    recipes: list[dict[str, Any]] = []
    for condition in SUCCESSOR_CONDITIONS:
        for ordinal in range(count_per_condition):
            seed = stable_int(recipe_seed_base, condition, ordinal)
            target_present = condition in {
                "target_only",
                "target_plus_non_target",
                "target_plus_noise",
                "target_plus_non_target_plus_noise",
            }
            target_speaker_index = seed % len(speakers)
            target_speaker = speakers[target_speaker_index]
            target_records = groups[target_speaker]
            enrollment_index = stable_int(seed, "enrollment") % len(target_records)
            target_index = (enrollment_index + 1 + stable_int(seed, "target") % (len(target_records) - 1)) % len(target_records)
            if target_index == enrollment_index:
                target_index = (target_index + 1) % len(target_records)
            enrollment_row = target_records[enrollment_index]
            target_row = target_records[target_index]

            non_target_payload = None
            non_target_row = None
            if "non_target" in condition:
                non_index = stable_int(seed, "non_target") % (len(speakers) - 1)
                if non_index >= target_speaker_index:
                    non_index += 1
                non_target_speaker = speakers[non_index]
                non_target_records = groups[non_target_speaker]
                non_target_row = non_target_records[stable_int(seed, "non_target_utterance") % len(non_target_records)]
                non_target_payload = _payload(
                    non_target_row,
                    str(non_target_row["archive_member"])[len(ARCHIVE_PREFIX) :],
                )

            target_payload = (
                _payload(target_row, str(target_row["archive_member"])[len(ARCHIVE_PREFIX) :])
                if target_present
                else None
            )
            duration_s = duration_choices[stable_int(seed, "duration") % len(duration_choices)]
            enrollment_duration_s = enrollment_choices[
                stable_int(seed, "enrollment_duration") % len(enrollment_choices)
            ]
            overlap = (
                overlap_choices[stable_int(seed, "overlap") % len(overlap_choices)]
                if non_target_payload is not None and target_present
                else 0
            )
            noise_payload = None
            if "noise" in condition:
                noise_path = noise_paths[stable_int(seed, "noise") % len(noise_paths)]
                noise_payload = {"dataset_id": "musan_slr17", "path": noise_path}
            use_rir = stable_int(seed, "use_rir") % 2 == 0
            rir_payload = (
                {
                    "dataset_id": "rirs_noises_slr28",
                    "path": rir_paths[stable_int(seed, "rir") % len(rir_paths)],
                }
                if use_rir
                else None
            )
            snr_db = (
                snr_choices[stable_int(seed, "snr") % len(snr_choices)]
                if noise_payload is not None and target_present
                else None
            )
            sir_db = (
                sir_choices[stable_int(seed, "sir") % len(sir_choices)]
                if non_target_payload is not None and target_present
                else None
            )
            recipe = {
                "schema_version": 1,
                "recipe_id": f"successor_{len(recipes):07d}_{condition}",
                "split": "successor_holdout",
                "condition": condition,
                "recipe_seed": int(seed),
                "base_seed": recipe_seed_base,
                "enrollment": _payload(
                    enrollment_row,
                    str(enrollment_row["archive_member"])[len(ARCHIVE_PREFIX) :],
                ),
                "target": target_payload,
                "non_target": non_target_payload,
                "noise": noise_payload,
                "rir": rir_payload,
                "enrollment_noise": None,
                "target_duration_s": float(duration_s),
                "enrollment_duration_s": float(enrollment_duration_s),
                "target_start_s": 0.0,
                "non_target_start_s": (
                    round(float(duration_s) * (1.0 - overlap / 100.0), 6)
                    if non_target_payload is not None
                    else None
                ),
                "overlap_percent": int(overlap),
                "snr_db": snr_db,
                "sir_db": sir_db,
                "rir_probability": rir_probability[stable_int(seed, "rir_probability") % len(rir_probability)],
                "enrollment_noise_snr_db": None,
                "label_method": "energy_v1_target_priority_with_semantic_recipe_presence",
                "semantic_target_present": bool(target_present),
            }
            recipes.append(recipe)
    return recipes


def freeze_successor_recipes(
    successor_root: Path,
    phase1_root: Path,
    phase0_manifest_path: Path,
    phase0_config_path: Path,
    output_root: Path,
    count_per_condition: int,
    recipe_seed_base: str,
) -> dict[str, Any]:
    holdout_manifest = read_json(successor_root / "successor_holdout_manifest.json")
    if holdout_manifest.get("status") != "FROZEN_UNUSED_SUCCESSOR_HOLDOUT":
        raise RuntimeError("successor holdout manifest is not frozen")
    if holdout_manifest["source"]["archive_sha256"] != EXPECTED_SUCCESSOR_ARCHIVE_SHA256:
        raise RuntimeError("successor holdout archive hash in manifest is not the frozen hash")
    archive_path = Path(holdout_manifest["source"]["archive_path"]).resolve()
    verify_archive(archive_path, EXPECTED_SUCCESSOR_ARCHIVE_SHA256)
    source_rows = load_successor_rows(successor_root)
    output_root.mkdir(parents=True, exist_ok=True)
    extraction = extract_successor_audio(archive_path, source_rows, output_root)
    split_manifest = read_json(phase0_manifest_path)
    phase0_config = read_json(phase0_config_path)
    noise_paths, rir_paths = phase0_train_noise_rir_paths(split_manifest)
    recipes = generate_successor_recipes(
        source_rows,
        noise_paths,
        rir_paths,
        phase0_config,
        count_per_condition,
        recipe_seed_base,
    )
    if len(recipes) != count_per_condition * len(SUCCESSOR_CONDITIONS):
        raise RuntimeError("successor recipe count mismatch")
    recipe_path = output_root / "successor_mixture_recipes.jsonl"
    recipe_sha256 = canonical_jsonl(recipe_path, recipes)
    receipt = {
        "schema_version": 1,
        "protocol_id": "XH-202615-V25b-Phase2-v0.2",
        "artifact_type": "successor_mixture_recipe_freeze",
        "status": "FROZEN_SUCCESSOR_MIXTURE_RECIPES",
        "created_at": utc_now(),
        "model_access_before_freeze": {
            "pvad_checkpoint_loaded": False,
            "campp_model_loaded": False,
            "src_infer_imported": False,
            "dataset_a_accessed": False,
        },
        "source": {
            "holdout_manifest": str(successor_root / "successor_holdout_manifest.json"),
            "holdout_manifest_sha256": sha256_file(successor_root / "successor_holdout_manifest.json"),
            "source_file_manifest": str(successor_root / "source_file_manifest.jsonl"),
            "source_file_manifest_sha256": sha256_file(successor_root / "source_file_manifest.jsonl"),
            "archive_path": str(archive_path),
            "archive_sha256": EXPECTED_SUCCESSOR_ARCHIVE_SHA256,
            "phase0_split_manifest": str(phase0_manifest_path),
            "phase0_split_manifest_sha256": sha256_file(phase0_manifest_path),
            "phase0_config": str(phase0_config_path),
            "phase0_config_sha256": sha256_file(phase0_config_path),
            "phase1_root": str(phase1_root),
            "phase1_train_recipe_read_for_noise_rir": False,
            "phase1_test_recipe_read": False,
        },
        "recipe_protocol": {
            "conditions": list(SUCCESSOR_CONDITIONS),
            "count_per_condition": count_per_condition,
            "recipe_count": len(recipes),
            "recipe_seed_base": recipe_seed_base,
            "speaker_source": "frozen successor holdout speakers",
            "noise_and_rir_source": "Phase 0 train-only file lists",
            "mixture_waveforms_written": False,
        },
        "extraction": extraction,
        "recipes": {
            "path": str(recipe_path),
            "sha256": recipe_sha256,
        },
    }
    receipt_path = output_root / "successor_recipe_freeze_receipt.json"
    if receipt_path.is_file():
        existing = read_json(receipt_path)
        if existing.get("recipes", {}).get("sha256") != recipe_sha256:
            raise RuntimeError("existing successor recipe receipt differs; refusing to overwrite frozen recipes")
    write_json(receipt_path, receipt)
    receipt_sha256 = sha256_file(receipt_path)
    (output_root / "successor_recipe_freeze_receipt.sha256").write_text(
        f"{receipt_sha256} *{receipt_path.name}\n",
        encoding="ascii",
    )
    return receipt


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    patch = subparsers.add_parser("build-label-patch")
    patch.add_argument("--audit-csv", default=str(DEFAULT_PHASE1R_ROOT / "label_alignment.csv"))
    patch.add_argument("--train-recipe", default=str(DEFAULT_EXTERNAL_ROOT / "recipes" / "train.jsonl"))
    patch.add_argument("--dev-recipe", default=str(DEFAULT_EXTERNAL_ROOT / "recipes" / "dev.jsonl"))
    patch.add_argument("--output", default="configs/v25b_phase2_label_patch_manifest.json")

    successor = subparsers.add_parser("freeze-successor-recipes")
    successor.add_argument("--successor-root", default=str(DEFAULT_SUCCESSOR_ROOT))
    successor.add_argument("--phase1-root", default=str(DEFAULT_EXTERNAL_ROOT))
    successor.add_argument("--phase0-manifest", default=PHASE0_SPLIT_MANIFEST)
    successor.add_argument("--phase0-config", default=PHASE0_CONFIG)
    successor.add_argument("--output-root", default=str(DEFAULT_SUCCESSOR_ROOT / "phase2"))
    successor.add_argument("--count-per-condition", type=int, default=256)
    successor.add_argument(
        "--recipe-seed-base",
        default="XH-202615-V25b-successor-recipes-20260809",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "build-label-patch":
        result = build_label_patch(
            Path(args.audit_csv),
            Path(args.train_recipe),
            Path(args.dev_recipe),
            Path(args.output),
        )
    else:
        result = freeze_successor_recipes(
            Path(args.successor_root),
            Path(args.phase1_root),
            Path(args.phase0_manifest),
            Path(args.phase0_config),
            Path(args.output_root),
            int(args.count_per_condition),
            str(args.recipe_seed_base),
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
