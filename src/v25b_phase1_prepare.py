"""Prepare immutable external source audio, recipes, and train-only normalizer.

The script extracts only official source members into the independent V25b
external-data directory.  It never reads Dataset A and never writes mixture
waveforms.  Mixtures are rendered in memory later from the JSONL recipes.
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
from typing import Any, Iterable
import zipfile

from .v25b_phase1_data import AudioStore
from .v25b_phase1_data import SourceCatalog
from .v25b_phase1_data import compute_train_normalizer
from .v25b_phase1_data import generate_recipes
from .v25b_phase1_data import read_json
from .v25b_phase1_data import sha256_file
from .v25b_phase1_data import write_json
from .v25b_phase1_data import write_recipes


DEFAULT_PHASE0_MANIFEST = "configs/v25b_phase0_external_data_manifest.json"
DEFAULT_SPLIT_MANIFEST = "configs/v25b_phase0_speaker_split_manifest.json"
DEFAULT_PHASE0_CONFIG = "configs/v25b_phase0_experiment.json"
DEFAULT_PHASE1_CONFIG = "configs/v25b_phase1_experiment.json"
DEFAULT_EXTERNAL_ROOT = r"D:\XH-202615_V25b_external_data\phase1"


def normalize_member(name: str) -> str:
    value = name.replace("\\", "/")
    while value.startswith("./"):
        value = value[2:]
    return value


def safe_output(root: Path, member_name: str) -> Path:
    relative = PurePosixPath(normalize_member(member_name))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"unsafe archive member path: {member_name}")
    result = (root / Path(*relative.parts)).resolve()
    if result != root.resolve() and root.resolve() not in result.parents:
        raise ValueError(f"archive member escapes extraction root: {member_name}")
    return result


def required_members(split_manifest: dict[str, Any]) -> dict[str, set[str]]:
    required: dict[str, set[str]] = {}
    for source in split_manifest.get("source_manifests", []):
        dataset_id = str(source["dataset_id"])
        paths: set[str] = set()
        if "utterances" in source:
            for split in ("train", "dev", "test"):
                paths.update(normalize_member(str(item["path"])) for item in source["utterances"][split])
        else:
            for split in ("train", "dev", "test"):
                paths.update(normalize_member(str(path)) for path in source["files"][split])
        required[dataset_id] = paths
    return required


def _copy_stream(stream: Any, output: Path) -> int:
    output.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with output.open("wb") as handle:
        while True:
            block = stream.read(1024 * 1024)
            if not block:
                break
            handle.write(block)
            total += len(block)
    return total


def _archive_path(item: dict[str, Any]) -> Path:
    path = Path(str(item["local_archive"]))
    if not path.is_absolute():
        raise ValueError(f"external archive must be an audited absolute path: {path}")
    return path


def extract_dataset(
    item: dict[str, Any],
    required: set[str],
    source_audio_root: Path,
) -> dict[str, Any]:
    dataset_id = str(item["id"])
    archive_path = _archive_path(item)
    if not archive_path.is_file():
        raise FileNotFoundError(archive_path)
    actual_hash = sha256_file(archive_path)
    expected_hash = str(item["sha256"]).upper()
    if actual_hash != expected_hash:
        raise ValueError(f"archive hash mismatch for {dataset_id}: {actual_hash} != {expected_hash}")

    output_root = (source_audio_root / dataset_id).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    selected_bytes = 0
    extracted = 0
    extracted_bytes = 0
    seen: set[str] = set()

    if archive_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(archive_path) as archive:
            infos = {normalize_member(info.filename): info for info in archive.infolist() if not info.is_dir()}
            missing = required - set(infos)
            if missing:
                raise ValueError(f"{dataset_id}: missing {len(missing)} required archive members")
            selected_bytes = sum(int(infos[name].file_size) for name in required)
            for name in sorted(required):
                info = infos[name]
                output = safe_output(output_root, name)
                if output.is_file() and output.stat().st_size == info.file_size:
                    extracted += 1
                    extracted_bytes += info.file_size
                    seen.add(name)
                    continue
                with archive.open(info, "r") as stream:
                    written = _copy_stream(stream, output)
                if written != info.file_size:
                    raise IOError(f"{dataset_id}: extracted size mismatch for {name}")
                extracted += 1
                extracted_bytes += written
                seen.add(name)
    else:
        with tarfile.open(archive_path, mode="r:*") as archive:
            members = {
                normalize_member(member.name): member
                for member in archive.getmembers()
                if member.isfile()
            }
            missing = required - set(members)
            if missing:
                raise ValueError(f"{dataset_id}: missing {len(missing)} required archive members")
            selected_bytes = sum(int(members[name].size) for name in required)
            for name in sorted(required):
                member = members[name]
                output = safe_output(output_root, name)
                if output.is_file() and output.stat().st_size == member.size:
                    extracted += 1
                    extracted_bytes += member.size
                    seen.add(name)
                    continue
                stream = archive.extractfile(member)
                if stream is None:
                    raise IOError(f"{dataset_id}: cannot read archive member {name}")
                with stream:
                    written = _copy_stream(stream, output)
                if written != member.size:
                    raise IOError(f"{dataset_id}: extracted size mismatch for {name}")
                extracted += 1
                extracted_bytes += written
                seen.add(name)
    if seen != required:
        raise AssertionError(f"{dataset_id}: extracted member set mismatch")
    return {
        "dataset_id": dataset_id,
        "archive_path": str(archive_path),
        "archive_sha256": actual_hash,
        "required_member_count": len(required),
        "selected_archive_bytes": selected_bytes,
        "extracted_member_count": extracted,
        "extracted_bytes": extracted_bytes,
        "output_root": str(output_root),
    }


def extract_all(
    phase0_manifest: dict[str, Any],
    split_manifest: dict[str, Any],
    external_root: Path,
) -> dict[str, Any]:
    source_audio_root = external_root / "source_audio"
    required = required_members(split_manifest)
    selected_bytes = 0
    for item in phase0_manifest["datasets"]:
        archive = _archive_path(item)
        if not archive.is_file():
            raise FileNotFoundError(archive)
        # The archive index is read by extract_dataset; this check prevents a
        # full extraction from starting when the target drive is too full.
        selected_bytes += int(item["archive_size_bytes"])
    usage = shutil.disk_usage(external_root.anchor or str(external_root))
    if usage.free < selected_bytes:
        raise RuntimeError(f"insufficient free space: free={usage.free} required={selected_bytes}")
    results = []
    for item in phase0_manifest["datasets"]:
        results.append(extract_dataset(item, required[str(item["id"])], source_audio_root))
    receipt = {
        "schema_version": 1,
        "protocol_id": "XH-202615-V25b-Phase1",
        "created_at": datetime_now(),
        "source_audio_root": str(source_audio_root),
        "disk_check": {
            "root": str(external_root),
            "free_bytes_before_extract": usage.free,
            "conservative_required_archive_bytes": selected_bytes,
        },
        "contains_mixtures": False,
        "datasets": results,
    }
    write_json(external_root / "source_extract_receipt.json", receipt)
    return receipt


def datetime_now() -> str:
    return datetime_now_utc().isoformat()


def datetime_now_utc():
    return datetime.now(timezone.utc)


def generate_all_recipes(
    split_manifest: dict[str, Any],
    phase0_config: dict[str, Any],
    phase1_config: dict[str, Any],
    external_root: Path,
) -> dict[str, Any]:
    catalog = SourceCatalog(split_manifest)
    protocol = phase0_config["synthetic_mixture"]
    recipe_root = external_root / "recipes"
    receipts: dict[str, Any] = {
        "schema_version": 1,
        "protocol_id": "XH-202615-V25b-Phase1",
        "created_at": datetime_now(),
        "source_split_manifest": "configs/v25b_phase0_speaker_split_manifest.json",
        "recipe_generation": "deterministic_on_the_fly_v1",
        "conditions": list(protocol["conditions"]),
        "splits": {},
    }
    for split in ("train", "dev", "test"):
        count = int(phase1_config["recipe_counts_per_condition"][split])
        recipes = generate_recipes(catalog, split, count, int(protocol["random_seed_base"]), protocol)
        path = recipe_root / f"{split}.jsonl"
        digest = write_recipes(path, recipes)
        receipts["splits"][split] = {
            "path": str(path),
            "sha256": digest,
            "recipe_count": len(recipes),
            "count_per_condition": count,
        }
    write_json(external_root / "recipe_receipt.json", receipts)
    return receipts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare V25b Phase 1 external data without training.")
    parser.add_argument("command", choices=["extract", "recipes", "normalizer", "all"])
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--external-root", default=DEFAULT_EXTERNAL_ROOT)
    parser.add_argument("--phase0-manifest", default=DEFAULT_PHASE0_MANIFEST)
    parser.add_argument("--split-manifest", default=DEFAULT_SPLIT_MANIFEST)
    parser.add_argument("--phase0-config", default=DEFAULT_PHASE0_CONFIG)
    parser.add_argument("--phase1-config", default=DEFAULT_PHASE1_CONFIG)
    parser.add_argument("--normalizer-limit", type=int, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    repo_root = Path(args.repo_root).resolve()
    external_root = Path(args.external_root)
    if not external_root.is_absolute():
        external_root = (repo_root / external_root).resolve()
    phase0_manifest = read_json(repo_root / args.phase0_manifest)
    split_manifest = read_json(repo_root / args.split_manifest)
    phase0_config = read_json(repo_root / args.phase0_config)
    phase1_config = read_json(repo_root / args.phase1_config)
    if args.command in {"extract", "all"}:
        print(json.dumps(extract_all(phase0_manifest, split_manifest, external_root), ensure_ascii=False, indent=2))
    if args.command in {"recipes", "all"}:
        print(
            json.dumps(
                generate_all_recipes(split_manifest, phase0_config, phase1_config, external_root),
                ensure_ascii=False,
                indent=2,
            )
        )
    if args.command in {"normalizer", "all"}:
        train_recipe_path = external_root / "recipes" / "train.jsonl"
        normalizer = compute_train_normalizer(
            train_recipe_path,
            AudioStore(external_root),
            external_root / "normalizer_train_only.json",
            max_recipes=args.normalizer_limit,
        )
        print(
            json.dumps(
                {
                    "normalizer_path": str(external_root / "normalizer_train_only.json"),
                    "recipe_count": normalizer["recipe_count"],
                    "frame_count": normalizer["frame_count"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
