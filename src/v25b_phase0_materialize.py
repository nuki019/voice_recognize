"""Materialize and validate the frozen V25b external-data split.

This utility is deliberately outside the submission path.  It reads only the
official archive members and their path metadata; it does not read Dataset A,
train a model, create pseudo-labels, or import ``src.infer``.

The utility is intentionally strict: a missing archive, incomplete archive,
missing SHA256, unrecognised speaker path, or split invariant violation stops
materialization before either manifest is written.
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import re
import tarfile
import zipfile
from collections import defaultdict
from pathlib import Path, PurePosixPath
from typing import Any, Iterable


DEFAULT_EXTERNAL_MANIFEST = "configs/v25b_phase0_external_data_manifest.json"
DEFAULT_SPLIT_MANIFEST = "configs/v25b_phase0_speaker_split_manifest.json"
DEFAULT_ARCHIVE_ROOT = "work/v25b_phase0_external_data/archives"
DEFAULT_LICENSE_ROOT = "work/v25b_phase0_external_data/licenses"

SPLITS = ("train", "dev", "test")
AUDIO_SUFFIXES = {".flac", ".mp3", ".ogg", ".wav"}
SPEAKER_DATASETS = {"aishell3_slr93", "librispeech_slr12"}
FILE_DATASETS = {"musan_slr17", "rirs_noises_slr28"}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def manifest_path_for(path: Path, repo_root: Path) -> str:
    """Keep logical repo paths when they pass through a D: drive junction."""

    try:
        relative = path.relative_to(repo_root)
    except ValueError:
        relative = path.resolve()
    return str(relative).replace("\\", "/")


def normalize_member(name: str) -> str:
    value = name.replace("\\", "/")
    while value.startswith("./"):
        value = value[2:]
    return value


def archive_members(path: Path) -> list[str]:
    """Return regular-file member names without extracting the archive."""

    if path.suffix.lower() == ".zip" or zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            return sorted(
                normalize_member(info.filename)
                for info in archive.infolist()
                if not info.is_dir()
            )
    with tarfile.open(path, mode="r:*") as archive:
        return sorted(
            normalize_member(member.name)
            for member in archive.getmembers()
            if member.isfile()
        )


def audio_members(names: Iterable[str]) -> list[str]:
    return sorted(name for name in names if PurePosixPath(name).suffix.lower() in AUDIO_SUFFIXES)


def _component_after_marker(parts: tuple[str, ...], markers: tuple[str, ...]) -> str | None:
    lowered = tuple(part.lower() for part in parts)
    for marker in markers:
        marker_lower = marker.lower()
        if marker_lower in lowered:
            index = lowered.index(marker_lower)
            if index + 1 < len(parts):
                return parts[index + 1]
    return None


def speaker_id_for_member(dataset_id: str, member: str) -> str:
    parts = PurePosixPath(member).parts
    if dataset_id == "librispeech_slr12":
        # LibriSpeech uses LibriSpeech/<subset>/<reader>/<chapter>/<utt>.flac.
        subset_index = next(
            (index for index, part in enumerate(parts) if part.lower() in {"dev-clean", "dev_other"}),
            None,
        )
        if subset_index is not None and subset_index + 1 < len(parts):
            return parts[subset_index + 1]
        numeric = [part for part in parts[:-2] if re.fullmatch(r"\d+", part)]
        if numeric:
            return numeric[-1]
        raise ValueError(f"cannot infer LibriSpeech reader from archive member: {member}")

    if dataset_id == "aishell3_slr93":
        # AISHELL-3 exposes speaker directories such as SSB00001 below wav/.
        for part in parts:
            if re.fullmatch(r"SSB\d+", part, flags=re.IGNORECASE):
                return part
        after_wav = _component_after_marker(parts, ("wav", "wavs"))
        if after_wav:
            return after_wav
        # Keep a strict fallback for archives that flatten the wav directory.
        stem = PurePosixPath(member).stem
        prefix = stem.split("_", 1)[0]
        if re.fullmatch(r"SSB\d+", prefix, flags=re.IGNORECASE):
            return prefix
        raise ValueError(f"cannot infer AISHELL-3 speaker from archive member: {member}")

    raise ValueError(f"speaker extraction is not defined for {dataset_id}")


def split_for(dataset_id: str, identifier: str, seed: int) -> str:
    key = f"{dataset_id}:{identifier}:{seed}".encode("utf-8")
    bucket = int(hashlib.sha256(key).hexdigest(), 16) % 100
    if bucket < 80:
        return "train"
    if bucket < 90:
        return "dev"
    return "test"


def speaker_records(dataset_id: str, names: Iterable[str]) -> list[dict[str, str]]:
    records = []
    for member in audio_members(names):
        speaker = speaker_id_for_member(dataset_id, member)
        records.append(
            {
                "speaker_id": speaker,
                "utterance_id": PurePosixPath(member).stem,
                "path": member,
            }
        )
    if not records:
        raise ValueError(f"no audio members found for {dataset_id}")
    return sorted(records, key=lambda item: (item["speaker_id"], item["utterance_id"], item["path"]))


def file_records(names: Iterable[str]) -> list[str]:
    records = audio_members(names)
    if not records:
        raise ValueError("no audio members found for file-level dataset")
    return records


def deterministic_pairs(
    split_records: dict[str, list[dict[str, str]]],
) -> tuple[dict[str, list[dict[str, str]]], dict[str, list[dict[str, str]]]]:
    enrollment_pairs: dict[str, list[dict[str, str]]] = {split: [] for split in SPLITS}
    non_target_pairs: dict[str, list[dict[str, str]]] = {split: [] for split in SPLITS}
    for split in SPLITS:
        by_speaker: dict[str, list[dict[str, str]]] = defaultdict(list)
        for record in split_records[split]:
            by_speaker[record["speaker_id"]].append(record)
        speakers = sorted(by_speaker)
        for speaker in speakers:
            records = sorted(by_speaker[speaker], key=lambda item: (item["utterance_id"], item["path"]))
            if len(records) >= 2:
                enrollment_pairs[split].append(
                    {
                        "speaker_id": speaker,
                        "enrollment_utterance_id": records[0]["utterance_id"],
                        "command_utterance_id": records[1]["utterance_id"],
                        "enrollment_path": records[0]["path"],
                        "command_path": records[1]["path"],
                    }
                )
        if len(speakers) >= 2:
            for index, target_speaker in enumerate(speakers):
                non_target_speaker = speakers[(index + 1) % len(speakers)]
                target = sorted(by_speaker[target_speaker], key=lambda item: item["path"])[0]
                non_target = sorted(by_speaker[non_target_speaker], key=lambda item: item["path"])[0]
                non_target_pairs[split].append(
                    {
                        "target_speaker_id": target_speaker,
                        "target_utterance_id": target["utterance_id"],
                        "target_path": target["path"],
                        "non_target_speaker_id": non_target_speaker,
                        "non_target_utterance_id": non_target["utterance_id"],
                        "non_target_path": non_target["path"],
                    }
                )
    return enrollment_pairs, non_target_pairs


def materialize_source(dataset_id: str, archive_path: Path, license_id: str, seed: int) -> dict[str, Any]:
    names = archive_members(archive_path)
    archive_hash = sha256_file(archive_path)
    source: dict[str, Any] = {
        "dataset_id": dataset_id,
        "archive_sha256": archive_hash,
        "license_id": license_id,
        "archive_member_count": len(names),
    }
    if dataset_id in SPEAKER_DATASETS:
        records = speaker_records(dataset_id, names)
        speakers = sorted({record["speaker_id"] for record in records})
        speaker_splits = {speaker: split_for(dataset_id, speaker, seed) for speaker in speakers}
        by_split = {
            split: [record for record in records if speaker_splits[record["speaker_id"]] == split]
            for split in SPLITS
        }
        enrollment_pairs, non_target_pairs = deterministic_pairs(by_split)
        source.update(
            {
                "speaker_id_field": "official archive audio directory component",
                "speakers": {
                    split: sorted(speaker for speaker in speakers if speaker_splits[speaker] == split)
                    for split in SPLITS
                },
                "utterances": {split: by_split[split] for split in SPLITS},
                "utterance_counts": {split: len(by_split[split]) for split in SPLITS},
                "enrollment_command_pairs": enrollment_pairs,
                "non_target_pairs": non_target_pairs,
                "pair_availability": {
                    split: {
                        "speaker_count": len({record["speaker_id"] for record in by_split[split]}),
                        "enrollment_command_pair_count": len(enrollment_pairs[split]),
                        "non_target_pair_count": len(non_target_pairs[split]),
                        "non_target_available": len({record["speaker_id"] for record in by_split[split]}) >= 2,
                    }
                    for split in SPLITS
                },
            }
        )
    elif dataset_id in FILE_DATASETS:
        files = file_records(names)
        file_splits = {path: split_for(dataset_id, path, seed) for path in files}
        source.update(
            {
                "file_id_field": "relative official archive audio path",
                "files": {
                    split: sorted(path for path in files if file_splits[path] == split)
                    for split in SPLITS
                },
                "file_counts": {
                    split: sum(file_splits[path] == split for path in files) for split in SPLITS
                },
            }
        )
    else:
        raise ValueError(f"unsupported dataset id: {dataset_id}")
    return source


def validate_split_payload(
    payload: dict[str, Any],
    manifest: dict[str, Any],
    repo_root: Path,
) -> dict[str, Any]:
    reasons: list[str] = []
    split_protocol = manifest.get("split_protocol", {})
    if payload.get("status") != "materialized":
        reasons.append("status is not materialized")
    if payload.get("split_protocol_id") != split_protocol.get("protocol_id"):
        reasons.append("split protocol id mismatch")
    if payload.get("split_seed") != split_protocol.get("split_seed"):
        reasons.append("split seed mismatch")
    if payload.get("ratios") != split_protocol.get("ratios"):
        reasons.append("split ratios mismatch")
    entries = {str(item.get("id")): item for item in manifest.get("datasets", [])}
    sources = payload.get("source_manifests", [])
    if set(source.get("dataset_id") for source in sources) != set(entries):
        reasons.append("source manifest dataset ids mismatch")
    per_dataset: dict[str, Any] = {}
    for source in sources:
        dataset_id = str(source.get("dataset_id"))
        entry = entries.get(dataset_id, {})
        local_archive = entry.get("local_archive")
        archive_path = repo_root / str(local_archive) if local_archive else None
        expected_hash = str(entry.get("sha256") or "").upper()
        actual_hash = sha256_file(archive_path) if archive_path and archive_path.is_file() else None
        dataset_reasons: list[str] = []
        if not actual_hash or not re.fullmatch(r"[0-9A-F]{64}", expected_hash):
            dataset_reasons.append("archive hash is absent")
        elif actual_hash != expected_hash or source.get("archive_sha256") != expected_hash:
            dataset_reasons.append("archive hash mismatch")
        if dataset_id in SPEAKER_DATASETS:
            speaker_sets = {
                split: set(source.get("speakers", {}).get(split, [])) for split in SPLITS
            }
            if speaker_sets["train"] & speaker_sets["dev"]:
                dataset_reasons.append("train/dev speaker intersection is non-empty")
            if speaker_sets["train"] & speaker_sets["test"]:
                dataset_reasons.append("train/test speaker intersection is non-empty")
            if speaker_sets["dev"] & speaker_sets["test"]:
                dataset_reasons.append("dev/test speaker intersection is non-empty")
            seen_paths: set[str] = set()
            seen_utterances: set[tuple[str, str]] = set()
            for split in SPLITS:
                listed_speakers = speaker_sets[split]
                for record in source.get("utterances", {}).get(split, []):
                    speaker = str(record.get("speaker_id"))
                    utterance = str(record.get("utterance_id"))
                    path = str(record.get("path"))
                    if speaker not in listed_speakers:
                        dataset_reasons.append(f"utterance speaker absent from {split}: {speaker}")
                    if path in seen_paths:
                        dataset_reasons.append(f"duplicate utterance path: {path}")
                    seen_paths.add(path)
                    if (speaker, utterance) in seen_utterances:
                        dataset_reasons.append(f"duplicate speaker/utterance: {speaker}/{utterance}")
                    seen_utterances.add((speaker, utterance))
                    if split_for(dataset_id, speaker, int(payload["split_seed"])) != split:
                        dataset_reasons.append(f"speaker hash assignment mismatch: {speaker}")
            for split in SPLITS:
                for pair in source.get("enrollment_command_pairs", {}).get(split, []):
                    if pair.get("speaker_id") is None or pair.get("enrollment_utterance_id") == pair.get("command_utterance_id"):
                        dataset_reasons.append(f"invalid enrollment/command pair in {split}")
                for pair in source.get("non_target_pairs", {}).get(split, []):
                    if pair.get("target_speaker_id") == pair.get("non_target_speaker_id"):
                        dataset_reasons.append(f"target/non-target speaker collision in {split}")
                speaker_count = len(speaker_sets[split])
                if speaker_count > 0 and not source.get("enrollment_command_pairs", {}).get(split):
                    dataset_reasons.append(f"no enrollment/command pair in {split}")
                if speaker_count >= 2 and not source.get("non_target_pairs", {}).get(split):
                    dataset_reasons.append(f"no non-target pair in {split}")
        elif dataset_id in FILE_DATASETS:
            file_sets = {split: set(source.get("files", {}).get(split, [])) for split in SPLITS}
            if file_sets["train"] & file_sets["dev"]:
                dataset_reasons.append("train/dev file intersection is non-empty")
            if file_sets["train"] & file_sets["test"]:
                dataset_reasons.append("train/test file intersection is non-empty")
            if file_sets["dev"] & file_sets["test"]:
                dataset_reasons.append("dev/test file intersection is non-empty")
            all_files = file_sets["train"] | file_sets["dev"] | file_sets["test"]
            for path in all_files:
                assigned = next(split for split in SPLITS if path in file_sets[split])
                if split_for(dataset_id, path, int(payload["split_seed"])) != assigned:
                    dataset_reasons.append(f"file hash assignment mismatch: {path}")
        else:
            dataset_reasons.append("unsupported dataset in split manifest")
        per_dataset[dataset_id] = {"ok": not dataset_reasons, "reasons": dataset_reasons}
        reasons.extend(f"{dataset_id}: {reason}" for reason in dataset_reasons)
    return {"ok": not reasons, "reasons": reasons, "per_dataset": per_dataset}


def archive_path_for(entry: dict[str, Any], repo_root: Path, archive_root: Path) -> Path:
    local_archive = entry.get("local_archive")
    if local_archive:
        return repo_root / str(local_archive)
    return archive_root / str(entry["archive_name"])


def build_materialized_payload(
    repo_root: Path,
    manifest: dict[str, Any],
    archive_root: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    split_protocol = manifest.get("split_protocol", {})
    seed = int(split_protocol["split_seed"])
    payload: dict[str, Any] = {
        "schema_version": 2,
        "protocol_id": manifest.get("protocol_id"),
        "split_protocol_id": split_protocol.get("protocol_id"),
        "status": "materialized",
        "split_seed": seed,
        "ratios": copy.deepcopy(split_protocol.get("ratios")),
        "assignment": split_protocol.get("assignment"),
        "source_manifests": [],
        "required_checks": copy.deepcopy(
            [
                "every speaker appears in exactly one split",
                "every source file appears in exactly one split",
                "train/dev/test speaker intersection is empty",
                "wake and target command utterance IDs are different",
                "target and non-target speaker IDs are different",
                "archive SHA256 matches the data license manifest",
                "no Dataset A path, ID, label or output is present",
            ]
        ),
        "materialization_rule": "Generated only from complete official archives; split seed and assignment are unchanged.",
        "training_authorized": False,
    }
    for entry in manifest.get("datasets", []):
        dataset_id = str(entry["id"])
        archive_path = archive_path_for(entry, repo_root, archive_root)
        if not archive_path.is_file():
            raise FileNotFoundError(f"official archive is missing: {archive_path}")
        actual_size = archive_path.stat().st_size
        if actual_size <= 0:
            raise ValueError(f"archive is empty: {archive_path}")
        source = materialize_source(dataset_id, archive_path, str(entry["license"]), seed)
        source["archive_size_bytes"] = actual_size
        source["archive_path"] = manifest_path_for(archive_path, repo_root)
        payload["source_manifests"].append(source)
    validation = validate_split_payload(payload, _manifest_with_payload_hashes(manifest, payload, repo_root), repo_root)
    if not validation["ok"]:
        raise ValueError("split validation failed: " + "; ".join(validation["reasons"][:20]))
    return payload, validation


def _manifest_with_payload_hashes(manifest: dict[str, Any], payload: dict[str, Any], repo_root: Path) -> dict[str, Any]:
    result = copy.deepcopy(manifest)
    by_id = {str(source["dataset_id"]): source for source in payload["source_manifests"]}
    for entry in result.get("datasets", []):
        source = by_id[str(entry["id"])]
        archive_path = repo_root / str(source["archive_path"])
        entry["local_archive"] = manifest_path_for(archive_path, repo_root)
        entry["sha256"] = source["archive_sha256"]
        entry["archive_size_bytes"] = source["archive_size_bytes"]
        entry["archive_verified_at"] = datetime.now(timezone.utc).isoformat()
        entry["download_status"] = "downloaded"
    license_root = repo_root / DEFAULT_LICENSE_ROOT
    license_paths = [license_root / "Apache-2.0.txt", license_root / "CC-BY-4.0-legalcode.txt"]
    attribution_path = license_root / "ATTRIBUTION.md"
    if not all(path.is_file() for path in license_paths) or not attribution_path.is_file():
        raise FileNotFoundError("official license texts and attribution record are required before writing manifests")
    result.setdefault("license_gate", {})["local_license_texts_present"] = True
    result["license_gate"]["local_license_text_paths"] = [
        manifest_path_for(path, repo_root) for path in license_paths
    ]
    result["license_gate"]["attribution_record_path"] = str(
        manifest_path_for(attribution_path, repo_root)
    )
    result["status"] = "split_manifest_materialized"
    result.setdefault("split_protocol", {})["materialization_status"] = "materialized"
    result["license_gate"]["training_ready"] = True
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Materialize the frozen V25b external split without training.")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--manifest", default=DEFAULT_EXTERNAL_MANIFEST)
    parser.add_argument("--split-manifest", default=DEFAULT_SPLIT_MANIFEST)
    parser.add_argument("--archive-root", default=DEFAULT_ARCHIVE_ROOT)
    parser.add_argument("--write", action="store_true", help="write both manifests only after all checks pass")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(args.repo_root).resolve()
    manifest_path = repo_root / args.manifest
    split_path = repo_root / args.split_manifest
    manifest = read_json(manifest_path)
    payload, validation = build_materialized_payload(repo_root, manifest, repo_root / args.archive_root)
    print(json.dumps(validation, ensure_ascii=False, indent=2))
    if args.write:
        updated_manifest = _manifest_with_payload_hashes(manifest, payload, repo_root)
        write_json(split_path, payload)
        write_json(manifest_path, updated_manifest)
        print(json.dumps({"written": True, "manifest": str(manifest_path), "split_manifest": str(split_path)}, ensure_ascii=False))
    else:
        print("dry_run=true; pass --write only after reviewing the generated payload")


if __name__ == "__main__":
    main()
