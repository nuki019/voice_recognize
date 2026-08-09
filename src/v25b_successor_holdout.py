"""Freeze an unused, speaker-disjoint LibriSpeech successor holdout.

The command only inspects tar metadata. It does not extract audio, train a
model, evaluate the retired external test split, or access Dataset A.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ARCHIVE_BYTES = 6_387_309_499
ARCHIVE_SHA256 = "D4DDD1D5A6AB303066F14971D768EE43278A5F2A0AA43DC716B0E64ECBBBF6E2"
DATASET_ID = "librispeech_slr12_train_clean_100"
LICENSE_ID = "CC-BY-4.0"
CANONICAL_SOURCE_PAGE = "https://www.openslr.org/12/"
CANONICAL_DOWNLOAD_URL = "https://openslr.trmal.net/resources/12/train-clean-100.tar.gz"
MIRROR_DOWNLOAD_URL = "https://hf-mirror.com/datasets/k2-fsa/LibriSpeech/resolve/main/train-clean-100.tar.gz"
ARCHIVE_PREFIX = "LibriSpeech/train-clean-100/"
SELECTION_SEED = "XH-202615-V25b-Phase1R-successor-20260809"
HOLDOUT_SPEAKER_COUNT = 32


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(4 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest().upper()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest().upper()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def collect_archive_metadata(archive_path: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    audio_members: list[dict[str, Any]] = []
    speaker_counts: dict[str, int] = {}
    with tarfile.open(archive_path, mode="r:gz") as archive:
        for member in archive:
            name = member.name.replace("\\", "/")
            if not member.isfile() or not name.startswith(ARCHIVE_PREFIX):
                continue
            relative = name[len(ARCHIVE_PREFIX) :]
            parts = relative.split("/")
            if len(parts) != 3 or not parts[2].lower().endswith(".flac"):
                continue
            speaker_id, chapter_id, filename = parts
            utterance_id = filename.rsplit(".", 1)[0]
            record = {
                "dataset_id": DATASET_ID,
                "speaker_id": speaker_id,
                "chapter_id": chapter_id,
                "utterance_id": utterance_id,
                "archive_member": name,
                "member_bytes": int(member.size),
                "archive_sha256": ARCHIVE_SHA256,
                "license_id": LICENSE_ID,
            }
            audio_members.append(record)
            speaker_counts[speaker_id] = speaker_counts.get(speaker_id, 0) + 1
    audio_members.sort(key=lambda row: row["archive_member"])
    return audio_members, dict(sorted(speaker_counts.items()))


def select_speakers(speaker_ids: list[str]) -> list[str]:
    ranked = sorted(
        speaker_ids,
        key=lambda speaker: hashlib.sha256(
            f"{SELECTION_SEED}:{speaker}".encode("utf-8")
        ).hexdigest(),
    )
    return sorted(ranked[:HOLDOUT_SPEAKER_COUNT], key=lambda value: int(value))


def known_speaker_keys(phase0_manifest: dict[str, Any]) -> set[str]:
    keys: set[str] = set()
    for source in phase0_manifest.get("source_manifests", []):
        speakers = source.get("speakers")
        if not isinstance(speakers, dict):
            continue
        dataset_id = str(source["dataset_id"])
        for split_speakers in speakers.values():
            for speaker_id in split_speakers:
                keys.add(f"{dataset_id}::{speaker_id}")
    return keys


def known_speaker_ids_for_dataset(
    phase0_manifest: dict[str, Any], dataset_id: str
) -> set[str]:
    ids: set[str] = set()
    for source in phase0_manifest.get("source_manifests", []):
        if source.get("dataset_id") != dataset_id:
            continue
        speakers = source.get("speakers")
        if isinstance(speakers, dict):
            for split_speakers in speakers.values():
                ids.update(str(value) for value in split_speakers)
    return ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        default=r"D:\XH-202615_V25b_successor_holdout\archives\train-clean-100.tar.gz",
    )
    parser.add_argument(
        "--output-root",
        default=r"D:\XH-202615_V25b_successor_holdout",
    )
    parser.add_argument(
        "--phase0-manifest",
        default="configs/v25b_phase0_speaker_split_manifest.json",
    )
    args = parser.parse_args()

    archive_path = Path(args.archive).resolve()
    output_root = Path(args.output_root).resolve()
    phase0_manifest_path = Path(args.phase0_manifest).resolve()
    if not archive_path.is_file():
        raise FileNotFoundError(archive_path)
    if archive_path.stat().st_size != ARCHIVE_BYTES:
        raise RuntimeError(
            f"archive size mismatch: {archive_path.stat().st_size} != {ARCHIVE_BYTES}"
        )
    archive_sha256 = sha256_file(archive_path)
    if archive_sha256 != ARCHIVE_SHA256:
        raise RuntimeError(f"archive sha256 mismatch: {archive_sha256} != {ARCHIVE_SHA256}")

    output_root.mkdir(parents=True, exist_ok=True)
    audio_members, speaker_counts = collect_archive_metadata(archive_path)
    all_speakers = sorted(speaker_counts, key=lambda value: int(value))
    selected_speakers = select_speakers(all_speakers)
    if len(selected_speakers) != HOLDOUT_SPEAKER_COUNT:
        raise RuntimeError("not enough successor speakers for the predeclared holdout")
    selected_set = set(selected_speakers)
    selected_audio = [
        row for row in audio_members if row["speaker_id"] in selected_set
    ]
    if not selected_audio:
        raise RuntimeError("successor holdout has no audio members")

    phase0_manifest = read_json(phase0_manifest_path)
    phase0_sha256 = sha256_file(phase0_manifest_path)
    known_keys = known_speaker_keys(phase0_manifest)
    selected_keys = {f"{DATASET_ID}::{speaker}" for speaker in selected_speakers}
    intersection = sorted(known_keys.intersection(selected_keys))
    if intersection:
        raise RuntimeError(f"speaker overlap with frozen Phase 0 sources: {intersection}")
    same_corpus_known_ids = known_speaker_ids_for_dataset(
        phase0_manifest, "librispeech_slr12"
    )
    raw_id_intersection = sorted(same_corpus_known_ids.intersection(selected_set))
    if raw_id_intersection:
        raise RuntimeError(
            f"raw LibriSpeech reader overlap with frozen Phase 0 sources: {raw_id_intersection}"
        )

    speaker_rows = []
    for speaker_id in selected_speakers:
        rows = [row for row in selected_audio if row["speaker_id"] == speaker_id]
        speaker_rows.append(
            {
                "dataset_id": DATASET_ID,
                "speaker_id": speaker_id,
                "audio_member_count": len(rows),
                "chapter_ids": sorted({row["chapter_id"] for row in rows}),
                "archive_sha256": ARCHIVE_SHA256,
                "license_id": LICENSE_ID,
            }
        )

    source_manifest_path = output_root / "source_file_manifest.jsonl"
    with source_manifest_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in selected_audio:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    speaker_manifest_path = output_root / "speaker_manifest.json"
    write_json(speaker_manifest_path, speaker_rows)

    holdout_manifest = {
        "schema_version": 1,
        "protocol_id": "XH-202615-V25b-Phase1R",
        "artifact_type": "successor_holdout_manifest",
        "status": "FROZEN_UNUSED_SUCCESSOR_HOLDOUT",
        "created_at": utc_now(),
        "consumption_policy": {
            "evaluation_only": True,
            "v02_training_allowed": False,
            "phase1r_audit_used": False,
            "old_external_test": "historical_regression_only; not re-evaluated",
            "dataset_a_accessed": False,
        },
        "source": {
            "dataset_id": DATASET_ID,
            "archive_path": str(archive_path),
            "archive_bytes": ARCHIVE_BYTES,
            "archive_sha256": ARCHIVE_SHA256,
            "canonical_source_page": CANONICAL_SOURCE_PAGE,
            "canonical_download_url": CANONICAL_DOWNLOAD_URL,
            "download_url_used": MIRROR_DOWNLOAD_URL,
            "license_id": LICENSE_ID,
        },
        "selection": {
            "seed": SELECTION_SEED,
            "selection_rule": "sha256(seed + ':' + speaker_id), first 32 speakers",
            "all_archive_speaker_count": len(all_speakers),
            "selected_speaker_count": len(selected_speakers),
            "selected_speaker_ids": selected_speakers,
            "selected_audio_member_count": len(selected_audio),
            "all_archive_audio_member_count": len(audio_members),
        },
        "speaker_disjoint_check": {
            "phase0_manifest": str(phase0_manifest_path),
            "phase0_manifest_sha256": phase0_sha256,
            "phase0_known_speaker_key_count": len(known_keys),
            "selected_key_count": len(selected_keys),
            "intersection_count": len(intersection),
            "intersection": intersection,
            "same_corpus_reference_dataset": "librispeech_slr12",
            "same_corpus_known_speaker_id_count": len(same_corpus_known_ids),
            "raw_speaker_id_intersection_count": len(raw_id_intersection),
            "raw_speaker_id_intersection": raw_id_intersection,
            "pass": not intersection and not raw_id_intersection,
            "namespace_rule": "dataset_id::speaker_id; the successor archive is not one of the Phase 0 sources",
        },
        "artifacts": {
            "speaker_manifest": str(speaker_manifest_path),
            "source_file_manifest": str(source_manifest_path),
        },
    }
    manifest_path = output_root / "successor_holdout_manifest.json"
    write_json(manifest_path, holdout_manifest)

    license_path = output_root / "licenses" / "CC-BY-4.0-legalcode.txt"
    attribution_path = output_root / "licenses" / "ATTRIBUTION.md"
    license_path.parent.mkdir(parents=True, exist_ok=True)
    if not license_path.is_file():
        raise FileNotFoundError(
            "Copy the frozen CC-BY-4.0 legal code into the successor licenses directory before running"
        )
    attribution_path.write_text(
        "# Successor holdout attribution\n\n"
        "- Dataset: LibriSpeech train-clean-100 (OpenSLR SLR12)\n"
        f"- Source page: {CANONICAL_SOURCE_PAGE}\n"
        "- License: CC BY 4.0\n"
        "- License text: `CC-BY-4.0-legalcode.txt`\n"
        "- This frozen holdout is evaluation-only and is not included in pVAD v0.2 training.\n",
        encoding="utf-8",
    )
    receipt = {
        "schema_version": 1,
        "protocol_id": "XH-202615-V25b-Phase1R",
        "receipt_type": "successor_holdout_freeze",
        "created_at": utc_now(),
        "status": "FROZEN_UNUSED_SUCCESSOR_HOLDOUT",
        "archive": {
            "path": str(archive_path),
            "bytes": ARCHIVE_BYTES,
            "sha256": ARCHIVE_SHA256,
            "canonical_source_page": CANONICAL_SOURCE_PAGE,
            "canonical_download_url": CANONICAL_DOWNLOAD_URL,
            "download_url_used": MIRROR_DOWNLOAD_URL,
        },
        "license": {
            "id": LICENSE_ID,
            "path": str(license_path),
            "sha256": sha256_file(license_path),
            "attribution_path": str(attribution_path),
            "attribution_sha256": sha256_file(attribution_path),
        },
        "speaker_disjoint": holdout_manifest["speaker_disjoint_check"],
        "selection": holdout_manifest["selection"],
        "phase1r_boundary": {
            "external_train_dev_only_for_failure_attribution": True,
            "old_external_test": "historical_regression_only; no model re-evaluation",
            "dataset_a_accessed": False,
            "new_model_training": False,
            "threshold_search": False,
            "v02_training_status": "NOT_STARTED",
        },
        "artifacts": {
            "successor_holdout_manifest": str(manifest_path),
            "successor_holdout_manifest_sha256": sha256_file(manifest_path),
            "speaker_manifest": str(speaker_manifest_path),
            "speaker_manifest_sha256": sha256_file(speaker_manifest_path),
            "source_file_manifest": str(source_manifest_path),
            "source_file_manifest_sha256": sha256_file(source_manifest_path),
            "successor_holdout_receipt_sha256_sidecar": str(
                output_root / "successor_holdout_receipt.sha256"
            ),
        },
    }
    receipt_path = output_root / "successor_holdout_receipt.json"
    receipt["artifacts"]["successor_holdout_receipt"] = str(receipt_path)
    write_json(receipt_path, receipt)
    receipt_sha256 = sha256_file(receipt_path)
    (output_root / "successor_holdout_receipt.sha256").write_text(
        f"{receipt_sha256} *{receipt_path.name}\n",
        encoding="ascii",
    )
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
