"""Audit and freeze V30 P0b speaker capacity without decoding audio.

This command reads archive metadata and historical receipts only. It refuses
Dataset A paths, never extracts audio, never loads a model, and writes one
immutable pass-or-blocked decision.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tarfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = REPO_ROOT / "configs" / "v30_waketrack_p0b_capacity_protocol.json"
ARCHIVE_PREFIX = "LibriSpeech/train-clean-100/"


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


def forbid_dataset_a(path: Path) -> None:
    normalized = str(path.resolve()).replace("\\", "/").lower()
    if "dataseta" in normalized or "dataset_a" in normalized:
        raise RuntimeError(f"Dataset A path is forbidden: {path}")


def parse_audio_member(name: str, size: int) -> dict[str, Any] | None:
    normalized = name.replace("\\", "/")
    if not normalized.startswith(ARCHIVE_PREFIX):
        return None
    relative = normalized[len(ARCHIVE_PREFIX) :]
    parts = relative.split("/")
    if len(parts) != 3 or not parts[2].lower().endswith(".flac"):
        return None
    speaker_id, chapter_id, filename = parts
    if not speaker_id.isdigit() or not chapter_id.isdigit():
        return None
    return {
        "speaker_id": speaker_id,
        "chapter_id": chapter_id,
        "utterance_id": filename.rsplit(".", 1)[0],
        "archive_member": normalized,
        "member_bytes": int(size),
    }


def collect_archive_metadata(archive_path: Path) -> dict[str, list[dict[str, Any]]]:
    by_speaker: dict[str, list[dict[str, Any]]] = {}
    with tarfile.open(archive_path, mode="r:gz") as archive:
        for member in archive:
            if not member.isfile():
                continue
            record = parse_audio_member(member.name, member.size)
            if record is None:
                continue
            by_speaker.setdefault(record["speaker_id"], []).append(record)
    for rows in by_speaker.values():
        rows.sort(key=lambda row: row["archive_member"])
    return dict(sorted(by_speaker.items(), key=lambda item: int(item[0])))


def phase0_librispeech_speakers(manifest: dict[str, Any]) -> set[str]:
    result: set[str] = set()
    for source in manifest.get("source_manifests", []):
        if not str(source.get("dataset_id", "")).startswith("librispeech_slr12"):
            continue
        speakers = source.get("speakers", {})
        if isinstance(speakers, dict):
            for values in speakers.values():
                result.update(str(value) for value in values)
    return result


def receipt_selected_speakers(receipt: dict[str, Any]) -> set[str]:
    selection = receipt.get("selection", {})
    return {str(value) for value in selection.get("selected_speaker_ids", [])}


def ledger_numeric_speakers(ledger: dict[str, Any]) -> set[str]:
    return {
        str(value)
        for value in ledger.get("speaker_ids", [])
        if str(value).isdigit()
    }


def rank_speakers(speaker_ids: Iterable[str], seed: str) -> list[str]:
    return sorted(
        (str(value) for value in speaker_ids),
        key=lambda speaker: (
            hashlib.sha256(f"{seed}:{speaker}".encode("utf-8")).hexdigest(),
            int(speaker),
        ),
    )


def allocate_speakers(
    eligible: Iterable[str], seed: str, counts: dict[str, int], order: list[str]
) -> dict[str, list[str]]:
    ranked = rank_speakers(eligible, seed)
    required = sum(int(counts[name]) for name in order)
    if len(ranked) < required:
        return {}
    allocated: dict[str, list[str]] = {}
    start = 0
    for name in order:
        stop = start + int(counts[name])
        allocated[name] = sorted(ranked[start:stop], key=int)
        start = stop
    return allocated


def build_split_manifest(
    protocol: dict[str, Any],
    by_speaker: dict[str, list[dict[str, Any]]],
    splits: dict[str, list[str]],
    exclusions: dict[str, set[str]],
    source_hashes: dict[str, str],
) -> dict[str, Any]:
    split_rows: dict[str, list[dict[str, Any]]] = {}
    for split, speaker_ids in splits.items():
        split_rows[split] = []
        for speaker_id in speaker_ids:
            rows = by_speaker[speaker_id]
            split_rows[split].append(
                {
                    "speaker_id": speaker_id,
                    "audio_member_count": len(rows),
                    "chapter_ids": sorted({row["chapter_id"] for row in rows}, key=int),
                    "archive_members": [row["archive_member"] for row in rows],
                }
            )
    return {
        "schema_version": 1,
        "artifact_type": "V30_P0B_SPEAKER_SPLIT_MANIFEST",
        "protocol_id": protocol["protocol_id"],
        "created_at": utc_now(),
        "dataset_id": protocol["source"]["dataset_id"],
        "archive_sha256": protocol["source"]["archive_sha256"],
        "license_id": protocol["source"]["license_id"],
        "allocation_seed": protocol["allocation"]["seed"],
        "allocation_order": protocol["allocation"]["order"],
        "speaker_disjoint": True,
        "file_disjoint": True,
        "historical_exclusion_counts": {
            name: len(values) for name, values in exclusions.items()
        },
        "source_artifact_sha256": source_hashes,
        "splits": split_rows,
        "dataset_a_audio_passes": 0,
        "dataset_a_label_joins": 0,
    }


def protected_hashes(protocol: dict[str, Any]) -> dict[str, str]:
    observed: dict[str, str] = {}
    for relative, expected in protocol["protected_files"].items():
        path = (REPO_ROOT / relative).resolve()
        actual = sha256_file(path)
        if actual != expected:
            raise RuntimeError(f"protected file changed: {relative}: {actual} != {expected}")
        observed[relative] = actual
    return observed


def run(protocol_path: Path) -> dict[str, Any]:
    protocol_path = protocol_path.resolve()
    protocol = read_json(protocol_path)
    output_root = (REPO_ROOT / protocol["output"]["root"]).resolve()
    pass_path = output_root / protocol["output"]["pass_receipt"]
    blocked_path = output_root / protocol["output"]["blocked_receipt"]
    if pass_path.exists() or blocked_path.exists():
        raise FileExistsError("terminal capacity receipt already exists; refusing to overwrite")

    archive_path = Path(protocol["source"]["archive"]).resolve()
    license_path = Path(protocol["source"]["license_path"]).resolve()
    holdout_path = Path(
        protocol["historical_exclusion"]["v25b_used_holdout_receipt"]
    ).resolve()
    phase0_path = (REPO_ROOT / protocol["historical_exclusion"]["phase0_speaker_manifest"]).resolve()
    ledger_path = (REPO_ROOT / protocol["historical_exclusion"]["global_history_ledger"]).resolve()
    for path in (protocol_path, archive_path, license_path, holdout_path, phase0_path, ledger_path):
        forbid_dataset_a(path)
        if not path.is_file():
            raise FileNotFoundError(path)

    if archive_path.stat().st_size != int(protocol["source"]["archive_bytes"]):
        raise RuntimeError("archive byte count mismatch")
    archive_hash = sha256_file(archive_path)
    if archive_hash != protocol["source"]["archive_sha256"]:
        raise RuntimeError("archive SHA256 mismatch")
    license_hash = sha256_file(license_path)
    if license_hash != protocol["source"]["license_sha256"]:
        raise RuntimeError("license SHA256 mismatch")

    source_hashes = {
        "protocol": sha256_file(protocol_path),
        "archive": archive_hash,
        "license": license_hash,
        "historical_holdout_receipt": sha256_file(holdout_path),
        "phase0_speaker_manifest": sha256_file(phase0_path),
        "global_history_ledger": sha256_file(ledger_path),
        "runner": sha256_file(Path(__file__).resolve()),
    }
    holdout = read_json(holdout_path)
    phase0 = read_json(phase0_path)
    ledger = read_json(ledger_path)
    exclusions = {
        "v25b_phase2_used": receipt_selected_speakers(holdout),
        "phase0_librispeech": phase0_librispeech_speakers(phase0),
        "global_history_numeric_ids": ledger_numeric_speakers(ledger),
    }
    exclusion_union = set().union(*exclusions.values())
    by_speaker = collect_archive_metadata(archive_path)
    minimum_files = int(protocol["allocation"]["minimum_audio_members_per_speaker"])
    eligible = {
        speaker_id
        for speaker_id, rows in by_speaker.items()
        if speaker_id not in exclusion_union and len(rows) >= minimum_files
    }
    counts = {
        name: int(value)
        for name, value in protocol["allocation"]["speaker_counts"].items()
    }
    order = [str(value) for value in protocol["allocation"]["order"]]
    splits = allocate_speakers(eligible, protocol["allocation"]["seed"], counts, order)

    output_root.mkdir(parents=True, exist_ok=True)
    common = {
        "schema_version": 1,
        "artifact_type": "V30_P0B_CAPACITY_DECISION",
        "protocol_id": protocol["protocol_id"],
        "created_at": utc_now(),
        "dataset_a_audio_passes": 0,
        "dataset_a_label_joins": 0,
        "archive_metadata_only": True,
        "model_loaded": False,
        "audio_extracted": False,
        "audio_decoded": False,
        "archive_speaker_count": len(by_speaker),
        "archive_audio_member_count": sum(len(rows) for rows in by_speaker.values()),
        "historical_exclusion_counts": {
            name: len(values) for name, values in exclusions.items()
        },
        "historical_exclusion_union_in_archive": len(exclusion_union.intersection(by_speaker)),
        "eligible_speaker_count": len(eligible),
        "required_speaker_count": sum(counts.values()),
        "minimum_audio_members_per_speaker": minimum_files,
        "source_artifact_sha256": source_hashes,
        "protected_file_sha256": protected_hashes(protocol),
        "scientific_scope": protocol["scientific_scope"],
    }
    if not splits:
        receipt = {
            **common,
            "status": "V30_P0B_DATA_CAPACITY_BLOCKED",
            "decision": "NO_GO_BEFORE_MATERIALIZATION",
            "shortfall_speakers": sum(counts.values()) - len(eligible),
        }
        atomic_write_json(blocked_path, receipt)
        return receipt

    split_manifest = build_split_manifest(
        protocol, by_speaker, splits, exclusions, source_hashes
    )
    manifest_path = output_root / protocol["output"]["split_manifest"]
    atomic_write_json(manifest_path, split_manifest)
    split_hash = sha256_file(manifest_path)
    split_speaker_sets = {name: set(values) for name, values in splits.items()}
    pairwise_overlap = {
        f"{left}__{right}": sorted(split_speaker_sets[left] & split_speaker_sets[right], key=int)
        for index, left in enumerate(order)
        for right in order[index + 1 :]
    }
    if any(pairwise_overlap.values()):
        raise RuntimeError(f"speaker split overlap: {pairwise_overlap}")
    receipt = {
        **common,
        "status": "V30_P0B_DATA_CAPACITY_PASS",
        "decision": "GO_TO_MIXTURE_MATERIALIZATION_ONLY",
        "split_speaker_counts": {name: len(values) for name, values in splits.items()},
        "split_audio_member_counts": {
            name: sum(len(by_speaker[speaker]) for speaker in values)
            for name, values in splits.items()
        },
        "pairwise_speaker_overlap": pairwise_overlap,
        "split_manifest": {
            "path": str(manifest_path),
            "sha256": split_hash,
        },
        "authorization": protocol["authorization_if_pass"],
    }
    atomic_write_json(pass_path, receipt)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    args = parser.parse_args()
    print(json.dumps(run(args.protocol), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
