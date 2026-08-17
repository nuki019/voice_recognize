"""Resumably extract and hash only source audio referenced by V30 P0b recipes."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tarfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil
import soundfile as sf


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = REPO_ROOT / "configs" / "v30_waketrack_p0b_source_materialization.json"
ROLE_FIELDS = (
    "enrollment_archive_member",
    "target_archive_member",
    "interferer_archive_member",
)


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
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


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
        raise RuntimeError(f"Dataset A path forbidden: {path}")


def speaker_from_member(member: str) -> str:
    normalized = member.replace("\\", "/")
    prefix = "LibriSpeech/train-clean-100/"
    if not normalized.startswith(prefix):
        raise ValueError(f"unexpected archive member: {member}")
    parts = normalized[len(prefix) :].split("/")
    if len(parts) != 3 or not parts[0].isdigit() or not parts[2].endswith(".flac"):
        raise ValueError(f"invalid LibriSpeech audio member: {member}")
    return parts[0]


def referenced_members(recipes: list[dict[str, Any]]) -> set[str]:
    result: set[str] = set()
    for row in recipes:
        for field in ROLE_FIELDS:
            value = row.get(field)
            if value:
                result.add(str(value).replace("\\", "/"))
    return result


def split_speaker_map(split_manifest: dict[str, Any]) -> dict[str, str]:
    result: dict[str, str] = {}
    for split, rows in split_manifest["splits"].items():
        for row in rows:
            speaker = str(row["speaker_id"])
            if speaker in result:
                raise RuntimeError(f"speaker appears in multiple splits: {speaker}")
            result[speaker] = str(split)
    return result


def safe_output_path(source_root: Path, split: str, member: str) -> Path:
    speaker = speaker_from_member(member)
    filename = Path(member).name
    path = (source_root / split / speaker / filename).resolve()
    path.relative_to(source_root.resolve())
    return path


def load_partial(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            rows[row["archive_member"]] = row
    return rows


def validate_audio(path: Path, required_rate: int, minimum_duration: float) -> dict[str, Any]:
    info = sf.info(str(path))
    duration = float(info.frames) / float(info.samplerate)
    if int(info.samplerate) != required_rate:
        raise RuntimeError(f"sample rate mismatch: {path}: {info.samplerate}")
    if duration < minimum_duration:
        raise RuntimeError(f"audio too short: {path}: {duration}")
    return {
        "sample_rate_hz": int(info.samplerate),
        "frames": int(info.frames),
        "channels": int(info.channels),
        "format": str(info.format),
        "subtype": str(info.subtype),
        "duration_seconds": duration,
    }


def acquire_lock(lock_path: Path) -> None:
    if lock_path.exists():
        try:
            prior = read_json(lock_path)
            pid = int(prior.get("pid", -1))
        except Exception:
            pid = -1
        if pid > 0 and psutil.pid_exists(pid):
            raise RuntimeError(f"active materialization writer exists: pid={pid}")
        stale = lock_path.with_name(lock_path.name + ".stale." + utc_now().replace(":", "-"))
        os.replace(lock_path, stale)
    atomic_write_json(lock_path, {"pid": os.getpid(), "created_at": utc_now()})


def run(protocol_path: Path) -> dict[str, Any]:
    protocol_path = protocol_path.resolve()
    protocol = read_json(protocol_path)
    archive_path = Path(protocol["archive"]["path"]).resolve()
    recipe_receipt_path = (REPO_ROOT / protocol["parents"]["recipe_receipt"]).resolve()
    recipes_path = (REPO_ROOT / protocol["parents"]["recipes"]).resolve()
    split_path = (REPO_ROOT / protocol["parents"]["speaker_split_manifest"]).resolve()
    output_root = Path(protocol["output"]["root"]).resolve()
    source_root = output_root / protocol["output"]["source_audio"]
    partial_path = output_root / protocol["output"]["partial_manifest"]
    final_path = output_root / protocol["output"]["final_manifest"]
    state_path = output_root / protocol["output"]["state"]
    receipt_path = output_root / protocol["output"]["receipt"]
    lock_path = output_root / protocol["output"]["writer_lock"]
    for path in (protocol_path, archive_path, recipe_receipt_path, recipes_path, split_path, output_root):
        forbid_dataset_a(path)
    if receipt_path.exists():
        receipt = read_json(receipt_path)
        if receipt.get("status") != "V30_P0B_SOURCE_MATERIALIZATION_PASS":
            raise RuntimeError("existing terminal receipt is not a pass")
        return receipt
    output_root.mkdir(parents=True, exist_ok=True)
    acquire_lock(lock_path)
    try:
        expected_hashes = {
            archive_path: protocol["archive"]["sha256"],
            recipe_receipt_path: protocol["parents"]["recipe_receipt_sha256"],
            recipes_path: protocol["parents"]["recipes_sha256"],
            split_path: protocol["parents"]["speaker_split_manifest_sha256"],
        }
        observed_hashes: dict[str, str] = {}
        for path, expected in expected_hashes.items():
            if not path.is_file():
                raise FileNotFoundError(path)
            actual = sha256_file(path)
            if actual != expected:
                raise RuntimeError(f"SHA256 mismatch: {path}: {actual} != {expected}")
            observed_hashes[str(path)] = actual
        if archive_path.stat().st_size != int(protocol["archive"]["bytes"]):
            raise RuntimeError("archive byte count mismatch")

        recipes = read_jsonl(recipes_path)
        split_manifest = read_json(split_path)
        member_set = referenced_members(recipes)
        speaker_split = split_speaker_map(split_manifest)
        for member in member_set:
            if speaker_from_member(member) not in speaker_split:
                raise RuntimeError(f"referenced speaker not in frozen split: {member}")
        partial = load_partial(partial_path)
        completed: dict[str, dict[str, Any]] = {}
        for member, row in partial.items():
            if member not in member_set:
                continue
            local_path = Path(row["local_path"])
            if local_path.is_file() and local_path.stat().st_size == int(row["file_bytes"]):
                completed[member] = row

        required_rate = int(protocol["integrity"]["required_sample_rate_hz"])
        minimum_duration = float(protocol["integrity"]["minimum_duration_seconds"])
        processed_since_state = 0
        with partial_path.open("a", encoding="utf-8", newline="\n") as partial_handle:
            with tarfile.open(archive_path, mode="r:gz") as archive:
                for member_info in archive:
                    member = member_info.name.replace("\\", "/")
                    if member not in member_set or not member_info.isfile():
                        continue
                    if member in completed:
                        continue
                    speaker = speaker_from_member(member)
                    split = speaker_split[speaker]
                    destination = safe_output_path(source_root, split, member)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    temporary = destination.with_name(destination.name + f".tmp.{os.getpid()}")
                    extracted = archive.extractfile(member_info)
                    if extracted is None:
                        raise RuntimeError(f"cannot extract archive member: {member}")
                    digest = hashlib.sha256()
                    written = 0
                    with temporary.open("wb") as output:
                        for block in iter(lambda: extracted.read(1024 * 1024), b""):
                            output.write(block)
                            digest.update(block)
                            written += len(block)
                    if written != int(member_info.size):
                        raise RuntimeError(f"extracted byte mismatch: {member}")
                    os.replace(temporary, destination)
                    audio_info = validate_audio(destination, required_rate, minimum_duration)
                    row = {
                        "archive_member": member,
                        "archive_member_bytes": int(member_info.size),
                        "speaker_id": speaker,
                        "split": split,
                        "local_path": str(destination),
                        "file_bytes": int(destination.stat().st_size),
                        "sha256": digest.hexdigest().upper(),
                        **audio_info,
                    }
                    partial_handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                    partial_handle.flush()
                    completed[member] = row
                    processed_since_state += 1
                    if len(completed) % 250 == 0:
                        atomic_write_json(
                            state_path,
                            {
                                "status": "V30_P0B_SOURCE_MATERIALIZATION_ACTIVE",
                                "updated_at": utc_now(),
                                "completed": len(completed),
                                "required": len(member_set),
                                "last_member": member,
                            },
                        )
                        print(f"materialized {len(completed)}/{len(member_set)}", flush=True)
        missing = sorted(member_set - set(completed))
        if missing:
            raise RuntimeError(f"archive missing {len(missing)} referenced members: {missing[:5]}")
        rows = [completed[member] for member in sorted(completed)]
        temporary_final = final_path.with_name(final_path.name + f".tmp.{os.getpid()}")
        with temporary_final.open("w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        os.replace(temporary_final, final_path)
        split_counts = Counter(row["split"] for row in rows)
        split_speakers = {
            split: {row["speaker_id"] for row in rows if row["split"] == split}
            for split in split_counts
        }
        if any(
            split_speakers[left] & split_speakers[right]
            for index, left in enumerate(split_speakers)
            for right in list(split_speakers)[index + 1 :]
        ):
            raise RuntimeError("materialized speaker overlap across splits")
        receipt = {
            "schema_version": 1,
            "artifact_type": "V30_P0B_SOURCE_MATERIALIZATION_RECEIPT",
            "protocol_id": protocol["protocol_id"],
            "created_at": utc_now(),
            "status": "V30_P0B_SOURCE_MATERIALIZATION_PASS",
            "decision": "GO_TO_LAZY_MIXTURE_AND_TRACK_HEAD_TRAINING",
            "dataset_a_audio_passes": 0,
            "dataset_a_label_joins": 0,
            "model_loaded": False,
            "mixture_waveforms_written": False,
            "archive_sha256": observed_hashes[str(archive_path)],
            "protocol_sha256": sha256_file(protocol_path),
            "runner_sha256": sha256_file(Path(__file__).resolve()),
            "recipes_sha256": observed_hashes[str(recipes_path)],
            "speaker_split_manifest_sha256": observed_hashes[str(split_path)],
            "source_file_count": len(rows),
            "source_file_bytes": sum(int(row["file_bytes"]) for row in rows),
            "source_duration_seconds": sum(float(row["duration_seconds"]) for row in rows),
            "split_file_counts": dict(sorted(split_counts.items())),
            "split_speaker_counts": {
                split: len(values) for split, values in sorted(split_speakers.items())
            },
            "source_manifest": {"path": str(final_path), "sha256": sha256_file(final_path)},
            "authorization": protocol["authorization_if_pass"],
        }
        atomic_write_json(receipt_path, receipt)
        atomic_write_json(
            state_path,
            {
                "status": "V30_P0B_SOURCE_MATERIALIZATION_COMPLETE",
                "updated_at": utc_now(),
                "completed": len(rows),
                "required": len(member_set),
                "receipt_sha256": sha256_file(receipt_path),
            },
        )
        return receipt
    finally:
        if lock_path.exists():
            lock_path.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    args = parser.parse_args()
    print(json.dumps(run(args.protocol), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
