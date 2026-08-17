#!/usr/bin/env python3
"""Materialize the one pre-registered AISHELL-1 source gate for V29 P1b3.

This is a source/license acquisition stage only.  It neither accesses Dataset A
nor evaluates a target-speaker rule.  The download is resumable at the archive
level, while receipts are append-only and the source is accepted only after
official-page, archive-size, SHA256, extraction, transcript and speaker-count
checks all pass.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src import v29_p1b_timestamp_adapter as core


REPO_ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = REPO_ROOT / "configs" / "v29_p1b3_aishell1_source_gate_protocol.json"
OUTPUT_ROOT = REPO_ROOT / "outputs" / "v29_p1b3_aishell1_source_gate"
PARENT_P1B2_PROTOCOL = REPO_ROOT / "configs" / "v29_p1b2_wake_text_aligned_enrollment_protocol.json"


class SourceGateFailure(RuntimeError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_protocol() -> dict[str, Any]:
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    if protocol.get("protocol_id") != "XH-202615-V29-P1b3-AISHELL1-source-gate-v1":
        raise SourceGateFailure("unexpected P1b3 source-gate protocol ID")
    if protocol["source"]["license"] != "Apache License v.2.0":
        raise SourceGateFailure("source license drifted from P1b3 protocol")
    return protocol


def run_capture(command: list[str], timeout: int | None = None) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(command, check=False, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)


def official_page_evidence(protocol: dict[str, Any]) -> dict[str, Any]:
    page = run_capture(["curl.exe", "--fail", "--location", "--silent", "--show-error", protocol["source"]["official_page"]], timeout=60)
    if page.returncode != 0:
        raise SourceGateFailure(f"cannot read official OpenSLR page: {page.stdout.decode('utf-8', errors='replace')[-500:]}")
    body = page.stdout.decode("utf-8", errors="strict")
    missing = [value for value in protocol["license_gate"]["required_page_text"] if value not in body]
    if missing:
        raise SourceGateFailure(f"official license page is missing required text: {missing}")
    return {
        "url": protocol["source"]["official_page"],
        "page_sha256": core.sha256_bytes(page.stdout),
        "required_page_text_present": True,
        "required_page_text": protocol["license_gate"]["required_page_text"],
    }


def archive_head_evidence(protocol: dict[str, Any]) -> dict[str, Any]:
    head = run_capture(["curl.exe", "-I", "--fail", "--location", "--silent", "--show-error", protocol["source"]["archive_url"]], timeout=60)
    if head.returncode != 0:
        raise SourceGateFailure(f"cannot read official archive header: {head.stdout.decode('utf-8', errors='replace')[-500:]}")
    text = head.stdout.decode("utf-8", errors="replace")
    lower = text.lower()
    expected_size = str(protocol["source"]["expected_content_length_bytes"])
    if f"content-length: {expected_size}" not in lower:
        raise SourceGateFailure("archive Content-Length does not match frozen source gate")
    if "accept-ranges: bytes" not in lower:
        raise SourceGateFailure("archive does not advertise resumable byte ranges")
    if protocol["source"]["expected_etag"] not in text:
        raise SourceGateFailure("archive ETag drifted from frozen source gate")
    return {
        "url": protocol["source"]["archive_url"],
        "head_sha256": core.sha256_bytes(head.stdout),
        "content_length_bytes": int(protocol["source"]["expected_content_length_bytes"]),
        "accept_ranges": True,
        "etag": protocol["source"]["expected_etag"],
        "last_modified_expected": protocol["source"]["expected_last_modified"],
    }


def archive_paths(protocol: dict[str, Any]) -> tuple[Path, Path, Path]:
    materialization_root = Path(protocol["source"]["materialization_root"])
    archive_root = materialization_root / "archives"
    archive = archive_root / "data_aishell.tgz"
    extracted = materialization_root / "source_audio"
    return materialization_root, archive, extracted


def verify_disk_space(protocol: dict[str, Any]) -> dict[str, Any]:
    root, _, _ = archive_paths(protocol)
    drive = root.drive or "D:"
    usage = shutil.disk_usage(drive + "\\")
    # Archive plus extracted data plus hash/extraction working room.
    required = int(protocol["source"]["expected_content_length_bytes"]) * 3
    if usage.free < required:
        raise SourceGateFailure(f"insufficient free space: need at least {required}, found {usage.free}")
    return {"drive": drive, "free_bytes_before_download": usage.free, "minimum_required_bytes": required}


def download_archive(protocol: dict[str, Any], archive: Path) -> dict[str, Any]:
    archive.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "curl.exe",
        "--fail",
        "--location",
        "--retry",
        "5",
        "--retry-delay",
        "5",
        "--continue-at",
        "-",
        "--output",
        str(archive),
        protocol["source"]["archive_url"],
    ]
    started = utc_now()
    completed = subprocess.run(command, check=False)
    if completed.returncode != 0:
        raise SourceGateFailure(f"curl download failed with exit code {completed.returncode}; archive may be resumed safely")
    if not archive.is_file():
        raise SourceGateFailure("curl reported success but archive file is absent")
    size = archive.stat().st_size
    expected = int(protocol["source"]["expected_content_length_bytes"])
    if size != expected:
        raise SourceGateFailure(f"downloaded archive size mismatch: {size} != {expected}")
    return {
        "started_at": started,
        "completed_at": utc_now(),
        "archive": str(archive),
        "bytes": size,
        "sha256": core.sha256_file(archive),
        "curl_command": command[:-1] + ["<official_archive_url>"],
        "resumable": True,
    }


def extract_and_validate(protocol: dict[str, Any], archive: Path, extracted: Path) -> dict[str, Any]:
    if extracted.exists():
        raise SourceGateFailure(f"refusing to overwrite existing AISHELL-1 extraction: {extracted}")
    extracted.mkdir(parents=True, exist_ok=False)
    # Python tarfile avoids a shell redirection and retains a deterministic,
    # auditable single-process extraction path.
    with tarfile.open(archive, mode="r:gz") as handle:
        members = handle.getmembers()
        if not any(member.name.endswith("data_aishell/transcript/aishell_transcript_v0.8.txt") for member in members):
            raise SourceGateFailure("AISHELL-1 archive layout missing official transcript")
        handle.extractall(extracted)
    transcript = extracted / protocol["source"]["official_transcript_relative_path"]
    if not transcript.is_file():
        raise SourceGateFailure("official AISHELL-1 transcript absent after extraction")
    wav_root = extracted / "data_aishell" / "wav"
    partitions = [path for path in (wav_root / "train", wav_root / "dev", wav_root / "test") if path.is_dir()]
    if len(partitions) != 3:
        raise SourceGateFailure("AISHELL-1 train/dev/test partition layout missing")
    speakers: set[str] = set()
    counts: dict[str, int] = {}
    audio_files = 0
    for partition in partitions:
        count = 0
        for audio in partition.rglob("*.wav"):
            audio_files += 1
            count += 1
            speakers.add(audio.parent.name)
        counts[partition.name] = count
    minimum = int(protocol["license_gate"]["minimum_unique_speakers"])
    if len(speakers) < minimum:
        raise SourceGateFailure(f"AISHELL-1 has {len(speakers)} unique speaker directories, below {minimum}")
    transcript_lines = sum(1 for line in transcript.read_text(encoding="utf-8").splitlines() if line.strip())
    if transcript_lines < audio_files * 0.95:
        raise SourceGateFailure("official transcript coverage is unexpectedly incomplete")
    return {
        "extracted_root": str(extracted),
        "transcript": str(transcript),
        "transcript_sha256": core.sha256_file(transcript),
        "transcript_nonempty_lines": transcript_lines,
        "wav_partition_file_counts": counts,
        "audio_file_count": audio_files,
        "unique_speaker_count": len(speakers),
        "minimum_unique_speakers": minimum,
        "archive_member_count": len(members),
    }


def terminal_state(status: str, writer_id: str) -> None:
    core.write_json_new(
        OUTPUT_ROOT / "WRITER_FINAL_STATE.json",
        {
            "protocol_id": "XH-202615-V29-P1b3-AISHELL1-source-gate-v1",
            "writer_id": writer_id,
            "state": "closed",
            "status": status,
            "closed_at": utc_now(),
            "a_access_count": 0,
        },
    )


def write_failure(protocol: dict[str, Any], writer_id: str, error: BaseException) -> None:
    core.write_json_new(
        OUTPUT_ROOT / "P1B3_AISHELL1_SOURCE_GATE_FAILURE_RECEIPT.json",
        {
            "schema_version": 1,
            "artifact_type": "v29_p1b3_aishell1_source_gate_failure_receipt",
            "protocol_id": protocol["protocol_id"],
            "created_at": utc_now(),
            "status": "SOURCE_OR_LICENSE_GATE_FAILURE_NO_EVALUATION",
            "a_access_count": 0,
            "dataset_a_accessed": False,
            "failure": {"type": type(error).__name__, "message": str(error)},
            "archive_may_be_resumed": True,
            "provenance": {"git": core.git_provenance(), "protected_file_sha256": core.protected_hashes(), "protocol_sha256": core.sha256_file(PROTOCOL_PATH), "runner_sha256": core.sha256_file(Path(__file__))},
            "single_writer": {"writer_id": writer_id, "lock": "WRITER.lock", "state": "closed"},
        },
    )
    terminal_state("SOURCE_OR_LICENSE_GATE_FAILURE_NO_EVALUATION", writer_id)


def run(protocol: dict[str, Any], writer_id: str) -> int:
    if OUTPUT_ROOT.exists():
        raise SourceGateFailure(f"P1b3 output root already exists: {OUTPUT_ROOT}")
    root, archive, extracted = archive_paths(protocol)
    if root.exists():
        raise SourceGateFailure(f"P1b3 materialization root already exists: {root}")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=False)
    core.write_json_new(
        OUTPUT_ROOT / "WRITER.lock",
        {"protocol_id": protocol["protocol_id"], "writer_id": writer_id, "pid": os.getpid(), "started_at": utc_now(), "stage": "source_license_materialization", "state": "active_single_writer", "a_access_count": 0},
    )
    try:
        if not PARENT_P1B2_PROTOCOL.is_file():
            raise SourceGateFailure("P1b2 capacity protocol is missing")
        root.mkdir(parents=True, exist_ok=False)
        page = official_page_evidence(protocol)
        head = archive_head_evidence(protocol)
        disk = verify_disk_space(protocol)
        initial = {
            "schema_version": 1,
            "artifact_type": "v29_p1b3_aishell1_source_gate_initial_receipt",
            "protocol_id": protocol["protocol_id"],
            "created_at": utc_now(),
            "status": "AISHELL1_SOURCE_GATE_ACTIVE",
            "a_access_count": 0,
            "dataset_a_accessed": False,
            "parent_capacity_protocol": {"path": str(PARENT_P1B2_PROTOCOL.relative_to(REPO_ROOT)).replace("\\", "/"), "sha256": core.sha256_file(PARENT_P1B2_PROTOCOL)},
            "official_page": page,
            "archive_head": head,
            "disk": disk,
            "provenance": {"git": core.git_provenance(), "protected_file_sha256": core.protected_hashes(), "protocol_sha256": core.sha256_file(PROTOCOL_PATH), "runner_sha256": core.sha256_file(Path(__file__)), "environment": core.hardware_provenance()},
            "single_writer": {"writer_id": writer_id, "lock": "WRITER.lock", "state": "active"},
        }
        core.write_json_new(OUTPUT_ROOT / "P1B3_AISHELL1_SOURCE_GATE_INITIAL_RECEIPT.json", initial)
        download = download_archive(protocol, archive)
        core.write_json_new(OUTPUT_ROOT / "P1B3_AISHELL1_DOWNLOAD_RECEIPT.json", download)
        materialized = extract_and_validate(protocol, archive, extracted)
        final = {
            "schema_version": 1,
            "artifact_type": "v29_p1b3_aishell1_source_gate_pass_receipt",
            "protocol_id": protocol["protocol_id"],
            "created_at": utc_now(),
            "status": "AISHELL1_SOURCE_GATE_PASS_TO_P1B3_ADAPTER_PREPARE",
            "decision": "PASS",
            "a_access_count": 0,
            "dataset_a_accessed": False,
            "official_page": page,
            "archive_head": head,
            "download": {"path": str(archive), "sha256": download["sha256"], "bytes": download["bytes"]},
            "materialized": materialized,
            "source_disjoint_from_historical_aishell3_tests": True,
            "provenance": {"git": core.git_provenance(), "protected_file_sha256": core.protected_hashes(), "protocol_sha256": core.sha256_file(PROTOCOL_PATH), "runner_sha256": core.sha256_file(Path(__file__))},
            "next_action": "register a fresh P1b3 timestamp adapter and 60+60 speaker external dev/test from this source; do not use Dataset A",
            "single_writer": {"writer_id": writer_id, "lock": "WRITER.lock", "state": "closed"},
        }
        core.write_json_new(OUTPUT_ROOT / "P1B3_AISHELL1_SOURCE_GATE_PASS_RECEIPT.json", final)
        terminal_state(final["status"], writer_id)
        return 0
    except Exception as error:
        write_failure(protocol, writer_id, error)
        return 2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--writer-id", default=f"codex-v29-p1b3-source-{uuid.uuid4().hex[:12]}")
    args = parser.parse_args()
    protocol = load_protocol()
    exit_code = run(protocol, str(args.writer_id))
    if exit_code:
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
