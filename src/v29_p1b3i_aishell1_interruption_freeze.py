#!/usr/bin/env python3
"""Freeze a cancelled V29 P1b3 AISHELL-1 download as an immutable no-result receipt.

This successor is intentionally read-only with respect to the original P1b3
output and the partial archive.  It establishes that the original writer is
no longer present, records the incomplete byte-exact artifact, and leaves any
future mirror choice to a separately registered source-gate successor.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

from src import v29_p1b_timestamp_adapter as core


REPO_ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = REPO_ROOT / "configs" / "v29_p1b3i_aishell1_interruption_freeze_protocol.json"
PARENT_PROTOCOL_PATH = REPO_ROOT / "configs" / "v29_p1b3_aishell1_source_gate_protocol.json"
PARENT_RUNNER_PATH = REPO_ROOT / "src" / "v29_p1b3_aishell1_source_gate.py"
PARENT_CAPACITY_PROTOCOL = REPO_ROOT / "configs" / "v29_p1b2_wake_text_aligned_enrollment_protocol.json"
PARENT_OUTPUT_ROOT = REPO_ROOT / "outputs" / "v29_p1b3_aishell1_source_gate"
OUTPUT_ROOT = REPO_ROOT / "outputs" / "v29_p1b3i_aishell1_interruption_freeze"


class FreezeFailure(RuntimeError):
    """The old attempt does not match the narrowly registered interruption state."""


def utc_now() -> str:
    return core.utc_now()


def invocation_provenance() -> dict[str, Any]:
    return {
        "python_executable": sys.executable,
        "argv": list(sys.argv),
        "cwd": os.getcwd(),
    }


def relative_or_absolute(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT)).replace("\\", "/")
    except ValueError:
        return str(path)


def file_snapshot(path: Path, *, require_file: bool = True) -> dict[str, Any]:
    if require_file and not path.is_file():
        raise FreezeFailure(f"required file missing: {path}")
    if not path.is_file():
        return {"path": relative_or_absolute(path), "exists": False}
    return {
        "path": relative_or_absolute(path),
        "exists": True,
        "bytes": path.stat().st_size,
        "sha256": core.sha256_file(path),
    }


def load_protocol() -> dict[str, Any]:
    if not PROTOCOL_PATH.is_file():
        raise FreezeFailure(f"missing successor protocol: {PROTOCOL_PATH}")
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    if protocol.get("protocol_id") != "XH-202615-V29-P1b3i-AISHELL1-interruption-freeze-v1":
        raise FreezeFailure("unexpected P1b3 interruption-freeze protocol ID")
    if protocol["lineage"]["parent_protocol"] != "XH-202615-V29-P1b3-AISHELL1-source-gate-v1":
        raise FreezeFailure("parent protocol lineage drifted")
    return protocol


def tasklist_pid_evidence(pid: int) -> dict[str, Any]:
    completed = subprocess.run(
        ["tasklist.exe", "/FO", "CSV", "/NH", "/FI", f"PID eq {pid}"],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    output = completed.stdout.decode("utf-8", errors="replace")
    # A valid CSV task row contains the exact PID in its second field.  The
    # raw output hash is retained so this absence check can be audited later.
    pid_present = f'"{pid}"' in output
    return {
        "command": ["tasklist.exe", "/FO", "CSV", "/NH", "/FI", f"PID eq {pid}"],
        "exit_code": completed.returncode,
        "stdout_sha256": core.sha256_bytes(completed.stdout),
        "stdout": output.strip(),
        "pid_present": pid_present,
    }


def parent_state(protocol: dict[str, Any]) -> dict[str, Any]:
    parent_initial = PARENT_OUTPUT_ROOT / "P1B3_AISHELL1_SOURCE_GATE_INITIAL_RECEIPT.json"
    parent_lock = PARENT_OUTPUT_ROOT / "WRITER.lock"
    initial_file = file_snapshot(parent_initial)
    lock_file = file_snapshot(parent_lock)
    parent_protocol = file_snapshot(PARENT_PROTOCOL_PATH)
    parent_runner = file_snapshot(PARENT_RUNNER_PATH)
    capacity_protocol = file_snapshot(PARENT_CAPACITY_PROTOCOL)

    initial = json.loads(parent_initial.read_text(encoding="utf-8"))
    lock = json.loads(parent_lock.read_text(encoding="utf-8"))
    old = protocol["frozen_old_attempt"]
    if initial.get("protocol_id") != protocol["lineage"]["parent_protocol"]:
        raise FreezeFailure("parent initial receipt protocol ID mismatch")
    if initial.get("status") != old["expected_initial_status"]:
        raise FreezeFailure("parent initial receipt does not have the registered active status")
    if initial.get("a_access_count") != 0 or initial.get("dataset_a_accessed") is not False:
        raise FreezeFailure("parent initial receipt does not prove zero Dataset A access")
    if lock.get("protocol_id") != protocol["lineage"]["parent_protocol"]:
        raise FreezeFailure("parent lock protocol ID mismatch")
    if int(lock.get("pid", -1)) != int(old["expected_old_writer_pid"]):
        raise FreezeFailure("parent lock PID differs from the frozen interruption target")
    if lock.get("state") != "active_single_writer":
        raise FreezeFailure("parent lock state is no longer the registered interrupted state")

    archive = Path(old["expected_archive_path"])
    archive_file = file_snapshot(archive)
    expected_bytes = int(old["expected_archive_bytes"])
    received_bytes = int(archive_file["bytes"])
    if received_bytes <= 0 or received_bytes >= expected_bytes:
        raise FreezeFailure("partial archive is not strictly between zero and the frozen full length")

    absent_parent_artifacts: dict[str, bool] = {}
    for name in old["required_absent_parent_terminal_artifacts"]:
        path = PARENT_OUTPUT_ROOT / name
        absent_parent_artifacts[name] = not path.exists()
    if not all(absent_parent_artifacts.values()):
        raise FreezeFailure("a parent terminal artifact exists; do not freeze it as an interrupted attempt")

    extraction_root = archive.parents[1] / "source_audio"
    if extraction_root.exists():
        raise FreezeFailure("an extracted source tree exists; do not freeze this as a download-only interruption")

    pid_evidence = tasklist_pid_evidence(int(old["expected_old_writer_pid"]))
    if pid_evidence["exit_code"] != 0:
        raise FreezeFailure("tasklist PID check failed")
    if pid_evidence["pid_present"]:
        raise FreezeFailure("parent writer PID is currently present; do not create a competing terminal receipt")

    source = json.loads(PARENT_PROTOCOL_PATH.read_text(encoding="utf-8"))["source"]
    if int(source["expected_content_length_bytes"]) != expected_bytes:
        raise FreezeFailure("parent source byte length differs from the successor freeze protocol")
    return {
        "parent_initial_receipt": initial_file,
        "parent_writer_lock": lock_file,
        "parent_protocol": parent_protocol,
        "parent_runner": parent_runner,
        "parent_capacity_protocol": capacity_protocol,
        "parent_initial_summary": {
            "status": initial["status"],
            "created_at": initial["created_at"],
            "a_access_count": initial["a_access_count"],
            "dataset_a_accessed": initial["dataset_a_accessed"],
        },
        "parent_lock_summary": {
            "writer_id": lock.get("writer_id"),
            "pid": lock["pid"],
            "started_at": lock.get("started_at"),
            "stage": lock.get("stage"),
            "state": lock["state"],
            "a_access_count": lock.get("a_access_count"),
        },
        "pid_absence_evidence": pid_evidence,
        "partial_archive": {
            **archive_file,
            "expected_bytes": expected_bytes,
            "bytes_missing": expected_bytes - received_bytes,
            "received_fraction": received_bytes / expected_bytes,
            "complete": False,
            "must_not_be_resumed_or_modified_by_this_successor": True,
        },
        "parent_terminal_artifacts_absent": absent_parent_artifacts,
        "extraction_root": {"path": str(extraction_root), "exists": False},
    }


def write_terminal_state(protocol: dict[str, Any], writer_id: str, status: str) -> None:
    core.write_json_new(
        OUTPUT_ROOT / protocol["output"]["terminal_state"],
        {
            "schema_version": 1,
            "protocol_id": protocol["protocol_id"],
            "writer_id": writer_id,
            "state": "closed",
            "status": status,
            "closed_at": utc_now(),
            "a_access_count": 0,
            "dataset_a_accessed": False,
            "invocation": invocation_provenance(),
        },
    )


def write_infrastructure_mismatch(protocol: dict[str, Any], writer_id: str, error: BaseException) -> None:
    core.write_json_new(
        OUTPUT_ROOT / "P1B3I_INTERRUPTION_FREEZE_INFRASTRUCTURE_MISMATCH_RECEIPT.json",
        {
            "schema_version": 1,
            "artifact_type": "v29_p1b3i_interruption_freeze_infrastructure_mismatch_receipt",
            "protocol_id": protocol["protocol_id"],
            "created_at": utc_now(),
            "status": protocol["decision_policy"]["on_integrity_or_writer_state_mismatch"],
            "decision": "NO_EVALUATION_RESULT",
            "a_access_count": 0,
            "dataset_a_accessed": False,
            "invocation": invocation_provenance(),
            "failure": {"type": type(error).__name__, "message": str(error)},
            "provenance": {
                "git": core.git_provenance(),
                "protected_file_sha256": core.protected_hashes(),
                "protocol_sha256": core.sha256_file(PROTOCOL_PATH),
                "runner_sha256": core.sha256_file(Path(__file__)),
                "environment": core.hardware_provenance(),
            },
            "single_writer": {"writer_id": writer_id, "lock": protocol["output"]["lock"], "state": "closed"},
        },
    )
    write_terminal_state(protocol, writer_id, protocol["decision_policy"]["on_integrity_or_writer_state_mismatch"])


def run(protocol: dict[str, Any], writer_id: str) -> int:
    if OUTPUT_ROOT.exists():
        raise FreezeFailure(f"successor output root already exists: {OUTPUT_ROOT}")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=False)
    core.write_json_new(
        OUTPUT_ROOT / protocol["output"]["lock"],
        {
            "protocol_id": protocol["protocol_id"],
            "writer_id": writer_id,
            "pid": os.getpid(),
            "started_at": utc_now(),
            "stage": "read_only_interruption_freeze",
            "state": "active_single_writer",
            "a_access_count": 0,
            "dataset_a_accessed": False,
            "invocation": invocation_provenance(),
        },
    )
    try:
        snapshot = parent_state(protocol)
        receipt = {
            "schema_version": 1,
            "artifact_type": "v29_p1b3_aishell1_download_interrupted_freeze_receipt",
            "protocol_id": protocol["protocol_id"],
            "created_at": utc_now(),
            "status": protocol["decision_policy"]["on_all_checks_pass"],
            "decision": "FROZEN_NO_EVALUATION_RESULT",
            "a_access_count": 0,
            "dataset_a_accessed": False,
            "external_evaluation_entered": False,
            "invocation": invocation_provenance(),
            "parent_attempt": snapshot,
            "interpretation": {
                "source_license_gate_passed": False,
                "archive_materialized": False,
                "archive_integrity_verified": False,
                "speaker_capacity_verified": False,
                "timestamp_adapter_executed": False,
                "embedding_executed": False,
                "dev_or_test_executed": False,
                "cer_or_rr_result_exists": False,
                "parent_download_resumption_forbidden": True,
            },
            "next_route": protocol["decision_policy"]["next_route"],
            "provenance": {
                "git": core.git_provenance(),
                "protected_file_sha256": core.protected_hashes(),
                "protocol_sha256": core.sha256_file(PROTOCOL_PATH),
                "runner_sha256": core.sha256_file(Path(__file__)),
                "environment": core.hardware_provenance(),
            },
            "single_writer": {"writer_id": writer_id, "lock": protocol["output"]["lock"], "state": "closed"},
        }
        core.write_json_new(OUTPUT_ROOT / protocol["output"]["terminal_receipt"], receipt)
        write_terminal_state(protocol, writer_id, receipt["status"])
        return 0
    except BaseException as error:
        write_infrastructure_mismatch(protocol, writer_id, error)
        return 2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--writer-id", default=f"codex-v29-p1b3i-freeze-{uuid.uuid4().hex[:12]}")
    args = parser.parse_args()
    protocol = load_protocol()
    exit_code = run(protocol, str(args.writer_id))
    if exit_code:
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
