#!/usr/bin/env python3
"""Write the immutable recovery receipt for the interrupted V29 P1b3 source attempt.

The recovery intentionally has no network, model, audio, or Dataset A action.
It uses the Windows process-query API rather than spawning a process-listing
command, because the first interruption-freeze successor stopped after only
writing its lock while doing that child-process query.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import uuid
from ctypes import wintypes
from pathlib import Path
from typing import Any

from src import v29_p1b_timestamp_adapter as core


REPO_ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = REPO_ROOT / "configs" / "v29_p1b3ii_aishell1_interruption_recovery_protocol.json"
OUTPUT_ROOT = REPO_ROOT / "outputs" / "v29_p1b3ii_aishell1_interruption_recovery"
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
STILL_ACTIVE = 259
ERROR_INVALID_PARAMETER = 87


class RecoveryFailure(RuntimeError):
    """The registered interrupted-state evidence no longer matches disk/runtime state."""


def utc_now() -> str:
    return core.utc_now()


def invocation_provenance() -> dict[str, Any]:
    return {"python_executable": sys.executable, "argv": list(sys.argv), "cwd": os.getcwd()}


def resolve_protocol_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT)).replace("\\", "/")
    except ValueError:
        return str(path)


def snapshot_frozen_file(spec: dict[str, Any]) -> dict[str, Any]:
    path = resolve_protocol_path(str(spec["path"]))
    if not path.is_file():
        raise RecoveryFailure(f"frozen input missing: {path}")
    observed = {"path": display_path(path), "bytes": path.stat().st_size, "sha256": core.sha256_file(path)}
    if observed["bytes"] != int(spec["bytes"]) or observed["sha256"] != str(spec["sha256"]):
        raise RecoveryFailure(f"frozen input hash or size mismatch: {path}")
    return observed


def windows_process_liveness(pid: int) -> dict[str, Any]:
    if os.name != "nt":
        raise RecoveryFailure("registered Windows process-absence check is unavailable on this platform")
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel32.GetExitCodeProcess.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        error = ctypes.get_last_error()
        return {
            "method": "kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION)",
            "pid": pid,
            "handle_opened": False,
            "last_error": error,
            "running": False if error == ERROR_INVALID_PARAMETER else None,
        }
    exit_code = wintypes.DWORD()
    try:
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
            raise RecoveryFailure(f"GetExitCodeProcess failed for PID {pid}: {ctypes.get_last_error()}")
        return {
            "method": "kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION)",
            "pid": pid,
            "handle_opened": True,
            "last_error": 0,
            "exit_code": int(exit_code.value),
            "running": int(exit_code.value) == STILL_ACTIVE,
        }
    finally:
        if not kernel32.CloseHandle(handle):
            raise RecoveryFailure(f"CloseHandle failed for PID {pid}: {ctypes.get_last_error()}")


def load_protocol() -> dict[str, Any]:
    if not PROTOCOL_PATH.is_file():
        raise RecoveryFailure(f"missing recovery protocol: {PROTOCOL_PATH}")
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    if protocol.get("protocol_id") != "XH-202615-V29-P1b3ii-AISHELL1-interruption-recovery-v1":
        raise RecoveryFailure("unexpected P1b3ii recovery protocol ID")
    if len(protocol.get("frozen_input_files", [])) != 9:
        raise RecoveryFailure("recovery protocol must bind all nine frozen interruption inputs")
    return protocol


def validate_interrupted_state(protocol: dict[str, Any]) -> dict[str, Any]:
    frozen = [snapshot_frozen_file(spec) for spec in protocol["frozen_input_files"]]
    old = protocol["old_attempt_state"]
    archive = frozen[-1]
    expected_full = int(old["expected_archive_bytes"])
    if not 0 < int(archive["bytes"]) < expected_full:
        raise RecoveryFailure("partial archive is not strictly between zero and frozen full archive size")

    missing = {}
    for value in old["required_absent_parent_artifacts"]:
        missing[value] = not resolve_protocol_path(value).exists()
    if not all(missing.values()):
        raise RecoveryFailure("a registered parent or first-freeze terminal artifact now exists")
    extraction_root = resolve_protocol_path(str(old["required_absent_extraction_root"]))
    if extraction_root.exists():
        raise RecoveryFailure("an extraction tree exists, so this is not download-only interruption state")

    first_freeze_root = REPO_ROOT / protocol["lineage"]["first_interruption_output"]
    first_freeze_files = sorted(path.name for path in first_freeze_root.iterdir() if path.is_file())
    if first_freeze_files != sorted(old["expected_first_freeze_output_files"]):
        raise RecoveryFailure("first interruption-freeze output no longer has the registered lock-only state")

    source_liveness = windows_process_liveness(int(old["source_writer_pid"]))
    first_freeze_liveness = windows_process_liveness(int(old["first_freeze_writer_pid"]))
    if source_liveness["running"] is not False or first_freeze_liveness["running"] is not False:
        raise RecoveryFailure("a prior writer is live or process liveness is indeterminate")

    parent_initial = json.loads((REPO_ROOT / "outputs/v29_p1b3_aishell1_source_gate/P1B3_AISHELL1_SOURCE_GATE_INITIAL_RECEIPT.json").read_text(encoding="utf-8"))
    source_lock = json.loads((REPO_ROOT / "outputs/v29_p1b3_aishell1_source_gate/WRITER.lock").read_text(encoding="utf-8"))
    first_freeze_lock = json.loads((first_freeze_root / "WRITER.lock").read_text(encoding="utf-8"))
    if parent_initial.get("status") != "AISHELL1_SOURCE_GATE_ACTIVE" or parent_initial.get("a_access_count") != 0 or parent_initial.get("dataset_a_accessed") is not False:
        raise RecoveryFailure("source initial receipt does not preserve the registered zero-A active state")
    if source_lock.get("pid") != int(old["source_writer_pid"]) or source_lock.get("state") != "active_single_writer":
        raise RecoveryFailure("source writer lock differs from registered interrupted state")
    if first_freeze_lock.get("pid") != int(old["first_freeze_writer_pid"]) or first_freeze_lock.get("state") != "active_single_writer":
        raise RecoveryFailure("first interruption-freeze lock differs from registered interrupted state")
    return {
        "frozen_input_files": frozen,
        "partial_archive": {
            **archive,
            "expected_full_bytes": expected_full,
            "bytes_missing": expected_full - int(archive["bytes"]),
            "received_fraction": int(archive["bytes"]) / expected_full,
            "complete": False,
            "modified_by_recovery": False,
        },
        "absent_terminal_artifacts": missing,
        "extraction_root": {"path": str(extraction_root), "exists": False},
        "source_writer_liveness": source_liveness,
        "first_freeze_writer_liveness": first_freeze_liveness,
        "first_freeze_output_files": first_freeze_files,
        "source_initial_summary": {"status": parent_initial["status"], "a_access_count": parent_initial["a_access_count"], "dataset_a_accessed": parent_initial["dataset_a_accessed"]},
        "source_lock_summary": {"writer_id": source_lock.get("writer_id"), "pid": source_lock["pid"], "stage": source_lock.get("stage"), "state": source_lock["state"]},
        "first_freeze_lock_summary": {"writer_id": first_freeze_lock.get("writer_id"), "pid": first_freeze_lock["pid"], "stage": first_freeze_lock.get("stage"), "state": first_freeze_lock["state"]},
    }


def write_final_state(protocol: dict[str, Any], writer_id: str, status: str) -> None:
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


def write_mismatch(protocol: dict[str, Any], writer_id: str, error: BaseException) -> None:
    core.write_json_new(
        OUTPUT_ROOT / "P1B3II_INTERRUPTION_RECOVERY_INFRASTRUCTURE_MISMATCH_RECEIPT.json",
        {
            "schema_version": 1,
            "artifact_type": "v29_p1b3ii_interruption_recovery_infrastructure_mismatch_receipt",
            "protocol_id": protocol["protocol_id"],
            "created_at": utc_now(),
            "status": protocol["decision_policy"]["on_any_mismatch"],
            "decision": "NO_EVALUATION_RESULT",
            "a_access_count": 0,
            "dataset_a_accessed": False,
            "invocation": invocation_provenance(),
            "failure": {"type": type(error).__name__, "message": str(error)},
            "provenance": {"git": core.git_provenance(), "protected_file_sha256": core.protected_hashes(), "protocol_sha256": core.sha256_file(PROTOCOL_PATH), "runner_sha256": core.sha256_file(Path(__file__)), "environment": core.hardware_provenance()},
            "single_writer": {"writer_id": writer_id, "lock": protocol["output"]["lock"], "state": "closed"},
        },
    )
    write_final_state(protocol, writer_id, protocol["decision_policy"]["on_any_mismatch"])


def run(protocol: dict[str, Any], writer_id: str) -> int:
    if OUTPUT_ROOT.exists():
        raise RecoveryFailure(f"recovery output root already exists: {OUTPUT_ROOT}")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=False)
    core.write_json_new(
        OUTPUT_ROOT / protocol["output"]["lock"],
        {"protocol_id": protocol["protocol_id"], "writer_id": writer_id, "pid": os.getpid(), "started_at": utc_now(), "stage": "read_only_interruption_recovery", "state": "active_single_writer", "a_access_count": 0, "dataset_a_accessed": False, "invocation": invocation_provenance()},
    )
    try:
        state = validate_interrupted_state(protocol)
        receipt = {
            "schema_version": 1,
            "artifact_type": "v29_p1b3ii_aishell1_download_interrupted_recovery_receipt",
            "protocol_id": protocol["protocol_id"],
            "created_at": utc_now(),
            "status": protocol["decision_policy"]["on_all_checks_pass"],
            "decision": "FROZEN_NO_EVALUATION_RESULT",
            "a_access_count": 0,
            "dataset_a_accessed": False,
            "external_evaluation_entered": False,
            "invocation": invocation_provenance(),
            "interruption_state": state,
            "interpretation": {
                "source_license_gate_passed": False,
                "archive_materialized": False,
                "archive_integrity_verified": False,
                "speaker_capacity_verified": False,
                "timestamp_adapter_executed": False,
                "embedding_executed": False,
                "dev_or_test_executed": False,
                "cer_or_rr_result_exists": False,
                "old_partial_archive_remains_unmodified": True,
                "old_download_resumption_forbidden": True,
            },
            "next_route": protocol["decision_policy"]["next_route"],
            "provenance": {"git": core.git_provenance(), "protected_file_sha256": core.protected_hashes(), "protocol_sha256": core.sha256_file(PROTOCOL_PATH), "runner_sha256": core.sha256_file(Path(__file__)), "environment": core.hardware_provenance()},
            "single_writer": {"writer_id": writer_id, "lock": protocol["output"]["lock"], "state": "closed"},
        }
        core.write_json_new(OUTPUT_ROOT / protocol["output"]["terminal_receipt"], receipt)
        write_final_state(protocol, writer_id, receipt["status"])
        return 0
    except BaseException as error:
        write_mismatch(protocol, writer_id, error)
        return 2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--writer-id", default=f"codex-v29-p1b3ii-recovery-{uuid.uuid4().hex[:12]}")
    args = parser.parse_args()
    protocol = load_protocol()
    exit_code = run(protocol, str(args.writer_id))
    if exit_code:
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
