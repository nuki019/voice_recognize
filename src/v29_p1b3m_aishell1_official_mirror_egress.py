#!/usr/bin/env python3
"""Bounded, content-discarding official AISHELL-1 mirror egress gate for V29 P1b.

This source-stage runner reads the official OpenSLR landing page, makes only
three 512 KiB HTTP Range requests per page-listed mirror, discards bytes to
the Windows NUL device, and writes immutable receipts.  It never resumes the
old archive and never enters target-speaker or Dataset A evaluation.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

from src import v29_p1b_timestamp_adapter as core


REPO_ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = REPO_ROOT / "configs" / "v29_p1b3m_aishell1_official_mirror_egress_protocol.json"
OUTPUT_ROOT = REPO_ROOT / "outputs" / "v29_p1b3m_aishell1_official_mirror_egress_gate"
MARKER = "__P1B3M_CURL_METRICS__"


class EgressFailure(RuntimeError):
    """The source-page or frozen predecessor evidence does not meet protocol."""


def utc_now() -> str:
    return core.utc_now()


def invocation_provenance() -> dict[str, Any]:
    return {"python_executable": sys.executable, "argv": list(sys.argv), "cwd": os.getcwd()}


def resolve_protocol_path(value: str) -> Path:
    candidate = Path(value)
    return candidate if candidate.is_absolute() else REPO_ROOT / candidate


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT)).replace("\\", "/")
    except ValueError:
        return str(path)


def snapshot_file(spec: dict[str, Any]) -> dict[str, Any]:
    path = resolve_protocol_path(str(spec["path"]))
    if not path.is_file():
        raise EgressFailure(f"frozen predecessor receipt missing: {path}")
    snapshot = {"path": display_path(path), "bytes": path.stat().st_size, "sha256": core.sha256_file(path)}
    if snapshot["bytes"] != int(spec["bytes"]) or snapshot["sha256"] != str(spec["sha256"]):
        raise EgressFailure(f"frozen predecessor receipt drifted: {path}")
    return snapshot


def snapshot_old_archive(protocol: dict[str, Any]) -> dict[str, Any]:
    spec = protocol["old_partial_archive"]
    path = resolve_protocol_path(str(spec["path"]))
    if not path.is_file():
        raise EgressFailure(f"old partial archive missing: {path}")
    snapshot = {"path": str(path), "bytes": path.stat().st_size, "sha256": core.sha256_file(path)}
    if snapshot["bytes"] != int(spec["bytes"]) or snapshot["sha256"] != str(spec["sha256"]):
        raise EgressFailure("old partial archive changed before egress probes")
    if not 0 < snapshot["bytes"] < int(spec["expected_full_bytes"]):
        raise EgressFailure("old partial archive is not the frozen incomplete byte range")
    return snapshot


def load_protocol() -> dict[str, Any]:
    if not PROTOCOL_PATH.is_file():
        raise EgressFailure(f"missing egress protocol: {PROTOCOL_PATH}")
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    if protocol.get("protocol_id") != "XH-202615-V29-P1b3m-AISHELL1-official-mirror-egress-gate-v1":
        raise EgressFailure("unexpected P1b3m egress protocol ID")
    probe = protocol["probe"]
    if int(probe["range_bytes"]) != 524288 or list(probe["range_starts"]) != [0, 524288, 1048576] or int(probe["rounds_per_mirror"]) != 3:
        raise EgressFailure("registered bounded Range probe shape drifted")
    if int(probe["minimum_median_speed_bytes_per_second"]) != 1048576:
        raise EgressFailure("registered materialization-rate threshold drifted")
    return protocol


def official_page_evidence(protocol: dict[str, Any]) -> dict[str, Any]:
    page_cfg = protocol["official_page"]
    completed = subprocess.run(
        ["curl.exe", "--fail", "--location", "--silent", "--show-error", "--max-time", "30", str(page_cfg["url"])],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=35,
    )
    if completed.returncode != 0:
        raise EgressFailure(f"cannot fetch official OpenSLR page: {completed.stderr.decode('utf-8', errors='replace')[-500:]}")
    body = completed.stdout.decode("utf-8", errors="strict")
    for phrase in page_cfg["required_text"]:
        if phrase not in body:
            raise EgressFailure(f"official page missing required text: {phrase}")
    found = sorted(set(re.findall(r"https?://[^\"'\s<>]*data_aishell[^\"'\s<>]*", body)))
    expected = list(page_cfg["required_archive_urls"])
    missing = [url for url in expected if url not in found]
    if missing:
        raise EgressFailure(f"official page no longer lists frozen archive URL(s): {missing}")
    return {
        "url": page_cfg["url"],
        "page_sha256": core.sha256_bytes(completed.stdout),
        "matches_discovery_page_sha256": core.sha256_bytes(completed.stdout) == page_cfg["discovery_page_sha256"],
        "required_text_present": True,
        "page_listed_archive_urls": found,
        "frozen_candidate_urls": expected,
    }


def parse_metrics(stdout: bytes) -> tuple[dict[str, Any], str]:
    text = stdout.decode("utf-8", errors="replace")
    if MARKER not in text:
        return {"present": False}, text
    headers, metrics = text.rsplit(MARKER, 1)
    values = metrics.strip().split("|")
    if len(values) != 5:
        return {"present": False, "parse_error": "wrong field count", "raw": metrics.strip()}, headers
    try:
        return {
            "present": True,
            "http_code": int(values[0]),
            "size_download": float(values[1]),
            "speed_download": float(values[2]),
            "time_total": float(values[3]),
            "url_effective": values[4],
        }, headers
    except ValueError as error:
        return {"present": False, "parse_error": str(error), "raw": metrics.strip()}, headers


def probe_once(protocol: dict[str, Any], url: str, start: int, round_index: int) -> dict[str, Any]:
    probe = protocol["probe"]
    length = int(probe["range_bytes"])
    end = start + length - 1
    write_out = f"\\n{MARKER}%{{http_code}}|%{{size_download}}|%{{speed_download}}|%{{time_total}}|%{{url_effective}}\\n"
    command = [
        "curl.exe", "--fail", "--location", "--silent", "--show-error", "--no-progress-meter",
        "--connect-timeout", str(probe["connect_timeout_seconds"]),
        "--max-time", str(probe["max_time_seconds"]),
        "--max-filesize", str(length),
        "--range", f"{start}-{end}",
        "--output", str(probe["discard_response_content_to"]),
        "--dump-header", "-",
        "--write-out", write_out,
        url,
    ]
    try:
        completed = subprocess.run(
            command,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=int(probe["process_timeout_seconds"]),
        )
        metrics, headers = parse_metrics(completed.stdout)
        ranges = re.findall(r"(?im)^content-range:\s*([^\r\n]+)", headers)
        expected_range = f"bytes {start}-{end}/{protocol['old_partial_archive']['expected_full_bytes']}"
        observed_range = ranges[-1].strip() if ranges else None
        exact_range = observed_range is not None and observed_range.lower() == expected_range.lower()
        size_ok = bool(metrics.get("present")) and abs(float(metrics["size_download"]) - length) < 0.5
        status_ok = bool(metrics.get("present")) and int(metrics["http_code"]) == 206
        valid = completed.returncode == 0 and status_ok and size_ok and exact_range
        return {
            "round": round_index,
            "range": {"start": start, "end": end, "bytes": length, "expected_content_range": expected_range},
            "curl_command": command,
            "curl_exit_code": completed.returncode,
            "stderr_tail": completed.stderr.decode("utf-8", errors="replace")[-500:],
            "headers_sha256": core.sha256_bytes(headers.encode("utf-8")),
            "observed_content_range": observed_range,
            "metrics": metrics,
            "checks": {"http_206": status_ok, "exact_payload_bytes": size_ok, "exact_content_range": exact_range},
            "valid": valid,
        }
    except subprocess.TimeoutExpired as error:
        captured = (error.stdout or b"")
        metrics, headers = parse_metrics(captured)
        return {
            "round": round_index,
            "range": {"start": start, "end": end, "bytes": length, "expected_content_range": f"bytes {start}-{end}/{protocol['old_partial_archive']['expected_full_bytes']}"},
            "curl_command": command,
            "curl_exit_code": None,
            "timeout": True,
            "stderr_tail": (error.stderr or b"").decode("utf-8", errors="replace")[-500:],
            "headers_sha256": core.sha256_bytes(headers.encode("utf-8")),
            "observed_content_range": None,
            "metrics": metrics,
            "checks": {"http_206": False, "exact_payload_bytes": False, "exact_content_range": False},
            "valid": False,
        }


def probe_mirror(protocol: dict[str, Any], url: str) -> dict[str, Any]:
    rows = [probe_once(protocol, url, int(start), index + 1) for index, start in enumerate(protocol["probe"]["range_starts"])]
    speeds = [float(row["metrics"]["speed_download"]) for row in rows if row.get("valid") and row.get("metrics", {}).get("present")]
    median_speed = statistics.median(speeds) if len(speeds) == len(rows) else None
    eligible = bool(all(row.get("valid") for row in rows)) and median_speed is not None and median_speed >= float(protocol["probe"]["minimum_median_speed_bytes_per_second"])
    return {"url": url, "probes": rows, "all_ranges_valid": all(row.get("valid") for row in rows), "median_speed_download_bytes_per_second": median_speed, "eligible": eligible}


def select_mirror(results: list[dict[str, Any]]) -> dict[str, Any] | None:
    eligible = [result for result in results if result["eligible"]]
    if not eligible:
        return None
    return sorted(eligible, key=lambda item: (-float(item["median_speed_download_bytes_per_second"]), item["url"]))[0]


def write_final_state(protocol: dict[str, Any], writer_id: str, status: str) -> None:
    core.write_json_new(
        OUTPUT_ROOT / protocol["output"]["terminal_state"],
        {"schema_version": 1, "protocol_id": protocol["protocol_id"], "writer_id": writer_id, "state": "closed", "status": status, "closed_at": utc_now(), "a_access_count": 0, "dataset_a_accessed": False, "invocation": invocation_provenance()},
    )


def write_failure(protocol: dict[str, Any], writer_id: str, error: BaseException) -> None:
    core.write_json_new(
        OUTPUT_ROOT / "P1B3M_OFFICIAL_MIRROR_EGRESS_INFRASTRUCTURE_FAILURE_RECEIPT.json",
        {
            "schema_version": 1,
            "artifact_type": "v29_p1b3m_official_mirror_egress_infrastructure_failure_receipt",
            "protocol_id": protocol["protocol_id"],
            "created_at": utc_now(),
            "status": protocol["decision_policy"]["infrastructure_failure_status"],
            "decision": "NO_EVALUATION_RESULT",
            "a_access_count": 0,
            "dataset_a_accessed": False,
            "invocation": invocation_provenance(),
            "failure": {"type": type(error).__name__, "message": str(error)},
            "provenance": {"git": core.git_provenance(), "protected_file_sha256": core.protected_hashes(), "protocol_sha256": core.sha256_file(PROTOCOL_PATH), "runner_sha256": core.sha256_file(Path(__file__)), "environment": core.hardware_provenance()},
            "single_writer": {"writer_id": writer_id, "lock": protocol["output"]["lock"], "state": "closed"},
        },
    )
    write_final_state(protocol, writer_id, protocol["decision_policy"]["infrastructure_failure_status"])


def run(protocol: dict[str, Any], writer_id: str) -> int:
    if OUTPUT_ROOT.exists():
        raise EgressFailure(f"egress output root already exists: {OUTPUT_ROOT}")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=False)
    core.write_json_new(
        OUTPUT_ROOT / protocol["output"]["lock"],
        {"protocol_id": protocol["protocol_id"], "writer_id": writer_id, "pid": os.getpid(), "started_at": utc_now(), "stage": "official_page_and_bounded_range_probes", "state": "active_single_writer", "a_access_count": 0, "dataset_a_accessed": False, "invocation": invocation_provenance()},
    )
    try:
        parents = [snapshot_file(spec) for spec in protocol["parent_receipts"]]
        archive_before = snapshot_old_archive(protocol)
        page = official_page_evidence(protocol)
        initial = {
            "schema_version": 1,
            "artifact_type": "v29_p1b3m_official_mirror_egress_initial_receipt",
            "protocol_id": protocol["protocol_id"],
            "created_at": utc_now(),
            "status": "P1B3M_OFFICIAL_MIRROR_EGRESS_ACTIVE",
            "a_access_count": 0,
            "dataset_a_accessed": False,
            "external_evaluation_entered": False,
            "parent_receipts": parents,
            "old_partial_archive_before_probes": archive_before,
            "official_page": page,
            "probe_contract": protocol["probe"],
            "selection_rule": protocol["selection_rule"],
            "provenance": {"git": core.git_provenance(), "protected_file_sha256": core.protected_hashes(), "protocol_sha256": core.sha256_file(PROTOCOL_PATH), "runner_sha256": core.sha256_file(Path(__file__)), "environment": core.hardware_provenance()},
            "invocation": invocation_provenance(),
            "single_writer": {"writer_id": writer_id, "lock": protocol["output"]["lock"], "state": "active"},
        }
        core.write_json_new(OUTPUT_ROOT / protocol["output"]["initial_receipt"], initial)
        results = [probe_mirror(protocol, url) for url in protocol["official_page"]["required_archive_urls"]]
        archive_after = snapshot_old_archive(protocol)
        if archive_after != archive_before:
            raise EgressFailure("old partial archive changed during content-discarding mirror probes")
        selected = select_mirror(results)
        passed = selected is not None
        status = protocol["decision_policy"]["pass_status"] if passed else protocol["decision_policy"]["no_go_status"]
        final = {
            "schema_version": 1,
            "artifact_type": "v29_p1b3m_official_mirror_egress_gate_receipt",
            "protocol_id": protocol["protocol_id"],
            "created_at": utc_now(),
            "status": status,
            "decision": "PASS_TO_NEW_SOURCE_GATE" if passed else "NO_GO_NO_MATERIALIZATION",
            "a_access_count": 0,
            "dataset_a_accessed": False,
            "external_evaluation_entered": False,
            "old_partial_archive_before_probes": archive_before,
            "old_partial_archive_after_probes": archive_after,
            "results": results,
            "selected_official_mirror": selected["url"] if selected else None,
            "selected_median_speed_download_bytes_per_second": selected["median_speed_download_bytes_per_second"] if selected else None,
            "next_route": protocol["decision_policy"]["next_on_pass"] if passed else protocol["decision_policy"]["next_on_no_go"],
            "interpretation": {"response_content_written_to_disk": False, "old_partial_archive_resumed": False, "source_materialized": False, "timestamp_adapter_executed": False, "embedding_executed": False, "dev_or_test_executed": False, "cer_or_rr_result_exists": False},
            "provenance": {"git": core.git_provenance(), "protected_file_sha256": core.protected_hashes(), "protocol_sha256": core.sha256_file(PROTOCOL_PATH), "runner_sha256": core.sha256_file(Path(__file__)), "environment": core.hardware_provenance()},
            "invocation": invocation_provenance(),
            "single_writer": {"writer_id": writer_id, "lock": protocol["output"]["lock"], "state": "closed"},
        }
        core.write_json_new(OUTPUT_ROOT / protocol["output"]["terminal_receipt"], final)
        write_final_state(protocol, writer_id, status)
        return 0 if passed else 3
    except BaseException as error:
        write_failure(protocol, writer_id, error)
        return 2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--writer-id", default=f"codex-v29-p1b3m-egress-{uuid.uuid4().hex[:12]}")
    args = parser.parse_args()
    protocol = load_protocol()
    exit_code = run(protocol, str(args.writer_id))
    if exit_code:
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
