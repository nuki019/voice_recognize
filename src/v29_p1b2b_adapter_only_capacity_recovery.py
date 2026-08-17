#!/usr/bin/env python3
"""Strict P1b adapter-only recovery after the P1b2a schema failure.

No dev/test, target-speaker decision, CER/RR calculation, or Dataset A action
is present here.  The only permitted model work is two strict forced-alignment
and two CAM++ embedding passes over the registered 100 external wake files.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from src import v29_p1b2_timestamp_adapter as p1b2
from src import v29_p1b_timestamp_adapter as core


REPO_ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = REPO_ROOT / "configs" / "v29_p1b2b_adapter_only_capacity_recovery_protocol.json"
OUTPUT_ROOT = REPO_ROOT / "outputs" / "v29_p1b2b_adapter_only_capacity_recovery"
PARENT_P1B2_OUTPUT_ROOT = REPO_ROOT / "outputs" / "v29_p1b2_wake_text_aligned_successor"


class AdapterRecoveryFailure(RuntimeError):
    pass


def utc_now() -> str:
    return core.utc_now()


def invocation() -> dict[str, Any]:
    return {"python_executable": sys.executable, "argv": list(sys.argv), "cwd": os.getcwd()}


def resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def snapshot(spec: dict[str, Any]) -> dict[str, Any]:
    path = resolve(str(spec["path"]))
    if not path.is_file():
        raise AdapterRecoveryFailure(f"frozen parent artifact missing: {path}")
    result = {"path": str(path.relative_to(REPO_ROOT)).replace("\\", "/"), "bytes": path.stat().st_size, "sha256": core.sha256_file(path)}
    if result["bytes"] != int(spec["bytes"]) or result["sha256"] != str(spec["sha256"]):
        raise AdapterRecoveryFailure(f"frozen parent artifact drifted: {path}")
    return result


def load_protocol() -> dict[str, Any]:
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    if protocol.get("protocol_id") != "XH-202615-V29-P1b2b-AISHELL3-adapter-only-capacity-recovery-v1":
        raise AdapterRecoveryFailure("unexpected P1b2b protocol ID")
    required = protocol.get("future_external_data_requirements")
    if not isinstance(required, dict) or int(required.get("new_speakers_required_minimum", -1)) != 120:
        raise AdapterRecoveryFailure("P1b2b must include frozen future_external_data_requirements with 120 speakers")
    if int(protocol["adapter_probe"]["wake_count"]) != 100 or int(protocol["adapter_probe"]["required_three_segment_rows"]) != 100:
        raise AdapterRecoveryFailure("P1b2b adapter cardinality drifted")
    return protocol


def assert_preflight(protocol: dict[str, Any], outcome: dict[str, Any]) -> None:
    capacity = outcome["capacity"]
    for key, expected in protocol["preflight_contract"].items():
        if capacity.get(key) != expected:
            raise AdapterRecoveryFailure(f"preflight drift {key}: {capacity.get(key)!r} != {expected!r}")
    if not capacity["adapter_preflight_pass"] or capacity["future_data_pool_preflight_pass"]:
        raise AdapterRecoveryFailure("P1b2b requires adapter pool pass and future capacity failure")


def provenance(with_model: bool) -> dict[str, Any]:
    result: dict[str, Any] = {
        "git": core.git_provenance(),
        "protected_file_sha256": core.protected_hashes(),
        "protocol_sha256": core.sha256_file(PROTOCOL_PATH),
        "runner_sha256": core.sha256_file(Path(__file__)),
        "environment": core.hardware_provenance(),
    }
    if with_model:
        result["model"] = core.model_manifest()
    return result


def write_terminal(protocol: dict[str, Any], writer_id: str, status: str) -> None:
    core.write_json_new(
        OUTPUT_ROOT / protocol["output"]["terminal_state"],
        {"schema_version": 1, "protocol_id": protocol["protocol_id"], "writer_id": writer_id, "state": "closed", "status": status, "closed_at": utc_now(), "a_access_count": 0, "dataset_a_accessed": False, "invocation": invocation()},
    )


def write_failure(protocol: dict[str, Any], writer_id: str, error: BaseException, adapter_invalid: bool) -> None:
    status_key = "adapter_failure_status" if adapter_invalid else "infrastructure_failure_status"
    output_key = "adapter_no_go_receipt" if adapter_invalid else "infrastructure_failure_receipt"
    core.write_json_new(
        OUTPUT_ROOT / protocol["output"][output_key],
        {
            "schema_version": 1,
            "artifact_type": "v29_p1b2b_adapter_only_failure_receipt",
            "protocol_id": protocol["protocol_id"],
            "created_at": utc_now(),
            "status": protocol["decision_policy"][status_key],
            "decision": "NO_GO_STOP_BEFORE_EXTERNAL_EVALUATION" if adapter_invalid else "NO_EVALUATION_RESULT",
            "a_access_count": 0,
            "dataset_a_accessed": False,
            "external_evaluation_entered": False,
            "failure": {"type": type(error).__name__, "message": str(error)},
            "next_route": protocol["decision_policy"]["next_on_adapter_failure"] if adapter_invalid else "repair only infrastructure in a new successor; do not access Dataset A or run dev/test",
            "provenance": provenance(with_model=False),
            "invocation": invocation(),
            "single_writer": {"writer_id": writer_id, "lock": protocol["output"]["lock"], "state": "closed"},
        },
    )
    write_terminal(protocol, writer_id, protocol["decision_policy"][status_key])


def run(protocol: dict[str, Any], writer_id: str) -> int:
    if OUTPUT_ROOT.exists():
        raise AdapterRecoveryFailure(f"P1b2b output root already exists: {OUTPUT_ROOT}")
    if PARENT_P1B2_OUTPUT_ROOT.exists():
        raise AdapterRecoveryFailure("P1b2 output appeared; refuse parallel lineage")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=False)
    core.OUTPUT_ROOT = OUTPUT_ROOT
    core.write_json_new(
        OUTPUT_ROOT / protocol["output"]["lock"],
        {"protocol_id": protocol["protocol_id"], "writer_id": writer_id, "pid": os.getpid(), "started_at": utc_now(), "stage": "adapter_only_strict_timestamp_and_embedding", "state": "active_single_writer", "a_access_count": 0, "dataset_a_accessed": False, "invocation": invocation()},
    )
    try:
        parents = [snapshot(spec) for spec in protocol["frozen_parent_artifacts"]]
        outcome = p1b2.preflight(protocol)
        assert_preflight(protocol, outcome)
        if PARENT_P1B2_OUTPUT_ROOT.exists():
            raise AdapterRecoveryFailure("P1b2 output appeared during preflight")
        ledger = outcome["ledger"]
        rows = p1b2.build_probe_rows(protocol, outcome["per_speaker"])
        if len(rows) != 100 or len({row["speaker_id"] for row in rows}) != 100:
            raise core.ValidationFailure("registered adapter manifest violates 100 distinct-speaker contract")
        exclusions = [{"row_id": row["row_id"], "speaker_id": row["speaker_id"], "wake_audio_basename": Path(row["wake_audio"]).name, "wake_audio_sha256": row["wake_audio_sha256"], "reason": "P1B2B_adapter_probe_file_excluded_from_any_future_P1b_dev_or_test"} for row in rows]
        core.write_json_new(OUTPUT_ROOT / "P1B2B_HISTORICAL_TEST_EXCLUSION_LEDGER.json", ledger)
        core.write_jsonl_new(OUTPUT_ROOT / "adapter_probe_manifest.jsonl", rows)
        core.write_jsonl_new(OUTPUT_ROOT / "P1B2B_FUTURE_DEV_TEST_FILE_EXCLUSIONS.jsonl", exclusions)
        initial = {
            "schema_version": 1,
            "artifact_type": "v29_p1b2b_adapter_only_successor_initialization_receipt",
            "protocol_id": protocol["protocol_id"],
            "created_at": utc_now(),
            "status": "P1B2B_TIMESTAMP_ADAPTER_ONLY_ACTIVE",
            "a_access_count": 0,
            "dataset_a_accessed": False,
            "external_evaluation_entered": False,
            "frozen_parent_artifacts": parents,
            "ledger_counts": ledger["counts"],
            "capacity": outcome["capacity"],
            "capacity_boundary": protocol["capacity_boundary"],
            "provenance": provenance(with_model=True),
            "invocation": invocation(),
            "single_writer": {"writer_id": writer_id, "lock": protocol["output"]["lock"], "state": "active"},
        }
        core.write_json_new(OUTPUT_ROOT / protocol["output"]["initial_receipt"], initial)
        prepare = {
            "schema_version": 1,
            "artifact_type": "v29_p1b2b_timestamp_adapter_prepare_receipt",
            "protocol_id": protocol["protocol_id"],
            "created_at": utc_now(),
            "status": "P1B2B_TIMESTAMP_ADAPTER_PREPARED_CAPACITY_STILL_NO_GO",
            "a_access_count": 0,
            "dataset_a_accessed": False,
            "external_evaluation_entered": False,
            "ledger": {"path": "P1B2B_HISTORICAL_TEST_EXCLUSION_LEDGER.json", "sha256": core.sha256_file(OUTPUT_ROOT / "P1B2B_HISTORICAL_TEST_EXCLUSION_LEDGER.json"), "counts": ledger["counts"]},
            "probe": {"path": "adapter_probe_manifest.jsonl", "sha256": core.sha256_file(OUTPUT_ROOT / "adapter_probe_manifest.jsonl"), "rows": 100, "unique_speakers": 100},
            "future_dev_test_file_exclusions": {"path": "P1B2B_FUTURE_DEV_TEST_FILE_EXCLUSIONS.jsonl", "sha256": core.sha256_file(OUTPUT_ROOT / "P1B2B_FUTURE_DEV_TEST_FILE_EXCLUSIONS.jsonl"), "rows": 100},
            "capacity": outcome["capacity"],
            "guard": "Adapter-only prepare: no dev/test, P2-P5, Dataset A, or submission action.",
            "provenance": provenance(with_model=False),
            "invocation": invocation(),
            "single_writer": {"writer_id": writer_id, "lock": protocol["output"]["lock"], "state": "active"},
        }
        core.write_json_new(OUTPUT_ROOT / protocol["output"]["prepare_receipt"], prepare)

        seed = int(protocol["determinism"]["seed"])
        started = time.perf_counter()
        core.set_determinism(seed)
        firered = core.load_firered()
        alignments: list[list[dict[str, Any]]] = []
        for index in range(2):
            core.set_determinism(seed)
            current = [core.strict_forced_align(firered, row, protocol) for row in rows]
            alignments.append(current)
            core.write_jsonl_new(OUTPUT_ROOT / f"alignment_run_{index + 1}.jsonl", current)
        if core.canonical_json(alignments[0]) != core.canonical_json(alignments[1]):
            raise core.ValidationFailure("forced-alignment repeat is not field-for-field exact")
        segments = core.export_segments(alignments[0], protocol)
        core.write_jsonl_new(OUTPUT_ROOT / "segments_manifest.jsonl", segments)
        campplus = core.load_campplus()
        embedding_rows: list[list[dict[str, Any]]] = []
        vectors: list[dict[str, np.ndarray]] = []
        for index in range(2):
            records, values = core.embed_segments(campplus, segments, seed)
            embedding_rows.append(records)
            vectors.append(values)
            core.write_jsonl_new(OUTPUT_ROOT / f"embedding_run_{index + 1}.jsonl", records)
        if core.canonical_json(embedding_rows[0]) != core.canonical_json(embedding_rows[1]):
            raise core.ValidationFailure("embedding repeat is not field-for-field exact")
        for path in sorted(vectors[0]):
            if path not in vectors[1] or not np.array_equal(vectors[0][path], vectors[1][path]):
                raise core.ValidationFailure(f"embedding float32 bytes differ: {path}")
        validation = {
            "registered_wakes": 100,
            "registered_unique_speakers": 100,
            "token_count": sum(len(row["token_spans"]) for row in alignments[0]),
            "all_token_bounds_valid": all(row["all_token_bounds_valid"] for row in alignments[0]),
            "all_token_order_monotonic": all(row["all_token_order_monotonic"] for row in alignments[0]),
            "silent_clipping_used": any(row["silent_clipping_used"] for row in alignments[0]),
            "three_segment_rows": sum(bool(row["three_segments_eligible"]) for row in alignments[0]),
            "segment_rows": len(segments),
            "alignment_repeat_exact": True,
            "embedding_repeat_exact": True,
            "embedding_float32_bytes_exact": True,
            "elapsed_seconds": time.perf_counter() - started,
        }
        if not validation["all_token_bounds_valid"] or not validation["all_token_order_monotonic"] or validation["silent_clipping_used"] or validation["three_segment_rows"] != 100 or validation["segment_rows"] != 300:
            raise core.ValidationFailure("strict adapter validation summary failed")
        artifact_names = ("P1B2B_HISTORICAL_TEST_EXCLUSION_LEDGER.json", "adapter_probe_manifest.jsonl", "P1B2B_FUTURE_DEV_TEST_FILE_EXCLUSIONS.jsonl", "alignment_run_1.jsonl", "alignment_run_2.jsonl", "segments_manifest.jsonl", "embedding_run_1.jsonl", "embedding_run_2.jsonl")
        final = {
            "schema_version": 1,
            "artifact_type": "v29_p1b2b_timestamp_adapter_pass_capacity_no_go_receipt",
            "protocol_id": protocol["protocol_id"],
            "created_at": utc_now(),
            "status": protocol["decision_policy"]["pass_status"],
            "decision": "ADAPTER_PASS_CAPACITY_NO_GO",
            "a_access_count": 0,
            "dataset_a_accessed": False,
            "external_evaluation_entered": False,
            "validation": validation,
            "capacity": outcome["capacity"],
            "future_dev_test_file_exclusion_count": 100,
            "artifacts": {name: {"path": name, "sha256": core.sha256_file(OUTPUT_ROOT / name)} for name in artifact_names},
            "guard": "AISHELL-3 remains below 120 speakers. This pass authorizes neither dev/test nor any V29 downstream phase or Dataset A action.",
            "next_route": protocol["decision_policy"]["next_on_adapter_pass"],
            "provenance": provenance(with_model=True),
            "invocation": invocation(),
            "single_writer": {"writer_id": writer_id, "lock": protocol["output"]["lock"], "state": "closed"},
        }
        core.write_json_new(OUTPUT_ROOT / protocol["output"]["pass_receipt"], final)
        write_terminal(protocol, writer_id, final["status"])
        return 0
    except core.ValidationFailure as error:
        write_failure(protocol, writer_id, error, adapter_invalid=True)
        return 2
    except BaseException as error:
        write_failure(protocol, writer_id, error, adapter_invalid=False)
        return 3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--writer-id", default=f"codex-v29-p1b2b-adapter-{uuid.uuid4().hex[:12]}")
    args = parser.parse_args()
    protocol = load_protocol()
    exit_code = run(protocol, str(args.writer_id))
    if exit_code:
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
