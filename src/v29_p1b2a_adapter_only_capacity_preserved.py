#!/usr/bin/env python3
"""Run only the strict P1b timestamp-adapter gate without bypassing the capacity No-Go.

P1b2's historical-test ledger currently has 103 eligible new AISHELL-3
speakers, enough for its separately registered 100-wake adapter probe but not
enough for the frozen 60+60 future dev/test requirement.  This successor keeps
that capacity failure explicit: it validates implementation primitives only.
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
PROTOCOL_PATH = REPO_ROOT / "configs" / "v29_p1b2a_adapter_only_capacity_preserved_protocol.json"
OUTPUT_ROOT = REPO_ROOT / "outputs" / "v29_p1b2a_adapter_only_capacity_preserved"
PARENT_P1B2_OUTPUT_ROOT = REPO_ROOT / "outputs" / "v29_p1b2_wake_text_aligned_successor"


class AdapterOnlyFailure(RuntimeError):
    """The frozen adapter-only contract cannot be established."""


def utc_now() -> str:
    return core.utc_now()


def invocation_provenance() -> dict[str, Any]:
    return {"python_executable": os.path.abspath(sys.executable), "argv": list(sys.argv), "cwd": os.getcwd()}


def resolve_protocol_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT)).replace("\\", "/")
    except ValueError:
        return str(path)


def frozen_snapshot(spec: dict[str, Any]) -> dict[str, Any]:
    path = resolve_protocol_path(str(spec["path"]))
    if not path.is_file():
        raise AdapterOnlyFailure(f"frozen parent artifact missing: {path}")
    result = {"path": display_path(path), "bytes": path.stat().st_size, "sha256": core.sha256_file(path)}
    if result["bytes"] != int(spec["bytes"]) or result["sha256"] != str(spec["sha256"]):
        raise AdapterOnlyFailure(f"frozen parent artifact drifted: {path}")
    return result


def load_protocol() -> dict[str, Any]:
    if not PROTOCOL_PATH.is_file():
        raise AdapterOnlyFailure(f"adapter-only protocol missing: {PROTOCOL_PATH}")
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    if protocol.get("protocol_id") != "XH-202615-V29-P1b2a-AISHELL3-adapter-only-capacity-preserved-v1":
        raise AdapterOnlyFailure("unexpected P1b2a protocol ID")
    if protocol["timestamp_adapter"]["forbidden_legacy_method"] != "ctc_alignment_to_timestamp_fixed_10ms_times_subsampling":
        raise AdapterOnlyFailure("legacy timestamp implementation was not prohibited")
    if int(protocol["adapter_probe"]["wake_count"]) != 100 or int(protocol["adapter_probe"]["required_three_segment_rows"]) != 100:
        raise AdapterOnlyFailure("P1b2a must retain the 100-wake / 100-three-segment adapter contract")
    if protocol["capacity_boundary"]["future_external_data_requirements_remain_unmet"] is not True:
        raise AdapterOnlyFailure("P1b2a may not erase the P1b2 capacity boundary")
    return protocol


def assert_preflight_contract(protocol: dict[str, Any], outcome: dict[str, Any]) -> None:
    observed = outcome["capacity"]
    expected = protocol["preflight_contract"]
    for key, value in expected.items():
        if observed.get(key) != value:
            raise AdapterOnlyFailure(f"P1b2 preflight drift for {key}: {observed.get(key)!r} != {value!r}")
    if not observed["adapter_preflight_pass"] or observed["future_data_pool_preflight_pass"]:
        raise AdapterOnlyFailure("adapter-only successor requires 100-wake pass while 120-speaker capacity remains false")


def adapter_exclusions(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "row_id": row["row_id"],
            "speaker_id": row["speaker_id"],
            "wake_audio_basename": Path(row["wake_audio"]).name,
            "wake_audio_sha256": row["wake_audio_sha256"],
            "reason": "P1B2A_adapter_probe_file_excluded_from_any_future_P1b_dev_or_test",
        }
        for row in rows
    ]


def make_initial_receipt(protocol: dict[str, Any], writer_id: str, parents: list[dict[str, Any]], outcome: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "artifact_type": "v29_p1b2a_adapter_only_successor_initialization_receipt",
        "protocol_id": protocol["protocol_id"],
        "created_at": utc_now(),
        "status": "P1B2A_TIMESTAMP_ADAPTER_ONLY_ACTIVE",
        "a_access_count": 0,
        "dataset_a_accessed": False,
        "external_evaluation_entered": False,
        "frozen_parent_artifacts": parents,
        "ledger_counts": outcome["ledger"]["counts"],
        "capacity": outcome["capacity"],
        "capacity_boundary": protocol["capacity_boundary"],
        "declared_input_policy": {
            "source": "only official AISHELL-3 audio/transcripts and registered historical external test/holdout artifacts for exclusion",
            "dataset_a_labels_read": False,
            "commands_from_dev_read": False,
            "old_neg_jsonl_read": False,
            "manual_listening_labels_read": False,
        },
        "provenance": {"git": core.git_provenance(), "protected_file_sha256": core.protected_hashes(), "protocol_sha256": core.sha256_file(PROTOCOL_PATH), "runner_sha256": core.sha256_file(Path(__file__)), "environment": core.hardware_provenance(), "model": core.model_manifest()},
        "invocation": invocation_provenance(),
        "single_writer": {"writer_id": writer_id, "lock": protocol["output"]["lock"], "state": "active"},
    }


def write_terminal_state(protocol: dict[str, Any], writer_id: str, status: str) -> None:
    core.write_json_new(
        OUTPUT_ROOT / protocol["output"]["terminal_state"],
        {"schema_version": 1, "protocol_id": protocol["protocol_id"], "writer_id": writer_id, "state": "closed", "status": status, "closed_at": utc_now(), "a_access_count": 0, "dataset_a_accessed": False, "invocation": invocation_provenance()},
    )


def write_adapter_no_go(protocol: dict[str, Any], writer_id: str, error: BaseException) -> None:
    core.write_json_new(
        OUTPUT_ROOT / protocol["output"]["adapter_no_go_receipt"],
        {
            "schema_version": 1,
            "artifact_type": "v29_p1b2a_timestamp_adapter_invalid_no_go_receipt",
            "protocol_id": protocol["protocol_id"],
            "created_at": utc_now(),
            "status": protocol["decision_policy"]["adapter_failure_status"],
            "decision": "NO_GO_STOP_BEFORE_EXTERNAL_EVALUATION",
            "a_access_count": 0,
            "dataset_a_accessed": False,
            "external_evaluation_entered": False,
            "failure": {"type": type(error).__name__, "message": str(error)},
            "next_route": protocol["decision_policy"]["next_on_adapter_failure"],
            "provenance": {"git": core.git_provenance(), "protected_file_sha256": core.protected_hashes(), "protocol_sha256": core.sha256_file(PROTOCOL_PATH), "runner_sha256": core.sha256_file(Path(__file__)), "environment": core.hardware_provenance(), "model": core.model_manifest()},
            "invocation": invocation_provenance(),
            "single_writer": {"writer_id": writer_id, "lock": protocol["output"]["lock"], "state": "closed"},
        },
    )
    write_terminal_state(protocol, writer_id, protocol["decision_policy"]["adapter_failure_status"])


def write_infrastructure_failure(protocol: dict[str, Any], writer_id: str, error: BaseException) -> None:
    core.write_json_new(
        OUTPUT_ROOT / protocol["output"]["infrastructure_failure_receipt"],
        {
            "schema_version": 1,
            "artifact_type": "v29_p1b2a_adapter_only_infrastructure_failure_receipt",
            "protocol_id": protocol["protocol_id"],
            "created_at": utc_now(),
            "status": protocol["decision_policy"]["infrastructure_failure_status"],
            "decision": "NO_EVALUATION_RESULT",
            "a_access_count": 0,
            "dataset_a_accessed": False,
            "external_evaluation_entered": False,
            "failure": {"type": type(error).__name__, "message": str(error)},
            "provenance": {"git": core.git_provenance(), "protected_file_sha256": core.protected_hashes(), "protocol_sha256": core.sha256_file(PROTOCOL_PATH), "runner_sha256": core.sha256_file(Path(__file__)), "environment": core.hardware_provenance()},
            "invocation": invocation_provenance(),
            "single_writer": {"writer_id": writer_id, "lock": protocol["output"]["lock"], "state": "closed"},
        },
    )
    write_terminal_state(protocol, writer_id, protocol["decision_policy"]["infrastructure_failure_status"])


def run(protocol: dict[str, Any], writer_id: str) -> int:
    if OUTPUT_ROOT.exists():
        raise AdapterOnlyFailure(f"adapter-only output root already exists: {OUTPUT_ROOT}")
    if PARENT_P1B2_OUTPUT_ROOT.exists():
        raise AdapterOnlyFailure("P1b2 output appeared; do not run a parallel successor against changed lineage")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=False)
    core.OUTPUT_ROOT = OUTPUT_ROOT
    core.write_json_new(
        OUTPUT_ROOT / protocol["output"]["lock"],
        {"protocol_id": protocol["protocol_id"], "writer_id": writer_id, "pid": os.getpid(), "started_at": utc_now(), "stage": "adapter_only_strict_timestamp_and_embedding", "state": "active_single_writer", "a_access_count": 0, "dataset_a_accessed": False, "invocation": invocation_provenance()},
    )
    try:
        parents = [frozen_snapshot(spec) for spec in protocol["frozen_parent_artifacts"]]
        outcome = p1b2.preflight(protocol)
        assert_preflight_contract(protocol, outcome)
        if PARENT_P1B2_OUTPUT_ROOT.exists():
            raise AdapterOnlyFailure("P1b2 output appeared during preflight; refuse concurrent successor execution")
        ledger = outcome["ledger"]
        rows = p1b2.build_probe_rows(protocol, outcome["per_speaker"])
        if len(rows) != 100 or len({row["speaker_id"] for row in rows}) != 100:
            raise core.ValidationFailure("adapter-only manifest lost one-wake-per-speaker contract")
        core.write_json_new(OUTPUT_ROOT / "P1B2A_HISTORICAL_TEST_EXCLUSION_LEDGER.json", ledger)
        core.write_jsonl_new(OUTPUT_ROOT / "adapter_probe_manifest.jsonl", rows)
        exclusions = adapter_exclusions(rows)
        core.write_jsonl_new(OUTPUT_ROOT / "P1B2A_FUTURE_DEV_TEST_FILE_EXCLUSIONS.jsonl", exclusions)
        core.write_json_new(OUTPUT_ROOT / protocol["output"]["initial_receipt"], make_initial_receipt(protocol, writer_id, parents, outcome))
        prepare = {
            "schema_version": 1,
            "artifact_type": "v29_p1b2a_timestamp_adapter_prepare_receipt",
            "protocol_id": protocol["protocol_id"],
            "created_at": utc_now(),
            "status": "P1B2A_TIMESTAMP_ADAPTER_PREPARED_CAPACITY_STILL_NO_GO",
            "a_access_count": 0,
            "dataset_a_accessed": False,
            "external_evaluation_entered": False,
            "ledger": {"path": "P1B2A_HISTORICAL_TEST_EXCLUSION_LEDGER.json", "sha256": core.sha256_file(OUTPUT_ROOT / "P1B2A_HISTORICAL_TEST_EXCLUSION_LEDGER.json"), "counts": ledger["counts"]},
            "probe": {"path": "adapter_probe_manifest.jsonl", "sha256": core.sha256_file(OUTPUT_ROOT / "adapter_probe_manifest.jsonl"), "rows": len(rows), "unique_speakers": len({row["speaker_id"] for row in rows})},
            "future_dev_test_file_exclusions": {"path": "P1B2A_FUTURE_DEV_TEST_FILE_EXCLUSIONS.jsonl", "sha256": core.sha256_file(OUTPUT_ROOT / "P1B2A_FUTURE_DEV_TEST_FILE_EXCLUSIONS.jsonl"), "rows": len(exclusions)},
            "capacity": outcome["capacity"],
            "guard": "This prepare receipt validates no dev/test, no P2-P5, no Dataset A, and no submission action.",
            "provenance": {"git": core.git_provenance(), "protected_file_sha256": core.protected_hashes(), "protocol_sha256": core.sha256_file(PROTOCOL_PATH), "runner_sha256": core.sha256_file(Path(__file__))},
            "invocation": invocation_provenance(),
            "single_writer": {"writer_id": writer_id, "lock": protocol["output"]["lock"], "state": "active"},
        }
        core.write_json_new(OUTPUT_ROOT / protocol["output"]["prepare_receipt"], prepare)

        seed = int(protocol["determinism"]["seed"])
        started = time.perf_counter()
        core.set_determinism(seed)
        firered = core.load_firered()
        alignment_runs: list[list[dict[str, Any]]] = []
        for index in range(int(protocol["determinism"]["repeat_alignment_runs"])):
            core.set_determinism(seed)
            aligned = [core.strict_forced_align(firered, row, protocol) for row in rows]
            alignment_runs.append(aligned)
            core.write_jsonl_new(OUTPUT_ROOT / f"alignment_run_{index + 1}.jsonl", aligned)
        if len(alignment_runs) != 2 or core.canonical_json(alignment_runs[0]) != core.canonical_json(alignment_runs[1]):
            raise core.ValidationFailure("forced-alignment repeats are not field-for-field exact")
        segment_rows = core.export_segments(alignment_runs[0], protocol)
        core.write_jsonl_new(OUTPUT_ROOT / "segments_manifest.jsonl", segment_rows)

        campplus = core.load_campplus()
        embedding_runs: list[list[dict[str, Any]]] = []
        vector_runs: list[dict[str, np.ndarray]] = []
        for index in range(int(protocol["determinism"]["repeat_embedding_runs"])):
            records, vectors = core.embed_segments(campplus, segment_rows, seed)
            embedding_runs.append(records)
            vector_runs.append(vectors)
            core.write_jsonl_new(OUTPUT_ROOT / f"embedding_run_{index + 1}.jsonl", records)
        if len(embedding_runs) != 2 or core.canonical_json(embedding_runs[0]) != core.canonical_json(embedding_runs[1]):
            raise core.ValidationFailure("embedding records are not field-for-field exact")
        for path in sorted(vector_runs[0]):
            if path not in vector_runs[1] or not np.array_equal(vector_runs[0][path], vector_runs[1][path]):
                raise core.ValidationFailure(f"embedding float32 bytes differ across repeats: {path}")
        elapsed = time.perf_counter() - started

        validation = {
            "registered_wakes": len(rows),
            "registered_unique_speakers": len({row["speaker_id"] for row in rows}),
            "token_count": sum(len(row["token_spans"]) for row in alignment_runs[0]),
            "all_token_bounds_valid": all(row["all_token_bounds_valid"] for row in alignment_runs[0]),
            "all_token_order_monotonic": all(row["all_token_order_monotonic"] for row in alignment_runs[0]),
            "silent_clipping_used": any(row["silent_clipping_used"] for row in alignment_runs[0]),
            "three_segment_rows": sum(bool(row["three_segments_eligible"]) for row in alignment_runs[0]),
            "segment_rows": len(segment_rows),
            "alignment_repeat_exact": True,
            "embedding_repeat_exact": True,
            "embedding_float32_bytes_exact": True,
            "elapsed_seconds": elapsed,
        }
        if not validation["all_token_bounds_valid"] or not validation["all_token_order_monotonic"] or validation["silent_clipping_used"] or validation["three_segment_rows"] != 100 or validation["segment_rows"] != 300:
            raise core.ValidationFailure("adapter validation summary violates the frozen strict contract")
        artifacts = {name: {"path": name, "sha256": core.sha256_file(OUTPUT_ROOT / name)} for name in ("P1B2A_HISTORICAL_TEST_EXCLUSION_LEDGER.json", "adapter_probe_manifest.jsonl", "P1B2A_FUTURE_DEV_TEST_FILE_EXCLUSIONS.jsonl", "alignment_run_1.jsonl", "alignment_run_2.jsonl", "segments_manifest.jsonl", "embedding_run_1.jsonl", "embedding_run_2.jsonl")}
        final = {
            "schema_version": 1,
            "artifact_type": "v29_p1b2a_timestamp_adapter_pass_capacity_no_go_receipt",
            "protocol_id": protocol["protocol_id"],
            "created_at": utc_now(),
            "status": protocol["decision_policy"]["pass_status"],
            "decision": "ADAPTER_PASS_CAPACITY_NO_GO",
            "a_access_count": 0,
            "dataset_a_accessed": False,
            "external_evaluation_entered": False,
            "validation": validation,
            "capacity": outcome["capacity"],
            "future_dev_test_file_exclusion_count": len(exclusions),
            "artifacts": artifacts,
            "guard": "The strict adapter passed only. AISHELL-3 remains below the frozen 120-speaker capacity requirement; no dev/test, P2-P5, Dataset A, default-path, or submission action is authorized.",
            "next_route": protocol["decision_policy"]["next_on_adapter_pass"],
            "provenance": {"git": core.git_provenance(), "protected_file_sha256": core.protected_hashes(), "protocol_sha256": core.sha256_file(PROTOCOL_PATH), "runner_sha256": core.sha256_file(Path(__file__)), "environment": core.hardware_provenance(), "model": core.model_manifest()},
            "invocation": invocation_provenance(),
            "single_writer": {"writer_id": writer_id, "lock": protocol["output"]["lock"], "state": "closed"},
        }
        core.write_json_new(OUTPUT_ROOT / protocol["output"]["pass_receipt"], final)
        write_terminal_state(protocol, writer_id, final["status"])
        return 0
    except core.ValidationFailure as error:
        write_adapter_no_go(protocol, writer_id, error)
        return 2
    except BaseException as error:
        write_infrastructure_failure(protocol, writer_id, error)
        return 3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--writer-id", default=f"codex-v29-p1b2a-adapter-{uuid.uuid4().hex[:12]}")
    args = parser.parse_args()
    protocol = load_protocol()
    exit_code = run(protocol, str(args.writer_id))
    if exit_code:
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
