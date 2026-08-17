#!/usr/bin/env python3
"""P1b2 strict timestamp-adapter successor with a test-only history ledger.

P1b v1 is preserved as IMPLEMENTATION_INVALID_NO_GO.  Its failure was an
overbroad history scan, not an enrollment result: it included historical
training/full-source registrations even though the registered P1b exclusion
contract covers historical *external test/holdout* material.  This successor
shares only the audited CTC token-run adapter primitives; it never invokes the
old P1 runner or P1b v1's ledger/receipt workflow.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import soundfile as sf

from src import v29_p1b_timestamp_adapter as core


REPO_ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = REPO_ROOT / "configs" / "v29_p1b2_wake_text_aligned_enrollment_protocol.json"
OUTPUT_ROOT = REPO_ROOT / "outputs" / "v29_p1b2_wake_text_aligned_successor"
SOURCE_ROOT = Path(r"D:\XH-202615_V25b_external_data\phase1\source_audio\aishell3_slr93")
PARENT_ROOT = REPO_ROOT / "outputs" / "v29_p1b_wake_text_aligned_successor"
PARENT_RECEIPT = PARENT_ROOT / "V29_P1B_IMPLEMENTATION_INVALID_NO_GO.json"
TEXT_SUFFIXES = {".json", ".jsonl", ".csv", ".md", ".txt", ".yaml", ".yml"}
SKIP_DIRS = {".git", "archives", "cache", "generated_audio", "materialized", "models", "raw", "repo", "runtime", "source_audio", "windows"}
SPEAKER_RE = re.compile(r"\bSSB\d{4}\b", re.IGNORECASE)
AUDIO_BASENAME_RE = re.compile(r"\bSSB\d{8}\.wav\b", re.IGNORECASE)
SHA256_RE = re.compile(r"\b[A-Fa-f0-9]{64}\b")


class CapacityFailure(RuntimeError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_protocol() -> dict[str, Any]:
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    if protocol.get("protocol_id") != "XH-202615-V29-P1b2-wake-text-aligned-enrollment-successor-v1":
        raise core.ValidationFailure("unexpected P1b2 protocol ID")
    if protocol["historical_exclusion"]["scope"].find("test") < 0:
        raise core.ValidationFailure("P1b2 history scope is not explicitly test-only")
    if int(protocol["adapter_probe"]["wake_count"]) < 100:
        raise core.ValidationFailure("P1b2 requires at least 100 adapter wakes")
    return protocol


def iter_text_files(root: Path) -> Iterable[Path]:
    for current, dirs, names in os.walk(root):
        dirs[:] = [name for name in dirs if name.lower() not in SKIP_DIRS]
        for name in sorted(names):
            path = Path(current) / name
            if path.suffix.lower() in TEXT_SUFFIXES and path.is_file() and path.stat().st_size <= 64 * 1024 * 1024:
                yield path


def add_text_tree(entries: list[tuple[str, Path]], category: str, root: Path) -> None:
    if not root.is_dir():
        return
    for path in iter_text_files(root):
        entries.append((category, path))


def collect_historical_test_files() -> list[tuple[str, Path]]:
    """Return the frozen, auditable input set for historical external tests.

    The explicit selection deliberately excludes historical training/dev inputs
    and Dataset A artifacts.  It includes each known test, holdout, stress, or
    external evaluation lineage named in the P1b2 protocol.
    """
    entries: list[tuple[str, Path]] = []

    def add(category: str, *paths: str) -> None:
        for value in paths:
            path = Path(value)
            if path.is_file() and path.suffix.lower() in TEXT_SUFFIXES:
                entries.append((category, path))

    add(
        "v25b_phase1_test",
        r"D:\XH-202615_V25b_external_data\phase1\recipes\test.jsonl",
    )
    add_text_tree(entries, "v25b_successor_holdout", Path(r"D:\XH-202615_V25b_successor_holdout"))
    add_text_tree(entries, "v26b_external_pilot", Path(r"D:\XH-202615_V26b_phase0"))

    # V27a/b are completed pilot/stress evaluations.  These roots have no
    # training-source registry, so their text artifacts are historical tests.
    for directory in (
        r"D:\XH-202615_V27a_external_pilot",
        r"D:\XH-202615_V27b_external_asr_sir_postprocess_replay",
        r"D:\XH-202615_V27b_external_asr_sir_postprocess_stress_32",
        r"D:\XH-202615_V27b_external_asr_sir_smoke",
        r"D:\XH-202615_V27b_external_asr_sir_stress_32",
        r"D:\XH-202615_V27b_external_identity_smoke",
        r"D:\XH-202615_V27b_external_identity_stress_32",
    ):
        add_text_tree(entries, "v27_completed_external", Path(directory))

    # V27c/d retain train.jsonl and embeddings_manifest.json as full-source
    # registration/training artifacts.  Their test source manifest and final
    # evaluation outputs alone prove historical holdout use.
    for root_text in (
        r"D:\XH-202615_V27c_external_pse",
        r"D:\XH-202615_V27d_phase_consistent_pse",
    ):
        root = Path(root_text)
        add("v27_heldout_source", str(root / "test_source_manifest.jsonl"))
        add_text_tree(entries, "v27_heldout_evaluation", root / "evaluation")
        add_text_tree(entries, "v27_heldout_evaluation", root / "evaluation_corrected")
        add_text_tree(entries, "v27_heldout_evaluation", root / "evaluation_corrected_v2")

    # V27e/f/g use a final evaluation directory; their protocol/embedding
    # inventories may list all source speakers and are intentionally excluded.
    for root_text in (
        r"D:\XH-202615_V27e_external_campp_sliding_target_evidence",
        r"D:\XH-202615_V27f_external_camp_cohort_presence_gate",
        r"D:\XH-202615_V27g_external_campp_asnorm",
    ):
        add_text_tree(entries, "v27_heldout_evaluation", Path(root_text) / "evaluation")

    # V27h/i include dev/calibration source manifests.  Only their held-out
    # test/evaluation files are ledger inputs.
    for directory in (
        r"D:\XH-202615_V27h_external_fpr_calibrated_asnorm\evaluation",
        r"D:\XH-202615_V27i_conditional_hmm_target_mask\evaluation",
    ):
        add_text_tree(entries, "v27_heldout_evaluation", Path(directory))
    for directory in (
        r"D:\XH-202615_V27h_external_fpr_calibrated_asnorm\manifests",
        r"D:\XH-202615_V27i_conditional_hmm_target_mask\manifests",
    ):
        root = Path(directory)
        if root.is_dir():
            for path in iter_text_files(root):
                if "test" in path.name.lower() or "\\test\\" in str(path).lower():
                    entries.append(("v27_heldout_manifest", path))

    # V28 expanded rule-audit dev files are deliberately absent.  The external
    # gate/evaluation lineage is included; the A shadow is never read.
    expanded = Path(r"D:\XH-202615_V28_expanded_external_presence_gate")
    if expanded.is_dir():
        for path in iter_text_files(expanded):
            lowered = str(path.relative_to(expanded)).lower().replace("\\", "/")
            if "rule_audit/dev" not in lowered and "/dev/" not in lowered:
                entries.append(("v28_external_test", path))
    v28r = Path(r"D:\XH-202615_V28r_external_rule_family")
    if v28r.is_dir():
        for path in iter_text_files(v28r):
            lowered = str(path.relative_to(v28r)).lower().replace("\\", "/")
            allowed = (
                "test" in path.name.lower()
                or lowered.startswith("manifests/test/")
                or path.name in {"external_test_gate_receipt.json"}
            )
            if allowed:
                entries.append(("v28r_external_test", path))

    add(
        "v29_old_p1_test",
        str(REPO_ROOT / "outputs" / "v29_campaign" / "p1_external" / "test" / "test.jsonl"),
        str(REPO_ROOT / "outputs" / "v29_campaign" / "p1_external" / "test" / "source_hashes.json"),
        str(REPO_ROOT / "outputs" / "v29_campaign" / "V29_P1_NO_GO_CLOSURE_RECEIPT.json"),
    )

    deduplicated: dict[Path, str] = {}
    for category, path in entries:
        deduplicated[path.resolve()] = category
    return sorted(((category, path) for path, category in deduplicated.items()), key=lambda item: str(item[1]).lower())


def build_test_only_ledger(protocol: dict[str, Any]) -> dict[str, Any]:
    files = collect_historical_test_files()
    if not files:
        raise core.ValidationFailure("test-only history ledger has no registered artifact files")
    speakers: set[str] = set()
    audio_basenames: set[str] = set()
    hashes: set[str] = set()
    rows: list[dict[str, Any]] = []
    category_counts: dict[str, int] = {}
    for category, path in files:
        text = path.read_text(encoding="utf-8", errors="ignore")
        file_speakers = sorted({value.upper() for value in SPEAKER_RE.findall(text)})
        file_audio = sorted({value.upper() for value in AUDIO_BASENAME_RE.findall(text)})
        file_hashes = sorted({value.upper() for value in SHA256_RE.findall(text)})
        speakers.update(file_speakers)
        audio_basenames.update(file_audio)
        hashes.update(file_hashes)
        category_counts[category] = category_counts.get(category, 0) + 1
        rows.append(
            {
                "category": category,
                "path": str(path),
                "sha256": core.sha256_file(path),
                "speaker_matches": len(file_speakers),
                "audio_basename_matches": len(file_audio),
                "sha256_token_matches": len(file_hashes),
            }
        )
    if not speakers:
        raise core.ValidationFailure("test-only history ledger has no speaker identifiers")
    return {
        "schema_version": 1,
        "protocol_id": protocol["protocol_id"],
        "created_at": utc_now(),
        "scope": protocol["historical_exclusion"]["scope"],
        "source_file_manifest": rows,
        "category_file_counts": category_counts,
        "historical_test_speaker_ids": sorted(speakers),
        "historical_test_audio_basenames": sorted(audio_basenames),
        "historical_test_sha256_tokens": sorted(hashes),
        "counts": {
            "source_files": len(rows),
            "speaker_ids": len(speakers),
            "audio_basenames": len(audio_basenames),
            "sha256_tokens": len(hashes),
        },
    }


def official_transcripts() -> dict[str, str]:
    result: dict[str, str] = {}
    for partition in ("train", "test"):
        path = SOURCE_ROOT / partition / "content.txt"
        if not path.is_file():
            raise core.InfrastructureFailure(f"official AISHELL-3 transcript missing: {path}")
        for line in path.read_text(encoding="utf-8").splitlines():
            if "\t" not in line:
                continue
            filename, raw = line.split("\t", 1)
            text = "".join(value for value in raw if "\u4e00" <= value <= "\u9fff")
            if text:
                result[filename] = text
    return result


def source_candidates(protocol: dict[str, Any], ledger: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if SOURCE_ROOT != Path(protocol["source"]["source_root"]):
        raise core.ValidationFailure("AISHELL-3 source root drifted from P1b2 protocol")
    transcripts = official_transcripts()
    historical_speakers = set(ledger["historical_test_speaker_ids"])
    historical_audio = set(ledger["historical_test_audio_basenames"])
    historical_hashes = set(ledger["historical_test_sha256_tokens"])
    minimum_duration = float(protocol["adapter_probe"]["minimum_source_duration_seconds"])
    minimum_chars = int(protocol["adapter_probe"]["minimum_cjk_characters"])
    seed = int(protocol["adapter_probe"]["selection_seed"])
    per_speaker: list[dict[str, Any]] = []
    all_speaker_ids: set[str] = set()
    for partition in protocol["source"]["allowed_partitions"]:
        wav_root = SOURCE_ROOT / partition / "wav"
        if not wav_root.is_dir():
            raise core.InfrastructureFailure(f"AISHELL-3 wav root missing: {wav_root}")
        for directory in wav_root.iterdir():
            if not directory.is_dir():
                continue
            speaker = directory.name.upper()
            all_speaker_ids.add(speaker)
            if speaker in historical_speakers:
                continue
            options: list[dict[str, Any]] = []
            for audio in sorted(directory.glob("*.wav"), key=lambda value: core.stable_int(seed, speaker, value.name)):
                if audio.name.upper() in historical_audio:
                    continue
                text = transcripts.get(audio.name, "")
                if len(text) < minimum_chars:
                    continue
                info = sf.info(audio)
                if info.frames <= 0 or info.samplerate <= 0:
                    continue
                duration = float(info.frames / info.samplerate)
                if duration < minimum_duration:
                    continue
                digest = core.sha256_file(audio)
                if digest in historical_hashes:
                    continue
                options.append(
                    {
                        "speaker_id": speaker,
                        "wake_audio": str(audio.resolve()),
                        "wake_audio_sha256": digest,
                        "wake_text": text,
                        "duration_seconds": round(duration, 9),
                        "sample_rate": int(info.samplerate),
                        "source_partition": str(partition),
                    }
                )
                # The frozen downstream requirement is three different wake
                # files per speaker.  A fourth candidate is enough to avoid
                # scanning/hashing the full corpus merely to prove capacity.
                if len(options) >= 4:
                    break
            if options:
                per_speaker.append({"speaker_id": speaker, "options": options})
    per_speaker.sort(key=lambda row: core.stable_int(seed, "speaker", row["speaker_id"]))
    return per_speaker, {
        "source_unique_speakers": len(all_speaker_ids),
        "historical_test_speakers": len(historical_speakers),
        "eligible_new_speakers": len(per_speaker),
        "eligible_speakers_with_three_or_more_candidate_wakes": sum(len(row["options"]) >= 3 for row in per_speaker),
    }


def build_probe_rows(protocol: dict[str, Any], per_speaker: list[dict[str, Any]]) -> list[dict[str, Any]]:
    required = int(protocol["adapter_probe"]["wake_count"])
    if len(per_speaker) < required:
        raise CapacityFailure(f"only {len(per_speaker)} clean-history speakers available for {required} registered adapter wakes")
    rows: list[dict[str, Any]] = []
    for index, record in enumerate(per_speaker[:required]):
        chosen = dict(record["options"][0])
        chosen["row_id"] = f"p1b2_adapter_{index:03d}"
        rows.append(chosen)
    return rows


def write_terminal_state(status: str, writer_id: str) -> None:
    core.write_json_new(
        OUTPUT_ROOT / "WRITER_FINAL_STATE.json",
        {
            "protocol_id": "XH-202615-V29-P1b2-wake-text-aligned-enrollment-successor-v1",
            "writer_id": writer_id,
            "state": "closed",
            "status": status,
            "closed_at": utc_now(),
            "a_access_count": 0,
        },
    )


def successor_initialization(protocol: dict[str, Any], writer_id: str) -> dict[str, Any]:
    if not PARENT_RECEIPT.is_file():
        raise core.InfrastructureFailure("P1b v1 invalid receipt missing; P1b2 cannot establish successor lineage")
    parent = json.loads(PARENT_RECEIPT.read_text(encoding="utf-8"))
    if parent.get("status") != "IMPLEMENTATION_INVALID_NO_GO":
        raise core.ValidationFailure("P1b2 parent must be implementation-invalid No-Go")
    return {
        "schema_version": 1,
        "artifact_type": "v29_p1b2_successor_invalidation_receipt",
        "protocol_id": protocol["protocol_id"],
        "created_at": utc_now(),
        "status": "P1B2_TIMESTAMP_ADAPTER_ACTIVE",
        "a_access_count": 0,
        "dataset_a_accessed": False,
        "parent_invalid_artifact": {
            "path": str(PARENT_RECEIPT.relative_to(REPO_ROOT)).replace("\\", "/"),
            "sha256": core.sha256_file(PARENT_RECEIPT),
            "parent_status": parent["status"],
            "parent_failure": parent["failure"],
            "preserved_without_modification": True,
        },
        "invalidation_reason": "P1b v1 history ledger overincluded historical training/full-source registrations; no adapter wake was selected, no alignment/embedding ran, and no Dataset A was accessed.",
        "replacement_scope": protocol["historical_exclusion"]["scope"],
        "single_writer": {"writer_id": writer_id, "lock": "WRITER.lock", "state": "active"},
        "provenance": {
            "git": core.git_provenance(),
            "protected_file_sha256": core.protected_hashes(),
            "protocol_sha256": core.sha256_file(PROTOCOL_PATH),
            "runner_sha256": core.sha256_file(Path(__file__)),
            "shared_adapter_primitives": {
                "path": "src/v29_p1b_timestamp_adapter.py",
                "sha256": core.sha256_file(REPO_ROOT / "src" / "v29_p1b_timestamp_adapter.py"),
                "scope": "CTC token-run timestamp and strict segment/embedding primitives only; v1 ledger and receipt code are not invoked",
            },
            "environment": core.hardware_provenance(),
            "model": core.model_manifest(),
        },
    }


def write_capacity_no_go(protocol: dict[str, Any], writer_id: str, summary: dict[str, Any]) -> None:
    receipt = {
        "schema_version": 1,
        "artifact_type": "V29_P1B2_INSUFFICIENT_NEW_POOL_NO_GO",
        "protocol_id": protocol["protocol_id"],
        "created_at": utc_now(),
        "status": "INSUFFICIENT_NEW_POOL_NO_GO",
        "decision": "NO_GO",
        "a_access_count": 0,
        "dataset_a_accessed": False,
        "failed_stage": "TEST_ONLY_HISTORY_LEDGER_CAPACITY",
        "capacity": summary,
        "prohibition": "do not weaken historical-test exclusion, reuse a held-out speaker/file, or run adapter/dev/test under this protocol",
        "next_route": "obtain a newly licensed Chinese multi-speaker corpus and register a new successor; no Dataset A access",
        "provenance": {
            "git": core.git_provenance(),
            "protected_file_sha256": core.protected_hashes(),
            "protocol_sha256": core.sha256_file(PROTOCOL_PATH),
            "runner_sha256": core.sha256_file(Path(__file__)),
        },
        "single_writer": {"writer_id": writer_id, "lock": "WRITER.lock", "state": "closed"},
    }
    core.write_json_new(OUTPUT_ROOT / "V29_P1B2_INSUFFICIENT_NEW_POOL_NO_GO.json", receipt)
    write_terminal_state(receipt["status"], writer_id)


def write_adapter_no_go(protocol: dict[str, Any], writer_id: str, error: BaseException) -> None:
    receipt = {
        "schema_version": 1,
        "artifact_type": "V29_P1B2_IMPLEMENTATION_INVALID_NO_GO",
        "protocol_id": protocol["protocol_id"],
        "created_at": utc_now(),
        "status": "IMPLEMENTATION_INVALID_NO_GO",
        "decision": "NO_GO",
        "a_access_count": 0,
        "dataset_a_accessed": False,
        "failed_stage": "STRICT_TIMESTAMP_ADAPTER",
        "failure": {"type": type(error).__name__, "message": str(error)},
        "prohibition": "do not construct dev/test or tune enrollment rules under P1b2",
        "next_route": "new independently registered timestamp/enrollment implementation; no Dataset A access",
        "provenance": {
            "git": core.git_provenance(),
            "protected_file_sha256": core.protected_hashes(),
            "protocol_sha256": core.sha256_file(PROTOCOL_PATH),
            "runner_sha256": core.sha256_file(Path(__file__)),
        },
        "single_writer": {"writer_id": writer_id, "lock": "WRITER.lock", "state": "closed"},
    }
    core.write_json_new(OUTPUT_ROOT / "V29_P1B2_IMPLEMENTATION_INVALID_NO_GO.json", receipt)
    write_terminal_state(receipt["status"], writer_id)


def preflight(protocol: dict[str, Any]) -> dict[str, Any]:
    ledger = build_test_only_ledger(protocol)
    per_speaker, capacity = source_candidates(protocol, ledger)
    capacity["required_adapter_wakes"] = int(protocol["adapter_probe"]["wake_count"])
    capacity["required_future_new_speakers"] = int(protocol["future_external_data_requirements"]["new_speakers_required_minimum"])
    capacity["adapter_preflight_pass"] = len(per_speaker) >= capacity["required_adapter_wakes"]
    capacity["future_data_pool_preflight_pass"] = (
        capacity["eligible_speakers_with_three_or_more_candidate_wakes"] >= capacity["required_future_new_speakers"]
    )
    return {"ledger": ledger, "capacity": capacity, "per_speaker": per_speaker}


def run(protocol: dict[str, Any], writer_id: str) -> int:
    if OUTPUT_ROOT.exists():
        raise core.InfrastructureFailure(f"P1b2 output root already exists: {OUTPUT_ROOT}")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=False)
    core.OUTPUT_ROOT = OUTPUT_ROOT  # runtime-local binding for shared strict primitives
    core.write_json_new(
        OUTPUT_ROOT / "WRITER.lock",
        {
            "protocol_id": protocol["protocol_id"],
            "writer_id": writer_id,
            "pid": os.getpid(),
            "started_at": utc_now(),
            "stage": "strict_timestamp_adapter",
            "state": "active_single_writer",
            "a_access_count": 0,
        },
    )
    core.write_json_new(OUTPUT_ROOT / "P1B2_SUCCESSOR_INVALIDATION_RECEIPT.json", successor_initialization(protocol, writer_id))
    try:
        result = preflight(protocol)
        ledger = result["ledger"]
        capacity = result["capacity"]
        per_speaker = result["per_speaker"]
        core.write_json_new(OUTPUT_ROOT / "P1B2_HISTORICAL_TEST_EXCLUSION_LEDGER.json", ledger)
        if not capacity["future_data_pool_preflight_pass"]:
            core.write_json_new(OUTPUT_ROOT / "P1B2_CAPACITY_PREFLIGHT.json", capacity)
            write_capacity_no_go(protocol, writer_id, capacity)
            return 3
        probe_rows = build_probe_rows(protocol, per_speaker)
        core.write_jsonl_new(OUTPUT_ROOT / "adapter_probe_manifest.jsonl", probe_rows)
        prepare = {
            "schema_version": 1,
            "artifact_type": "v29_p1b2_timestamp_adapter_prepare_receipt",
            "protocol_id": protocol["protocol_id"],
            "created_at": utc_now(),
            "status": "P1B2_TIMESTAMP_ADAPTER_PREPARED",
            "a_access_count": 0,
            "dataset_a_accessed": False,
            "ledger": {"path": "P1B2_HISTORICAL_TEST_EXCLUSION_LEDGER.json", "sha256": core.sha256_file(OUTPUT_ROOT / "P1B2_HISTORICAL_TEST_EXCLUSION_LEDGER.json"), "counts": ledger["counts"]},
            "capacity": capacity,
            "probe": {"path": "adapter_probe_manifest.jsonl", "sha256": core.sha256_file(OUTPUT_ROOT / "adapter_probe_manifest.jsonl"), "rows": len(probe_rows), "unique_speakers": len({row["speaker_id"] for row in probe_rows})},
            "provenance": {"git": core.git_provenance(), "protected_file_sha256": core.protected_hashes(), "protocol_sha256": core.sha256_file(PROTOCOL_PATH), "runner_sha256": core.sha256_file(Path(__file__))},
        }
        core.write_json_new(OUTPUT_ROOT / "P1B2_TIMESTAMP_ADAPTER_PREPARE_RECEIPT.json", prepare)

        seed = int(protocol["determinism"]["seed"])
        core.set_determinism(seed)
        model = core.load_firered()
        alignment_runs: list[list[dict[str, Any]]] = []
        for index in range(int(protocol["determinism"]["repeat_alignment_runs"])):
            core.set_determinism(seed)
            rows = [core.strict_forced_align(model, row, protocol) for row in probe_rows]
            alignment_runs.append(rows)
            core.write_jsonl_new(OUTPUT_ROOT / f"alignment_run_{index + 1}.jsonl", rows)
        if len(alignment_runs) != 2 or core.canonical_json(alignment_runs[0]) != core.canonical_json(alignment_runs[1]):
            raise core.ValidationFailure("P1b2 forced-alignment repeat is not field-for-field exact")
        segment_rows = core.export_segments(alignment_runs[0], protocol)
        core.write_jsonl_new(OUTPUT_ROOT / "segments_manifest.jsonl", segment_rows)

        campplus = core.load_campplus()
        embedding_runs: list[list[dict[str, Any]]] = []
        vector_runs: list[dict[str, Any]] = []
        for index in range(int(protocol["determinism"]["repeat_embedding_runs"])):
            records, vectors = core.embed_segments(campplus, segment_rows, seed)
            embedding_runs.append(records)
            vector_runs.append(vectors)
            core.write_jsonl_new(OUTPUT_ROOT / f"embedding_run_{index + 1}.jsonl", records)
        if len(embedding_runs) != 2 or core.canonical_json(embedding_runs[0]) != core.canonical_json(embedding_runs[1]):
            raise core.ValidationFailure("P1b2 embedding repeat is not field-for-field exact")
        for path in sorted(vector_runs[0]):
            if path not in vector_runs[1] or not np.array_equal(vector_runs[0][path], vector_runs[1][path]):
                raise core.ValidationFailure(f"P1b2 embedding bytes differ across repeats: {path}")

        pass_receipt = {
            "schema_version": 1,
            "artifact_type": "v29_p1b2_timestamp_adapter_pass_receipt",
            "protocol_id": protocol["protocol_id"],
            "created_at": utc_now(),
            "status": "P1B2_TIMESTAMP_ADAPTER_PASS_TO_EXTERNAL_DATA_PREPARE",
            "decision": "PASS",
            "a_access_count": 0,
            "dataset_a_accessed": False,
            "validation": {
                "registered_wakes": len(probe_rows),
                "registered_unique_speakers": len({row["speaker_id"] for row in probe_rows}),
                "token_count": sum(len(row["token_spans"]) for row in alignment_runs[0]),
                "all_token_bounds_valid": all(row["all_token_bounds_valid"] for row in alignment_runs[0]),
                "all_token_order_monotonic": all(row["all_token_order_monotonic"] for row in alignment_runs[0]),
                "silent_clipping_used": any(row["silent_clipping_used"] for row in alignment_runs[0]),
                "three_segment_rows": sum(bool(row["three_segments_eligible"]) for row in alignment_runs[0]),
                "segment_rows": len(segment_rows),
                "alignment_repeat_exact": True,
                "embedding_repeat_exact": True,
                "embedding_float32_bytes_exact": True,
            },
            "capacity": capacity,
            "artifacts": {name: {"path": name, "sha256": core.sha256_file(OUTPUT_ROOT / name)} for name in ("P1B2_HISTORICAL_TEST_EXCLUSION_LEDGER.json", "adapter_probe_manifest.jsonl", "alignment_run_1.jsonl", "alignment_run_2.jsonl", "segments_manifest.jsonl", "embedding_run_1.jsonl", "embedding_run_2.jsonl")},
            "provenance": {"git": core.git_provenance(), "protected_file_sha256": core.protected_hashes(), "protocol_sha256": core.sha256_file(PROTOCOL_PATH), "runner_sha256": core.sha256_file(Path(__file__)), "environment": core.hardware_provenance(), "model": core.model_manifest()},
            "next_action": "freeze the ledger and construct a new 60+60 speaker external dev/test, with probe files excluded from both splits; no Dataset A",
        }
        core.write_json_new(OUTPUT_ROOT / "P1B2_TIMESTAMP_ADAPTER_PASS_RECEIPT.json", pass_receipt)
        core.write_json_new(
            OUTPUT_ROOT / "P1B2_TIMESTAMP_ADAPTER_CLOSURE_RECEIPT.json",
            {
                "schema_version": 1,
                "artifact_type": "v29_p1b2_timestamp_adapter_closure_receipt",
                "protocol_id": protocol["protocol_id"],
                "created_at": utc_now(),
                "status": pass_receipt["status"],
                "decision": "PASS_TO_EXTERNAL_DATA_PREPARE_ONLY",
                "a_access_count": 0,
                "adapter_pass_receipt": {"path": "P1B2_TIMESTAMP_ADAPTER_PASS_RECEIPT.json", "sha256": core.sha256_file(OUTPUT_ROOT / "P1B2_TIMESTAMP_ADAPTER_PASS_RECEIPT.json")},
                "guard": "Adapter-only pass is not a dev/test metric, P2 approval, or Dataset A authorization.",
                "single_writer": {"writer_id": writer_id, "lock": "WRITER.lock", "state": "closed"},
            },
        )
        write_terminal_state(pass_receipt["status"], writer_id)
        return 0
    except core.ValidationFailure as error:
        write_adapter_no_go(protocol, writer_id, error)
        return 2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true", help="read-only capacity/ledger audit; creates no output artifact")
    parser.add_argument("--writer-id", default=f"codex-v29-p1b2-{uuid.uuid4().hex[:12]}")
    args = parser.parse_args()
    protocol = load_protocol()
    if args.preflight:
        outcome = preflight(protocol)
        print(json.dumps({"ledger_counts": outcome["ledger"]["counts"], "capacity": outcome["capacity"]}, ensure_ascii=False, indent=2))
        return
    exit_code = run(protocol, str(args.writer_id))
    if exit_code:
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
