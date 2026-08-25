"""Stage-C role-blind track materialization and speaker embeddings.

This module consumes only the sealed opaque I1 separation index.  It never
loads the external role key, external test, or Dataset A.  Non-technical gate
signals are recorded as counterfactual audit fields and never delete a track.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from src.multitrack_semantic_r2 import activity_statistics
from src.multitrack_semantic_r3_gate_audit import (
    REPO_ROOT,
    R3Failure,
    WriterLock,
    git_state,
    load_json,
    read_jsonl,
    resolve,
    sha256_file,
    utc_now,
    verify_hash,
    write_json_new,
    write_jsonl_new,
)
from src.multitrack_semantic_r3_minimal_causal_core import _atomic_npz_new, _rms, _write_wav_new
from src.multitrack_semantic_r3_stage_c_i1_separation import _validate_row as validate_i1_row


DEFAULT_SPEC = REPO_ROOT / "configs" / "multitrack_semantic_r3_stage_c_tracks_embeddings.json"
EXECUTION_ID = "XH-202615-R3-STAGE-C-ROLE-BLIND-TRACKS-20260822"
FREEZE_RECEIPT = "R3_STAGE_C_TRACK_FEATURE_FREEZE_RECEIPT.json"
MATERIALIZATION_RECEIPT = "R3_STAGE_C_TRACK_MATERIALIZATION_RECEIPT.json"
MANIFEST_FIELDS = {
    "track_id",
    "item_id",
    "window_index",
    "start_sample",
    "local_track_id",
    "technical_valid",
    "technical_reasons",
    "input_pcm_rms",
    "model_output_unpostscaled_rms",
    "model_output_unpostscaled_peak",
    "model_output_unpostscaled_clip_fraction_cropped",
    "model_output_unpostscaled_clip_fraction_full",
    "official_postscaled_rms",
    "official_postscaled_peak",
    "shared_serialization_gain",
    "serialized_pcm_float_rms",
    "serialized_pcm_float_peak",
    "activity_fraction",
    "activity_seconds",
    "gate_flags_audit_only",
    "wav_path",
    "wav_sha256",
}
FORBIDDEN_SEMANTIC_FIELDS = {
    "split",
    "reference",
    "reference_text",
    "label",
    "cer",
    "pos",
    "neg",
    "condition",
    "role",
    "speaker",
    "target",
    "interferer",
    "source",
    "expected",
    "original_id",
}


def _atomic_replace_json(path: Path, value: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    temporary = path.with_name(f"{path.name}.partial.{os.getpid()}")
    with temporary.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return hashlib.sha256(payload).hexdigest().upper()


def load_spec(path: str | Path = DEFAULT_SPEC) -> tuple[dict[str, Any], Path, str]:
    target = resolve(path)
    spec = load_json(target)
    if spec.get("artifact_type") != "R3_STAGE_C_ROLE_BLIND_TRACK_EMBEDDING_SPEC":
        raise R3Failure("unexpected Stage-C track-feature artifact type")
    if spec.get("execution_id") != EXECUTION_ID:
        raise R3Failure(f"unexpected Stage-C track-feature execution id: {spec.get('execution_id')}")
    if spec.get("status") != "FROZEN_AFTER_I1_RAW_SEAL_BEFORE_TRACK_MATERIALIZATION":
        raise R3Failure("Stage-C track-feature spec is not frozen")
    scope = spec.get("scope", {})
    if not bool(scope.get("external_dev_only")):
        raise R3Failure("Stage-C track features must remain external-dev only")
    for key in (
        "external_test_access",
        "dataset_a_audio_access",
        "dataset_a_label_access",
        "role_key_access",
    ):
        if int(scope.get(key, -1)) != 0:
            raise R3Failure(f"Stage-C track-feature scope drift: {key}")
    if bool(scope.get("new_CER_RR")) or bool(scope.get("formal_default_modified")):
        raise R3Failure("Stage-C track-feature spec claims a forbidden formal result")
    embedding = spec.get("embeddings", {})
    if int(embedding.get("initial_batch", 0)) != 32:
        raise R3Failure("research embedding batch must start at 32")
    if list(map(int, embedding.get("oom_batch_ladder", []))) != [32, 16, 8, 4, 2, 1]:
        raise R3Failure("unexpected embedding OOM ladder")
    if int(embedding.get("official_efficiency_batch", 0)) != 1:
        raise R3Failure("official efficiency batch must remain 1")
    if not bool(spec.get("audit_gates", {}).get("all_nontechnical_gates_audit_only")):
        raise R3Failure("all non-technical gates must remain audit-only")
    return spec, target, sha256_file(target)


def _verify_chain(spec: dict[str, Any]) -> dict[str, Any]:
    frozen: dict[str, Any] = {}
    for name, value in spec["inputs"].items():
        frozen[name] = verify_hash(value["path"], value["sha256"], name)
    separation = load_json(spec["inputs"]["i1_separation_receipt"]["path"])
    audit = load_json(spec["inputs"]["i1_integrity_audit_receipt"]["path"])
    if separation.get("status") != spec["inputs"]["i1_separation_receipt"]["required_status"]:
        raise R3Failure("I1 separation receipt is not complete")
    if audit.get("status") != spec["inputs"]["i1_integrity_audit_receipt"]["required_status"]:
        raise R3Failure("I1 integrity receipt is not complete")
    expected = spec["inputs"]["i1_index"]
    for receipt in (separation, audit):
        if int(receipt.get("rows", -1)) != int(expected["rows"]):
            raise R3Failure("I1 receipt row-count drift")
        if int(receipt.get("windows", -1)) != int(expected["windows"]):
            raise R3Failure("I1 receipt window-count drift")
        for key in ("role_key_access", "external_test_access", "dataset_a_audio_access", "dataset_a_label_access"):
            if int(receipt.get(key, -1)) != 0:
                raise R3Failure(f"I1 receipt access drift: {key}")
        if bool(receipt.get("new_CER_RR")) or bool(receipt.get("formal_default_modified")):
            raise R3Failure("I1 receipt claims a forbidden formal result")
    if int(audit.get("tracks", -1)) != int(expected["tracks"]):
        raise R3Failure("I1 integrity receipt track-count drift")
    for name, expected_hash in spec["protected_files"].items():
        frozen[f"protected::{name}"] = verify_hash(name, expected_hash, f"protected file {name}")
    for backbone, model in spec["embeddings"]["backbones"].items():
        frozen[f"model::{backbone}"] = verify_hash(
            model["checkpoint"], model["checkpoint_sha256"], f"{backbone} checkpoint"
        )
    return frozen


def _require_freeze(spec: dict[str, Any], spec_path: Path, spec_sha: str) -> dict[str, Any]:
    receipt_path = resolve(spec["output_root"]) / FREEZE_RECEIPT
    if not receipt_path.is_file():
        raise R3Failure("freeze Stage-C track features before materialization")
    receipt = load_json(receipt_path)
    if receipt.get("status") != "FROZEN_BEFORE_ROLE_BLIND_TRACK_MATERIALIZATION":
        raise R3Failure("Stage-C track-feature freeze receipt status drift")
    if receipt.get("execution_spec", {}).get("sha256") != spec_sha:
        raise R3Failure("Stage-C track-feature freeze receipt binds another spec")
    if str(receipt.get("execution_spec", {}).get("path")) != str(spec_path):
        raise R3Failure("Stage-C track-feature freeze receipt path drift")
    return receipt


def freeze(spec_path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, path, spec_sha = load_spec(spec_path)
    root = resolve(spec["output_root"])
    receipt_path = root / FREEZE_RECEIPT
    if receipt_path.is_file():
        return _require_freeze(spec, path, spec_sha)
    root.mkdir(parents=True, exist_ok=True)
    with WriterLock(root, "R3_STAGE_C_TRACK_FEATURE_FREEZE_WRITER.lock"):
        frozen = _verify_chain(spec)
        receipt = {
            "schema_version": 1,
            "artifact_type": "R3_STAGE_C_TRACK_FEATURE_FREEZE_RECEIPT",
            "status": "FROZEN_BEFORE_ROLE_BLIND_TRACK_MATERIALIZATION",
            "created_at": utc_now(),
            "execution_spec": {"path": str(path), "sha256": spec_sha},
            "frozen_inputs": frozen,
            "expected_rows": int(spec["inputs"]["i1_index"]["rows"]),
            "expected_windows": int(spec["inputs"]["i1_index"]["windows"]),
            "expected_tracks": int(spec["inputs"]["i1_index"]["tracks"]),
            "research_initial_batch": int(spec["embeddings"]["initial_batch"]),
            "oom_batch_ladder": list(map(int, spec["embeddings"]["oom_batch_ladder"])),
            "official_efficiency_batch": int(spec["embeddings"]["official_efficiency_batch"]),
            "role_key_access": 0,
            "external_test_access": 0,
            "dataset_a_audio_access": 0,
            "dataset_a_label_access": 0,
            "new_CER_RR": False,
            "formal_default_modified": False,
            "runner_sha256": sha256_file(Path(__file__)),
            "git": git_state(),
        }
        write_json_new(receipt_path, receipt)
        return receipt


def _load_i1_index(spec: dict[str, Any]) -> list[dict[str, Any]]:
    info = spec["inputs"]["i1_index"]
    verify_hash(info["path"], info["sha256"], "sealed I1 index")
    rows = read_jsonl(info["path"])
    expected = int(info["rows"])
    required = {"item_id", "path", "sha256", "technical_status", "windows"}
    if len(rows) != expected or any(set(row) != required for row in rows):
        raise R3Failure(f"sealed I1 index schema/count drift: {len(rows)}/{expected}")
    ids = [str(row["item_id"]) for row in rows]
    if len(set(ids)) != expected:
        raise R3Failure("sealed I1 index item IDs are not unique")
    if any(str(row["technical_status"]) != "ok" for row in rows):
        raise R3Failure("sealed I1 index contains a technical failure")
    if sum(int(row["windows"]) for row in rows) != int(info["windows"]):
        raise R3Failure("sealed I1 index window-count drift")
    return rows


def _track_id(item_id: str, window_index: int, local_track_id: int) -> str:
    payload = f"{EXECUTION_ID}\x1f{item_id}\x1f{window_index}\x1f{local_track_id}".encode("utf-8")
    return f"r3trk_{hashlib.sha256(payload).hexdigest()[:32].upper()}"


def _technical_validity(track: np.ndarray, expected_samples: int) -> tuple[bool, list[str]]:
    value = np.asarray(track)
    reasons: list[str] = []
    if value.shape != (expected_samples,):
        reasons.append("shape_or_length")
    if value.dtype.kind != "f" or not np.isfinite(value).all():
        reasons.append("nonfinite_or_nonfloat")
    if value.size == 0 or not np.any(value != 0.0):
        reasons.append("strict_all_zero")
    return not reasons, reasons


def _audit_gate_flags(
    *,
    technical_valid: bool,
    input_rms: float,
    raw_rms: float,
    raw_clip_fraction: float,
    activity_fraction: float,
    activity_seconds: float,
    spec: dict[str, Any],
) -> dict[str, bool]:
    gates = spec["audit_gates"]
    return {
        "T0_contract": not technical_valid,
        "A0_input_silence": input_rms < float(gates["A0_input_silence_rms_below"]),
        "A1_raw_near_zero": raw_rms < float(gates["A1_raw_near_zero_rms_below"]),
        "A2_raw_clip": raw_clip_fraction > float(gates["A2_raw_clip_fraction_above"]),
        "S0_activity": activity_seconds < float(gates["S0_minimum_activity_seconds"])
        or activity_fraction < float(gates["S0_minimum_activity_fraction"]),
    }


def _materialization_shard_paths(spec: dict[str, Any], shard_index: int) -> tuple[Path, Path]:
    root = resolve(spec["materialization"]["shard_root"])
    return root / f"shard_{shard_index:04d}.neutral.jsonl", root / f"shard_{shard_index:04d}.receipt.json"


def _smoke_spec(spec: dict[str, Any], smoke_root: str | Path) -> dict[str, Any]:
    """Return an isolated materialization view for a bounded smoke run.

    A bounded run must never write into the formal shard/manifest root.  The
    input chain and frozen spec remain the same, while every mutable
    materialization path is redirected below the explicitly supplied smoke
    directory.  This makes a smoke run resumable without causing source-range
    or receipt drift in the subsequent full run.
    """
    root = resolve(smoke_root)
    if root == resolve(spec["output_root"]):
        raise R3Failure("smoke root must be distinct from the formal track-feature root")
    value = copy.deepcopy(spec)
    value["output_root"] = str(root)
    materialization = value["materialization"]
    materialization["wav_root"] = str(root / "wav")
    materialization["shard_root"] = str(root / "materialization_shards")
    materialization["final_manifest"] = str(root / "R3_STAGE_C_ROLE_BLIND_TRACK_MANIFEST.jsonl")
    materialization["progress"] = str(root / "R3_STAGE_C_TRACK_MATERIALIZATION_PROGRESS.json")
    return value


def _validate_materialization_shard(
    spec: dict[str, Any],
    receipt_path: Path,
    expected_source_start: int,
    expected_source_end: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    receipt = load_json(receipt_path)
    if receipt.get("status") != "SHARD_COMPLETE":
        raise R3Failure(f"materialization shard receipt status drift: {receipt_path}")
    if [int(value) for value in receipt.get("source_row_range", [])] != [
        expected_source_start,
        expected_source_end,
    ]:
        raise R3Failure(f"materialization shard source-range drift: {receipt_path}")
    manifest_info = receipt.get("manifest", {})
    verify_hash(manifest_info["path"], manifest_info["sha256"], f"materialization shard {receipt_path.name}")
    rows = read_jsonl(manifest_info["path"])
    if len(rows) != int(receipt.get("tracks", -1)):
        raise R3Failure(f"materialization shard track-count drift: {receipt_path}")
    if any(set(row) != MANIFEST_FIELDS for row in rows):
        raise R3Failure(f"materialization shard field drift: {receipt_path}")
    ids = [str(row["track_id"]) for row in rows]
    if len(ids) != len(set(ids)):
        raise R3Failure(f"duplicate track IDs in shard: {receipt_path}")
    for row in rows:
        if bool(row["technical_valid"]):
            wav_path = resolve(row["wav_path"])
            if not wav_path.is_file():
                raise R3Failure(f"missing materialized track WAV: {wav_path}")
        elif row["wav_path"] is not None or row["wav_sha256"] is not None:
            raise R3Failure(f"invalid technical track unexpectedly has WAV: {row['track_id']}")
    return receipt, rows


def _build_materialization_shard(
    spec: dict[str, Any],
    r2: dict[str, Any],
    index_rows: Sequence[dict[str, Any]],
    source_start: int,
    source_end: int,
    shard_index: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest_path, receipt_path = _materialization_shard_paths(spec, shard_index)
    if receipt_path.is_file():
        return _validate_materialization_shard(spec, receipt_path, source_start, source_end)
    sample_rate = int(spec["audio"]["sample_rate_hz"])
    window = int(spec["audio"]["window_samples"])
    wav_root = resolve(spec["materialization"]["wav_root"])
    rows: list[dict[str, Any]] = []
    gate_counts: Counter[str] = Counter()
    technical_reasons: Counter[str] = Counter()
    windows = 0
    started = time.perf_counter()
    for index_row in index_rows:
        item_id = str(index_row["item_id"])
        npz_path = resolve(index_row["path"])
        if sha256_file(npz_path) != str(index_row["sha256"]).upper():
            raise R3Failure(f"sealed I1 row hash drift: {item_id}")
        validate_i1_row(npz_path, item_id, window)
        with np.load(npz_path, allow_pickle=False) as payload:
            starts = payload["starts"].astype(np.int64)
            tracks = payload["tracks_postscaled"].astype(np.float32)
            raw_rms = payload["raw_rms"].astype(np.float32)
            raw_peak = payload["raw_peak"].astype(np.float32)
            raw_clip_crop = payload["raw_clip_fraction_cropped"].astype(np.float32)
            raw_clip_full = payload["raw_clip_fraction_full"].astype(np.float32)
            input_rms = payload["input_rms"].astype(np.float32)
            post_rms = payload["postscaled_rms"].astype(np.float32)
            post_peak = payload["postscaled_peak"].astype(np.float32)
            shared_gain = payload["shared_serialization_gain"].astype(np.float32)
        windows += len(starts)
        for window_index, start in enumerate(starts.tolist()):
            serialized_pair = tracks[window_index] * float(shared_gain[window_index])
            for local_track_id in range(2):
                track = tracks[window_index, local_track_id]
                serialized = serialized_pair[local_track_id]
                technical_valid, reasons = _technical_validity(track, window)
                technical_reasons.update(reasons)
                fraction, seconds = activity_statistics(track, r2)
                flags = _audit_gate_flags(
                    technical_valid=technical_valid,
                    input_rms=float(input_rms[window_index]),
                    raw_rms=float(raw_rms[window_index, local_track_id]),
                    raw_clip_fraction=float(raw_clip_crop[window_index, local_track_id]),
                    activity_fraction=fraction,
                    activity_seconds=seconds,
                    spec=spec,
                )
                gate_counts.update(name for name, value in flags.items() if value)
                track_id = _track_id(item_id, window_index, local_track_id)
                wav_path: Path | None = None
                wav_sha: str | None = None
                if technical_valid:
                    wav_path = wav_root / item_id / f"w{window_index:04d}_t{local_track_id}.wav"
                    wav_sha = _write_wav_new(
                        wav_path,
                        serialized,
                        sample_rate,
                        str(spec["audio"]["serialization_subtype"]),
                    )
                row = {
                    "track_id": track_id,
                    "item_id": item_id,
                    "window_index": window_index,
                    "start_sample": int(start),
                    "local_track_id": local_track_id,
                    "technical_valid": technical_valid,
                    "technical_reasons": reasons,
                    "input_pcm_rms": float(input_rms[window_index]),
                    "model_output_unpostscaled_rms": float(raw_rms[window_index, local_track_id]),
                    "model_output_unpostscaled_peak": float(raw_peak[window_index, local_track_id]),
                    "model_output_unpostscaled_clip_fraction_cropped": float(
                        raw_clip_crop[window_index, local_track_id]
                    ),
                    "model_output_unpostscaled_clip_fraction_full": float(
                        raw_clip_full[window_index, local_track_id]
                    ),
                    "official_postscaled_rms": float(post_rms[window_index, local_track_id]),
                    "official_postscaled_peak": float(post_peak[window_index, local_track_id]),
                    "shared_serialization_gain": float(shared_gain[window_index]),
                    "serialized_pcm_float_rms": _rms(serialized),
                    "serialized_pcm_float_peak": float(np.max(np.abs(serialized))),
                    "activity_fraction": fraction,
                    "activity_seconds": seconds,
                    "gate_flags_audit_only": flags,
                    "wav_path": str(wav_path) if wav_path is not None else None,
                    "wav_sha256": wav_sha,
                }
                if set(row) != MANIFEST_FIELDS:
                    raise R3Failure("internal Stage-C track manifest field drift")
                rows.append(row)
    manifest_sha = write_jsonl_new(manifest_path, rows)
    receipt = {
        "schema_version": 1,
        "artifact_type": "R3_STAGE_C_TRACK_MATERIALIZATION_SHARD_RECEIPT",
        "status": "SHARD_COMPLETE",
        "created_at": utc_now(),
        "shard_index": shard_index,
        "source_row_range": [source_start, source_end],
        "source_rows": len(index_rows),
        "windows": windows,
        "tracks": len(rows),
        "technical_valid_tracks": sum(bool(row["technical_valid"]) for row in rows),
        "technical_reason_counts": dict(sorted(technical_reasons.items())),
        "gate_trigger_counts_audit_only": dict(sorted(gate_counts.items())),
        "manifest": {"path": str(manifest_path), "sha256": manifest_sha, "rows": len(rows)},
        "runtime_seconds": time.perf_counter() - started,
        "role_key_access": 0,
        "external_test_access": 0,
        "dataset_a_audio_access": 0,
        "dataset_a_label_access": 0,
        "new_CER_RR": False,
    }
    write_json_new(receipt_path, receipt)
    return receipt, rows


def _iter_shard_rows(shard_paths: Sequence[Path]) -> Iterable[dict[str, Any]]:
    for path in shard_paths:
        yield from read_jsonl(path)


def materialize(
    spec_path: str | Path = DEFAULT_SPEC,
    max_source_rows: int | None = None,
    smoke_root: str | Path | None = None,
) -> dict[str, Any]:
    original_spec, path, spec_sha = load_spec(spec_path)
    _require_freeze(original_spec, path, spec_sha)
    _verify_chain(original_spec)
    if max_source_rows is not None and smoke_root is None:
        raise R3Failure("--max-source-rows requires an explicit isolated --smoke-root")
    spec = _smoke_spec(original_spec, smoke_root) if smoke_root is not None else original_spec
    index = _load_i1_index(spec)
    if max_source_rows is not None:
        limit = max(1, min(int(max_source_rows), len(index)))
        index = index[:limit]
    root = resolve(spec["output_root"])
    receipt_path = root / MATERIALIZATION_RECEIPT
    is_full = len(index) == int(spec["inputs"]["i1_index"]["rows"])
    if receipt_path.is_file():
        if not is_full:
            raise R3Failure("full materialization already sealed; smoke limit is no longer valid")
        receipt = load_json(receipt_path)
        verify_hash(receipt["manifest"]["path"], receipt["manifest"]["sha256"], "Stage-C track manifest")
        return receipt
    r2 = load_json(spec["inputs"]["r2_frozen_config"]["path"])
    per_shard = int(spec["materialization"]["source_rows_per_shard"])
    started = time.perf_counter()
    shard_receipts: list[dict[str, Any]] = []
    shard_manifests: list[Path] = []
    gate_counts: Counter[str] = Counter()
    technical_reasons: Counter[str] = Counter()
    track_ids: set[str] = set()
    total_windows = 0
    total_tracks = 0
    valid_tracks = 0
    with WriterLock(root, str(spec["materialization"]["writer_lock"])):
        for shard_index, offset in enumerate(range(0, len(index), per_shard)):
            current = index[offset : offset + per_shard]
            receipt, rows = _build_materialization_shard(
                spec,
                r2,
                current,
                offset,
                offset + len(current) - 1,
                shard_index,
            )
            shard_receipts.append(receipt)
            shard_manifests.append(resolve(receipt["manifest"]["path"]))
            total_windows += int(receipt["windows"])
            total_tracks += int(receipt["tracks"])
            valid_tracks += int(receipt["technical_valid_tracks"])
            gate_counts.update({key: int(value) for key, value in receipt["gate_trigger_counts_audit_only"].items()})
            technical_reasons.update({key: int(value) for key, value in receipt["technical_reason_counts"].items()})
            for row in rows:
                track_id = str(row["track_id"])
                if track_id in track_ids:
                    raise R3Failure(f"duplicate Stage-C track ID: {track_id}")
                track_ids.add(track_id)
            progress = {
                "schema_version": 1,
                "artifact_type": "R3_STAGE_C_TRACK_MATERIALIZATION_PROGRESS",
                "updated_at": utc_now(),
                "completed_source_rows": min(offset + len(current), len(index)),
                "total_source_rows": len(index),
                "completed_windows": total_windows,
                "completed_tracks": total_tracks,
                "elapsed_seconds": time.perf_counter() - started,
            }
            _atomic_replace_json(resolve(spec["materialization"]["progress"]), progress)
            print(
                json.dumps(
                    {
                        "stage": "R3_STAGE_C_TRACK_MATERIALIZATION",
                        "done": progress["completed_source_rows"],
                        "total": len(index),
                        "tracks": total_tracks,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
        if not is_full:
            return {
                "status": "SMOKE_MATERIALIZATION_COMPLETE_NOT_SEALED",
                "source_rows": len(index),
                "windows": total_windows,
                "tracks": total_tracks,
                "technical_valid_tracks": valid_tracks,
                "gate_trigger_counts_audit_only": dict(sorted(gate_counts.items())),
            }
        expected_windows = int(spec["inputs"]["i1_index"]["windows"])
        expected_tracks = int(spec["inputs"]["i1_index"]["tracks"])
        if total_windows != expected_windows or total_tracks != expected_tracks or len(track_ids) != expected_tracks:
            raise R3Failure(
                f"Stage-C track coverage drift: windows={total_windows}/{expected_windows}, "
                f"tracks={total_tracks}/{expected_tracks}, ids={len(track_ids)}"
            )
        final_manifest = resolve(spec["materialization"]["final_manifest"])
        manifest_sha = write_jsonl_new(final_manifest, _iter_shard_rows(shard_manifests))
        receipt = {
            "schema_version": 1,
            "artifact_type": "R3_STAGE_C_ROLE_BLIND_TRACK_MATERIALIZATION_RECEIPT",
            "status": "FULL_88040_ROLE_BLIND_TRACKS_MATERIALIZED",
            "created_at": utc_now(),
            "execution_spec": {"path": str(path), "sha256": spec_sha},
            "source_rows": len(index),
            "windows": total_windows,
            "tracks": total_tracks,
            "technical_valid_tracks": valid_tracks,
            "technical_invalid_tracks": total_tracks - valid_tracks,
            "technical_reason_counts": dict(sorted(technical_reasons.items())),
            "gate_trigger_counts_audit_only": dict(sorted(gate_counts.items())),
            "all_nontechnical_gates_audit_only": True,
            "manifest": {"path": str(final_manifest), "sha256": manifest_sha, "rows": total_tracks},
            "shards": [
                {
                    "receipt_path": str(_materialization_shard_paths(spec, int(item["shard_index"]))[1]),
                    "receipt_sha256": sha256_file(
                        _materialization_shard_paths(spec, int(item["shard_index"]))[1]
                    ),
                    "manifest": item["manifest"],
                    "tracks": int(item["tracks"]),
                }
                for item in shard_receipts
            ],
            "runtime_seconds": time.perf_counter() - started,
            "role_key_access": 0,
            "external_test_access": 0,
            "dataset_a_audio_access": 0,
            "dataset_a_label_access": 0,
            "new_CER_RR": False,
            "formal_default_modified": False,
            "runner_sha256": sha256_file(Path(__file__)),
            "git": git_state(),
        }
        write_json_new(receipt_path, receipt)
        return receipt


def _is_cuda_capacity_error(error: BaseException, aliases: Sequence[str]) -> bool:
    message = str(error).casefold()
    return isinstance(error, RuntimeError) and any(str(alias).casefold() in message for alias in aliases)


def _next_batch(current: int, ladder: Sequence[int]) -> int | None:
    values = list(map(int, ladder))
    if current not in values:
        raise R3Failure(f"actual batch is not registered in OOM ladder: {current}")
    index = values.index(current)
    return values[index + 1] if index + 1 < len(values) else None


def _validate_embedding_matrix(matrix: np.ndarray, rows: int, dimension: int) -> None:
    value = np.asarray(matrix)
    if value.shape != (rows, dimension) or value.dtype.kind != "f" or not np.isfinite(value).all():
        raise R3Failure(f"invalid speaker embedding matrix: {value.shape}/{value.dtype}")
    if not np.allclose(np.linalg.norm(value, axis=1), 1.0, atol=1e-4):
        raise R3Failure("speaker embeddings are not unit normalized")


def _embedding_paths(spec: dict[str, Any], backbone: str, start: int, end: int) -> tuple[Path, Path]:
    root = resolve(spec["output_root"]) / "embeddings" / backbone / "shards"
    stem = f"{start:06d}_{end:06d}"
    return root / f"{stem}.npz", root / f"{stem}.receipt.json"


def _validate_embedding_shard(
    spec: dict[str, Any],
    backbone: str,
    receipt_path: Path,
    expected_ids: Sequence[str],
) -> tuple[dict[str, Any], np.ndarray]:
    receipt = load_json(receipt_path)
    if receipt.get("status") != "SHARD_COMPLETE":
        raise R3Failure(f"embedding shard receipt status drift: {receipt_path}")
    shard_info = receipt["embedding_shard"]
    verify_hash(shard_info["path"], shard_info["sha256"], f"{backbone} embedding shard")
    with np.load(shard_info["path"], allow_pickle=False) as payload:
        if set(payload.files) != {"ids", "embeddings"}:
            raise R3Failure(f"embedding shard field drift: {shard_info['path']}")
        ids = payload["ids"].astype(str).tolist()
        matrix = payload["embeddings"].astype(np.float32)
    if ids != list(expected_ids):
        raise R3Failure(f"embedding shard ID drift: {receipt_path}")
    _validate_embedding_matrix(
        matrix,
        len(expected_ids),
        int(spec["embeddings"]["backbones"][backbone]["expected_dimension"]),
    )
    return receipt, matrix


def _record_oom_event(
    spec: dict[str, Any],
    backbone: str,
    start: int,
    batch: int,
    error: BaseException,
) -> dict[str, Any]:
    root = resolve(spec["output_root"]) / "embeddings" / backbone / "oom_events"
    root.mkdir(parents=True, exist_ok=True)
    sequence = len(list(root.glob(f"offset_{start:06d}_*.json")))
    path = root / f"offset_{start:06d}_{sequence:03d}_batch_{batch}.json"
    payload = {
        "schema_version": 1,
        "artifact_type": "R3_STAGE_C_EMBEDDING_OOM_EVENT",
        "status": "RECOVERABLE_BATCH_DOWNSHIFT",
        "created_at": utc_now(),
        "backbone": backbone,
        "offset": start,
        "failed_batch": batch,
        "error_type": type(error).__name__,
        "error_message": str(error)[:2000],
        "role_key_access": 0,
        "dataset_a_audio_access": 0,
        "dataset_a_label_access": 0,
        "external_test_access": 0,
    }
    sha = write_json_new(path, payload)
    return {"path": str(path), "sha256": sha, "failed_batch": batch}


def embed(backbone: str, spec_path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    if backbone not in {"campp", "eres2netv2"}:
        raise R3Failure(f"unsupported Stage-C speaker backbone: {backbone}")
    import psutil
    import torch
    from src.batched_speaker import FunASRBatchSpeakerScorer
    from src.v30_waketrack_p0c_campp_temporal import embed_paths_true_batch

    spec, path, spec_sha = load_spec(spec_path)
    _require_freeze(spec, path, spec_sha)
    _verify_chain(spec)
    root = resolve(spec["output_root"])
    materialization_path = root / MATERIALIZATION_RECEIPT
    if not materialization_path.is_file():
        raise R3Failure("complete full Stage-C track materialization before embeddings")
    materialization = load_json(materialization_path)
    if materialization.get("status") != "FULL_88040_ROLE_BLIND_TRACKS_MATERIALIZED":
        raise R3Failure("Stage-C track materialization is incomplete")
    verify_hash(
        materialization["manifest"]["path"],
        materialization["manifest"]["sha256"],
        "Stage-C role-blind track manifest",
    )
    manifest = read_jsonl(materialization["manifest"]["path"])
    if len(manifest) != int(spec["inputs"]["i1_index"]["tracks"]):
        raise R3Failure("Stage-C role-blind track manifest count drift")
    candidates = [row for row in manifest if bool(row["technical_valid"])]
    if len(candidates) != int(materialization["technical_valid_tracks"]):
        raise R3Failure("Stage-C technical-valid track count drift")
    stage_root = root / "embeddings" / backbone
    final_receipt_path = stage_root / "EMBEDDING_RECEIPT.json"
    if final_receipt_path.is_file():
        receipt = load_json(final_receipt_path)
        if receipt.get("status") != "FULL_ROLE_BLIND_TRACK_EMBEDDINGS_COMPLETE":
            raise R3Failure(f"existing {backbone} embedding receipt status drift")
        return receipt
    stage_root.mkdir(parents=True, exist_ok=True)
    model_spec = spec["embeddings"]["backbones"][backbone]
    verify_hash(model_spec["checkpoint"], model_spec["checkpoint_sha256"], f"{backbone} checkpoint")
    ladder = list(map(int, spec["embeddings"]["oom_batch_ladder"]))
    current_batch = int(spec["embeddings"]["initial_batch"])
    shard_size = int(spec["embeddings"]["tracks_per_shard"])
    usage: Counter[int] = Counter()
    oom: Counter[int] = Counter()
    shard_receipts: list[dict[str, Any]] = []
    scorer: Any = None
    started = time.perf_counter()
    model_load_seconds = 0.0
    lock_name = str(spec["embeddings"]["writer_lock_template"]).format(backbone=backbone)
    with WriterLock(root, lock_name):
        try:
            load_started = time.perf_counter()
            scorer = FunASRBatchSpeakerScorer(
                model=str(model_spec["model_id"]), device="cuda", batch_input=True
            )
            model_load_seconds = time.perf_counter() - load_started
            torch.cuda.reset_peak_memory_stats()
            for offset in range(0, len(candidates), shard_size):
                current = candidates[offset : offset + shard_size]
                end = offset + len(current) - 1
                ids = [str(row["track_id"]) for row in current]
                shard_path, receipt_path = _embedding_paths(spec, backbone, offset, end)
                if receipt_path.is_file():
                    shard_receipt, _ = _validate_embedding_shard(spec, backbone, receipt_path, ids)
                    actual = shard_receipt.get("actual_batch")
                    if isinstance(actual, int):
                        current_batch = min(current_batch, actual)
                        usage[actual] += len(current)
                    for value in shard_receipt.get("oom_events", []):
                        oom[int(value["failed_batch"])] += 1
                    shard_receipts.append(shard_receipt)
                    continue
                if shard_path.is_file():
                    with np.load(shard_path, allow_pickle=False) as payload:
                        observed_ids = payload["ids"].astype(str).tolist()
                        matrix = payload["embeddings"].astype(np.float32)
                    if observed_ids != ids:
                        raise R3Failure(f"orphan embedding shard ID drift: {shard_path}")
                    _validate_embedding_matrix(matrix, len(ids), int(model_spec["expected_dimension"]))
                    shard_receipt = {
                        "schema_version": 1,
                        "artifact_type": "R3_STAGE_C_ROLE_BLIND_TRACK_EMBEDDING_SHARD_RECEIPT",
                        "status": "SHARD_COMPLETE",
                        "created_at": utc_now(),
                        "backbone": backbone,
                        "offset_range": [offset, end],
                        "rows": len(ids),
                        "actual_batch": None,
                        "recovered_existing_npz_after_interruption": True,
                        "attempted_batches": [],
                        "oom_events": [],
                        "embedding_shard": {
                            "path": str(shard_path),
                            "sha256": sha256_file(shard_path),
                            "rows": len(ids),
                        },
                    }
                    write_json_new(receipt_path, shard_receipt)
                    shard_receipts.append(shard_receipt)
                    continue
                paths = [resolve(row["wav_path"]) for row in current]
                if any(not item.is_file() for item in paths):
                    raise R3Failure(f"missing Stage-C track WAV in {backbone} shard {offset}")
                attempted: list[int] = []
                oom_events: list[dict[str, Any]] = []
                shard_started = time.perf_counter()
                while True:
                    attempted.append(current_batch)
                    try:
                        embedded = embed_paths_true_batch(scorer, paths, current_batch)
                        break
                    except RuntimeError as error:
                        if not _is_cuda_capacity_error(
                            error, spec["embeddings"]["cuda_capacity_error_aliases"]
                        ):
                            raise
                        event = _record_oom_event(spec, backbone, offset, current_batch, error)
                        oom_events.append(event)
                        oom[current_batch] += 1
                        next_batch = _next_batch(current_batch, ladder)
                        if next_batch is None:
                            raise R3Failure(f"{backbone} embedding OOM at batch=1") from error
                        current_batch = next_batch
                        gc.collect()
                        try:
                            torch.cuda.empty_cache()
                        except RuntimeError as cleanup_error:
                            raise R3Failure(
                                f"{backbone} CUDA context remained exhausted; restart resumable stage"
                            ) from cleanup_error
                matrix = np.stack([embedded[str(item.resolve())] for item in paths]).astype(np.float32)
                _validate_embedding_matrix(matrix, len(ids), int(model_spec["expected_dimension"]))
                _atomic_npz_new(shard_path, ids=np.asarray(ids), embeddings=matrix)
                usage[current_batch] += len(current)
                shard_receipt = {
                    "schema_version": 1,
                    "artifact_type": "R3_STAGE_C_ROLE_BLIND_TRACK_EMBEDDING_SHARD_RECEIPT",
                    "status": "SHARD_COMPLETE",
                    "created_at": utc_now(),
                    "backbone": backbone,
                    "offset_range": [offset, end],
                    "rows": len(ids),
                    "actual_batch": current_batch,
                    "recovered_existing_npz_after_interruption": False,
                    "attempted_batches": attempted,
                    "oom_events": oom_events,
                    "embedding_shard": {
                        "path": str(shard_path),
                        "sha256": sha256_file(shard_path),
                        "rows": len(ids),
                    },
                    "runtime_seconds": time.perf_counter() - shard_started,
                    "role_key_access": 0,
                    "dataset_a_audio_access": 0,
                    "dataset_a_label_access": 0,
                    "external_test_access": 0,
                }
                write_json_new(receipt_path, shard_receipt)
                shard_receipts.append(shard_receipt)
                progress = {
                    "schema_version": 1,
                    "artifact_type": "R3_STAGE_C_ROLE_BLIND_TRACK_EMBEDDING_PROGRESS",
                    "updated_at": utc_now(),
                    "backbone": backbone,
                    "completed_tracks": min(offset + len(current), len(candidates)),
                    "total_tracks": len(candidates),
                    "actual_batch": current_batch,
                    "batch_usage": {str(key): value for key, value in sorted(usage.items())},
                    "oom_events": {str(key): value for key, value in sorted(oom.items())},
                    "elapsed_seconds": time.perf_counter() - started,
                }
                _atomic_replace_json(stage_root / "PROGRESS.json", progress)
                print(
                    json.dumps(
                        {
                            "stage": f"R3_STAGE_C_EMBED_{backbone}",
                            "done": progress["completed_tracks"],
                            "total": len(candidates),
                            "batch": current_batch,
                            "oom": dict(sorted(oom.items())),
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
            covered: list[str] = []
            final_shards: list[dict[str, Any]] = []
            for offset in range(0, len(candidates), shard_size):
                current = candidates[offset : offset + shard_size]
                end = offset + len(current) - 1
                ids = [str(row["track_id"]) for row in current]
                _, receipt_path = _embedding_paths(spec, backbone, offset, end)
                shard_receipt, _ = _validate_embedding_shard(spec, backbone, receipt_path, ids)
                covered.extend(ids)
                final_shards.append(
                    {
                        "receipt_path": str(receipt_path),
                        "receipt_sha256": sha256_file(receipt_path),
                        **shard_receipt["embedding_shard"],
                        "actual_batch": shard_receipt.get("actual_batch"),
                    }
                )
            expected_ids = [str(row["track_id"]) for row in candidates]
            if covered != expected_ids:
                raise R3Failure(f"Stage-C {backbone} embedding coverage/order drift")
            receipt = {
                "schema_version": 1,
                "artifact_type": "R3_STAGE_C_ROLE_BLIND_TRACK_EMBEDDING_RECEIPT",
                "status": "FULL_ROLE_BLIND_TRACK_EMBEDDINGS_COMPLETE",
                "created_at": utc_now(),
                "backbone": backbone,
                "execution_spec": {"path": str(path), "sha256": spec_sha},
                "materialization_receipt": {
                    "path": str(materialization_path),
                    "sha256": sha256_file(materialization_path),
                },
                "rows": len(covered),
                "dimension": int(model_spec["expected_dimension"]),
                "requested_initial_batch": int(spec["embeddings"]["initial_batch"]),
                "oom_batch_ladder": ladder,
                "batch_usage": {str(key): value for key, value in sorted(usage.items())},
                "oom_events": {str(key): value for key, value in sorted(oom.items())},
                "shards": final_shards,
                "model": {
                    "id": model_spec["model_id"],
                    "checkpoint": verify_hash(
                        model_spec["checkpoint"], model_spec["checkpoint_sha256"], f"{backbone} checkpoint"
                    ),
                },
                "model_load_seconds": model_load_seconds,
                "runtime_seconds": time.perf_counter() - started,
                "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / 1048576.0,
                "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / 1048576.0,
                "rss_mb": psutil.Process().memory_info().rss / 1048576.0,
                "research_throughput_only": True,
                "official_efficiency_batch": 1,
                "official_efficiency_not_measured_here": True,
                "role_key_access": 0,
                "external_test_access": 0,
                "dataset_a_audio_access": 0,
                "dataset_a_label_access": 0,
                "new_CER_RR": False,
                "formal_default_modified": False,
                "runner_sha256": sha256_file(Path(__file__)),
                "git": git_state(),
            }
            write_json_new(final_receipt_path, receipt)
            return receipt
        finally:
            if scorer is not None:
                del scorer
            gc.collect()
            try:
                torch.cuda.empty_cache()
            except RuntimeError:
                pass


def status(spec_path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, path, spec_sha = load_spec(spec_path)
    root = resolve(spec["output_root"])
    result: dict[str, Any] = {
        "execution_spec": {"path": str(path), "sha256": spec_sha},
        "root": str(root),
    }
    for name in (FREEZE_RECEIPT, MATERIALIZATION_RECEIPT):
        target = root / name
        result[name] = {
            "exists": target.is_file(),
            "sha256": sha256_file(target) if target.is_file() else None,
        }
    progress = resolve(spec["materialization"]["progress"])
    result["materialization_progress"] = load_json(progress) if progress.is_file() else None
    for backbone in ("campp", "eres2netv2"):
        target = root / "embeddings" / backbone / "EMBEDDING_RECEIPT.json"
        progress = root / "embeddings" / backbone / "PROGRESS.json"
        result[f"embedding_{backbone}"] = {
            "receipt_exists": target.is_file(),
            "receipt_sha256": sha256_file(target) if target.is_file() else None,
            "progress": load_json(progress) if progress.is_file() else None,
        }
    result["role_key_access"] = 0
    result["dataset_a_audio_access"] = 0
    result["dataset_a_label_access"] = 0
    result["external_test_access"] = 0
    result["new_CER_RR"] = False
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=("freeze", "materialize", "embed-campp", "embed-eres2netv2", "status"),
    )
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    parser.add_argument("--max-source-rows", type=int)
    parser.add_argument(
        "--smoke-root",
        type=Path,
        help="isolated output root required for bounded materialization smoke runs",
    )
    args = parser.parse_args(argv)
    if args.command == "freeze":
        result = freeze(args.spec)
    elif args.command == "materialize":
        result = materialize(args.spec, max_source_rows=args.max_source_rows, smoke_root=args.smoke_root)
    elif args.command == "embed-campp":
        result = embed("campp", args.spec)
    elif args.command == "embed-eres2netv2":
        result = embed("eres2netv2", args.spec)
    else:
        result = status(args.spec)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
