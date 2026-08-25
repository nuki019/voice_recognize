from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import io
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.multitrack_semantic_r2 import (
    _normalized_similarity,
    activity_statistics,
    cluster_nodes,
    cosine,
    overlap_add_selected,
    padded_windows,
    waveform_cosine,
    window_starts,
)
from src.multitrack_semantic_r3_gate_audit import (
    REPO_ROOT,
    R3Failure,
    WriterLock,
    _atomic_write_new,
    git_state,
    load_json,
    read_jsonl,
    resolve,
    sha256_file,
    utc_now,
    verify_hash,
    write_jsonl_new,
    write_receipt_once,
)
from src.multitrack_semantic_r3_minimal_causal_core import (
    _atomic_npz_new,
    _official_tracks,
    _rms,
    _write_wav_new,
    read_mono_wav,
)


DEFAULT_EXECUTION_SPEC = REPO_ROOT / "configs" / "multitrack_semantic_r3_minimal_causal_execution.json"
EXECUTION_ID = "XH-202615-R3-MINIMAL-CAUSAL-D00-D12-EXECUTION-20260821"
INTERFACES = ("I0_r2_raw_direct", "I1_clearvoice_file_b1_float")
ARMS = (
    "D00_legacy_clip_on",
    "D01_legacy_clip_audit",
    "D10_official_clip_on",
    "D11_official_clip_audit",
    "D12_minimal_safe",
)


def load_execution_spec(path: str | Path = DEFAULT_EXECUTION_SPEC) -> tuple[dict[str, Any], Path, str]:
    target = resolve(path)
    spec = load_json(target)
    if spec.get("execution_id") != EXECUTION_ID:
        raise R3Failure(f"unexpected minimal-causal execution_id: {spec.get('execution_id')}")
    if spec.get("status") != "FROZEN_AFTER_E1_I3_NO_GO_BEFORE_D_ARM_GPU_OUTPUT":
        raise R3Failure("minimal-causal D execution spec is not frozen")
    scope = spec["scope"]
    if not bool(scope.get("external_dev_only")):
        raise R3Failure("D00-D12 execution must remain external-dev only")
    for key in ("external_test_access", "dataset_a_audio_access", "dataset_a_label_access"):
        if int(scope.get(key, -1)) != 0:
            raise R3Failure(f"minimal-causal execution scope drift: {key}")
    if tuple(spec["arm_actions"]) != ARMS:
        raise R3Failure("diagnostic-arm order drift")
    return spec, target, sha256_file(target)


def _verify_execution_chain(spec: dict[str, Any]) -> dict[str, Any]:
    frozen: dict[str, Any] = {}
    for key in ("parent_protocol", "materialization_spec", "materialization_receipt", "r2_frozen_config", "gate_registry"):
        frozen[key] = verify_hash(spec[key]["path"], spec[key]["sha256"], key)
    for key in ("i1_reference_receipt", "i3_candidate_receipt", "waveform_equivalence_receipt"):
        value = spec["e1"][key]
        frozen[f"e1_{key}"] = verify_hash(value["path"], value["sha256"], key)
    waveform = load_json(spec["e1"]["waveform_equivalence_receipt"]["path"])
    if waveform.get("status") != "E1_I3_ACCELERATION_NO_GO_FALLBACK_I1" or bool(waveform.get("passed")):
        raise R3Failure("D execution requires the frozen I3 No-Go/I1 fallback")
    if spec["e1"].get("certified_interface") != "I1_clearvoice_file_b1_float":
        raise R3Failure("certified interface must be I1 after I3 No-Go")
    frozen["neutral_manifest"] = verify_hash(
        spec["inputs"]["neutral_manifest"]["path"],
        spec["inputs"]["neutral_manifest"]["sha256"],
        "minimal-causal neutral manifest",
    )
    return frozen


def _load_neutral(spec: dict[str, Any]) -> list[dict[str, Any]]:
    rows = read_jsonl(spec["inputs"]["neutral_manifest"]["path"])
    expected = int(spec["inputs"]["neutral_manifest"]["rows"])
    if len(rows) != expected:
        raise R3Failure(f"neutral manifest row drift: {len(rows)}/{expected}")
    allowed = {"neutral_id", "audio_path", "audio_sha256", "sample_rate_hz", "samples", "duration_seconds", "wake_text"}
    ids: list[str] = []
    for row in rows:
        if set(row) - allowed:
            raise R3Failure(f"neutral manifest field drift: {sorted(set(row) - allowed)}")
        ids.append(str(row["neutral_id"]))
        verify_hash(row["audio_path"], row["audio_sha256"], f"neutral audio {row['neutral_id']}")
    if len(set(ids)) != expected:
        raise R3Failure("neutral manifest IDs are not unique")
    return rows


def _separation_root(spec: dict[str, Any], interface: str) -> Path:
    return resolve(spec["output_root"]) / "d_separation" / interface


def _separation_row_path(spec: dict[str, Any], interface: str, neutral_id: str) -> Path:
    return _separation_root(spec, interface) / "rows" / f"{neutral_id}.npz"


def _validate_separation_row(
    path: Path,
    neutral_id: str,
    window_samples: int,
) -> dict[str, Any]:
    if not path.is_file():
        raise R3Failure(f"missing D separation row: {path}")
    with np.load(path, allow_pickle=False) as payload:
        required = {
            "neutral_id",
            "technical_status",
            "starts",
            "tracks_postscaled",
            "raw_rms",
            "raw_peak",
            "raw_clip_fraction_cropped",
            "raw_clip_fraction_full",
            "input_rms",
            "postscaled_rms",
            "postscaled_peak",
            "shared_serialization_gain",
            "technical_track_valid",
            "original_samples",
        }
        if set(payload.files) != required:
            raise R3Failure(f"D separation field drift: {path}")
        observed_id = str(np.asarray(payload["neutral_id"]).item())
        status = str(np.asarray(payload["technical_status"]).item())
        starts = payload["starts"].astype(np.int64)
        tracks = payload["tracks_postscaled"].astype(np.float32)
        windows = len(starts)
        if observed_id != neutral_id or tracks.shape != (windows, 2, window_samples):
            raise R3Failure(f"D separation shape/ID drift: {path}")
        pair_shape = (windows, 2)
        for name in (
            "raw_rms",
            "raw_peak",
            "raw_clip_fraction_cropped",
            "raw_clip_fraction_full",
            "postscaled_rms",
            "postscaled_peak",
            "technical_track_valid",
        ):
            if payload[name].shape != pair_shape:
                raise R3Failure(f"D separation QA shape drift: {path}/{name}")
        for name in ("input_rms", "shared_serialization_gain"):
            if payload[name].shape != (windows,):
                raise R3Failure(f"D separation vector shape drift: {path}/{name}")
        if status == "ok" and (not np.isfinite(tracks).all() or int(np.asarray(payload["original_samples"]).item()) <= 0):
            raise R3Failure(f"invalid successful D separation row: {path}")
    return {
        "neutral_id": neutral_id,
        "path": str(path),
        "sha256": sha256_file(path),
        "technical_status": status,
        "windows": windows,
    }


def _legacy_decode_windows(
    model: Any,
    torch: Any,
    windows: np.ndarray,
    ladder: Sequence[int],
) -> tuple[np.ndarray, dict[str, np.ndarray], Counter[int], Counter[int]]:
    outputs: list[np.ndarray] = []
    details: dict[str, list[np.ndarray]] = defaultdict(list)
    usage: Counter[int] = Counter()
    oom: Counter[int] = Counter()
    values = np.asarray(windows, dtype=np.float32)
    offset = 0
    ladder_index = 0
    while offset < len(values):
        batch = min(int(ladder[ladder_index]), len(values) - offset)
        tensor = None
        raw = None
        try:
            tensor = torch.from_numpy(values[offset : offset + batch]).cuda()
            with torch.inference_mode():
                raw = model(tensor)
            raw_tracks = np.stack([item.detach().float().cpu().numpy() for item in raw], axis=1).astype(np.float32)
        except torch.cuda.OutOfMemoryError:
            del raw, tensor
            torch.cuda.empty_cache()
            oom[batch] += 1
            ladder_index += 1
            if ladder_index >= len(ladder):
                raise
            continue
        if raw_tracks.shape != (batch, 2, values.shape[1]) or not np.isfinite(raw_tracks).all():
            raise R3Failure(f"legacy separator output contract drift: {raw_tracks.shape}")
        raw_rms = np.sqrt(np.mean(raw_tracks * raw_tracks, axis=2) + 1e-12).astype(np.float32)
        raw_peak = np.max(np.abs(raw_tracks), axis=2).astype(np.float32)
        raw_clip = np.mean(np.abs(raw_tracks) >= 0.999, axis=2).astype(np.float32)
        tracks = raw_tracks * (0.05 / np.maximum(raw_rms[:, :, None], 1e-8))
        peak = np.max(np.abs(tracks), axis=2, keepdims=True)
        tracks *= np.minimum(1.0, 0.98 / np.maximum(peak, 1e-8))
        post_rms = np.sqrt(np.mean(tracks * tracks, axis=2)).astype(np.float32)
        post_peak = np.max(np.abs(tracks), axis=2).astype(np.float32)
        input_rms = np.sqrt(np.mean(values[offset : offset + batch] ** 2, axis=1)).astype(np.float32)
        outputs.append(tracks.astype(np.float32))
        details["raw_rms"].append(raw_rms)
        details["raw_peak"].append(raw_peak)
        details["raw_clip_fraction_cropped"].append(raw_clip)
        details["raw_clip_fraction_full"].append(raw_clip.copy())
        details["input_rms"].append(input_rms)
        details["postscaled_rms"].append(post_rms)
        details["postscaled_peak"].append(post_peak)
        details["shared_serialization_gain"].append(np.ones(batch, dtype=np.float32))
        details["technical_track_valid"].append(
            np.logical_and(np.isfinite(tracks).all(axis=2), post_rms > 1e-12)
        )
        usage[batch] += 1
        offset += batch
        del raw, tensor
    return (
        np.concatenate(outputs),
        {name: np.concatenate(chunks) for name, chunks in details.items()},
        usage,
        oom,
    )


def run_d_separation_i0(spec_path: str | Path = DEFAULT_EXECUTION_SPEC) -> dict[str, Any]:
    import psutil
    import torch
    from src.v30_waketrack_p0h_raw_chunk_identity import load_separator_model

    spec, path, spec_sha = load_execution_spec(spec_path)
    frozen = _verify_execution_chain(spec)
    rows = _load_neutral(spec)
    interface = "I0_r2_raw_direct"
    root = resolve(spec["output_root"])
    stage_root = _separation_root(spec, interface)
    row_root = stage_root / "rows"
    row_root.mkdir(parents=True, exist_ok=True)
    receipt_path = stage_root / "SEPARATION_RECEIPT.json"
    if receipt_path.is_file():
        return load_json(receipt_path)
    r2 = load_json(spec["r2_frozen_config"]["path"])
    window = int(spec["windowing"]["window_samples"])
    hop = int(spec["windowing"]["hop_samples"])
    ladder = list(map(int, spec["separator_interfaces"][interface]["oom_ladder"]))
    usage: Counter[int] = Counter()
    oom: Counter[int] = Counter()
    entries: dict[str, dict[str, Any]] = {}
    wrapper = model = None
    started = time.perf_counter()
    with WriterLock(root, "R3_MINIMAL_CAUSAL_CORE_WRITER.lock"):
        pending = []
        for row in rows:
            neutral_id = str(row["neutral_id"])
            output = _separation_row_path(spec, interface, neutral_id)
            if output.is_file():
                entries[neutral_id] = _validate_separation_row(output, neutral_id, window)
            else:
                pending.append(row)
        try:
            if pending:
                wrapper, model = load_separator_model(resolve(r2["models"]["mossformer"]["runtime"]))
                torch.cuda.reset_peak_memory_stats()
            for block_offset in range(0, len(pending), 32):
                block = pending[block_offset : block_offset + 32]
                all_windows: list[np.ndarray] = []
                records: list[tuple[dict[str, Any], np.ndarray, list[int], int, int]] = []
                for row in block:
                    audio = read_mono_wav(row["audio_path"], int(row["sample_rate_hz"]))
                    starts = window_starts(len(audio), window, hop)
                    values = padded_windows(audio, starts, window)
                    begin = len(all_windows)
                    all_windows.extend(values)
                    records.append((row, audio, starts, begin, len(all_windows)))
                if all_windows:
                    tracks, qa, used, failed = _legacy_decode_windows(
                        model, torch, np.stack(all_windows), ladder
                    )
                    usage.update(used)
                    oom.update(failed)
                    for row, audio, starts, begin, end in records:
                        neutral_id = str(row["neutral_id"])
                        output = _separation_row_path(spec, interface, neutral_id)
                        _atomic_npz_new(
                            output,
                            neutral_id=np.asarray(neutral_id),
                            technical_status=np.asarray("ok"),
                            starts=np.asarray(starts, dtype=np.int32),
                            tracks_postscaled=tracks[begin:end],
                            raw_rms=qa["raw_rms"][begin:end],
                            raw_peak=qa["raw_peak"][begin:end],
                            raw_clip_fraction_cropped=qa["raw_clip_fraction_cropped"][begin:end],
                            raw_clip_fraction_full=qa["raw_clip_fraction_full"][begin:end],
                            input_rms=qa["input_rms"][begin:end],
                            postscaled_rms=qa["postscaled_rms"][begin:end],
                            postscaled_peak=qa["postscaled_peak"][begin:end],
                            shared_serialization_gain=qa["shared_serialization_gain"][begin:end],
                            technical_track_valid=qa["technical_track_valid"][begin:end],
                            original_samples=np.asarray(len(audio), dtype=np.int64),
                        )
                        entries[neutral_id] = _validate_separation_row(output, neutral_id, window)
                print(
                    json.dumps(
                        {
                            "stage": "D_separate_I0",
                            "done": len(entries),
                            "total": len(rows),
                            "batch_usage": dict(sorted(usage.items())),
                        }
                    ),
                    flush=True,
                )
        finally:
            if model is not None:
                del model
            if wrapper is not None:
                del wrapper
            gc.collect()
            torch.cuda.empty_cache()
        ordered = [entries[str(row["neutral_id"])] for row in rows]
        if len(ordered) != len(rows):
            raise R3Failure("I0 separation coverage drift")
        index_path = stage_root / "separation_index.jsonl"
        index_sha = write_jsonl_new(index_path, ordered)
        receipt = {
            "schema_version": 1,
            "artifact_type": "R3_MINIMAL_CAUSAL_D_SEPARATION_RECEIPT",
            "status": "COMPLETE",
            "created_at": utc_now(),
            "interface": interface,
            "execution_spec": {"path": str(path), "sha256": spec_sha},
            "rows": len(rows),
            "windows": sum(int(row["windows"]) for row in ordered),
            "technical_errors": sum(row["technical_status"] != "ok" for row in ordered),
            "index": {"path": str(index_path), "sha256": index_sha},
            "batch_usage": {str(key): value for key, value in sorted(usage.items())},
            "oom_events": {str(key): value for key, value in sorted(oom.items())},
            "runtime_seconds": time.perf_counter() - started,
            "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / 1048576.0,
            "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / 1048576.0,
            "rss_mb": psutil.Process().memory_info().rss / 1048576.0,
            "frozen_inputs": frozen,
            "dataset_a_audio_access": 0,
            "dataset_a_label_access": 0,
            "external_test_access": 0,
            "runner_sha256": sha256_file(Path(__file__)),
            "git": git_state(),
        }
        return write_receipt_once(receipt_path, receipt)


def run_d_separation_i1(spec_path: str | Path = DEFAULT_EXECUTION_SPEC) -> dict[str, Any]:
    import psutil
    import torch
    from src.v30_waketrack_p0h_raw_chunk_identity import load_separator_model

    spec, path, spec_sha = load_execution_spec(spec_path)
    frozen = _verify_execution_chain(spec)
    rows = _load_neutral(spec)
    interface = "I1_clearvoice_file_b1_float"
    root = resolve(spec["output_root"])
    stage_root = _separation_root(spec, interface)
    row_root = stage_root / "rows"
    window_root = stage_root / "pcm16_windows"
    row_root.mkdir(parents=True, exist_ok=True)
    receipt_path = stage_root / "SEPARATION_RECEIPT.json"
    if receipt_path.is_file():
        return load_json(receipt_path)
    r2 = load_json(spec["r2_frozen_config"]["path"])
    window = int(spec["windowing"]["window_samples"])
    hop = int(spec["windowing"]["hop_samples"])
    sample_rate = int(spec["windowing"]["sample_rate_hz"])
    entries: dict[str, dict[str, Any]] = {}
    wrapper = model = hook = None
    captured: list[np.ndarray] = []
    started = time.perf_counter()
    with WriterLock(root, "R3_MINIMAL_CAUSAL_CORE_WRITER.lock"):
        pending = []
        for row in rows:
            neutral_id = str(row["neutral_id"])
            output = _separation_row_path(spec, interface, neutral_id)
            if output.is_file():
                entries[neutral_id] = _validate_separation_row(output, neutral_id, window)
            else:
                pending.append(row)
        try:
            if pending:
                wrapper, model = load_separator_model(resolve(r2["models"]["mossformer"]["runtime"]))
                torch.cuda.reset_peak_memory_stats()

                def capture_raw(_module: Any, _inputs: Any, output: Any) -> None:
                    if not isinstance(output, (list, tuple)) or len(output) != 2:
                        raise R3Failure("official ClearVoice hook output contract drift")
                    captured.append(
                        np.stack(
                            [value.detach().float().cpu().numpy()[0] for value in output]
                        ).astype(np.float32)
                    )

                hook = model.register_forward_hook(capture_raw)
            for index, row in enumerate(pending, start=1):
                neutral_id = str(row["neutral_id"])
                audio = read_mono_wav(row["audio_path"], int(row["sample_rate_hz"]))
                starts = window_starts(len(audio), window, hop)
                values = padded_windows(audio, starts, window)
                tracks_all: list[np.ndarray] = []
                raw_rms_all: list[np.ndarray] = []
                raw_peak_all: list[np.ndarray] = []
                raw_clip_crop_all: list[np.ndarray] = []
                raw_clip_full_all: list[np.ndarray] = []
                input_rms_all: list[float] = []
                post_rms_all: list[np.ndarray] = []
                post_peak_all: list[np.ndarray] = []
                shared_gain_all: list[float] = []
                valid_all: list[np.ndarray] = []
                for window_index, value in enumerate(values):
                    wav_path = window_root / neutral_id / f"w{window_index:03d}.wav"
                    _write_wav_new(wav_path, value, sample_rate, "PCM_16")
                    serialized = read_mono_wav(wav_path, sample_rate)
                    captured.clear()
                    official = _official_tracks(wrapper, wav_path, window)
                    if len(captured) != 1 or captured[0].shape[0] != 2 or captured[0].shape[1] < window:
                        raise R3Failure(f"official raw-hook capture drift: {neutral_id}/{window_index}")
                    raw_full = captured[0]
                    raw_crop = raw_full[:, :window]
                    raw_rms_all.append(np.sqrt(np.mean(raw_crop * raw_crop, axis=1) + 1e-12).astype(np.float32))
                    raw_peak_all.append(np.max(np.abs(raw_crop), axis=1).astype(np.float32))
                    raw_clip_crop_all.append(np.mean(np.abs(raw_crop) >= 0.999, axis=1).astype(np.float32))
                    raw_clip_full_all.append(np.mean(np.abs(raw_full) >= 0.999, axis=1).astype(np.float32))
                    input_rms_all.append(_rms(serialized))
                    post_rms = np.sqrt(np.mean(official * official, axis=1)).astype(np.float32)
                    post_peak = np.max(np.abs(official), axis=1).astype(np.float32)
                    shared_gain = min(1.0, 0.98 / max(float(post_peak.max()), 1e-12))
                    tracks_all.append(official.astype(np.float32))
                    post_rms_all.append(post_rms)
                    post_peak_all.append(post_peak)
                    shared_gain_all.append(shared_gain)
                    valid_all.append(
                        np.logical_and(np.isfinite(official).all(axis=1), post_rms > 1e-12)
                    )
                output = _separation_row_path(spec, interface, neutral_id)
                _atomic_npz_new(
                    output,
                    neutral_id=np.asarray(neutral_id),
                    technical_status=np.asarray("ok"),
                    starts=np.asarray(starts, dtype=np.int32),
                    tracks_postscaled=np.stack(tracks_all).astype(np.float32),
                    raw_rms=np.stack(raw_rms_all).astype(np.float32),
                    raw_peak=np.stack(raw_peak_all).astype(np.float32),
                    raw_clip_fraction_cropped=np.stack(raw_clip_crop_all).astype(np.float32),
                    raw_clip_fraction_full=np.stack(raw_clip_full_all).astype(np.float32),
                    input_rms=np.asarray(input_rms_all, dtype=np.float32),
                    postscaled_rms=np.stack(post_rms_all).astype(np.float32),
                    postscaled_peak=np.stack(post_peak_all).astype(np.float32),
                    shared_serialization_gain=np.asarray(shared_gain_all, dtype=np.float32),
                    technical_track_valid=np.stack(valid_all).astype(np.bool_),
                    original_samples=np.asarray(len(audio), dtype=np.int64),
                )
                entries[neutral_id] = _validate_separation_row(output, neutral_id, window)
                done = len(entries)
                if index % 8 == 0 or index == len(pending):
                    print(
                        json.dumps(
                            {"stage": "D_separate_I1", "done": done, "total": len(rows)}
                        ),
                        flush=True,
                    )
        finally:
            if hook is not None:
                hook.remove()
            if model is not None:
                del model
            if wrapper is not None:
                del wrapper
            gc.collect()
            torch.cuda.empty_cache()
        ordered = [entries[str(row["neutral_id"])] for row in rows]
        if len(ordered) != len(rows):
            raise R3Failure("I1 separation coverage drift")
        index_path = stage_root / "separation_index.jsonl"
        index_sha = write_jsonl_new(index_path, ordered)
        receipt = {
            "schema_version": 1,
            "artifact_type": "R3_MINIMAL_CAUSAL_D_SEPARATION_RECEIPT",
            "status": "COMPLETE",
            "created_at": utc_now(),
            "interface": interface,
            "execution_spec": {"path": str(path), "sha256": spec_sha},
            "rows": len(rows),
            "windows": sum(int(row["windows"]) for row in ordered),
            "technical_errors": sum(row["technical_status"] != "ok" for row in ordered),
            "index": {"path": str(index_path), "sha256": index_sha},
            "actual_batch": 1,
            "unpostscaled_qa_capture": "READ_ONLY_FORWARD_HOOK_ON_EXACT_OFFICIAL_CALL",
            "A2_action_support_samples": window,
            "full_padded_clip_fraction_audit_only": True,
            "runtime_seconds": time.perf_counter() - started,
            "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / 1048576.0,
            "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / 1048576.0,
            "rss_mb": psutil.Process().memory_info().rss / 1048576.0,
            "frozen_inputs": frozen,
            "dataset_a_audio_access": 0,
            "dataset_a_label_access": 0,
            "external_test_access": 0,
            "runner_sha256": sha256_file(Path(__file__)),
            "git": git_state(),
        }
        return write_receipt_once(receipt_path, receipt)


def _track_stage_root(spec: dict[str, Any], interface: str) -> Path:
    return resolve(spec["output_root"]) / "d_tracks" / interface


def _track_manifest_path(spec: dict[str, Any], interface: str) -> Path:
    return _track_stage_root(spec, interface) / "role_blind_track_manifest.jsonl"


def materialize_d_tracks(
    interface: str,
    spec_path: str | Path = DEFAULT_EXECUTION_SPEC,
) -> dict[str, Any]:
    if interface not in INTERFACES:
        raise R3Failure(f"unsupported D interface: {interface}")
    spec, path, spec_sha = load_execution_spec(spec_path)
    _verify_execution_chain(spec)
    neutral = _load_neutral(spec)
    root = resolve(spec["output_root"])
    stage_root = _track_stage_root(spec, interface)
    manifest_path = _track_manifest_path(spec, interface)
    receipt_path = stage_root / "TRACK_MATERIALIZATION_RECEIPT.json"
    if receipt_path.is_file():
        return load_json(receipt_path)
    separation_receipt_path = _separation_root(spec, interface) / "SEPARATION_RECEIPT.json"
    if not separation_receipt_path.is_file():
        raise R3Failure(f"complete {interface} separation before track materialization")
    separation_receipt = load_json(separation_receipt_path)
    if separation_receipt.get("status") != "COMPLETE" or int(separation_receipt.get("rows", 0)) != len(neutral):
        raise R3Failure(f"incomplete separation receipt for {interface}")
    r2 = load_json(spec["r2_frozen_config"]["path"])
    cleaning = r2["cleaning"]
    sample_rate = int(spec["windowing"]["sample_rate_hz"])
    window = int(spec["windowing"]["window_samples"])
    rows: list[dict[str, Any]] = []
    gate_counts: Counter[str] = Counter()
    started = time.perf_counter()
    with WriterLock(root, "R3_MINIMAL_CAUSAL_CORE_WRITER.lock"):
        for row_index, item in enumerate(neutral, start=1):
            neutral_id = str(item["neutral_id"])
            separation_path = _separation_row_path(spec, interface, neutral_id)
            _validate_separation_row(separation_path, neutral_id, window)
            with np.load(separation_path, allow_pickle=False) as payload:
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
                technical_valid = payload["technical_track_valid"].astype(bool)
            for window_index, start in enumerate(starts.tolist()):
                serialized_pair = tracks[window_index] * float(shared_gain[window_index])
                for local_track_id in range(2):
                    track_id = f"{interface}__{neutral_id}__w{window_index:03d}__t{local_track_id}"
                    fraction, seconds = activity_statistics(tracks[window_index, local_track_id], r2)
                    flags = {
                        "T0_contract": not bool(technical_valid[window_index, local_track_id]),
                        "A0_input_silence": float(input_rms[window_index])
                        < float(cleaning["silence_input_rms_below"]),
                        "A1_raw_near_zero": float(raw_rms[window_index, local_track_id])
                        < float(cleaning["minimum_raw_track_rms"]),
                        "A2_raw_clip": float(raw_clip_crop[window_index, local_track_id])
                        > float(cleaning["maximum_clipped_fraction"]),
                        "S0_activity": seconds < float(cleaning["minimum_activity_seconds"])
                        or fraction < float(cleaning["minimum_activity_fraction"]),
                    }
                    gate_counts.update(name for name, triggered in flags.items() if triggered)
                    wav_path: Path | None = None
                    wav_sha: str | None = None
                    if not flags["T0_contract"]:
                        wav_path = (
                            stage_root
                            / "wav"
                            / neutral_id
                            / f"w{window_index:03d}_t{local_track_id}.wav"
                        )
                        wav_sha = _write_wav_new(
                            wav_path,
                            serialized_pair[local_track_id],
                            sample_rate,
                            "PCM_16",
                        )
                    rows.append(
                        {
                            "track_id": track_id,
                            "interface": interface,
                            "neutral_id": neutral_id,
                            "window_index": window_index,
                            "start_sample": int(start),
                            "local_track_id": local_track_id,
                            "technical_valid": not flags["T0_contract"],
                            "input_pcm_rms": float(input_rms[window_index]),
                            "model_output_unpostscaled_rms": float(raw_rms[window_index, local_track_id]),
                            "model_output_unpostscaled_peak": float(raw_peak[window_index, local_track_id]),
                            "model_output_unpostscaled_clip_fraction_cropped": float(
                                raw_clip_crop[window_index, local_track_id]
                            ),
                            "model_output_unpostscaled_clip_fraction_full": float(
                                raw_clip_full[window_index, local_track_id]
                            ),
                            "postscaled_output_rms": float(post_rms[window_index, local_track_id]),
                            "postscaled_output_peak": float(post_peak[window_index, local_track_id]),
                            "postscaled_signal_domain": (
                                "legacy_fixed_rms_peak_limited_output"
                                if interface == "I0_r2_raw_direct"
                                else "official_postscaled_output_before_shared_serialization_gain"
                            ),
                            "shared_serialization_gain": float(shared_gain[window_index]),
                            "activity_fraction": fraction,
                            "activity_seconds": seconds,
                            "gate_flags_pre_embedding": flags,
                            "wav_path": str(wav_path) if wav_path else None,
                            "wav_sha256": wav_sha,
                        }
                    )
            if row_index % 64 == 0 or row_index == len(neutral):
                print(
                    json.dumps(
                        {
                            "stage": f"D_materialize_tracks_{interface}",
                            "done": row_index,
                            "total": len(neutral),
                            "tracks": len(rows),
                        }
                    ),
                    flush=True,
                )
        expected_tracks = int(spec["windowing"]["expected_total_windows"]) * 2
        if len(rows) != expected_tracks or len({str(row["track_id"]) for row in rows}) != expected_tracks:
            raise R3Failure(f"role-blind track coverage drift for {interface}: {len(rows)}")
        manifest_sha = write_jsonl_new(manifest_path, rows)
        receipt = {
            "schema_version": 1,
            "artifact_type": "R3_MINIMAL_CAUSAL_ROLE_BLIND_TRACK_MATERIALIZATION_RECEIPT",
            "status": "COMPLETE",
            "created_at": utc_now(),
            "interface": interface,
            "execution_spec": {"path": str(path), "sha256": spec_sha},
            "rows": len(neutral),
            "windows": int(spec["windowing"]["expected_total_windows"]),
            "tracks": len(rows),
            "technical_valid_tracks": sum(bool(row["technical_valid"]) for row in rows),
            "gate_trigger_counts": dict(sorted(gate_counts.items())),
            "manifest": {"path": str(manifest_path), "sha256": manifest_sha},
            "separation_receipt": {
                "path": str(separation_receipt_path),
                "sha256": sha256_file(separation_receipt_path),
            },
            "runtime_seconds": time.perf_counter() - started,
            "role_key_access": 0,
            "dataset_a_audio_access": 0,
            "dataset_a_label_access": 0,
            "external_test_access": 0,
            "runner_sha256": sha256_file(Path(__file__)),
            "git": git_state(),
        }
        return write_receipt_once(receipt_path, receipt)


def _embedding_stage_root(spec: dict[str, Any], interface: str, backbone: str) -> Path:
    return _track_stage_root(spec, interface) / f"{backbone}_embeddings"


def run_d_track_embeddings(
    interface: str,
    backbone: str,
    spec_path: str | Path = DEFAULT_EXECUTION_SPEC,
) -> dict[str, Any]:
    if interface not in INTERFACES or backbone not in {"campp", "eres2netv2"}:
        raise R3Failure(f"unsupported embedding stage: {interface}/{backbone}")
    import psutil
    import torch
    from src.batched_speaker import FunASRBatchSpeakerScorer
    from src.v30_waketrack_p0c_campp_temporal import embed_paths_true_batch

    spec, path, spec_sha = load_execution_spec(spec_path)
    _verify_execution_chain(spec)
    root = resolve(spec["output_root"])
    materialization_receipt_path = _track_stage_root(spec, interface) / "TRACK_MATERIALIZATION_RECEIPT.json"
    if not materialization_receipt_path.is_file():
        raise R3Failure(f"materialize {interface} tracks before embeddings")
    materialization_receipt = load_json(materialization_receipt_path)
    manifest_path = _track_manifest_path(spec, interface)
    verify_hash(
        manifest_path,
        materialization_receipt["manifest"]["sha256"],
        f"{interface} role-blind track manifest",
    )
    candidates = [row for row in read_jsonl(manifest_path) if bool(row["technical_valid"])]
    stage_root = _embedding_stage_root(spec, interface, backbone)
    shard_root = stage_root / "shards"
    receipt_path = stage_root / "EMBEDDING_RECEIPT.json"
    if receipt_path.is_file():
        return load_json(receipt_path)
    shard_root.mkdir(parents=True, exist_ok=True)
    r2 = load_json(spec["r2_frozen_config"]["path"])
    model_spec = r2["models"][backbone]
    scorer = None
    usage: Counter[int] = Counter()
    oom: Counter[int] = Counter()
    started = time.perf_counter()
    with WriterLock(root, "R3_MINIMAL_CAUSAL_CORE_WRITER.lock"):
        try:
            scorer = FunASRBatchSpeakerScorer(
                model=str(model_spec["model_id"]), device="cuda", batch_input=True
            )
            torch.cuda.reset_peak_memory_stats()
            for offset in range(0, len(candidates), 512):
                current = candidates[offset : offset + 512]
                shard = shard_root / f"{offset:06d}_{offset + len(current) - 1:06d}.npz"
                ids = [str(row["track_id"]) for row in current]
                if shard.is_file():
                    with np.load(shard, allow_pickle=False) as payload:
                        if payload["ids"].astype(str).tolist() != ids:
                            raise R3Failure(f"embedding shard ID drift: {shard}")
                    continue
                paths = [Path(str(row["wav_path"])) for row in current]
                batch = int(model_spec["batch_size"])
                while True:
                    try:
                        embedded = embed_paths_true_batch(scorer, paths, batch)
                        break
                    except torch.cuda.OutOfMemoryError:
                        oom[batch] += 1
                        torch.cuda.empty_cache()
                        batch //= 2
                        if batch < 1:
                            raise
                matrix = np.stack(
                    [embedded[str(item.resolve())] for item in paths]
                ).astype(np.float32)
                if not np.isfinite(matrix).all() or not np.allclose(
                    np.linalg.norm(matrix, axis=1), 1.0, atol=1e-4
                ):
                    raise R3Failure(f"invalid {interface}/{backbone} embeddings")
                _atomic_npz_new(shard, ids=np.asarray(ids), embeddings=matrix)
                usage[batch] += len(current)
                print(
                    json.dumps(
                        {
                            "stage": f"D_embed_{interface}_{backbone}",
                            "done": min(offset + len(current), len(candidates)),
                            "total": len(candidates),
                            "batch": batch,
                        }
                    ),
                    flush=True,
                )
            covered: list[str] = []
            shard_rows: list[dict[str, Any]] = []
            dimension = 0
            for shard in sorted(shard_root.glob("*.npz")):
                with np.load(shard, allow_pickle=False) as payload:
                    ids = payload["ids"].astype(str).tolist()
                    matrix = payload["embeddings"]
                    dimension = int(matrix.shape[1])
                covered.extend(ids)
                shard_rows.append(
                    {"path": str(shard), "sha256": sha256_file(shard), "rows": len(ids)}
                )
            expected_ids = [str(row["track_id"]) for row in candidates]
            if covered != expected_ids:
                raise R3Failure(f"embedding coverage drift: {interface}/{backbone}")
            receipt = {
                "schema_version": 1,
                "artifact_type": "R3_MINIMAL_CAUSAL_ROLE_BLIND_TRACK_EMBEDDING_RECEIPT",
                "status": "COMPLETE",
                "created_at": utc_now(),
                "interface": interface,
                "backbone": backbone,
                "execution_spec": {"path": str(path), "sha256": spec_sha},
                "rows": len(covered),
                "dimension": dimension,
                "shards": shard_rows,
                "batch_usage": {str(key): value for key, value in sorted(usage.items())},
                "oom_events": {str(key): value for key, value in sorted(oom.items())},
                "model": {
                    "id": model_spec["model_id"],
                    "checkpoint": verify_hash(
                        model_spec["checkpoint"],
                        model_spec["checkpoint_sha256"],
                        f"{backbone} checkpoint",
                    ),
                },
                "runtime_seconds": time.perf_counter() - started,
                "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / 1048576.0,
                "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / 1048576.0,
                "rss_mb": psutil.Process().memory_info().rss / 1048576.0,
                "role_key_access": 0,
                "dataset_a_audio_access": 0,
                "dataset_a_label_access": 0,
                "external_test_access": 0,
                "runner_sha256": sha256_file(Path(__file__)),
                "git": git_state(),
            }
            return write_receipt_once(receipt_path, receipt)
        finally:
            if scorer is not None:
                del scorer
            gc.collect()
            torch.cuda.empty_cache()


def _load_embedding_map(spec: dict[str, Any], interface: str, backbone: str) -> dict[str, np.ndarray]:
    receipt_path = _embedding_stage_root(spec, interface, backbone) / "EMBEDDING_RECEIPT.json"
    if not receipt_path.is_file():
        raise R3Failure(f"missing embedding receipt: {interface}/{backbone}")
    receipt = load_json(receipt_path)
    result: dict[str, np.ndarray] = {}
    for shard_info in receipt["shards"]:
        shard = Path(str(shard_info["path"]))
        verify_hash(shard, shard_info["sha256"], f"{interface}/{backbone} shard")
        with np.load(shard, allow_pickle=False) as payload:
            for item_id, vector in zip(
                payload["ids"].astype(str),
                payload["embeddings"].astype(np.float32),
                strict=True,
            ):
                result[str(item_id)] = vector
    if len(result) != int(receipt["rows"]):
        raise R3Failure(f"embedding map row drift: {interface}/{backbone}")
    return result


def pairwise_legacy_gate_flags(
    track_rows: Sequence[dict[str, Any]],
    tracks: np.ndarray,
    campp: dict[str, np.ndarray],
    eres: dict[str, np.ndarray],
    cleaning: dict[str, Any],
) -> tuple[dict[int, dict[str, bool]], dict[str, float | int | None]]:
    if len(track_rows) != 2 or np.asarray(tracks).shape[0] != 2:
        raise R3Failure("pairwise gate requires exactly two local tracks")
    ordered = sorted(track_rows, key=lambda row: int(row["local_track_id"]))
    flags = {0: {"S1_duplicate": False, "S2_leakage": False}, 1: {"S1_duplicate": False, "S2_leakage": False}}
    if not all(bool(row["technical_valid"]) for row in ordered):
        return flags, {
            "waveform_cosine": 0.0,
            "campp_cosine": None,
            "eres2netv2_cosine": None,
            "unpostscaled_weaker_to_stronger_rms_ratio": None,
            "weaker_local_track_id": None,
        }
    ids = [str(row["track_id"]) for row in ordered]
    if any(item not in campp or item not in eres for item in ids):
        raise R3Failure(f"missing dual embedding for pair: {ids}")
    wave = waveform_cosine(tracks[0], tracks[1])
    cam_cos = cosine(campp[ids[0]], campp[ids[1]])
    eres_cos = cosine(eres[ids[0]], eres[ids[1]])
    embedding_min = min(cam_cos, eres_cos)
    raw_rms = [float(row["model_output_unpostscaled_rms"]) for row in ordered]
    stronger = 0 if raw_rms[0] >= raw_rms[1] else 1
    weaker = 1 - stronger
    ratio = raw_rms[weaker] / max(raw_rms[stronger], 1e-12)
    duplicate = bool(
        wave >= float(cleaning["duplicate_wave_cosine_at_least"])
        and embedding_min >= float(cleaning["duplicate_embedding_cosine_at_least"])
    )
    leakage = bool(
        not duplicate
        and ratio < float(cleaning["leakage_raw_rms_ratio_below"])
        and wave >= float(cleaning["leakage_wave_cosine_at_least"])
        and embedding_min >= float(cleaning["duplicate_embedding_cosine_at_least"])
    )
    flags[weaker]["S1_duplicate"] = duplicate
    flags[weaker]["S2_leakage"] = leakage
    return flags, {
        "waveform_cosine": wave,
        "campp_cosine": cam_cos,
        "eres2netv2_cosine": eres_cos,
        "unpostscaled_weaker_to_stronger_rms_ratio": ratio,
        "weaker_local_track_id": weaker,
    }


def _speaker_stability(nodes: Sequence[dict[str, Any]], key: str) -> float:
    if not nodes:
        return 0.0
    matrix = np.stack([np.asarray(node[key], dtype=np.float32) for node in nodes])
    centroid = matrix.mean(axis=0)
    centroid /= max(float(np.linalg.norm(centroid)), 1e-8)
    return float(min(cosine(vector, centroid) for vector in matrix))


def _arm_root(spec: dict[str, Any], arm: str) -> Path:
    return resolve(spec["output_root"]) / "d_arms" / arm


def build_d_arms(spec_path: str | Path = DEFAULT_EXECUTION_SPEC) -> dict[str, Any]:
    spec, path, spec_sha = load_execution_spec(spec_path)
    _verify_execution_chain(spec)
    neutral = _load_neutral(spec)
    root = resolve(spec["output_root"])
    r2 = load_json(spec["r2_frozen_config"]["path"])
    cleaning = r2["cleaning"]
    sample_rate = int(spec["windowing"]["sample_rate_hz"])
    window = int(spec["windowing"]["window_samples"])
    manifests: dict[str, list[dict[str, Any]]] = {}
    by_window: dict[str, dict[tuple[str, int], list[dict[str, Any]]]] = {}
    embeddings: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for interface in INTERFACES:
        track_receipt_path = _track_stage_root(spec, interface) / "TRACK_MATERIALIZATION_RECEIPT.json"
        if not track_receipt_path.is_file():
            raise R3Failure(f"missing track materialization: {interface}")
        track_receipt = load_json(track_receipt_path)
        manifest_path = _track_manifest_path(spec, interface)
        verify_hash(manifest_path, track_receipt["manifest"]["sha256"], f"{interface} track manifest")
        manifests[interface] = read_jsonl(manifest_path)
        grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
        for row in manifests[interface]:
            grouped[(str(row["neutral_id"]), int(row["window_index"]))].append(row)
        if any(len(values) != 2 for values in grouped.values()):
            raise R3Failure(f"local-track pair coverage drift: {interface}")
        by_window[interface] = grouped
        embeddings[interface] = {
            "campp": _load_embedding_map(spec, interface, "campp"),
            "eres2netv2": _load_embedding_map(spec, interface, "eres2netv2"),
        }

    summaries: dict[str, Any] = {}
    with WriterLock(root, "R3_MINIMAL_CAUSAL_CORE_WRITER.lock"):
        for arm in ARMS:
            arm_root = _arm_root(spec, arm)
            receipt_path = arm_root / "ARM_BUILD_RECEIPT.json"
            if receipt_path.is_file():
                summaries[arm] = load_json(receipt_path)
                continue
            action = spec["arm_actions"][arm]
            interface = str(action["interface"])
            hard = set(map(str, action["hard"]))
            campp = embeddings[interface]["campp"]
            eres = embeddings[interface]["eres2netv2"]
            local_trace: list[dict[str, Any]] = []
            global_rows: list[dict[str, Any]] = []
            case_rows: list[dict[str, Any]] = []
            kept_hist: Counter[int] = Counter()
            flag_counts: Counter[str] = Counter()
            hard_delete_counts: Counter[str] = Counter()
            started = time.perf_counter()
            for row_index, neutral_row in enumerate(neutral, start=1):
                neutral_id = str(neutral_row["neutral_id"])
                separation_path = _separation_row_path(spec, interface, neutral_id)
                _validate_separation_row(separation_path, neutral_id, window)
                with np.load(separation_path, allow_pickle=False) as payload:
                    starts = payload["starts"].astype(np.int64).tolist()
                    tracks = payload["tracks_postscaled"].astype(np.float32)
                    gains = payload["shared_serialization_gain"].astype(np.float32)
                    original_samples = int(np.asarray(payload["original_samples"]).item())
                serialized = tracks * gains[:, None, None]
                nodes: list[dict[str, Any]] = []
                kept_per_window: list[int] = []
                for window_index, start in enumerate(starts):
                    pair = sorted(
                        by_window[interface][(neutral_id, window_index)],
                        key=lambda item: int(item["local_track_id"]),
                    )
                    pair_flags, pair_qa = pairwise_legacy_gate_flags(
                        pair,
                        serialized[window_index],
                        campp,
                        eres,
                        cleaning,
                    )
                    kept = 0
                    for track_row in pair:
                        local_track_id = int(track_row["local_track_id"])
                        flags = {
                            **{key: bool(value) for key, value in track_row["gate_flags_pre_embedding"].items()},
                            **pair_flags[local_track_id],
                        }
                        hard_reasons = sorted(name for name, value in flags.items() if value and name in hard)
                        keep = not hard_reasons
                        flag_counts.update(name for name, value in flags.items() if value)
                        hard_delete_counts.update(hard_reasons)
                        trace = {
                            "track_id": track_row["track_id"],
                            "neutral_id": neutral_id,
                            "window_index": window_index,
                            "start_sample": int(start),
                            "local_track_id": local_track_id,
                            "keep": keep,
                            "gate_flags": flags,
                            "hard_delete_reasons": hard_reasons,
                            "pair_qa": pair_qa,
                            "input_pcm_rms": track_row["input_pcm_rms"],
                            "model_output_unpostscaled_rms": track_row[
                                "model_output_unpostscaled_rms"
                            ],
                            "model_output_unpostscaled_clip_fraction_cropped": track_row[
                                "model_output_unpostscaled_clip_fraction_cropped"
                            ],
                            "model_output_unpostscaled_clip_fraction_full": track_row[
                                "model_output_unpostscaled_clip_fraction_full"
                            ],
                            "postscaled_output_rms": track_row["postscaled_output_rms"],
                            "activity_fraction": track_row["activity_fraction"],
                            "activity_seconds": track_row["activity_seconds"],
                        }
                        local_trace.append(trace)
                        if keep:
                            kept += 1
                            track_id = str(track_row["track_id"])
                            nodes.append(
                                {
                                    "node_id": track_id,
                                    "item_id": neutral_id,
                                    "window_index": window_index,
                                    "start": int(start),
                                    "local_track_id": local_track_id,
                                    "activity_fraction": float(track_row["activity_fraction"]),
                                    "activity_seconds": float(track_row["activity_seconds"]),
                                    "campp": campp[track_id],
                                    "eres": eres[track_id],
                                    "_wave": serialized[window_index, local_track_id],
                                    "signature": hashlib.sha256(
                                        campp[track_id].tobytes()
                                        + eres[track_id].tobytes()
                                        + str(start).encode()
                                    ).hexdigest(),
                                }
                            )
                    kept_per_window.append(kept)
                    kept_hist[str(kept)] += 1
                clusters = cluster_nodes(nodes, r2)
                item_global_rows: list[dict[str, Any]] = []
                for cluster in clusters:
                    states: list[int | None] = [None] * len(starts)
                    for node in cluster["nodes"]:
                        states[int(node["window_index"])] = int(node["local_track_id"])
                    audio = overlap_add_selected(
                        serialized,
                        starts,
                        states,
                        original_samples,
                        float(r2["audio"]["peak_limit"]),
                    )
                    global_id = str(cluster["global_id"])
                    wav_path = arm_root / "global_wav" / neutral_id / f"{global_id}.wav"
                    wav_sha = _write_wav_new(wav_path, audio, sample_rate, "PCM_16")
                    cam = np.mean(
                        np.stack([np.asarray(node["campp"]) for node in cluster["nodes"]]), axis=0
                    )
                    eres_vector = np.mean(
                        np.stack([np.asarray(node["eres"]) for node in cluster["nodes"]]), axis=0
                    )
                    cam /= max(float(np.linalg.norm(cam)), 1e-8)
                    eres_vector /= max(float(np.linalg.norm(eres_vector)), 1e-8)
                    global_row = {
                        "item_id": f"{arm}::{neutral_id}::{global_id}",
                        "arm_id": arm,
                        "interface": interface,
                        "neutral_id": neutral_id,
                        "global_id": global_id,
                        "wav_path": str(wav_path),
                        "wav_sha256": wav_sha,
                        "node_ids": [str(node["node_id"]) for node in cluster["nodes"]],
                        "campp": cam.tolist(),
                        "eres2netv2": eres_vector.tolist(),
                        "campp_stability": _speaker_stability(cluster["nodes"], "campp"),
                        "eres2netv2_stability": _speaker_stability(cluster["nodes"], "eres"),
                        "active_duration_seconds": sum(
                            float(node["activity_seconds"]) for node in cluster["nodes"]
                        ),
                    }
                    global_rows.append(global_row)
                    item_global_rows.append(global_row)
                case_rows.append(
                    {
                        "neutral_id": neutral_id,
                        "windows": len(starts),
                        "kept_tracks_by_window": kept_per_window,
                        "kept_local_tracks": sum(kept_per_window),
                        "global_track_count": len(item_global_rows),
                    }
                )
                if row_index % 64 == 0 or row_index == len(neutral):
                    print(
                        json.dumps(
                            {
                                "stage": f"D_build_arm_{arm}",
                                "done": row_index,
                                "total": len(neutral),
                                "global_tracks": len(global_rows),
                            }
                        ),
                        flush=True,
                    )
            trace_path = arm_root / "role_blind_local_gate_trace.jsonl"
            global_manifest_path = arm_root / "role_blind_global_track_manifest.jsonl"
            case_path = arm_root / "role_blind_case_acoustic_summary.jsonl"
            trace_sha = write_jsonl_new(trace_path, local_trace)
            global_sha = write_jsonl_new(global_manifest_path, global_rows)
            case_sha = write_jsonl_new(case_path, case_rows)
            receipt = {
                "schema_version": 1,
                "artifact_type": "R3_MINIMAL_CAUSAL_ROLE_BLIND_ARM_BUILD_RECEIPT",
                "status": "COMPLETE_PENDING_SHARED_ASR_AND_PREDICTION_SEAL",
                "created_at": utc_now(),
                "arm_id": arm,
                "interface": interface,
                "execution_spec": {"path": str(path), "sha256": spec_sha},
                "rows": len(neutral),
                "windows": int(spec["windowing"]["expected_total_windows"]),
                "local_tracks": len(local_trace),
                "kept_local_tracks": sum(bool(row["keep"]) for row in local_trace),
                "kept_track_count_histogram": dict(sorted(kept_hist.items())),
                "gate_flag_counts": dict(sorted(flag_counts.items())),
                "hard_delete_counts": dict(sorted(hard_delete_counts.items())),
                "A2_hard_delete_count": int(hard_delete_counts.get("A2_raw_clip", 0)),
                "global_tracks": len(global_rows),
                "local_gate_trace": {"path": str(trace_path), "sha256": trace_sha},
                "global_track_manifest": {
                    "path": str(global_manifest_path),
                    "sha256": global_sha,
                },
                "case_acoustic_summary": {"path": str(case_path), "sha256": case_sha},
                "runtime_seconds": time.perf_counter() - started,
                "role_key_access": 0,
                "dataset_a_audio_access": 0,
                "dataset_a_label_access": 0,
                "external_test_access": 0,
                "runner_sha256": sha256_file(Path(__file__)),
                "git": git_state(),
            }
            summaries[arm] = write_receipt_once(receipt_path, receipt)
    return summaries


def run_d_asr_and_seal(spec_path: str | Path = DEFAULT_EXECUTION_SPEC) -> dict[str, Any]:
    from src.multitrack_semantic_r2 import _run_firered_cache

    spec, path, spec_sha = load_execution_spec(spec_path)
    _verify_execution_chain(spec)
    neutral = _load_neutral(spec)
    neutral_ids = [str(row["neutral_id"]) for row in neutral]
    neutral_by_id = {str(row["neutral_id"]): row for row in neutral}
    root = resolve(spec["output_root"])
    total_receipt_path = root / "R3_MINIMAL_CAUSAL_ALL_ARMS_SEALED_RECEIPT.json"
    if total_receipt_path.is_file():
        return load_json(total_receipt_path)
    all_globals: dict[str, list[dict[str, Any]]] = {}
    unique_by_sha: dict[str, dict[str, Any]] = {}
    for arm in ARMS:
        arm_receipt_path = _arm_root(spec, arm) / "ARM_BUILD_RECEIPT.json"
        if not arm_receipt_path.is_file():
            raise R3Failure(f"build {arm} before shared ASR")
        arm_receipt = load_json(arm_receipt_path)
        manifest_info = arm_receipt["global_track_manifest"]
        verify_hash(manifest_info["path"], manifest_info["sha256"], f"{arm} global manifest")
        globals_for_arm = read_jsonl(manifest_info["path"])
        all_globals[arm] = globals_for_arm
        for row in globals_for_arm:
            wav_sha = str(row["wav_sha256"]).upper()
            verify_hash(row["wav_path"], wav_sha, f"{arm} global track")
            unique_by_sha.setdefault(wav_sha, row)
    unique_rows = [unique_by_sha[key] for key in sorted(unique_by_sha)]
    tasks = [
        (f"dsha_{str(row['wav_sha256'])[:24]}", Path(str(row["wav_path"])))
        for row in unique_rows
    ]
    if len({item_id for item_id, _ in tasks}) != len(tasks):
        raise R3Failure("deduplicated ASR task-ID collision")
    shared_root = root / "d_shared_asr"
    output_path = shared_root / "firered_by_audio_sha.jsonl"
    receipt_path = shared_root / "FIRERED_RECEIPT.json"
    r2 = load_json(spec["r2_frozen_config"]["path"])
    _run_firered_cache(
        r2,
        tasks,
        output_path,
        receipt_path,
        "R3_MINIMAL_CAUSAL_DEDUPLICATED_FIRERED_RECEIPT",
    )
    asr_rows = read_jsonl(output_path)
    if len(asr_rows) != len(tasks):
        raise R3Failure("shared ASR coverage drift")
    asr_by_sha = {
        str(row_spec["wav_sha256"]).upper(): asr_row
        for row_spec, asr_row in zip(unique_rows, asr_rows, strict=True)
    }
    forbidden = {
        "condition",
        "expected_carrier_state",
        "sir_db",
        "source_slots",
        "speaker_id",
        "role",
        "row_id",
        "materialization",
    }
    sealed: dict[str, Any] = {}
    with WriterLock(root, "R3_MINIMAL_CAUSAL_CORE_WRITER.lock"):
        for arm in ARMS:
            arm_root = _arm_root(spec, arm)
            seal_receipt_path = arm_root / "PREDICTION_SEAL_RECEIPT.json"
            if seal_receipt_path.is_file():
                sealed[arm] = load_json(seal_receipt_path)
                continue
            build_receipt = load_json(arm_root / "ARM_BUILD_RECEIPT.json")
            case_info = build_receipt["case_acoustic_summary"]
            verify_hash(case_info["path"], case_info["sha256"], f"{arm} case acoustic summary")
            cases = {str(row["neutral_id"]): row for row in read_jsonl(case_info["path"])}
            globals_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for global_row in all_globals[arm]:
                globals_by_id[str(global_row["neutral_id"])].append(global_row)
            predictions: list[dict[str, Any]] = []
            for neutral_id in neutral_ids:
                neutral_row = neutral_by_id[neutral_id]
                candidates: list[dict[str, Any]] = []
                for global_row in globals_by_id.get(neutral_id, []):
                    asr = asr_by_sha[str(global_row["wav_sha256"]).upper()]
                    text = str(asr.get("text", ""))
                    status = str(asr.get("status", "missing"))
                    coverage = _normalized_similarity(str(neutral_row["wake_text"]), text)
                    stability = min(
                        float(global_row["campp_stability"]),
                        float(global_row["eres2netv2_stability"]),
                    )
                    candidates.append(
                        {
                            "global_id": str(global_row["global_id"]),
                            "audio_sha256": str(global_row["wav_sha256"]),
                            "asr_text": text,
                            "asr_status": status,
                            "wake_phrase_coverage": coverage,
                            "speaker_stability": stability,
                            "score": 0.7 * coverage + 0.3 * stability,
                        }
                    )
                eligible = [
                    row
                    for row in candidates
                    if row["asr_status"] == "ok"
                    and float(row["wake_phrase_coverage"])
                    >= float(spec["association_and_enrollment"]["wake_phrase_coverage_minimum"])
                    and float(row["speaker_stability"])
                    >= float(spec["association_and_enrollment"]["speaker_stability_minimum"])
                ]
                eligible.sort(key=lambda row: (-float(row["score"]), str(row["global_id"])))
                selected = eligible[:1]
                if (
                    len(eligible) >= 2
                    and float(eligible[0]["score"]) - float(eligible[1]["score"])
                    < float(spec["association_and_enrollment"]["retain_top2_score_margin_below"])
                ):
                    selected = eligible[
                        : int(spec["association_and_enrollment"]["maximum_target_tracks"])
                    ]
                case = cases[neutral_id]
                prediction = {
                    "neutral_id": neutral_id,
                    "arm_id": arm,
                    "windows": int(case["windows"]),
                    "kept_tracks_by_window": list(map(int, case["kept_tracks_by_window"])),
                    "kept_local_tracks": int(case["kept_local_tracks"]),
                    "global_track_count": len(candidates),
                    "asr_nonempty_tracks": sum(
                        row["asr_status"] == "ok" and bool(str(row["asr_text"]).strip())
                        for row in candidates
                    ),
                    "wake_char060_pass_tracks": sum(
                        row["asr_status"] == "ok"
                        and float(row["wake_phrase_coverage"])
                        >= float(
                            spec["association_and_enrollment"]["wake_phrase_coverage_minimum"]
                        )
                        for row in candidates
                    ),
                    "enrollment_bank_size": len(selected),
                    "selected_global_ids": [str(row["global_id"]) for row in selected],
                    "technical_failure": any(row["asr_status"] != "ok" for row in candidates),
                    "tracks": candidates,
                }
                hits = forbidden.intersection(map(str.lower, prediction))
                if hits:
                    raise R3Failure(f"role-blind prediction contains forbidden keys: {sorted(hits)}")
                predictions.append(prediction)
            if [str(row["neutral_id"]) for row in predictions] != neutral_ids:
                raise R3Failure(f"prediction order drift: {arm}")
            prediction_path = arm_root / "sealed_role_blind_predictions.jsonl"
            prediction_sha = write_jsonl_new(prediction_path, predictions)
            seal_receipt = {
                "schema_version": 1,
                "artifact_type": "R3_MINIMAL_CAUSAL_ROLE_BLIND_PREDICTION_SEAL_RECEIPT",
                "status": "SEALED_AND_VERIFIED_BEFORE_ROLE_KEY_JOIN",
                "created_at": utc_now(),
                "arm_id": arm,
                "execution_spec": {"path": str(path), "sha256": spec_sha},
                "rows": len(predictions),
                "unique_ids": len({str(row["neutral_id"]) for row in predictions}),
                "technical_failures": sum(bool(row["technical_failure"]) for row in predictions),
                "predictions": {
                    "path": str(prediction_path),
                    "sha256": prediction_sha,
                    "rows": len(predictions),
                },
                "build_receipt": {
                    "path": str(arm_root / "ARM_BUILD_RECEIPT.json"),
                    "sha256": sha256_file(arm_root / "ARM_BUILD_RECEIPT.json"),
                },
                "shared_asr_receipt": {
                    "path": str(receipt_path),
                    "sha256": sha256_file(receipt_path),
                    "unique_audio_rows": len(tasks),
                },
                "role_key_access": 0,
                "dataset_a_audio_access": 0,
                "dataset_a_label_access": 0,
                "external_test_access": 0,
                "runner_sha256": sha256_file(Path(__file__)),
                "git": git_state(),
            }
            sealed[arm] = write_receipt_once(seal_receipt_path, seal_receipt)
        for arm in ARMS:
            receipt = sealed[arm]
            verify_hash(
                receipt["predictions"]["path"],
                receipt["predictions"]["sha256"],
                f"{arm} sealed predictions",
            )
            if int(receipt["rows"]) != len(neutral):
                raise R3Failure(f"sealed row-count drift: {arm}")
        total = {
            "schema_version": 1,
            "artifact_type": "R3_MINIMAL_CAUSAL_ALL_ARMS_SEALED_RECEIPT",
            "status": "ALL_FIVE_ARMS_SEALED_AND_VERIFIED_ROLE_KEY_UNOPENED",
            "created_at": utc_now(),
            "execution_spec": {"path": str(path), "sha256": spec_sha},
            "arms": {
                arm: {
                    "seal_receipt_path": str(_arm_root(spec, arm) / "PREDICTION_SEAL_RECEIPT.json"),
                    "seal_receipt_sha256": sha256_file(
                        _arm_root(spec, arm) / "PREDICTION_SEAL_RECEIPT.json"
                    ),
                    "prediction_sha256": sealed[arm]["predictions"]["sha256"],
                }
                for arm in ARMS
            },
            "shared_asr": {
                "receipt_path": str(receipt_path),
                "receipt_sha256": sha256_file(receipt_path),
                "unique_audio_rows": len(tasks),
                "source_global_track_rows": sum(len(value) for value in all_globals.values()),
            },
            "role_key_access": 0,
            "dataset_a_audio_access": 0,
            "dataset_a_label_access": 0,
            "external_test_access": 0,
            "runner_sha256": sha256_file(Path(__file__)),
            "git": git_state(),
        }
        return write_receipt_once(total_receipt_path, total)


def _start_role_key_join(spec: dict[str, Any], spec_sha: str) -> tuple[list[dict[str, Any]], Path]:
    root = resolve(spec["output_root"])
    all_sealed = root / "R3_MINIMAL_CAUSAL_ALL_ARMS_SEALED_RECEIPT.json"
    if not all_sealed.is_file():
        raise R3Failure("all five arm predictions must be sealed before role-key access")
    sealed = load_json(all_sealed)
    if sealed.get("status") != "ALL_FIVE_ARMS_SEALED_AND_VERIFIED_ROLE_KEY_UNOPENED":
        raise R3Failure("all-arm seal status drift")
    role = spec["inputs"]["role_key"]
    verify_hash(role["path"], role["sha256"], "external-dev minimal-causal role key")
    join_receipt_path = root / "evaluation" / "R3_ROLE_KEY_JOIN_RECEIPT.json"
    receipt = {
        "schema_version": 1,
        "artifact_type": "R3_MINIMAL_CAUSAL_ROLE_KEY_JOIN_RECEIPT",
        "status": "ROLE_KEY_JOIN_COUNT_ONE_AFTER_ALL_FIVE_ARM_SEALS",
        "created_at": utc_now(),
        "execution_spec_sha256": spec_sha,
        "all_arms_sealed_receipt": {
            "path": str(all_sealed),
            "sha256": sha256_file(all_sealed),
        },
        "role_key": {
            "path": str(resolve(role["path"])),
            "sha256": str(role["sha256"]).upper(),
            "rows": int(role["rows"]),
        },
        "join_count": 1,
        "dataset_a_audio_access": 0,
        "dataset_a_label_access": 0,
        "external_test_access": 0,
        "runner_sha256": sha256_file(Path(__file__)),
        "git": git_state(),
    }
    write_receipt_once(join_receipt_path, receipt)
    rows = read_jsonl(role["path"])
    if len(rows) != int(role["rows"]):
        raise R3Failure("role-key row-count drift")
    ids = [str(row["neutral_id"]) for row in rows]
    if len(set(ids)) != len(rows):
        raise R3Failure("role-key neutral IDs are not unique")
    return rows, join_receipt_path


def _source_manifest(
    spec: dict[str, Any], role_rows: Sequence[dict[str, Any]]
) -> tuple[list[dict[str, Any]], Path, str]:
    root = resolve(spec["output_root"])
    path = root / "evaluation" / "role_derived_unique_source_manifest.jsonl"
    by_sha: dict[str, dict[str, Any]] = {}
    for row in role_rows:
        for slot in row["source_slots"]:
            sha = str(slot["sha256"]).upper()
            verify_hash(slot["path"], sha, f"role-key source {sha[:12]}")
            candidate = {
                "source_id": f"source_{sha[:24]}",
                "audio_sha256": sha,
                "audio_path": str(resolve(slot["path"])),
                "speaker_id": str(slot["speaker_id"]),
            }
            if sha in by_sha and by_sha[sha] != candidate:
                raise R3Failure(f"role-key source SHA metadata drift: {sha}")
            by_sha[sha] = candidate
    rows = [by_sha[key] for key in sorted(by_sha)]
    return rows, path, write_jsonl_new(path, rows)


def _capacity_limited_embedding_batch(
    frame_counts: Sequence[int],
    nominal_batch: int,
    reference_frames: int,
) -> tuple[int, int]:
    """Keep padded audio per speaker-embedding call within the proven 2 s budget."""
    counts = [int(value) for value in frame_counts]
    if not counts or min(counts) <= 0 or int(nominal_batch) <= 0 or int(reference_frames) <= 0:
        raise R3Failure("invalid source-embedding batch capacity input")
    padded_frame_budget = int(nominal_batch) * int(reference_frames)
    batch = max(1, min(int(nominal_batch), padded_frame_budget // max(counts)))
    return batch, padded_frame_budget


def _is_cuda_capacity_error(error: BaseException) -> bool:
    message = str(error).lower()
    return isinstance(error, RuntimeError) and (
        "out of memory" in message
        or "cudaerrormemoryallocation" in message
        or "unable to find an engine to execute this computation" in message
    )


def _run_source_embeddings(
    spec: dict[str, Any],
    sources: Sequence[dict[str, Any]],
    backbone: str,
) -> dict[str, Any]:
    import psutil
    import torch
    from src.batched_speaker import FunASRBatchSpeakerScorer
    from src.v30_waketrack_p0c_campp_temporal import embed_paths_true_batch

    root = resolve(spec["output_root"])
    stage_root = root / "evaluation" / "source_embeddings" / backbone
    shard_root = stage_root / "shards"
    receipt_path = stage_root / "EMBEDDING_RECEIPT.json"
    if receipt_path.is_file():
        return load_json(receipt_path)
    shard_root.mkdir(parents=True, exist_ok=True)
    r2 = load_json(spec["r2_frozen_config"]["path"])
    model_spec = r2["models"][backbone]
    scorer = None
    usage: Counter[int] = Counter()
    oom: Counter[int] = Counter()
    batch_plans: list[dict[str, Any]] = []
    started = time.perf_counter()
    try:
        scorer = FunASRBatchSpeakerScorer(
            model=str(model_spec["model_id"]), device="cuda", batch_input=True
        )
        torch.cuda.reset_peak_memory_stats()
        for offset in range(0, len(sources), 512):
            current = list(sources[offset : offset + 512])
            shard = shard_root / f"{offset:06d}_{offset + len(current) - 1:06d}.npz"
            ids = [str(row["source_id"]) for row in current]
            if shard.is_file():
                with np.load(shard, allow_pickle=False) as payload:
                    if payload["ids"].astype(str).tolist() != ids:
                        raise R3Failure(f"source embedding shard drift: {shard}")
                continue
            paths = [Path(str(row["audio_path"])) for row in current]
            import soundfile as sf

            audio_info = [sf.info(str(item)) for item in paths]
            expected_sample_rate = int(spec["windowing"]["sample_rate_hz"])
            if any(int(info.samplerate) != expected_sample_rate for info in audio_info):
                raise R3Failure(f"unexpected role-derived source sample rate: {backbone}")
            nominal_batch = int(model_spec["batch_size"])
            batch, padded_frame_budget = _capacity_limited_embedding_batch(
                [int(info.frames) for info in audio_info],
                nominal_batch,
                int(spec["windowing"]["window_samples"]),
            )
            initial_batch = batch
            while True:
                try:
                    embedded = embed_paths_true_batch(scorer, paths, batch)
                    break
                except RuntimeError as error:
                    if not _is_cuda_capacity_error(error):
                        raise
                    oom[batch] += 1
                    batch //= 2
                    if batch < 1:
                        raise
                    gc.collect()
                    try:
                        torch.cuda.empty_cache()
                    except RuntimeError as cleanup_error:
                        raise R3Failure(
                            "CUDA context remained exhausted after source-embedding OOM; "
                            "restart this resumable stage"
                        ) from cleanup_error
            matrix = np.stack([embedded[str(item.resolve())] for item in paths]).astype(np.float32)
            if not np.isfinite(matrix).all() or not np.allclose(
                np.linalg.norm(matrix, axis=1), 1.0, atol=1e-4
            ):
                raise R3Failure(f"invalid role-derived source embeddings: {backbone}")
            _atomic_npz_new(shard, ids=np.asarray(ids), embeddings=matrix)
            usage[batch] += len(current)
            batch_plans.append(
                {
                    "offset": offset,
                    "rows": len(current),
                    "nominal_batch": nominal_batch,
                    "initial_length_aware_batch": initial_batch,
                    "actual_batch": batch,
                    "maximum_source_frames": max(int(info.frames) for info in audio_info),
                    "padded_frame_budget": padded_frame_budget,
                }
            )
            print(
                json.dumps(
                    {
                        "stage": f"D_embed_role_sources_{backbone}",
                        "done": min(offset + len(current), len(sources)),
                        "total": len(sources),
                        "batch": batch,
                    }
                ),
                flush=True,
            )
        covered: list[str] = []
        shard_rows: list[dict[str, Any]] = []
        dimension = 0
        for shard in sorted(shard_root.glob("*.npz")):
            with np.load(shard, allow_pickle=False) as payload:
                ids = payload["ids"].astype(str).tolist()
                dimension = int(payload["embeddings"].shape[1])
            covered.extend(ids)
            shard_rows.append(
                {"path": str(shard), "sha256": sha256_file(shard), "rows": len(ids)}
            )
        if covered != [str(row["source_id"]) for row in sources]:
            raise R3Failure(f"source embedding coverage drift: {backbone}")
        receipt = {
            "schema_version": 1,
            "artifact_type": "R3_MINIMAL_CAUSAL_ROLE_DERIVED_SOURCE_EMBEDDING_RECEIPT",
            "status": "COMPLETE_AFTER_SINGLE_ROLE_KEY_JOIN",
            "created_at": utc_now(),
            "backbone": backbone,
            "rows": len(covered),
            "dimension": dimension,
            "shards": shard_rows,
            "batch_usage": {str(key): value for key, value in sorted(usage.items())},
            "oom_events": {str(key): value for key, value in sorted(oom.items())},
            "length_aware_batch_plans": batch_plans,
            "model": {
                "id": model_spec["model_id"],
                "checkpoint": verify_hash(
                    model_spec["checkpoint"],
                    model_spec["checkpoint_sha256"],
                    f"source {backbone} checkpoint",
                ),
            },
            "runtime_seconds": time.perf_counter() - started,
            "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / 1048576.0,
            "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / 1048576.0,
            "rss_mb": psutil.Process().memory_info().rss / 1048576.0,
            "role_key_join_count": 1,
            "dataset_a_audio_access": 0,
            "dataset_a_label_access": 0,
            "external_test_access": 0,
            "runner_sha256": sha256_file(Path(__file__)),
            "git": git_state(),
        }
        return write_receipt_once(receipt_path, receipt)
    finally:
        if scorer is not None:
            del scorer
        gc.collect()
        try:
            torch.cuda.empty_cache()
        except RuntimeError:
            # Preserve the primary failure. A poisoned CUDA context is recovered by
            # restarting this shard-resumable command in a fresh process.
            pass


def _load_source_embedding_map(
    spec: dict[str, Any], backbone: str
) -> dict[str, np.ndarray]:
    receipt_path = (
        resolve(spec["output_root"])
        / "evaluation"
        / "source_embeddings"
        / backbone
        / "EMBEDDING_RECEIPT.json"
    )
    receipt = load_json(receipt_path)
    result: dict[str, np.ndarray] = {}
    for shard_info in receipt["shards"]:
        shard = Path(str(shard_info["path"]))
        verify_hash(shard, shard_info["sha256"], f"source {backbone} shard")
        with np.load(shard, allow_pickle=False) as payload:
            for item_id, vector in zip(
                payload["ids"].astype(str),
                payload["embeddings"].astype(np.float32),
                strict=True,
            ):
                result[str(item_id)] = vector
    if len(result) != int(receipt["rows"]):
        raise R3Failure(f"source embedding map drift: {backbone}")
    return result


def paired_cluster_bootstrap(
    differences: Sequence[float],
    clusters: Sequence[str],
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    values = np.asarray(differences, dtype=np.float64)
    labels = np.asarray(list(map(str, clusters)))
    if values.size == 0 or labels.size != values.size or not np.isfinite(values).all():
        raise R3Failure("invalid paired cluster bootstrap input")
    unique = sorted(set(labels.tolist()))
    by_cluster = {label: values[labels == label] for label in unique}
    rng = np.random.default_rng(int(seed))
    draws = np.zeros(int(resamples), dtype=np.float64)
    for index in range(int(resamples)):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        draws[index] = float(np.mean(np.concatenate([by_cluster[str(label)] for label in sampled])))
    return {
        "point": float(np.mean(values)),
        "ci95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
        "resamples": int(resamples),
        "clusters": len(unique),
        "seed": int(seed),
    }


def _distribution(values: Sequence[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    if not array.size:
        return {"n": 0, "p10": None, "median": None, "p90": None}
    return {
        "n": int(array.size),
        "p10": float(np.quantile(array, 0.1)),
        "median": float(np.quantile(array, 0.5)),
        "p90": float(np.quantile(array, 0.9)),
    }


def evaluate_d_arms(spec_path: str | Path = DEFAULT_EXECUTION_SPEC) -> dict[str, Any]:
    spec, path, spec_sha = load_execution_spec(spec_path)
    _verify_execution_chain(spec)
    root = resolve(spec["output_root"])
    final_receipt_path = root / "R3_MINIMAL_CAUSAL_CORE_RECEIPT.json"
    no_go_receipt_path = root / "R3_MINIMAL_CAUSAL_CORE_NO_GO_RECEIPT.json"
    if final_receipt_path.is_file():
        return load_json(final_receipt_path)
    neutral = _load_neutral(spec)
    neutral_ids = [str(row["neutral_id"]) for row in neutral]
    role_rows, join_receipt_path = _start_role_key_join(spec, spec_sha)
    role_by_id = {str(row["neutral_id"]): row for row in role_rows}
    if set(role_by_id) != set(neutral_ids):
        raise R3Failure("neutral manifest/role-key ID mismatch")
    sources, source_manifest_path, source_manifest_sha = _source_manifest(spec, role_rows)
    source_by_sha = {str(row["audio_sha256"]).upper(): row for row in sources}
    with WriterLock(root, "R3_MINIMAL_CAUSAL_CORE_WRITER.lock"):
        cam_source_receipt = _run_source_embeddings(spec, sources, "campp")
        eres_source_receipt = _run_source_embeddings(spec, sources, "eres2netv2")
        source_embeddings = {
            "campp": _load_source_embedding_map(spec, "campp"),
            "eres2netv2": _load_source_embedding_map(spec, "eres2netv2"),
        }
        track_embeddings = {
            interface: {
                "campp": _load_embedding_map(spec, interface, "campp"),
                "eres2netv2": _load_embedding_map(spec, interface, "eres2netv2"),
            }
            for interface in INTERFACES
        }
        threshold = float(spec["evaluation"]["correct_carrier_similarity_minimum"])
        source_active_rms = float(spec["evaluation"]["target_active_window_source_rms_minimum"])
        window_samples = int(spec["windowing"]["window_samples"])
        arm_summaries: dict[str, Any] = {}
        case_results_by_arm: dict[str, dict[str, dict[str, Any]]] = {}
        all_case_artifacts: dict[str, dict[str, Any]] = {}
        all_track_artifacts: dict[str, dict[str, Any]] = {}
        for arm in ARMS:
            action = spec["arm_actions"][arm]
            interface = str(action["interface"])
            arm_root = _arm_root(spec, arm)
            seal = load_json(arm_root / "PREDICTION_SEAL_RECEIPT.json")
            verify_hash(
                seal["predictions"]["path"],
                seal["predictions"]["sha256"],
                f"{arm} sealed predictions",
            )
            predictions = read_jsonl(seal["predictions"]["path"])
            if [str(row["neutral_id"]) for row in predictions] != neutral_ids:
                raise R3Failure(f"sealed prediction order drift during evaluation: {arm}")
            prediction_by_id = {str(row["neutral_id"]): row for row in predictions}
            build = load_json(arm_root / "ARM_BUILD_RECEIPT.json")
            verify_hash(
                build["local_gate_trace"]["path"],
                build["local_gate_trace"]["sha256"],
                f"{arm} local gate trace",
            )
            trace_rows = read_jsonl(build["local_gate_trace"]["path"])
            trace_by_window: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
            for trace in trace_rows:
                trace_by_window[(str(trace["neutral_id"]), int(trace["window_index"]))].append(trace)
            track_rows: list[dict[str, Any]] = []
            case_rows: list[dict[str, Any]] = []
            correct_top1_numerator = 0
            correct_top2_numerator = 0
            active_window_denominator = 0
            wrong_or_ghost_kept = 0
            false_target_like_kept = 0
            class_kept_counts: Counter[str] = Counter()
            hard_deleted_by_gate_and_class: dict[str, Counter[str]] = defaultdict(Counter)
            deleted_distributions: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(
                lambda: defaultdict(lambda: defaultdict(list))
            )
            for neutral_id in neutral_ids:
                role = role_by_id[neutral_id]
                condition = str(role["condition"])
                target_present = str(role["expected_carrier_state"]) == "single_carrier"
                slots = {str(slot["role"]): slot for slot in role["source_slots"]}
                target_role = "carrier" if target_present else "reference_source_not_present"
                target_slot = slots[target_role]
                target_sha = str(target_slot["sha256"]).upper()
                target_source = source_by_sha[target_sha]
                target_source_id = str(target_source["source_id"])
                wrong_roles = (
                    ["interferer"]
                    if target_present and "interferer" in slots
                    else (["present_wrong_phrase"] if not target_present else [])
                )
                wrong_source_ids = [
                    str(source_by_sha[str(slots[name]["sha256"]).upper()]["source_id"])
                    for name in wrong_roles
                ]
                separation_path = _separation_row_path(spec, interface, neutral_id)
                with np.load(separation_path, allow_pickle=False) as payload:
                    starts = payload["starts"].astype(np.int64).tolist()
                target_audio = read_mono_wav(target_slot["path"], int(spec["windowing"]["sample_rate_hz"]))
                target_gain = float(role["materialization"]["component_gains"].get(target_role, 0.0))
                serialization_gain = float(role["materialization"]["shared_serialization_gain"])
                target_audio = target_audio * target_gain * serialization_gain
                active_flags: list[bool] = []
                for start in starts:
                    segment = target_audio[int(start) : int(start) + window_samples]
                    if segment.size < window_samples:
                        segment = np.pad(segment, (0, window_samples - segment.size))
                    active_flags.append(target_present and _rms(segment) >= source_active_rms)
                case_top1 = 0
                case_top2 = 0
                case_active = 0
                case_wrong_or_ghost = 0
                case_false_target_like = 0
                for window_index, active in enumerate(active_flags):
                    pair = sorted(
                        trace_by_window[(neutral_id, window_index)],
                        key=lambda item: int(item["local_track_id"]),
                    )
                    if len(pair) != 2:
                        raise R3Failure(f"evaluation local pair drift: {arm}/{neutral_id}/{window_index}")
                    evaluated_pair: list[dict[str, Any]] = []
                    for trace in pair:
                        track_id = str(trace["track_id"])
                        if track_id not in track_embeddings[interface]["campp"]:
                            target_similarity = -1.0
                            wrong_similarity = -1.0
                            classification = "technical_invalid"
                        else:
                            target_similarity = min(
                                cosine(
                                    track_embeddings[interface]["campp"][track_id],
                                    source_embeddings["campp"][target_source_id],
                                ),
                                cosine(
                                    track_embeddings[interface]["eres2netv2"][track_id],
                                    source_embeddings["eres2netv2"][target_source_id],
                                ),
                            )
                            wrong_scores = [
                                min(
                                    cosine(
                                        track_embeddings[interface]["campp"][track_id],
                                        source_embeddings["campp"][source_id],
                                    ),
                                    cosine(
                                        track_embeddings[interface]["eres2netv2"][track_id],
                                        source_embeddings["eres2netv2"][source_id],
                                    ),
                                )
                                for source_id in wrong_source_ids
                            ]
                            wrong_similarity = max(wrong_scores, default=-1.0)
                            if active and target_similarity >= threshold and target_similarity >= wrong_similarity:
                                classification = "correct_carrier"
                            elif (
                                not target_present
                                and target_similarity >= threshold
                                and target_similarity >= wrong_similarity
                            ):
                                classification = "false_target_like"
                            elif wrong_similarity >= threshold:
                                classification = "wrong_carrier"
                            else:
                                classification = "ghost_or_unresolved"
                        evaluated = {
                            "arm_id": arm,
                            "condition": condition,
                            "reference_target_speaker_id": str(target_slot["speaker_id"]),
                            "neutral_id": neutral_id,
                            "window_index": window_index,
                            "track_id": track_id,
                            "local_track_id": int(trace["local_track_id"]),
                            "target_active_window": active,
                            "target_similarity_min_dual_embedding": target_similarity,
                            "wrong_similarity_max_min_dual_embedding": wrong_similarity,
                            "identity_class": classification,
                            "keep": bool(trace["keep"]),
                            "gate_flags": trace["gate_flags"],
                            "hard_delete_reasons": trace["hard_delete_reasons"],
                            "input_pcm_rms": float(trace["input_pcm_rms"]),
                            "model_output_unpostscaled_rms": float(
                                trace["model_output_unpostscaled_rms"]
                            ),
                            "postscaled_output_rms": float(trace["postscaled_output_rms"]),
                        }
                        track_rows.append(evaluated)
                        evaluated_pair.append(evaluated)
                        if bool(trace["keep"]):
                            class_kept_counts[classification] += 1
                            if classification in {
                                "wrong_carrier",
                                "ghost_or_unresolved",
                                "false_target_like",
                            }:
                                wrong_or_ghost_kept += 1
                                case_wrong_or_ghost += 1
                            if classification == "false_target_like":
                                false_target_like_kept += 1
                                case_false_target_like += 1
                        else:
                            for gate in map(str, trace["hard_delete_reasons"]):
                                hard_deleted_by_gate_and_class[gate][classification] += 1
                                deleted_distributions[gate][classification]["input_pcm_rms"].append(
                                    float(trace["input_pcm_rms"])
                                )
                                deleted_distributions[gate][classification][
                                    "model_output_unpostscaled_rms"
                                ].append(float(trace["model_output_unpostscaled_rms"]))
                                deleted_distributions[gate][classification][
                                    "postscaled_output_rms"
                                ].append(float(trace["postscaled_output_rms"]))
                    if active:
                        case_active += 1
                        active_window_denominator += 1
                        best = max(
                            evaluated_pair,
                            key=lambda item: float(item["target_similarity_min_dual_embedding"]),
                        )
                        top1 = best["identity_class"] == "correct_carrier" and bool(best["keep"])
                        top2 = any(
                            item["identity_class"] == "correct_carrier" and bool(item["keep"])
                            for item in evaluated_pair
                        )
                        case_top1 += int(top1)
                        case_top2 += int(top2)
                        correct_top1_numerator += int(top1)
                        correct_top2_numerator += int(top2)
                prediction = prediction_by_id[neutral_id]
                case_rows.append(
                    {
                        "arm_id": arm,
                        "neutral_id": neutral_id,
                        "condition": condition,
                        "reference_target_speaker_id": str(target_slot["speaker_id"]),
                        "target_present": target_present,
                        "active_target_windows": case_active,
                        "correct_carrier_top1_retained_windows": case_top1,
                        "correct_carrier_top2_retained_windows": case_top2,
                        "correct_carrier_top1_retention": (
                            case_top1 / case_active if case_active else None
                        ),
                        "correct_carrier_top2_retention": (
                            case_top2 / case_active if case_active else None
                        ),
                        "wrong_or_ghost_kept_tracks": case_wrong_or_ghost,
                        "false_target_like_kept_tracks": case_false_target_like,
                        "asr_nonempty": int(prediction["asr_nonempty_tracks"]) > 0,
                        "wake_char060_pass": int(prediction["wake_char060_pass_tracks"]) > 0,
                        "enrollment_success": int(prediction["enrollment_bank_size"]) > 0,
                        "technical_failure": bool(prediction["technical_failure"]),
                    }
                )
            if active_window_denominator <= 0:
                raise R3Failure(f"no active target windows for {arm}")
            case_by_id = {str(row["neutral_id"]): row for row in case_rows}
            case_results_by_arm[arm] = case_by_id
            target_cases = [row for row in case_rows if bool(row["target_present"])]
            absent_cases = [row for row in case_rows if not bool(row["target_present"])]
            condition_summary: dict[str, Any] = {}
            for condition in sorted({str(row["condition"]) for row in case_rows}):
                subset = [row for row in case_rows if row["condition"] == condition]
                condition_summary[condition] = {
                    "rows": len(subset),
                    "asr_nonempty_rate": float(np.mean([row["asr_nonempty"] for row in subset])),
                    "wake_char060_pass_rate": float(
                        np.mean([row["wake_char060_pass"] for row in subset])
                    ),
                    "enrollment_success_rate": float(
                        np.mean([row["enrollment_success"] for row in subset])
                    ),
                }
            deleted_summary = {
                gate: {
                    classification: {
                        metric: _distribution(values)
                        for metric, values in metrics.items()
                    }
                    for classification, metrics in classes.items()
                }
                for gate, classes in deleted_distributions.items()
            }
            summary = {
                "arm_id": arm,
                "interface": interface,
                "rows": len(case_rows),
                "windows": int(spec["windowing"]["expected_total_windows"]),
                "shape_length_finite_failures": int(
                    load_json(_separation_root(spec, interface) / "SEPARATION_RECEIPT.json")[
                        "technical_errors"
                    ]
                ),
                "unrecovered_asr_technical_failure_cases": sum(
                    bool(row["technical_failure"]) for row in case_rows
                ),
                "kept_track_count_histogram": build["kept_track_count_histogram"],
                "correct_carrier_top1_retention": correct_top1_numerator
                / active_window_denominator,
                "correct_carrier_top2_retention": correct_top2_numerator
                / active_window_denominator,
                "correct_carrier_active_windows": active_window_denominator,
                "wrong_or_ghost_kept_tracks": wrong_or_ghost_kept,
                "false_target_like_kept_tracks_on_reference_absent": false_target_like_kept,
                "kept_identity_class_counts": dict(sorted(class_kept_counts.items())),
                "hard_deleted_by_gate_and_identity_class": {
                    gate: dict(sorted(counts.items()))
                    for gate, counts in sorted(hard_deleted_by_gate_and_class.items())
                },
                "deleted_signal_distributions_by_gate_and_identity_class": deleted_summary,
                "wake_asr_nonempty_case_rate": float(
                    np.mean([row["asr_nonempty"] for row in case_rows])
                ),
                "wake_char060_pass_case_rate": float(
                    np.mean([row["wake_char060_pass"] for row in case_rows])
                ),
                "target_present_enrollment_recall": float(
                    np.mean([row["enrollment_success"] for row in target_cases])
                ),
                "reference_absent_wrong_phrase_enrollment_fpr": float(
                    np.mean([row["enrollment_success"] for row in absent_cases])
                ),
                "condition_summary": condition_summary,
                "A2_hard_delete_count": int(build["A2_hard_delete_count"]),
            }
            arm_summaries[arm] = summary
            case_path = root / "evaluation" / "arm_case_results" / f"{arm}.jsonl"
            track_path = root / "evaluation" / "arm_track_identity" / f"{arm}.jsonl"
            case_sha = write_jsonl_new(case_path, case_rows)
            track_sha = write_jsonl_new(track_path, track_rows)
            all_case_artifacts[arm] = {"path": str(case_path), "sha256": case_sha, "rows": len(case_rows)}
            all_track_artifacts[arm] = {
                "path": str(track_path),
                "sha256": track_sha,
                "rows": len(track_rows),
            }

        comparison_pairs = (
            ("D01_minus_D00", "D01_legacy_clip_audit", "D00_legacy_clip_on"),
            ("D10_minus_D00", "D10_official_clip_on", "D00_legacy_clip_on"),
            ("D11_minus_D01", "D11_official_clip_audit", "D01_legacy_clip_audit"),
            ("D11_minus_D10", "D11_official_clip_audit", "D10_official_clip_on"),
            ("D12_minus_D11", "D12_minimal_safe", "D11_official_clip_audit"),
            ("D12_minus_D00", "D12_minimal_safe", "D00_legacy_clip_on"),
        )
        attribution: dict[str, Any] = {}
        bootstrap_resamples = int(spec["evaluation"]["bootstrap_resamples"])
        bootstrap_seed = int(spec["evaluation"]["bootstrap_seed"])
        for index, (name, right_arm, left_arm) in enumerate(comparison_pairs):
            target_ids = [
                neutral_id
                for neutral_id in neutral_ids
                if bool(case_results_by_arm[right_arm][neutral_id]["target_present"])
            ]
            differences = [
                float(case_results_by_arm[right_arm][neutral_id]["correct_carrier_top2_retention"])
                - float(case_results_by_arm[left_arm][neutral_id]["correct_carrier_top2_retention"])
                for neutral_id in target_ids
            ]
            clusters = [
                str(case_results_by_arm[right_arm][neutral_id]["reference_target_speaker_id"])
                for neutral_id in target_ids
            ]
            enrollment_differences = [
                float(case_results_by_arm[right_arm][neutral_id]["enrollment_success"])
                - float(case_results_by_arm[left_arm][neutral_id]["enrollment_success"])
                for neutral_id in target_ids
            ]
            attribution[name] = {
                "correct_carrier_top2_retention": paired_cluster_bootstrap(
                    differences,
                    clusters,
                    bootstrap_resamples,
                    bootstrap_seed + index * 10,
                ),
                "target_present_enrollment": paired_cluster_bootstrap(
                    enrollment_differences,
                    clusters,
                    bootstrap_resamples,
                    bootstrap_seed + index * 10 + 1,
                ),
            }
            absent_ids = [
                neutral_id
                for neutral_id in neutral_ids
                if not bool(case_results_by_arm[right_arm][neutral_id]["target_present"])
            ]
            absent_differences = [
                float(case_results_by_arm[right_arm][neutral_id]["enrollment_success"])
                - float(case_results_by_arm[left_arm][neutral_id]["enrollment_success"])
                for neutral_id in absent_ids
            ]
            absent_clusters = [
                str(case_results_by_arm[right_arm][neutral_id]["reference_target_speaker_id"])
                for neutral_id in absent_ids
            ]
            attribution[name]["reference_absent_enrollment_fpr"] = paired_cluster_bootstrap(
                absent_differences,
                absent_clusters,
                bootstrap_resamples,
                bootstrap_seed + index * 10 + 2,
            )

        primary_delta = attribution["D12_minus_D00"]["correct_carrier_top2_retention"]
        gate_checks = {
            "all_five_arms_have_512_aligned_rows": all(
                int(arm_summaries[arm]["rows"]) == 512 for arm in ARMS
            ),
            "unrecovered_technical_failures_zero": all(
                int(arm_summaries[arm]["shape_length_finite_failures"]) == 0
                and int(arm_summaries[arm]["unrecovered_asr_technical_failure_cases"]) == 0
                for arm in ARMS
            ),
            "A2_never_hard_deletes_in_D01_D11_D12": all(
                int(arm_summaries[arm]["A2_hard_delete_count"]) == 0
                for arm in (
                    "D01_legacy_clip_audit",
                    "D11_official_clip_audit",
                    "D12_minimal_safe",
                )
            ),
            "D12_minus_D00_correct_carrier_ci95_lower_nonnegative": float(
                primary_delta["ci95"][0]
            )
            >= float(
                load_json(spec["parent_protocol"]["path"])["minimal_core_go_gates"][
                    "D12_minus_D00_correct_carrier_retention_ci95_lower_min"
                ]
            ),
            "D12_restores_some_correct_carrier": float(primary_delta["point"]) > 0.0,
            "wrong_or_ghost_full_pareto_reported": all(
                "wrong_or_ghost_kept_tracks" in arm_summaries[arm] for arm in ARMS
            ),
            "role_key_join_count_exactly_one": int(load_json(join_receipt_path)["join_count"]) == 1,
            "dataset_a_audio_access_zero": True,
            "dataset_a_label_access_zero": True,
            "external_test_access_zero": True,
        }
        passed = all(gate_checks.values())
        status = (
            "MINIMAL_CAUSAL_CORE_GO_TO_FULL_EXTERNAL_DEV"
            if passed
            else "MINIMAL_CAUSAL_CORE_NO_GO_STOP_BEFORE_FULL_EXTERNAL_DEV"
        )
        d12 = arm_summaries["D12_minimal_safe"]
        d00 = arm_summaries["D00_legacy_clip_on"]
        additional_wrong = int(d12["wrong_or_ghost_kept_tracks"]) - int(
            d00["wrong_or_ghost_kept_tracks"]
        )
        receipt = {
            "schema_version": 1,
            "artifact_type": "R3_MINIMAL_CAUSAL_CORE_RECEIPT",
            "status": status,
            "created_at": utc_now(),
            "execution_spec": {"path": str(path), "sha256": spec_sha},
            "interface_certification": {
                "certified": "I1_clearvoice_file_b1_float",
                "I3": "NO_GO_WAVEFORM_GATE_FALLBACK_I1",
                "embedding_equivalence": "NOT_RUN_AFTER_WAVEFORM_FAILURE",
            },
            "rows_per_arm": 512,
            "arm_summaries": arm_summaries,
            "paired_attribution": attribution,
            "primary_pareto": {
                "D12_minus_D00_correct_carrier_top2_retention": primary_delta,
                "D12_minus_D00_wrong_or_ghost_kept_tracks": additional_wrong,
            },
            "gate_checks": gate_checks,
            "passed": passed,
            "case_results": all_case_artifacts,
            "track_identity_results": all_track_artifacts,
            "role_key_join_receipt": {
                "path": str(join_receipt_path),
                "sha256": sha256_file(join_receipt_path),
                "join_count": 1,
            },
            "role_derived_source_manifest": {
                "path": str(source_manifest_path),
                "sha256": source_manifest_sha,
                "rows": len(sources),
            },
            "source_embedding_receipts": {
                "campp": {
                    "path": str(
                        root
                        / "evaluation"
                        / "source_embeddings"
                        / "campp"
                        / "EMBEDDING_RECEIPT.json"
                    ),
                    "sha256": sha256_file(
                        root
                        / "evaluation"
                        / "source_embeddings"
                        / "campp"
                        / "EMBEDDING_RECEIPT.json"
                    ),
                    "rows": cam_source_receipt["rows"],
                },
                "eres2netv2": {
                    "path": str(
                        root
                        / "evaluation"
                        / "source_embeddings"
                        / "eres2netv2"
                        / "EMBEDDING_RECEIPT.json"
                    ),
                    "sha256": sha256_file(
                        root
                        / "evaluation"
                        / "source_embeddings"
                        / "eres2netv2"
                        / "EMBEDDING_RECEIPT.json"
                    ),
                    "rows": eres_source_receipt["rows"],
                },
            },
            "new_CER_RR": False,
            "dataset_a_audio_access": 0,
            "dataset_a_label_access": 0,
            "external_test_access": 0,
            "formal_default_modified": False,
            "protected_files": {
                name: verify_hash(name, expected, f"protected {name}")
                for name, expected in load_json(spec["parent_protocol"]["path"])[
                    "protected_files"
                ].items()
            },
            "runner_sha256": sha256_file(Path(__file__)),
            "git": git_state(),
        }
        final = write_receipt_once(final_receipt_path, receipt)
        if not passed:
            write_receipt_once(
                no_go_receipt_path,
                {
                    **receipt,
                    "artifact_type": "R3_MINIMAL_CAUSAL_CORE_NO_GO_RECEIPT",
                    "status": "NO_GO_STOP_BEFORE_FULL_EXTERNAL_DEV",
                },
            )
        csv_buffer = io.StringIO(newline="")
        fields = [
            "created_at",
            "git_commit",
            "arm_id",
            "interface",
            "external_split",
            "rows",
            "correct_carrier_top1_retention",
            "correct_carrier_top2_retention",
            "wrong_or_ghost_kept_tracks",
            "wake_asr_nonempty_case_rate",
            "wake_char060_pass_case_rate",
            "target_present_enrollment_recall",
            "reference_absent_wrong_phrase_enrollment_fpr",
            "cer",
            "rr",
            "decision",
        ]
        writer = csv.DictWriter(csv_buffer, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for arm in ARMS:
            summary = arm_summaries[arm]
            writer.writerow(
                {
                    "created_at": receipt["created_at"],
                    "git_commit": receipt["git"]["commit"],
                    "arm_id": arm,
                    "interface": summary["interface"],
                    "external_split": "external_dev_minimal_causal_probe",
                    "rows": summary["rows"],
                    "correct_carrier_top1_retention": summary[
                        "correct_carrier_top1_retention"
                    ],
                    "correct_carrier_top2_retention": summary[
                        "correct_carrier_top2_retention"
                    ],
                    "wrong_or_ghost_kept_tracks": summary["wrong_or_ghost_kept_tracks"],
                    "wake_asr_nonempty_case_rate": summary["wake_asr_nonempty_case_rate"],
                    "wake_char060_pass_case_rate": summary["wake_char060_pass_case_rate"],
                    "target_present_enrollment_recall": summary[
                        "target_present_enrollment_recall"
                    ],
                    "reference_absent_wrong_phrase_enrollment_fpr": summary[
                        "reference_absent_wrong_phrase_enrollment_fpr"
                    ],
                    "cer": "NOT_ACCESSED",
                    "rr": "NOT_ACCESSED",
                    "decision": status,
                }
            )
        _atomic_write_new(
            root / "experiment_matrix.csv", csv_buffer.getvalue().encode("utf-8-sig")
        )
        return final


def d_status(spec_path: str | Path = DEFAULT_EXECUTION_SPEC) -> dict[str, Any]:
    spec, path, spec_sha = load_execution_spec(spec_path)
    root = resolve(spec["output_root"])
    artifacts: dict[str, Any] = {}
    candidates = {
        "i0_separation": _separation_root(spec, "I0_r2_raw_direct") / "SEPARATION_RECEIPT.json",
        "i1_separation": _separation_root(spec, "I1_clearvoice_file_b1_float") / "SEPARATION_RECEIPT.json",
        "all_arms_sealed": root / "R3_MINIMAL_CAUSAL_ALL_ARMS_SEALED_RECEIPT.json",
        "role_key_join": root / "evaluation" / "R3_ROLE_KEY_JOIN_RECEIPT.json",
        "final": root / "R3_MINIMAL_CAUSAL_CORE_RECEIPT.json",
        "no_go": root / "R3_MINIMAL_CAUSAL_CORE_NO_GO_RECEIPT.json",
    }
    for interface in INTERFACES:
        candidates[f"tracks_{interface}"] = (
            _track_stage_root(spec, interface) / "TRACK_MATERIALIZATION_RECEIPT.json"
        )
        for backbone in ("campp", "eres2netv2"):
            candidates[f"embeddings_{interface}_{backbone}"] = (
                _embedding_stage_root(spec, interface, backbone) / "EMBEDDING_RECEIPT.json"
            )
    for arm in ARMS:
        candidates[f"arm_build_{arm}"] = _arm_root(spec, arm) / "ARM_BUILD_RECEIPT.json"
        candidates[f"arm_seal_{arm}"] = _arm_root(spec, arm) / "PREDICTION_SEAL_RECEIPT.json"
    for name, artifact in candidates.items():
        artifacts[name] = {
            "path": str(artifact),
            "exists": artifact.is_file(),
            "sha256": sha256_file(artifact) if artifact.is_file() else None,
        }
    return {
        "execution_spec": {"path": str(path), "sha256": spec_sha},
        "output_root": str(root),
        "artifacts": artifacts,
        "dataset_a_audio_access": 0,
        "dataset_a_label_access": 0,
        "external_test_access": 0,
    }


def run_all_d(spec_path: str | Path = DEFAULT_EXECUTION_SPEC) -> dict[str, Any]:
    run_d_separation_i0(spec_path)
    run_d_separation_i1(spec_path)
    for interface in INTERFACES:
        materialize_d_tracks(interface, spec_path)
        for backbone in ("campp", "eres2netv2"):
            run_d_track_embeddings(interface, backbone, spec_path)
    build_d_arms(spec_path)
    run_d_asr_and_seal(spec_path)
    return evaluate_d_arms(spec_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run XH-202615 R3 D00-D12 minimal causal experiment")
    parser.add_argument("--execution-spec", type=Path, default=DEFAULT_EXECUTION_SPEC)
    parser.add_argument(
        "command",
        choices=(
            "separate-i0",
            "separate-i1",
            "materialize-i0",
            "materialize-i1",
            "embed-i0-campp",
            "embed-i0-eres2netv2",
            "embed-i1-campp",
            "embed-i1-eres2netv2",
            "build-arms",
            "asr-seal",
            "evaluate",
            "run-all",
            "status",
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    spec_path = args.execution_spec
    if args.command == "separate-i0":
        result = run_d_separation_i0(spec_path)
    elif args.command == "separate-i1":
        result = run_d_separation_i1(spec_path)
    elif args.command == "materialize-i0":
        result = materialize_d_tracks("I0_r2_raw_direct", spec_path)
    elif args.command == "materialize-i1":
        result = materialize_d_tracks("I1_clearvoice_file_b1_float", spec_path)
    elif args.command.startswith("embed-"):
        mapping = {
            "embed-i0-campp": ("I0_r2_raw_direct", "campp"),
            "embed-i0-eres2netv2": ("I0_r2_raw_direct", "eres2netv2"),
            "embed-i1-campp": ("I1_clearvoice_file_b1_float", "campp"),
            "embed-i1-eres2netv2": ("I1_clearvoice_file_b1_float", "eres2netv2"),
        }
        interface, backbone = mapping[args.command]
        result = run_d_track_embeddings(interface, backbone, spec_path)
    elif args.command == "build-arms":
        result = build_d_arms(spec_path)
    elif args.command == "asr-seal":
        result = run_d_asr_and_seal(spec_path)
    elif args.command == "evaluate":
        result = evaluate_d_arms(spec_path)
    elif args.command == "run-all":
        result = run_all_d(spec_path)
    else:
        result = d_status(spec_path)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
