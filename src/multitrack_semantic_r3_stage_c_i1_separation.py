"""Stage-C I1 separation: role-blind, official ClearVoice file calls, batch=1.

This module is deliberately separate from the frozen Stage-C preparation runner.
It consumes only the neutral materialization manifest and emits one atomic NPZ
per opaque audio item.  No role key is read during inference.  Existing rows
are validated and reused, so an interrupted run can resume without rerunning
completed audio.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import psutil
import soundfile as sf
import torch

from src.multitrack_semantic_r2 import padded_windows, window_starts
from src.multitrack_semantic_r3_gate_audit import (
    R3Failure,
    WriterLock,
    git_state,
    load_json,
    read_jsonl,
    resolve,
    sha256_bytes,
    sha256_file,
    utc_now,
    verify_hash,
    write_json_new,
    write_jsonl_new,
)
from src.multitrack_semantic_r3_minimal_causal_core import (
    _atomic_npz_new,
    _official_tracks,
    _rms,
    _write_wav_new,
    read_mono_wav,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPEC = REPO_ROOT / "configs" / "multitrack_semantic_r3_stage_c_i1_separation.json"
FREEZE_RECEIPT = "R3_STAGE_C_I1_EXECUTION_FREEZE_RECEIPT.json"
MANIFEST_RECEIPT = "R3_STAGE_C_I1_AUDIO_MANIFEST_RECEIPT.json"
SEPARATION_RECEIPT = "R3_STAGE_C_I1_SEPARATION_RECEIPT.json"
RAW_FIELDS = {
    "item_id",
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
FORBIDDEN_RAW_FRAGMENTS = (
    "split",
    "reference",
    "label",
    "cer",
    "pos",
    "neg",
    "original_id",
    "condition",
    "role",
    "speaker",
    "target",
    "interferer",
    "source",
    "expected",
)


def _load_spec(path: str | Path = DEFAULT_SPEC) -> tuple[dict[str, Any], Path, str]:
    spec_path = resolve(path)
    spec = load_json(spec_path)
    if spec.get("artifact_type") != "R3_STAGE_C_I1_SEPARATION_EXECUTION_SPEC":
        raise R3Failure("unexpected I1 execution spec artifact type")
    if spec.get("execution_id") != "XH-202615-R3-STAGE-C-FULL-EXTERNAL-DEV-20260822":
        raise R3Failure("unexpected I1 execution id")
    if spec.get("status") != "FROZEN_BEFORE_I1_GPU":
        raise R3Failure("I1 execution spec is not frozen")
    scope = spec.get("scope", {})
    for key in ("external_test_access", "dataset_a_audio_access", "dataset_a_label_access", "role_key_access_before_raw_seal"):
        if int(scope.get(key, -1)) != 0:
            raise R3Failure(f"I1 scope drift: {key}")
    if bool(scope.get("new_CER_RR")) or bool(scope.get("formal_default_modified")):
        raise R3Failure("I1 preparation cannot modify the formal default or claim CER/RR")
    if spec["model"].get("interface") != "I1_clearvoice_file_b1_float":
        raise R3Failure("I1 interface drift")
    if int(spec["model"].get("actual_batch", -1)) != 1 or not bool(spec["model"].get("official_file_call")):
        raise R3Failure("I1 must use official file calls at batch=1")
    audio = spec["audio"]
    if (int(audio["sample_rate_hz"]), int(audio["window_samples"]), int(audio["hop_samples"])) != (16000, 32000, 16000):
        raise R3Failure("I1 audio window contract drift")
    if audio.get("serialization_subtype") != "PCM_16" or audio.get("tail_rule") != "FINAL_START_THEN_RIGHT_ZERO_PAD":
        raise R3Failure("I1 serialization/tail contract drift")
    return spec, spec_path, sha256_file(spec_path)


def _stage_root(spec: dict[str, Any]) -> Path:
    return resolve(spec["execution"]["raw_output_root"]).parent


def _freeze_path(spec: dict[str, Any]) -> Path:
    return _stage_root(spec) / FREEZE_RECEIPT


def _manifest_path(spec: dict[str, Any]) -> Path:
    return resolve(spec["inputs"]["audio_manifest"]["path"])


def _manifest_receipt_path(spec: dict[str, Any]) -> Path:
    return _stage_root(spec) / MANIFEST_RECEIPT


def _atomic_replace_json(path: Path, value: Any) -> str:
    payload = (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.partial.{os.getpid()}")
    with temporary.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return sha256_bytes(payload)


def _opaque_item_id(neutral_id: str, audio_sha256: str, ordinal: int) -> str:
    digest = hashlib.sha256(f"{neutral_id}\x1f{audio_sha256}\x1f{ordinal}".encode("utf-8")).hexdigest()[:24].upper()
    return f"r3i1_{digest}"


def _verify_neutral_manifest(spec: dict[str, Any]) -> list[dict[str, Any]]:
    info = spec["inputs"]["neutral_manifest"]
    verify_hash(info["path"], info["sha256"], "Stage-C neutral manifest")
    rows = read_jsonl(info["path"])
    if len(rows) != int(info["rows"]):
        raise R3Failure(f"neutral manifest row drift: {len(rows)}/{info['rows']}")
    required = {
        "neutral_id",
        "wake_audio_path",
        "wake_audio_sha256",
        "wake_text",
        "command_audio_path",
        "command_audio_sha256",
    }
    for row in rows:
        if set(row) != required:
            raise R3Failure(f"neutral manifest schema drift: {sorted(set(row) ^ required)}")
        verify_hash(row["wake_audio_path"], row["wake_audio_sha256"], f"wake input {row['neutral_id']}")
        if row["command_audio_path"] is None:
            if row["command_audio_sha256"] is not None:
                raise R3Failure(f"null command has a hash: {row['neutral_id']}")
        else:
            verify_hash(row["command_audio_path"], row["command_audio_sha256"], f"command input {row['neutral_id']}")
    if len({str(row["neutral_id"]) for row in rows}) != len(rows):
        raise R3Failure("duplicate neutral_id in Stage-C manifest")
    return rows


def _link_opaque_input(source: Path, target: Path, expected_sha: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if sha256_file(target) != str(expected_sha).upper():
            raise R3Failure(f"opaque input drift: {target}")
        return
    temporary = target.with_name(f"{target.name}.partial.{os.getpid()}")
    try:
        os.link(source, temporary)
    except OSError:
        shutil.copy2(source, temporary)
    if sha256_file(temporary) != str(expected_sha).upper():
        temporary.unlink(missing_ok=True)
        raise R3Failure(f"opaque input hash mismatch: {source}")
    os.replace(temporary, target)


def _audio_info(path: Path, sample_rate: int) -> tuple[int, float]:
    info = sf.info(path)
    if info.samplerate != sample_rate or info.channels != 1:
        raise R3Failure(f"audio contract drift: {path} ({info.samplerate}, {info.channels})")
    if info.frames <= 0:
        raise R3Failure(f"empty audio input: {path}")
    return int(info.frames), float(info.frames / sample_rate)


def derive_audio_manifest(spec_path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, path, spec_sha = _load_spec(spec_path)
    stage_root = _stage_root(spec)
    manifest_path = _manifest_path(spec)
    receipt_path = _manifest_receipt_path(spec)
    with WriterLock(stage_root, spec["execution"]["writer_lock"]):
        neutral = _verify_neutral_manifest(spec)
        rows: list[dict[str, Any]] = []
        opaque_root = stage_root / "input_audio"
        sample_rate = int(spec["audio"]["sample_rate_hz"])
        ordinal = 0
        for item in neutral:
            for source_path_key, source_sha_key in (
                ("wake_audio_path", "wake_audio_sha256"),
                ("command_audio_path", "command_audio_sha256"),
            ):
                source_value = item[source_path_key]
                if source_value is None:
                    continue
                source = resolve(source_value)
                source_sha = str(item[source_sha_key]).upper()
                item_id = _opaque_item_id(str(item["neutral_id"]), source_sha, ordinal)
                ordinal += 1
                opaque_path = opaque_root / f"{item_id}.wav"
                _link_opaque_input(source, opaque_path, source_sha)
                samples, duration = _audio_info(opaque_path, sample_rate)
                rows.append(
                    {
                        "item_id": item_id,
                        "audio_path": str(opaque_path),
                        "audio_sha256": sha256_file(opaque_path),
                        "sample_rate_hz": sample_rate,
                        "samples": samples,
                        "duration_seconds": duration,
                    }
                )
        if len(rows) != int(spec["inputs"]["audio_manifest"]["rows"]):
            raise R3Failure(f"I1 audio manifest row drift: {len(rows)}")
        if len({row["item_id"] for row in rows}) != len(rows):
            raise R3Failure("I1 audio manifest item IDs are not unique")
        allowed = {"item_id", "audio_path", "audio_sha256", "sample_rate_hz", "samples", "duration_seconds"}
        if any(set(row) != allowed for row in rows):
            raise R3Failure("I1 audio manifest is not role-blind")
        manifest_sha = write_jsonl_new(manifest_path, rows)
        receipt = {
            "schema_version": 1,
            "artifact_type": "R3_STAGE_C_I1_AUDIO_MANIFEST_RECEIPT",
            "status": "ROLE_BLIND_AUDIO_MANIFEST_COMPLETE",
            "created_at": utc_now(),
            "execution_spec": {"path": str(path), "sha256": spec_sha},
            "neutral_manifest": {"path": str(spec["inputs"]["neutral_manifest"]["path"]), "sha256": spec["inputs"]["neutral_manifest"]["sha256"], "rows": len(neutral)},
            "audio_manifest": {"path": str(manifest_path), "sha256": manifest_sha, "rows": len(rows)},
            "input_files": len(rows),
            "role_key_access": 0,
            "external_test_access": 0,
            "dataset_a_audio_access": 0,
            "dataset_a_label_access": 0,
            "new_CER_RR": False,
            "formal_default_modified": False,
        }
        if receipt_path.exists():
            prior = load_json(receipt_path)
            if prior.get("audio_manifest", {}).get("sha256") != manifest_sha:
                raise R3Failure("existing I1 audio-manifest receipt drift")
            return prior
        write_json_new(receipt_path, receipt)
        return receipt


def _verify_parent_chain(spec: dict[str, Any]) -> dict[str, Any]:
    frozen: dict[str, Any] = {}
    frozen["stage_c_spec"] = verify_hash(spec["parent_stage_c_spec"]["path"], spec["parent_stage_c_spec"]["sha256"], "Stage-C execution spec")
    material = verify_hash(spec["parent_stage_c_materialization"]["path"], spec["parent_stage_c_materialization"]["sha256"], "Stage-C materialization receipt")
    material_receipt = load_json(spec["parent_stage_c_materialization"]["path"])
    if material_receipt.get("status") != "FULL_7200_EXTERNAL_DEV_NEUTRAL_INPUTS_MATERIALIZED":
        raise R3Failure("Stage-C materialization is not complete")
    if int(material_receipt.get("rows", material_receipt.get("neutral_manifest", {}).get("rows", -1))) != 7200:
        raise R3Failure("Stage-C materialization row count drift")
    for key in ("external_test_access", "dataset_a_audio_access", "dataset_a_label_access"):
        if int(material_receipt.get(key, -1)) != 0:
            raise R3Failure(f"Stage-C materialization access drift: {key}")
    frozen["materialization_receipt"] = material
    neutral = spec["inputs"]["neutral_manifest"]
    frozen["neutral_manifest"] = verify_hash(neutral["path"], neutral["sha256"], "I1 neutral manifest")
    contract = spec["clearvoice"]
    frozen["clearvoice"] = {}
    for name in ("dataloader", "networks", "decode", "decode_batch", "inference_yaml"):
        frozen["clearvoice"][name] = verify_hash(contract[f"{name}_path"], contract[f"{name}_sha256"], f"ClearVoice {name}")
    model = spec["model"]
    frozen["checkpoint"] = verify_hash(model["checkpoint"], model["checkpoint_sha256"], "MossFormer2 checkpoint")
    pointer = resolve(model["checkpoint_pointer"])
    if not pointer.is_file() or pointer.read_text(encoding="utf-8") != "last_best_checkpoint.pt\n":
        raise R3Failure("ClearVoice checkpoint pointer drift")
    runtime_checkpoint = pointer.parent / "last_best_checkpoint.pt"
    if sha256_file(runtime_checkpoint) != str(model["checkpoint_sha256"]).upper():
        raise R3Failure("ClearVoice runtime checkpoint hash drift")
    frozen["runtime_checkpoint"] = {"path": str(runtime_checkpoint), "sha256": sha256_file(runtime_checkpoint), "bytes": runtime_checkpoint.stat().st_size}
    return frozen


def freeze_i1(spec_path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, path, spec_sha = _load_spec(spec_path)
    stage_root = _stage_root(spec)
    manifest_receipt = derive_audio_manifest(spec_path)
    frozen = _verify_parent_chain(spec)
    manifest_info = manifest_receipt["audio_manifest"]
    freeze_path = _freeze_path(spec)
    module_path = Path(__file__).resolve()
    receipt = {
        "schema_version": 1,
        "artifact_type": "R3_STAGE_C_I1_EXECUTION_FREEZE_RECEIPT",
        "status": "I1_EXECUTION_FROZEN_BEFORE_GPU",
        "created_at": utc_now(),
        "execution_spec": {"path": str(path), "sha256": spec_sha, "bytes": path.stat().st_size},
        "runner": {"path": str(module_path), "sha256": sha256_file(module_path)},
        "frozen_inputs": frozen,
        "audio_manifest": {"path": str(manifest_info["path"]), "sha256": str(manifest_info["sha256"]), "rows": int(manifest_info["rows"])},
        "interface": spec["model"]["interface"],
        "actual_batch": 1,
        "gpu_inference_started": False,
        "role_key_access": 0,
        "external_test_access": 0,
        "dataset_a_audio_access": 0,
        "dataset_a_label_access": 0,
        "new_CER_RR": False,
        "formal_default_modified": False,
        "git": git_state(),
    }
    if freeze_path.exists():
        prior = load_json(freeze_path)
        for key in ("execution_spec", "runner", "audio_manifest"):
            if prior.get(key) != receipt.get(key):
                raise R3Failure(f"existing I1 freeze receipt drift: {key}")
        return prior
    write_json_new(freeze_path, receipt)
    return receipt


def _load_audio_manifest(spec: dict[str, Any]) -> list[dict[str, Any]]:
    receipt_path = _manifest_receipt_path(spec)
    if not receipt_path.is_file():
        raise R3Failure("derive the role-blind I1 audio manifest first")
    receipt = load_json(receipt_path)
    manifest_info = receipt.get("audio_manifest", {})
    manifest_path = resolve(manifest_info.get("path", _manifest_path(spec)))
    verify_hash(manifest_path, manifest_info.get("sha256", ""), "I1 audio manifest")
    rows = read_jsonl(manifest_path)
    if len(rows) != int(spec["inputs"]["audio_manifest"]["rows"]):
        raise R3Failure(f"I1 audio manifest count drift: {len(rows)}")
    allowed = {"item_id", "audio_path", "audio_sha256", "sample_rate_hz", "samples", "duration_seconds"}
    seen: set[str] = set()
    for row in rows:
        if set(row) != allowed:
            raise R3Failure("I1 audio manifest field drift")
        item_id = str(row["item_id"])
        if item_id in seen:
            raise R3Failure(f"duplicate I1 item_id: {item_id}")
        seen.add(item_id)
        if any(fragment in item_id.casefold() for fragment in FORBIDDEN_RAW_FRAGMENTS):
            raise R3Failure(f"forbidden fragment in opaque item id: {item_id}")
        verify_hash(row["audio_path"], row["audio_sha256"], f"I1 audio {item_id}")
        if int(row["sample_rate_hz"]) != int(spec["audio"]["sample_rate_hz"]):
            raise R3Failure(f"I1 sample-rate drift: {item_id}")
    return rows


def _require_freeze(spec: dict[str, Any], spec_sha: str) -> dict[str, Any]:
    freeze_path = _freeze_path(spec)
    if not freeze_path.is_file():
        raise R3Failure("run freeze before I1 GPU inference")
    receipt = load_json(freeze_path)
    if receipt.get("status") != "I1_EXECUTION_FROZEN_BEFORE_GPU":
        raise R3Failure("unexpected I1 freeze status")
    if receipt.get("execution_spec", {}).get("sha256") != spec_sha:
        raise R3Failure("I1 freeze binds a different execution spec")
    if receipt.get("runner", {}).get("sha256") != sha256_file(Path(__file__)):
        raise R3Failure("I1 runner changed after freeze")
    if int(receipt.get("gpu_inference_started", 1)) != 0:
        raise R3Failure("I1 freeze receipt already claims GPU inference")
    return receipt


def _load_separator(spec: dict[str, Any]) -> tuple[Any, Any, str]:
    model_spec = spec["model"]
    if not torch.cuda.is_available():
        raise R3Failure("I1 requires CUDA; no GPU is visible")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["MODELSCOPE_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    runtime = resolve(model_spec["runtime"])
    previous = Path.cwd()
    os.chdir(runtime)
    try:
        from clearvoice import ClearVoice

        wrapper = ClearVoice("speech_separation", [model_spec["network"]])
    finally:
        os.chdir(previous)
    if not getattr(wrapper, "models", None):
        raise R3Failure("ClearVoice did not construct a model")
    model = wrapper.models[0].model.eval()
    device = str(next(model.parameters()).device)
    if not device.startswith("cuda"):
        raise R3Failure(f"ClearVoice selected unexpected device: {device}")
    return wrapper, model, device


def _official_with_raw_hook(wrapper: Any, model: Any, wav_path: Path, window: int, captured: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    captured.clear()

    def capture(_module: Any, _inputs: Any, output: Any) -> None:
        if not isinstance(output, (list, tuple)) or len(output) != 2:
            raise R3Failure("official ClearVoice forward output is not a two-track sequence")
        tracks: list[np.ndarray] = []
        for value in output:
            array = value.detach().float().cpu().numpy()
            if array.ndim != 2 or array.shape[0] != 1:
                raise R3Failure(f"official ClearVoice hook batch/shape drift: {array.shape}")
            tracks.append(array[0])
        captured.append(np.stack(tracks).astype(np.float32))

    hook = model.register_forward_hook(capture)
    try:
        with torch.inference_mode():
            official = _official_tracks(wrapper, wav_path, window)
    finally:
        hook.remove()
    if len(captured) != 1:
        raise R3Failure(f"official ClearVoice forward-call count drift: {len(captured)}")
    raw = np.asarray(captured[0], dtype=np.float32)
    if raw.ndim != 2 or raw.shape[0] != 2 or raw.shape[1] < window or not np.isfinite(raw).all():
        raise R3Failure(f"official raw hook contract drift: {raw.shape}")
    if official.shape != (2, window) or not np.isfinite(official).all():
        raise R3Failure(f"official postscaled output contract drift: {official.shape}")
    return official.astype(np.float32), raw


def _row_path(spec: dict[str, Any], item_id: str) -> Path:
    return resolve(spec["execution"]["raw_output_root"]) / f"{item_id}.npz"


def _validate_row(path: Path, item_id: str, window: int) -> dict[str, Any]:
    if not path.is_file():
        raise R3Failure(f"missing I1 raw row: {path}")
    with np.load(path, allow_pickle=False) as payload:
        if set(payload.files) != RAW_FIELDS:
            raise R3Failure(f"I1 raw field drift: {path}")
        observed = str(np.asarray(payload["item_id"]).item())
        status = str(np.asarray(payload["technical_status"]).item())
        starts = np.asarray(payload["starts"], dtype=np.int64)
        tracks = np.asarray(payload["tracks_postscaled"], dtype=np.float32)
        windows = len(starts)
        if observed != item_id or status != "ok" or tracks.shape != (windows, 2, window):
            raise R3Failure(f"I1 row shape/status drift: {path}")
        pair_shape = (windows, 2)
        for name in ("raw_rms", "raw_peak", "raw_clip_fraction_cropped", "raw_clip_fraction_full", "postscaled_rms", "postscaled_peak", "technical_track_valid"):
            if payload[name].shape != pair_shape:
                raise R3Failure(f"I1 row QA shape drift: {path}/{name}")
        for name in ("input_rms", "shared_serialization_gain"):
            if payload[name].shape != (windows,):
                raise R3Failure(f"I1 row vector shape drift: {path}/{name}")
        if not np.isfinite(tracks).all() or int(np.asarray(payload["original_samples"]).item()) <= 0:
            raise R3Failure(f"I1 row has non-finite output: {path}")
    return {"item_id": item_id, "path": str(path), "sha256": sha256_file(path), "technical_status": status, "windows": windows}


def _build_row(spec: dict[str, Any], row: dict[str, Any], wrapper: Any, model: Any, captured: list[np.ndarray]) -> dict[str, Any]:
    item_id = str(row["item_id"])
    sample_rate = int(spec["audio"]["sample_rate_hz"])
    window = int(spec["audio"]["window_samples"])
    hop = int(spec["audio"]["hop_samples"])
    audio = read_mono_wav(row["audio_path"], sample_rate)
    starts = window_starts(len(audio), window, hop)
    values = padded_windows(audio, starts, window)
    window_root = resolve(spec["execution"]["pcm16_window_root"]) / item_id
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
        wav_path = window_root / f"w{window_index:04d}.wav"
        _write_wav_new(wav_path, value, sample_rate, str(spec["audio"]["serialization_subtype"]))
        serialized = read_mono_wav(wav_path, sample_rate)
        official, raw_full = _official_with_raw_hook(wrapper, model, wav_path, window, captured)
        raw_crop = raw_full[:, :window]
        raw_rms_all.append(np.sqrt(np.mean(raw_crop * raw_crop, axis=1) + 1e-12).astype(np.float32))
        raw_peak_all.append(np.max(np.abs(raw_crop), axis=1).astype(np.float32))
        raw_clip_crop_all.append(np.mean(np.abs(raw_crop) >= 0.999, axis=1).astype(np.float32))
        raw_clip_full_all.append(np.mean(np.abs(raw_full) >= 0.999, axis=1).astype(np.float32))
        input_rms_all.append(_rms(serialized))
        post_rms = np.sqrt(np.mean(official * official, axis=1) + 1e-12).astype(np.float32)
        post_peak = np.max(np.abs(official), axis=1).astype(np.float32)
        shared_gain = min(1.0, float(spec["audio"]["shared_peak_limit"]) / max(float(post_peak.max()), 1e-12))
        tracks_all.append(official.astype(np.float32))
        post_rms_all.append(post_rms)
        post_peak_all.append(post_peak)
        shared_gain_all.append(shared_gain)
        valid_all.append(np.logical_and(np.isfinite(official).all(axis=1), post_rms > 1e-12))
    output = _row_path(spec, item_id)
    _atomic_npz_new(
        output,
        item_id=np.asarray(item_id),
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
    return _validate_row(output, item_id, window)


def _write_failure(spec: dict[str, Any], item_id: str, error: BaseException, kind: str) -> None:
    path = _stage_root(spec) / f"R3_STAGE_C_I1_{kind}_FAILURE.json"
    payload = {
        "schema_version": 1,
        "artifact_type": "R3_STAGE_C_I1_TECHNICAL_FAILURE_RECEIPT",
        "status": "NO_GO",
        "created_at": utc_now(),
        "item_id": item_id,
        "error_type": type(error).__name__,
        "error_message": str(error),
        "actual_batch": 1,
        "external_test_access": 0,
        "dataset_a_audio_access": 0,
        "dataset_a_label_access": 0,
        "new_CER_RR": False,
        "formal_default_modified": False,
    }
    if not path.exists():
        write_json_new(path, payload)


def _update_progress(spec: dict[str, Any], completed: int, total: int, last_item_id: str | None, started: float, device: str | None) -> None:
    path = resolve(spec["execution"]["checkpoint_path"])
    _atomic_replace_json(
        path,
        {
            "schema_version": 1,
            "artifact_type": "R3_STAGE_C_I1_PROGRESS_CHECKPOINT",
            "updated_at": utc_now(),
            "completed_rows": completed,
            "total_rows": total,
            "last_item_id": last_item_id,
            "actual_batch": 1,
            "device": device,
            "elapsed_seconds": time.perf_counter() - started,
        },
    )


def run_smoke(spec_path: str | Path = DEFAULT_SPEC, count: int = 2) -> dict[str, Any]:
    spec, path, spec_sha = _load_spec(spec_path)
    freeze = _require_freeze(spec, spec_sha)
    rows = _load_audio_manifest(spec)
    count = max(1, min(int(count), len(rows)))
    smoke_root = resolve(spec["execution"]["smoke_root"])
    smoke_root.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    wrapper = model = None
    captured: list[np.ndarray] = []
    try:
        wrapper, model, device = _load_separator(spec)
        torch.cuda.reset_peak_memory_stats()
        smoke_rows = []
        for row in rows[:count]:
            # Use the regular row builder semantics, but isolate smoke outputs.
            item_id = str(row["item_id"])
            original_root = spec["execution"]["raw_output_root"]
            original_pcm = spec["execution"]["pcm16_window_root"]
            try:
                spec["execution"]["raw_output_root"] = str(smoke_root / "raw_rows")
                spec["execution"]["pcm16_window_root"] = str(smoke_root / "pcm16_windows")
                smoke_rows.append(_build_row(spec, row, wrapper, model, captured))
            finally:
                spec["execution"]["raw_output_root"] = original_root
                spec["execution"]["pcm16_window_root"] = original_pcm
        receipt = {
            "schema_version": 1,
            "artifact_type": "R3_STAGE_C_I1_SMOKE_RECEIPT",
            "status": "I1_SMOKE_PASS",
            "created_at": utc_now(),
            "execution_spec": {"path": str(path), "sha256": spec_sha},
            "freeze_receipt": {"path": str(_freeze_path(spec)), "sha256": sha256_file(_freeze_path(spec))},
            "rows": len(smoke_rows),
            "windows": sum(int(row["windows"]) for row in smoke_rows),
            "actual_batch": 1,
            "device": device,
            "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / 1048576.0,
            "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / 1048576.0,
            "rss_mb": psutil.Process().memory_info().rss / 1048576.0,
            "runtime_seconds": time.perf_counter() - started,
            "role_key_access": 0,
            "external_test_access": 0,
            "dataset_a_audio_access": 0,
            "dataset_a_label_access": 0,
            "new_CER_RR": False,
            "formal_default_modified": False,
        }
        write_json_new(smoke_root / "R3_STAGE_C_I1_SMOKE_RECEIPT.json", receipt)
        return receipt
    except torch.cuda.OutOfMemoryError as error:
        torch.cuda.empty_cache()
        raise R3Failure(f"I1 smoke OOM at batch=1: {error}") from error
    finally:
        if model is not None:
            del model
        if wrapper is not None:
            del wrapper
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_full(spec_path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, path, spec_sha = _load_spec(spec_path)
    freeze = _require_freeze(spec, spec_sha)
    rows = _load_audio_manifest(spec)
    root = _stage_root(spec)
    raw_root = resolve(spec["execution"]["raw_output_root"])
    raw_root.mkdir(parents=True, exist_ok=True)
    receipt_path = root / SEPARATION_RECEIPT
    if receipt_path.is_file():
        return load_json(receipt_path)
    started = time.perf_counter()
    entries: dict[str, dict[str, Any]] = {}
    pending: list[dict[str, Any]] = []
    window = int(spec["audio"]["window_samples"])
    for row in rows:
        item_id = str(row["item_id"])
        output = _row_path(spec, item_id)
        if output.is_file():
            entries[item_id] = _validate_row(output, item_id, window)
        else:
            pending.append(row)
    wrapper = model = None
    captured: list[np.ndarray] = []
    device: str | None = None
    with WriterLock(root, spec["execution"]["writer_lock"]):
        try:
            if pending:
                wrapper, model, device = _load_separator(spec)
                torch.cuda.reset_peak_memory_stats()
            _update_progress(spec, len(entries), len(rows), None, started, device)
            for index, row in enumerate(pending, start=1):
                item_id = str(row["item_id"])
                try:
                    entry = _build_row(spec, row, wrapper, model, captured)
                except torch.cuda.OutOfMemoryError as error:
                    torch.cuda.empty_cache()
                    _write_failure(spec, item_id, error, "OOM")
                    raise R3Failure(f"I1 batch=1 OOM for {item_id}; full run stopped with NO_GO") from error
                except Exception as error:  # noqa: BLE001 - preserve an auditable technical failure.
                    _write_failure(spec, item_id, error, "TECHNICAL")
                    raise
                entries[item_id] = entry
                _update_progress(spec, len(entries), len(rows), item_id, started, device)
                if index % 8 == 0 or index == len(pending):
                    print(json.dumps({"stage": "R3_STAGE_C_I1", "done": len(entries), "total": len(rows), "remaining": len(rows) - len(entries)}, ensure_ascii=False), flush=True)
        finally:
            if model is not None:
                del model
            if wrapper is not None:
                del wrapper
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        ordered = [entries[str(row["item_id"])] for row in rows]
        if len(ordered) != len(rows):
            raise R3Failure(f"I1 separation coverage drift: {len(ordered)}/{len(rows)}")
        index_sha = write_jsonl_new(resolve(spec["execution"]["index_path"]), ordered)
        receipt = {
            "schema_version": 1,
            "artifact_type": "R3_STAGE_C_I1_SEPARATION_RECEIPT",
            "status": "FULL_10800_I1_SEPARATION_COMPLETE",
            "created_at": utc_now(),
            "execution_spec": {"path": str(path), "sha256": spec_sha},
            "freeze_receipt": {"path": str(_freeze_path(spec)), "sha256": sha256_file(_freeze_path(spec))},
            "audio_manifest": {"path": str(_manifest_path(spec)), "sha256": sha256_file(_manifest_path(spec)), "rows": len(rows)},
            "index": {"path": str(resolve(spec["execution"]["index_path"])), "sha256": index_sha, "rows": len(ordered)},
            "rows": len(ordered),
            "windows": sum(int(row["windows"]) for row in ordered),
            "technical_errors": sum(row["technical_status"] != "ok" for row in ordered),
            "interface": spec["model"]["interface"],
            "actual_batch": 1,
            "official_file_call": True,
            "unpostscaled_qa_capture": "READ_ONLY_FORWARD_HOOK_ON_EXACT_OFFICIAL_CALL",
            "full_padded_clip_fraction_audit_only": True,
            "device": device,
            "runtime_seconds": time.perf_counter() - started,
            "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / 1048576.0,
            "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / 1048576.0,
            "rss_mb": psutil.Process().memory_info().rss / 1048576.0,
            "role_key_access": 0,
            "external_test_access": 0,
            "dataset_a_audio_access": 0,
            "dataset_a_label_access": 0,
            "new_CER_RR": False,
            "formal_default_modified": False,
            "git": git_state(),
        }
        write_json_new(receipt_path, receipt)
        return receipt


def status(spec_path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(spec_path)
    root = _stage_root(spec)
    result: dict[str, Any] = {"execution_spec_sha256": spec_sha, "root": str(root)}
    for name in (MANIFEST_RECEIPT, FREEZE_RECEIPT, SEPARATION_RECEIPT):
        target = root / name
        result[name] = {"exists": target.is_file(), "sha256": sha256_file(target) if target.is_file() else None}
    progress = resolve(spec["execution"]["checkpoint_path"])
    result["progress"] = load_json(progress) if progress.is_file() else None
    raw_root = resolve(spec["execution"]["raw_output_root"])
    result["raw_npz_count"] = len(list(raw_root.glob("*.npz"))) if raw_root.is_dir() else 0
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("derive", "freeze", "smoke", "run", "status"))
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    parser.add_argument("--count", type=int, default=2)
    args = parser.parse_args(argv)
    if args.stage == "derive":
        result = derive_audio_manifest(args.spec)
    elif args.stage == "freeze":
        result = freeze_i1(args.spec)
    elif args.stage == "smoke":
        result = run_smoke(args.spec, args.count)
    elif args.stage == "run":
        result = run_full(args.spec)
    else:
        result = status(args.spec)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
