"""Dataset-A adapted, role-blind multitrack separation (R1).

This runner is intentionally a new, append-only experiment.  ``prepare`` is
the only command that reads the A labels: it creates a deterministic 70/30
development/holdout split and then emits neutral audio manifests.  GPU
commands consume only those neutral manifests.  Separation uses the exact
official ClearVoice file call at batch=1 and captures the pre-normalisation
forward output so downstream code can use the registered raw-relative signal
instead of the known per-track-RMS-distorted representation.

The module stops at sealed separation artifacts.  It does not run ASR,
speaker scoring, Qwen, or CER/RR evaluation.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import os
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import psutil
import soundfile as sf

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
from src.multitrack_semantic_r3_stage_c_i1_separation import (
    RAW_FIELDS,
    _build_row,
    _load_separator,
    _validate_row,
)
from src.multitrack_semantic_r3_stage_c_raw_relative_repair import recover_raw_relative


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPEC = REPO_ROOT / "configs" / "multitrack_a_domain_r1_separation.json"
RUNNER_PATH = Path(__file__).resolve()
I1_SOURCE_PATH = REPO_ROOT / "src" / "multitrack_semantic_r3_stage_c_i1_separation.py"
R1_FREEZE_STATUS = "A_DOMAIN_R1_FROZEN_BEFORE_GPU"
R1_PREPARE_STATUS = "A_DOMAIN_R1_SPLIT_AND_NEUTRAL_INPUTS_COMPLETE"
R1_SEPARATION_STATUS = "A_DOMAIN_R1_ROLE_BLIND_BATCH1_SEPARATION_COMPLETE"
FORBIDDEN = {"split", "reference", "reference_text", "label", "cer", "pos", "neg", "original_id", "class"}


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _read_json(path: str | Path) -> dict[str, Any]:
    value = load_json(path)
    if not isinstance(value, dict):
        raise R3Failure(f"expected JSON object: {path}")
    return value


def _write_json(path: Path, value: Mapping[str, Any]) -> str:
    return write_json_new(path, dict(value))


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = read_jsonl(path)
    if not all(isinstance(row, dict) for row in rows):
        raise R3Failure(f"expected object rows: {path}")
    return rows


def _hash_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest().upper()


def _stable_key(seed: int, *parts: Any) -> str:
    payload = "\x1f".join([str(seed), *(str(part) for part in parts)]).encode("utf-8")
    return hashlib.sha256(payload).hexdigest().upper()


def _load_spec(path: str | Path = DEFAULT_SPEC) -> tuple[dict[str, Any], Path, str]:
    spec_path = resolve(path)
    spec = _read_json(spec_path)
    if spec.get("artifact_type") != "XH202615_A_DOMAIN_R1_SEPARATION_SPEC":
        raise R3Failure("A-domain R1 artifact type drift")
    if spec.get("protocol_id") != "XH-202615-A-DOMAIN-MULTITRACK-R1-20260824":
        raise R3Failure("A-domain R1 protocol id drift")
    source = spec.get("source", {})
    if str(source.get("negative_jsonl", "")).replace("\\", "/") != "datasetA/neg_new.jsonl":
        raise R3Failure("A-domain R1 must use datasetA/neg_new.jsonl")
    audio = spec.get("audio", {})
    if (int(audio.get("sample_rate_hz", -1)), int(audio.get("window_samples", -1)), int(audio.get("hop_samples", -1))) != (16000, 32000, 16000):
        raise R3Failure("A-domain R1 audio geometry drift")
    model = spec.get("model", {})
    if model.get("interface") != "I1_clearvoice_file_b1_float" or int(model.get("actual_batch", -1)) != 1 or not bool(model.get("official_file_call")):
        raise R3Failure("A-domain R1 must use official ClearVoice batch=1")
    counts = spec["split"]
    if counts["dev_counts"] != {"positive": 955, "negative": 332, "total": 1287} or counts["holdout_counts"] != {"positive": 409, "negative": 142, "total": 551}:
        raise R3Failure("A-domain R1 split count contract drift")
    return spec, spec_path, sha256_file(spec_path)


def _root(spec: Mapping[str, Any]) -> Path:
    return resolve(spec["execution"]["output_root"])


def _control_root(spec: Mapping[str, Any]) -> Path:
    return resolve(spec["execution"]["control_root"])


def _split_root(spec: Mapping[str, Any], split: str) -> Path:
    if split not in {"dev", "holdout"}:
        raise R3Failure(f"unknown A-domain split: {split}")
    return _root(spec) / split


def _protected_hashes(spec: Mapping[str, Any]) -> dict[str, str]:
    return {str(name): verify_hash(name, expected, f"protected {name}")["sha256"] for name, expected in spec["protected_files"].items()}


def _forbidden_hits(value: Any) -> set[str]:
    hits: set[str] = set()
    if isinstance(value, Mapping):
        for key, nested in value.items():
            if str(key).casefold() in FORBIDDEN:
                hits.add(str(key))
            hits.update(_forbidden_hits(nested))
    elif isinstance(value, list):
        for nested in value:
            hits.update(_forbidden_hits(nested))
    return hits


def _audio_hash(path: Path) -> tuple[str, int, float]:
    if not path.is_file():
        raise R3Failure(f"missing Dataset A audio: {path}")
    info = sf.info(path)
    if info.samplerate != 16000 or info.channels != 1 or info.frames <= 0:
        raise R3Failure(f"Dataset A audio contract drift: {path}")
    return sha256_file(path), int(info.frames), float(info.frames / 16000.0)


def _copy_immutable(source: Path, target: Path, expected_sha: str) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        observed = sha256_file(target)
        if observed != expected_sha:
            raise R3Failure(f"immutable A input drift: {target}")
        return observed
    temporary = target.with_name(f".{target.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        try:
            os.link(source, temporary)
        except OSError:
            shutil.copy2(source, temporary)
        observed = sha256_file(temporary)
        if observed != expected_sha:
            raise R3Failure(f"copied A input hash drift: {source}")
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()
    return expected_sha


def _source_rows(spec: Mapping[str, Any]) -> list[dict[str, Any]]:
    source = spec["source"]
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_pairs: dict[str, str] = {}
    for class_name, file_name, expected in (
        ("positive", source["positive_jsonl"], int(source["positive_rows"])),
        ("negative", source["negative_jsonl"], int(source["negative_rows"])),
    ):
        path = resolve(file_name)
        actual = _read_jsonl(path)
        if len(actual) != expected:
            raise R3Failure(f"A source row count drift for {class_name}: {len(actual)}/{expected}")
        for row in actual:
            required = {"id", "唤醒音频", "唤醒文本", "识别音频", "识别文本"}
            if set(row) != required:
                raise R3Failure(f"A source schema drift in {file_name}: {sorted(set(row) ^ required)}")
            original_id = str(row["id"])
            if original_id in seen_ids:
                raise R3Failure(f"duplicate A source id: {original_id}")
            seen_ids.add(original_id)
            wake = resolve(Path(source["dataset_root"]) / str(row["唤醒音频"]))
            command = resolve(Path(source["dataset_root"]) / str(row["识别音频"]))
            wake_sha, wake_samples, wake_seconds = _audio_hash(wake)
            command_sha, command_samples, command_seconds = _audio_hash(command)
            pair_key = _hash_bytes(f"{wake_sha}\x1f{command_sha}".encode("utf-8"))
            prior_class = seen_pairs.get(pair_key)
            if prior_class is not None and prior_class != class_name:
                raise R3Failure(f"same audio pair appears in both A classes: {pair_key}")
            seen_pairs[pair_key] = class_name
            rows.append({
                "original_id": original_id,
                "class": class_name,
                "wake_audio": str(wake),
                "wake_audio_sha256": wake_sha,
                "wake_samples": wake_samples,
                "wake_duration_seconds": wake_seconds,
                "wake_text": str(row["唤醒文本"] or ""),
                "command_audio": str(command),
                "command_audio_sha256": command_sha,
                "command_samples": command_samples,
                "command_duration_seconds": command_seconds,
                "reference_text": "" if row["识别文本"] is None else str(row["识别文本"]),
                "pair_key": pair_key,
                "source_row_hash": _hash_bytes(_canonical(row).encode("utf-8")),
            })
    return rows


def _prepare_receipt_path(spec: Mapping[str, Any]) -> Path:
    return _root(spec) / str(spec["execution"]["prepare_receipt"])


def _freeze_receipt_path(spec: Mapping[str, Any]) -> Path:
    return _root(spec) / str(spec["execution"]["freeze_receipt"])


def _split_manifest_paths(spec: Mapping[str, Any], split: str) -> dict[str, Path]:
    root = _split_root(spec, split)
    return {
        "neutral": root / "A_DOMAIN_R1_NEUTRAL_MANIFEST.jsonl",
        "audio": root / "A_DOMAIN_R1_AUDIO_MANIFEST.jsonl",
        "key": _control_root(spec) / f"A_DOMAIN_R1_{split.upper()}_KEY.jsonl",
        "raw": root / str(spec["execution"]["raw_dir_name"]),
        "windows": root / str(spec["execution"]["window_dir_name"]),
        "index": root / str(spec["execution"]["index_name"]).replace("<split>", split),
        "receipt": root / str(spec["execution"]["separation_receipt"]).replace("<split>", split),
        "checkpoint": root / str(spec["execution"]["checkpoint_name"]).replace("<split>", split),
        "smoke": root / str(spec["execution"]["smoke_receipt"]).replace("<split>", split),
    }


def audit(spec_path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, path, spec_sha = _load_spec(spec_path)
    source = spec["source"]
    source_hashes = {"positive_jsonl": sha256_file(source["positive_jsonl"]), "negative_jsonl": sha256_file(source["negative_jsonl"])}
    protected = _protected_hashes(spec)
    result = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R1_AUDIT_RECEIPT",
        "status": "AUDIT_PASS_READY_FOR_PREPARE",
        "created_at": utc_now(),
        "protocol": {"path": str(path), "sha256": spec_sha},
        "source_hashes": source_hashes,
        "protected_files": protected,
        "gpu_inference_started": False,
        "dataset_a_audio_access_count": 0,
        "dataset_a_label_access_count": 0,
        "new_CER_RR": False,
        "formal_default_modified": False,
        "git": git_state(),
    }
    target = _root(spec) / "A_DOMAIN_R1_AUDIT_RECEIPT.json"
    if target.exists():
        prior = _read_json(target)
        if prior.get("protocol") != result["protocol"] or prior.get("source_hashes") != result["source_hashes"] or prior.get("protected_files") != protected:
            raise R3Failure("existing A-domain audit receipt drift")
        return prior
    _write_json(target, result)
    return result


def _allocate_split(rows: Sequence[Mapping[str, Any]], spec: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    expected = spec["split"]
    groups: dict[str, list[dict[str, Any]]] = {"positive": [], "negative": []}
    for row in rows:
        groups[str(row["class"])].append(dict(row))
    output: dict[str, list[dict[str, Any]]] = {"dev": [], "holdout": []}
    for class_name in ("positive", "negative"):
        ordered = sorted(groups[class_name], key=lambda row: _stable_key(int(expected["seed"]), row["pair_key"]))
        dev_n = int(expected["dev_counts"][class_name])
        if dev_n + int(expected["holdout_counts"][class_name]) != len(ordered):
            raise R3Failure(f"split count mismatch for {class_name}")
        output["dev"].extend(ordered[:dev_n])
        output["holdout"].extend(ordered[dev_n:])
    for split in output:
        output[split].sort(key=lambda row: str(row["pair_key"]))
    return output


def prepare(spec_path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, path, spec_sha = _load_spec(spec_path)
    root = _root(spec)
    root.mkdir(parents=True, exist_ok=True)
    target = _prepare_receipt_path(spec)
    if target.exists():
        prior = _read_json(target)
        if prior.get("protocol", {}).get("sha256") != spec_sha or prior.get("status") != R1_PREPARE_STATUS:
            raise R3Failure("existing A-domain prepare receipt drift")
        return prior
    with WriterLock(root, str(spec["execution"]["writer_lock"])):
        rows = _source_rows(spec)
        splits = _allocate_split(rows, spec)
        split_infos: dict[str, Any] = {}
        for split, split_rows in splits.items():
            paths = _split_manifest_paths(spec, split)
            paths["neutral"].parent.mkdir(parents=True, exist_ok=True)
            key_rows: list[dict[str, Any]] = []
            neutral_rows: list[dict[str, Any]] = []
            audio_rows: list[dict[str, Any]] = []
            input_root = resolve(spec["execution"]["input_root"]) / split
            for row in split_rows:
                sample_id = f"a1_{str(row['pair_key'])[:24]}"
                wake_target = input_root / f"{sample_id}_wake.wav"
                command_target = input_root / f"{sample_id}_command.wav"
                _copy_immutable(Path(row["wake_audio"]), wake_target, str(row["wake_audio_sha256"]))
                _copy_immutable(Path(row["command_audio"]), command_target, str(row["command_audio_sha256"]))
                key_rows.append({
                    "sample_id": sample_id,
                    "original_id": str(row["original_id"]),
                    "class": str(row["class"]),
                    "reference_text": str(row["reference_text"]),
                    "wake_text": str(row["wake_text"]),
                    "wake_audio_sha256": str(row["wake_audio_sha256"]),
                    "command_audio_sha256": str(row["command_audio_sha256"]),
                    "pair_key": str(row["pair_key"]),
                    "source_row_hash": str(row["source_row_hash"]),
                })
                neutral_rows.append({
                    "sample_id": sample_id,
                    "wake_audio_path": str(wake_target),
                    "wake_audio_sha256": str(row["wake_audio_sha256"]),
                    "command_audio_path": str(command_target),
                    "command_audio_sha256": str(row["command_audio_sha256"]),
                    "wake_text": str(row["wake_text"]),
                })
                for stream, audio_path, audio_sha, samples, duration in (
                    ("wake", wake_target, row["wake_audio_sha256"], row["wake_samples"], row["wake_duration_seconds"]),
                    ("command", command_target, row["command_audio_sha256"], row["command_samples"], row["command_duration_seconds"]),
                ):
                    audio_rows.append({
                        "item_id": f"{sample_id}_{stream[0]}",
                        "sample_id": sample_id,
                        "stream": stream,
                        "audio_path": str(audio_path),
                        "audio_sha256": str(audio_sha),
                        "sample_rate_hz": 16000,
                        "samples": int(samples),
                        "duration_seconds": float(duration),
                    })
            if _forbidden_hits(neutral_rows) or _forbidden_hits(audio_rows):
                raise R3Failure(f"A neutral/audio manifest contains forbidden fields: {split}")
            key_sha = write_jsonl_new(paths["key"], key_rows)
            neutral_sha = write_jsonl_new(paths["neutral"], neutral_rows)
            audio_sha = write_jsonl_new(paths["audio"], audio_rows)
            split_infos[split] = {
                "key": {"path": str(paths["key"]), "sha256": key_sha, "rows": len(key_rows)},
                "neutral_manifest": {"path": str(paths["neutral"]), "sha256": neutral_sha, "rows": len(neutral_rows)},
                "audio_manifest": {"path": str(paths["audio"]), "sha256": audio_sha, "rows": len(audio_rows)},
                "positive_rows": sum(str(row["class"]) == "positive" for row in split_rows),
                "negative_rows": sum(str(row["class"]) == "negative" for row in split_rows),
                "audio_files": len(audio_rows),
            }
        receipt = {
            "schema_version": 1,
            "artifact_type": "XH202615_A_DOMAIN_R1_PREPARE_RECEIPT",
            "protocol": {"path": str(path), "sha256": spec_sha},
            "status": R1_PREPARE_STATUS,
            "created_at": utc_now(),
            "split_method": spec["split"],
            "source": {
                "positive": {"path": str(resolve(spec["source"]["positive_jsonl"])), "sha256": sha256_file(spec["source"]["positive_jsonl"]), "rows": int(spec["source"]["positive_rows"])},
                "negative": {"path": str(resolve(spec["source"]["negative_jsonl"])), "sha256": sha256_file(spec["source"]["negative_jsonl"]), "rows": int(spec["source"]["negative_rows"])},
            },
            "splits": split_infos,
            "label_access": {"dataset_a_label_access_count": 1, "source_files_read": 2, "labels_embedded_only_in_control_key": True},
            "dataset_a_audio_access_count": 1,
            "new_CER_RR": False,
            "formal_default_modified": False,
            "protected_files": _protected_hashes(spec),
            "git": git_state(),
        }
        _write_json(target, receipt)
        return receipt


def freeze(spec_path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, path, spec_sha = _load_spec(spec_path)
    prep = prepare(spec_path)
    target = _freeze_receipt_path(spec)
    if target.exists():
        prior = _read_json(target)
        if prior.get("protocol", {}).get("sha256") != spec_sha or prior.get("status") != R1_FREEZE_STATUS:
            raise R3Failure("existing A-domain freeze receipt drift")
        return prior
    model_interface = resolve(spec["model"]["source_interface_module"])
    with WriterLock(_root(spec), str(spec["execution"]["writer_lock"])):
        frozen_clearvoice = {}
        for name in ("dataloader", "networks", "decode", "decode_batch", "inference_yaml"):
            entry = spec["clearvoice"]
            frozen_clearvoice[name] = verify_hash(entry[f"{name}_path"], entry[f"{name}_sha256"], f"ClearVoice {name}")
        checkpoint = verify_hash(spec["model"]["checkpoint"], spec["model"]["checkpoint_sha256"], "MossFormer checkpoint")
        protected = _protected_hashes(spec)
        receipt = {
            "schema_version": 1,
            "artifact_type": "XH202615_A_DOMAIN_R1_FREEZE_RECEIPT",
            "protocol": {"path": str(path), "sha256": spec_sha, "bytes": path.stat().st_size},
            "status": R1_FREEZE_STATUS,
            "created_at": utc_now(),
            "prepare_receipt": {"path": str(_prepare_receipt_path(spec)), "sha256": sha256_file(_prepare_receipt_path(spec))},
            "neutral_manifests": {split: prep["splits"][split]["neutral_manifest"] for split in ("dev", "holdout")},
            "audio_manifests": {split: prep["splits"][split]["audio_manifest"] for split in ("dev", "holdout")},
            "runner": {"path": str(RUNNER_PATH), "sha256": sha256_file(RUNNER_PATH)},
            "i1_interface": {"path": str(I1_SOURCE_PATH), "sha256": sha256_file(I1_SOURCE_PATH)},
            "clearvoice": frozen_clearvoice,
            "checkpoint": checkpoint,
            "actual_batch": 1,
            "official_file_call": True,
            "gpu_inference_started": False,
            "dataset_a_audio_access_count": 1,
            "dataset_a_label_access_count": 1,
            "role_key_access": 0,
            "new_CER_RR": False,
            "evidence_class": "A_ADAPTED_DEVELOPMENT_NOT_B_CLEAN",
            "formal_default_modified": False,
            "protected_files": protected,
            "git": git_state(),
        }
        _write_json(target, receipt)
        return receipt


def _require_frozen(spec: Mapping[str, Any]) -> dict[str, Any]:
    target = _freeze_receipt_path(spec)
    if not target.is_file():
        raise R3Failure("run freeze before A-domain GPU inference")
    receipt = _read_json(target)
    if receipt.get("status") != R1_FREEZE_STATUS:
        raise R3Failure("A-domain freeze status drift")
    if receipt.get("runner", {}).get("sha256") != sha256_file(RUNNER_PATH):
        raise R3Failure("A-domain runner changed after freeze")
    if receipt.get("i1_interface", {}).get("sha256") != sha256_file(I1_SOURCE_PATH):
        raise R3Failure("I1 interface source changed after freeze")
    _protected_hashes(spec)
    return receipt


def synthetic_smoke(spec_path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, path, spec_sha = _load_spec(spec_path)
    # Pure numeric smoke: the raw-relative representation must recover both
    # RMS values, and a shared peak gain must never alter the pair ratio.
    rng = np.random.default_rng(20260824)
    raw = rng.normal(0.0, 1.0, size=(2, 32000)).astype(np.float32)
    raw[1] *= 0.01
    raw_rms = np.sqrt(np.mean(raw * raw, axis=1))
    post = raw * (0.05 / np.maximum(raw_rms[:, None], 1e-8))
    post_rms = np.sqrt(np.mean(post * post, axis=1))
    recovered, scales, err = recover_raw_relative(post[None, ...], raw_rms[None, ...], post_rms[None, ...])
    ratio_before = float(min(raw_rms) / max(raw_rms))
    ratio_after = float(min(np.sqrt(np.mean(recovered[0] ** 2, axis=1))) / max(np.sqrt(np.mean(recovered[0] ** 2, axis=1))))
    if err > 2e-6 or abs(ratio_before - ratio_after) > 2e-6:
        raise R3Failure("A-domain raw-relative synthetic smoke failed")
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R1_SYNTHETIC_SMOKE_RECEIPT",
        "status": "A_DOMAIN_R1_SYNTHETIC_SMOKE_PASS",
        "created_at": utc_now(),
        "protocol": {"path": str(path), "sha256": spec_sha},
        "rms_recovery_error": float(err),
        "pair_ratio_before": ratio_before,
        "pair_ratio_after": ratio_after,
        "gpu_inference_started": False,
        "dataset_a_audio_access_count": 0,
        "dataset_a_label_access_count": 0,
        "new_CER_RR": False,
        "formal_default_modified": False,
    }
    target = _root(spec) / "A_DOMAIN_R1_SYNTHETIC_SMOKE_RECEIPT.json"
    if target.exists():
        prior = _read_json(target)
        if prior.get("protocol") != receipt["protocol"] or prior.get("status") != receipt["status"]:
            raise R3Failure("existing A synthetic smoke drift")
        return prior
    _write_json(target, receipt)
    return receipt


def _manifest_rows(spec: Mapping[str, Any], split: str) -> list[dict[str, Any]]:
    paths = _split_manifest_paths(spec, split)
    receipt = _read_json(_prepare_receipt_path(spec))
    expected = receipt["splits"][split]["audio_manifest"]
    if sha256_file(expected["path"]) != str(expected["sha256"]).upper():
        raise R3Failure(f"A audio manifest hash drift: {split}")
    rows = _read_jsonl(paths["audio"])
    if len(rows) != int(expected["rows"]):
        raise R3Failure(f"A audio manifest row drift: {split}")
    allowed = {"item_id", "sample_id", "stream", "audio_path", "audio_sha256", "sample_rate_hz", "samples", "duration_seconds"}
    ids: set[str] = set()
    for row in rows:
        if set(row) != allowed or _forbidden_hits(row):
            raise R3Failure(f"A audio manifest schema/forbidden drift: {split}")
        item_id = str(row["item_id"])
        if item_id in ids:
            raise R3Failure(f"duplicate A audio item: {item_id}")
        ids.add(item_id)
        verify_hash(row["audio_path"], row["audio_sha256"], f"A audio {item_id}")
        if int(row["sample_rate_hz"]) != 16000 or int(row["samples"]) <= 0:
            raise R3Failure(f"A audio geometry drift: {item_id}")
    return rows


def _split_spec_for_paths(spec: Mapping[str, Any], split: str) -> dict[str, Any]:
    value = copy.deepcopy(dict(spec))
    paths = _split_manifest_paths(spec, split)
    value.setdefault("execution", {})["raw_output_root"] = str(paths["raw"])
    value["execution"]["pcm16_window_root"] = str(paths["windows"])
    return value


def _index_entry(row: Mapping[str, Any], built: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "item_id": str(row["item_id"]),
        "sample_id": str(row["sample_id"]),
        "stream": str(row["stream"]),
        "path": str(built["path"]),
        "sha256": str(built["sha256"]),
        "technical_status": str(built["technical_status"]),
        "windows": int(built["windows"]),
        "samples": int(row["samples"]),
    }


def _write_progress(path: Path, split: str, done: int, total: int, started: float, last_item: str | None, device: str | None) -> None:
    value = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R1_PROGRESS",
        "updated_at": utc_now(),
        "pid": os.getpid(),
        "split": split,
        "done": int(done),
        "total": int(total),
        "last_item_id": last_item,
        "actual_batch": 1,
        "device": device,
        "elapsed_seconds": time.perf_counter() - started,
        "rss_bytes": psutil.Process(os.getpid()).memory_info().rss,
    }
    if device:
        try:
            import torch
            value["vram_allocated_bytes"] = int(torch.cuda.memory_allocated())
            value["vram_reserved_bytes"] = int(torch.cuda.memory_reserved())
        except Exception:
            pass
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)
    print(json.dumps({"stage": f"A_DOMAIN_R1_{split}", "done": done, "total": total, "pid": os.getpid(), "device": device, "rss_bytes": value["rss_bytes"], "vram_allocated_bytes": value.get("vram_allocated_bytes")}, ensure_ascii=False), flush=True)


def smoke(spec_path: str | Path = DEFAULT_SPEC, split: str = "dev", count: int | None = None) -> dict[str, Any]:
    spec, path, spec_sha = _load_spec(spec_path)
    freeze = _require_frozen(spec)
    rows = _manifest_rows(spec, split)
    count = int(count if count is not None else spec["execution"]["smoke_audio_rows"])
    count = max(1, min(count, len(rows)))
    paths = _split_manifest_paths(spec, split)
    target = paths["smoke"]
    if target.exists():
        return _read_json(target)
    import torch
    wrapper = model = None
    started = time.perf_counter()
    split_spec = _split_spec_for_paths(spec, split)
    try:
        wrapper, model, device = _load_separator(split_spec)
        torch.cuda.reset_peak_memory_stats()
        outputs: list[dict[str, Any]] = []
        captured: list[np.ndarray] = []
        for row in rows[:count]:
            built = _build_row(split_spec, row, wrapper, model, captured)
            outputs.append(_index_entry(row, built))
        receipt = {
            "schema_version": 1,
            "artifact_type": "XH202615_A_DOMAIN_R1_SMOKE_RECEIPT",
            "status": "A_DOMAIN_R1_SMOKE_PASS",
            "created_at": utc_now(),
            "protocol": {"path": str(path), "sha256": spec_sha},
            "freeze_receipt_sha256": sha256_file(_freeze_receipt_path(spec)),
            "split": split,
            "rows": count,
            "windows": sum(int(row["windows"]) for row in outputs),
            "actual_batch": 1,
            "official_file_call": True,
            "device": device,
            "runtime_seconds": time.perf_counter() - started,
            "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / 1048576.0,
            "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / 1048576.0,
            "rss_mb": psutil.Process(os.getpid()).memory_info().rss / 1048576.0,
            "output_rows": outputs,
            "forbidden_field_hits": [],
            "dataset_a_audio_access_count": 1,
            "dataset_a_label_access_count": 0,
            "new_CER_RR": False,
            "formal_default_modified": False,
        }
        _write_json(target, receipt)
        return receipt
    finally:
        if model is not None:
            del model
        if wrapper is not None:
            del wrapper
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_split(spec_path: str | Path = DEFAULT_SPEC, split: str = "dev") -> dict[str, Any]:
    spec, path, spec_sha = _load_spec(spec_path)
    _require_frozen(spec)
    rows = _manifest_rows(spec, split)
    paths = _split_manifest_paths(spec, split)
    target = paths["receipt"]
    if target.exists():
        return _read_json(target)
    paths["raw"].mkdir(parents=True, exist_ok=True)
    paths["windows"].mkdir(parents=True, exist_ok=True)
    index_entries: dict[str, dict[str, Any]] = {}
    pending: list[dict[str, Any]] = []
    split_spec = _split_spec_for_paths(spec, split)
    for row in rows:
        output = paths["raw"] / f"{row['item_id']}.npz"
        if output.is_file():
            built = _validate_row(output, str(row["item_id"]), 32000)
            index_entries[str(row["item_id"])] = _index_entry(row, built)
        else:
            pending.append(row)
    started = time.perf_counter()
    import torch
    wrapper = model = None
    device: str | None = None
    with WriterLock(_root(spec), str(spec["execution"]["writer_lock"])):
        try:
            if pending:
                wrapper, model, device = _load_separator(split_spec)
                torch.cuda.reset_peak_memory_stats()
            _write_progress(paths["checkpoint"], split, len(index_entries), len(rows), started, None, device)
            captured: list[np.ndarray] = []
            for row in pending:
                item_id = str(row["item_id"])
                output = paths["raw"] / f"{item_id}.npz"
                try:
                    built = _build_row(split_spec, row, wrapper, model, captured)
                except torch.cuda.OutOfMemoryError as error:
                    torch.cuda.empty_cache()
                    failure = {
                        "schema_version": 1,
                        "artifact_type": "XH202615_A_DOMAIN_R1_FAILURE_RECEIPT",
                        "status": "NO_GO_OOM",
                        "created_at": utc_now(),
                        "split": split,
                        "item_id": item_id,
                        "error_type": type(error).__name__,
                        "error_message": str(error),
                        "actual_batch": 1,
                        "dataset_a_audio_access_count": 1,
                        "dataset_a_label_access_count": 0,
                        "new_CER_RR": False,
                        "formal_default_modified": False,
                    }
                    _write_json(_root(spec) / f"A_DOMAIN_R1_{split.upper()}_NO_GO.json", failure)
                    raise R3Failure(f"A-domain batch=1 OOM at {item_id}") from error
                except Exception as error:  # noqa: BLE001
                    failure = {
                        "schema_version": 1,
                        "artifact_type": "XH202615_A_DOMAIN_R1_FAILURE_RECEIPT",
                        "status": "NO_GO_TECHNICAL",
                        "created_at": utc_now(),
                        "split": split,
                        "item_id": item_id,
                        "error_type": type(error).__name__,
                        "error_message": str(error),
                        "actual_batch": 1,
                        "dataset_a_audio_access_count": 1,
                        "dataset_a_label_access_count": 0,
                        "new_CER_RR": False,
                        "formal_default_modified": False,
                    }
                    _write_json(_root(spec) / f"A_DOMAIN_R1_{split.upper()}_NO_GO.json", failure)
                    raise
                index_entries[item_id] = _index_entry(row, built)
                _write_progress(paths["checkpoint"], split, len(index_entries), len(rows), started, item_id, device)
            ordered = [index_entries[str(row["item_id"])] for row in rows]
            index_sha = write_jsonl_new(paths["index"], ordered)
            receipt = {
                "schema_version": 1,
                "artifact_type": "XH202615_A_DOMAIN_R1_SEPARATION_RECEIPT",
                "status": R1_SEPARATION_STATUS,
                "created_at": utc_now(),
                "protocol": {"path": str(path), "sha256": spec_sha},
                "freeze_receipt_sha256": sha256_file(_freeze_receipt_path(spec)),
                "split": split,
                "rows": len(ordered),
                "windows": sum(int(row["windows"]) for row in ordered),
                "technical_errors": sum(str(row["technical_status"]) != "ok" for row in ordered),
                "index": {"path": str(paths["index"]), "sha256": index_sha, "rows": len(ordered)},
                "actual_batch": 1,
                "official_file_call": True,
                "device": device,
                "runtime_seconds": time.perf_counter() - started,
                "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / 1048576.0 if torch.cuda.is_available() else 0.0,
                "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / 1048576.0 if torch.cuda.is_available() else 0.0,
                "peak_rss_mb": psutil.Process(os.getpid()).memory_info().rss / 1048576.0,
                "forbidden_field_hits": [],
                "role_key_access": 0,
                "dataset_a_audio_access_count": 1,
                "dataset_a_label_access_count": 0,
                "new_CER_RR": False,
                "evidence_class": "A_ADAPTED_DEVELOPMENT_NOT_B_CLEAN",
                "formal_default_modified": False,
                "protected_files": _protected_hashes(spec),
                "git": git_state(),
            }
            _write_json(target, receipt)
            return receipt
        finally:
            if model is not None:
                del model
            if wrapper is not None:
                del wrapper
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def verify_split(spec: Mapping[str, Any], split: str) -> dict[str, Any]:
    paths = _split_manifest_paths(spec, split)
    target = paths["receipt"]
    if not target.is_file():
        raise R3Failure(f"missing A separation receipt: {split}")
    receipt = _read_json(target)
    if receipt.get("status") != R1_SEPARATION_STATUS:
        raise R3Failure(f"A separation status drift: {split}")
    rows = _manifest_rows(spec, split)
    if int(receipt.get("rows", -1)) != len(rows):
        raise R3Failure(f"A separation count drift: {split}")
    index_info = receipt.get("index", {})
    verify_hash(index_info.get("path", ""), index_info.get("sha256", ""), f"A separation index {split}")
    index_rows = _read_jsonl(index_info["path"])
    if len(index_rows) != len(rows) or int(index_info.get("rows", -1)) != len(rows):
        raise R3Failure(f"A separation index row count drift: {split}")
    expected_ids = [str(row["item_id"]) for row in rows]
    observed_ids = [str(row["item_id"]) for row in index_rows]
    if observed_ids != expected_ids or len(set(observed_ids)) != len(observed_ids):
        raise R3Failure(f"A separation order/identity drift: {split}")
    hits: set[str] = set()
    for row in index_rows:
        hits.update(_forbidden_hits(row))
        verify_hash(row["path"], row["sha256"], f"A separation NPZ {row['item_id']}")
        _validate_row(resolve(row["path"]), str(row["item_id"]), 32000)
    if hits:
        raise R3Failure(f"A separation forbidden fields: {sorted(hits)}")
    if receipt.get("actual_batch") != 1 or receipt.get("official_file_call") is not True:
        raise R3Failure("A separation batch/interface drift")
    _protected_hashes(spec)
    return {"split": split, "status": "A_DOMAIN_R1_SEPARATION_VERIFIED", "rows": len(index_rows), "windows": sum(int(row["windows"]) for row in index_rows), "forbidden_field_hits": [], "dataset_a_label_access_count": 0}


def verify(spec_path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(spec_path)
    freeze = _require_frozen(spec)
    if freeze.get("protocol", {}).get("sha256") != spec_sha:
        raise R3Failure("A-domain freeze protocol drift")
    results = {split: verify_split(spec, split) for split in ("dev", "holdout")}
    return {
        "status": "A_DOMAIN_R1_ALL_SEPARATION_VERIFIED",
        "protocol_sha256": spec_sha,
        "splits": results,
        "total_audio_rows": sum(value["rows"] for value in results.values()),
        "total_windows": sum(value["windows"] for value in results.values()),
        "dataset_a_label_access_count": 0,
        "new_CER_RR": False,
        "formal_default_modified": False,
    }


def status(spec_path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(spec_path)
    result: dict[str, Any] = {"protocol_sha256": spec_sha, "root": str(_root(spec)), "pid": os.getpid()}
    for name, path in (("audit", _root(spec) / "A_DOMAIN_R1_AUDIT_RECEIPT.json"), ("prepare", _prepare_receipt_path(spec)), ("freeze", _freeze_receipt_path(spec)), ("synthetic_smoke", _root(spec) / "A_DOMAIN_R1_SYNTHETIC_SMOKE_RECEIPT.json")):
        result[name] = {"exists": path.is_file(), "sha256": sha256_file(path) if path.is_file() else None}
    for split in ("dev", "holdout"):
        paths = _split_manifest_paths(spec, split)
        progress = _read_json(paths["checkpoint"]) if paths["checkpoint"].is_file() else None
        result[split] = {"receipt_exists": paths["receipt"].is_file(), "receipt_sha256": sha256_file(paths["receipt"]) if paths["receipt"].is_file() else None, "progress": progress, "npz_count": len(list(paths["raw"].glob("*.npz"))) if paths["raw"].is_dir() else 0}
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("audit", "prepare", "freeze", "synthetic-smoke", "smoke", "run", "verify", "status"))
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    parser.add_argument("--split", choices=("dev", "holdout", "all"), default="dev")
    parser.add_argument("--count", type=int, default=None)
    args = parser.parse_args(argv)
    if args.command == "audit":
        result = audit(args.spec)
    elif args.command == "prepare":
        result = prepare(args.spec)
    elif args.command == "freeze":
        result = freeze(args.spec)
    elif args.command == "synthetic-smoke":
        result = synthetic_smoke(args.spec)
    elif args.command == "smoke":
        result = smoke(args.spec, "dev" if args.split == "all" else args.split, args.count)
    elif args.command == "run":
        if args.split == "all":
            result = {split: run_split(args.spec, split) for split in ("dev", "holdout")}
        else:
            result = run_split(args.spec, args.split)
    elif args.command == "verify":
        result = verify(args.spec)
    else:
        result = status(args.spec)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
