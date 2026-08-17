"""V41c: single-candidate Dataset-A shadow using the externally frozen V41b tracker.

The runner never reads the Dataset-A evaluation key before sealing all 1,838
predictions.  It reuses the label-free V30 command-separation cache for the 753
V5-rejected rows, rebuilds the V41b wake-enrollment path, applies the frozen
V41b head without threshold search, and evaluates exactly once afterwards.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import pickle
import random
import re
import subprocess
import tempfile
import time
import uuid
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import soundfile as sf

from . import v41b_chinese_enrollment_tracker as core
from .metrics import cer_counts, normalize_text


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = ROOT / "configs" / "v41c_frozen_tracker_a_shadow.json"
PROTOCOL_ID = "XH-202615-V41c-Frozen-tracker-A-shadow-v1"
FORBIDDEN_NEUTRAL_FIELDS = {
    "split",
    "reference",
    "reference_text",
    "label",
    "cer",
    "condition",
    "target_present",
    "speaker_id",
}


class V41cFailure(RuntimeError):
    pass


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def sha256_file(path: Path, block_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def atomic_json_new(path: Path, value: Any) -> None:
    core.atomic_json_new(path, value)


def atomic_jsonl_new(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    core.atomic_jsonl_new(path, rows)


def atomic_npz_new(path: Path, **arrays: Any) -> None:
    core.atomic_npz_new(path, **arrays)


def output_root(cfg: dict[str, Any]) -> Path:
    path = resolve(cfg["output"]["root"])
    path.mkdir(parents=True, exist_ok=True)
    return path


def git_state() -> dict[str, Any]:
    return core.git_state()


def require_hash(path: Path, expected: str, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    actual = sha256_file(path)
    if actual != str(expected).upper():
        raise V41cFailure(f"{label} hash drift: {actual} != {expected}: {path}")


def protected_hashes(cfg: dict[str, Any]) -> dict[str, str]:
    actual = {relative: sha256_file(resolve(relative)) for relative in cfg["protected_files"]}
    expected = {relative: str(value).upper() for relative, value in cfg["protected_files"].items()}
    if actual != expected:
        raise V41cFailure(f"protected file hash drift: {actual}")
    return actual


def load_protocol(path: Path) -> dict[str, Any]:
    cfg = read_json(path.resolve())
    if cfg.get("protocol_id") != PROTOCOL_ID:
        raise V41cFailure("unexpected V41c protocol id")
    if int(cfg["candidate"]["count"]) != 1 or bool(cfg["candidate"]["threshold_mutable"]):
        raise V41cFailure("V41c must remain one frozen candidate")
    if bool(cfg["candidate"]["dataset_a_model_selection"]):
        raise V41cFailure("Dataset A model selection is forbidden")
    return cfg


def receipt_base(cfg: dict[str, Any], protocol_path: Path) -> dict[str, Any]:
    return {
        "protocol_id": PROTOCOL_ID,
        "protocol_sha256": sha256_file(protocol_path.resolve()),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "protected_files": protected_hashes(cfg),
        "formal_default_modified": False,
        "git": git_state(),
    }


def verify(protocol_path: Path) -> dict[str, Any]:
    cfg = load_protocol(protocol_path)
    inputs = cfg["inputs"]
    frozen = cfg["frozen_v41b"]
    models = cfg["models"]
    pairs = [
        (inputs["paired_manifest"], inputs["paired_manifest_sha256"], "paired manifest"),
        (inputs["v5_neutral"], inputs["v5_neutral_sha256"], "V5 neutral"),
        (inputs["neutral_input_manifest"], inputs["neutral_input_manifest_sha256"], "neutral input"),
        (inputs["firered_raw"], inputs["firered_raw_sha256"], "FireRed raw"),
        (inputs["firered_receipt"], inputs["firered_receipt_sha256"], "FireRed receipt"),
        (
            inputs["v30_command_separation_protocol"],
            inputs["v30_command_separation_protocol_sha256"],
            "V30 separation protocol",
        ),
        (
            inputs["v30_command_separation_receipt"],
            inputs["v30_command_separation_receipt_sha256"],
            "V30 separation receipt",
        ),
        (frozen["protocol"], frozen["protocol_sha256"], "V41b protocol"),
        (frozen["head_freeze_receipt"], frozen["head_freeze_receipt_sha256"], "V41b freeze receipt"),
        (frozen["head"], frozen["head_sha256"], "V41b frozen head"),
        (
            frozen["virgin_evaluation_receipt"],
            frozen["virgin_evaluation_receipt_sha256"],
            "V41b virgin evaluation",
        ),
        (models["mossformer_checkpoint"], models["mossformer_checkpoint_sha256"], "MossFormer checkpoint"),
        (models["eres_checkpoint"], models["eres_checkpoint_sha256"], "ERes checkpoint"),
        (models["campp_checkpoint"], models["campp_checkpoint_sha256"], "CAM++ checkpoint"),
    ]
    for value, expected, label in pairs:
        require_hash(resolve(value), expected, label)
    evaluation = read_json(resolve(frozen["virgin_evaluation_receipt"]))
    metrics = evaluation["metrics"]
    if not bool(evaluation.get("diagnostic_gate_pass")):
        raise V41cFailure("frozen V41b virgin gate did not pass")
    if abs(float(metrics["threshold"]) - float(frozen["threshold"])) > 1e-12:
        raise V41cFailure("frozen threshold drift")
    if float(metrics["target_recall"]) < 0.99 or float(metrics["fpr"]) > 0.01:
        raise V41cFailure("V41b external evidence no longer meets V41c preregistration")
    freeze = read_json(resolve(frozen["head_freeze_receipt"]))
    if sha256_file(Path(str(freeze["head"]["path"]))) != str(freeze["head"]["sha256"]):
        raise V41cFailure("V41b head receipt does not bind the current head")
    payload = {
        "schema_version": 1,
        "artifact_type": "V41C_PROTOCOL_VERIFICATION",
        "status": "V41C_PROTOCOL_VERIFIED_BEFORE_A_FEATURE_INFERENCE",
        "frozen_threshold": float(frozen["threshold"]),
        "v41b_virgin_metrics": metrics,
        "dataset_a_label_access": 0,
        **receipt_base(cfg, protocol_path),
    }
    return payload


def _v30_separation_rows(cfg: dict[str, Any], *, verify_shards: bool) -> tuple[list[str], list[Path]]:
    receipt_path = resolve(cfg["inputs"]["v30_command_separation_receipt"])
    receipt = read_json(receipt_path)
    if receipt.get("status") != "COMPLETE" or int(receipt.get("dataset_a_label_joins", -1)) != 0:
        raise V41cFailure("V30 separation cache is not a complete label-free artifact")
    paths = [Path(str(item["path"])) for item in receipt["shards"]]
    if verify_shards:
        for path, item in zip(paths, receipt["shards"], strict=True):
            require_hash(path, item["sha256"], "V30 separation shard")
    ids: list[str] = []
    for path in paths:
        with np.load(path, allow_pickle=False) as payload:
            ids.extend(payload["row_ids"].astype(str).tolist())
            if payload["tracks"].shape[1:] != (3, 2, int(cfg["audio"]["chunk_samples"])):
                raise V41cFailure(f"V30 separation shape drift: {path}")
    return ids, paths


def prepare(protocol_path: Path) -> dict[str, Any]:
    cfg = load_protocol(protocol_path)
    root = output_root(cfg)
    receipt_path = root / "V41C_PREPARE_RECEIPT.json"
    if receipt_path.exists():
        return read_json(receipt_path)
    verify(protocol_path)
    inputs = cfg["inputs"]
    paired = read_jsonl(resolve(inputs["paired_manifest"]))
    v5 = read_jsonl(resolve(inputs["v5_neutral"]))
    neutral = read_jsonl(resolve(inputs["neutral_input_manifest"]))
    firered = read_jsonl(resolve(inputs["firered_raw"]))
    expected = int(inputs["expected_rows"])
    if not all(len(rows) == expected for rows in (paired, v5, neutral, firered)):
        raise V41cFailure("full A neutral input row count drift")
    row_ids = [f"row_{index:08d}" for index in range(expected)]
    if [str(row["row_id"]) for row in paired] != row_ids:
        raise V41cFailure("paired manifest order drift")
    if [str(row["row_id"]) for row in v5] != row_ids or [str(row["row_id"]) for row in firered] != row_ids:
        raise V41cFailure("neutral prediction order drift")
    pair_root = resolve(inputs["paired_audio_root"])
    neutral_audio_root = resolve(inputs["neutral_input_audio_root"])
    neutral_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for source in neutral:
        source_wake = (neutral_audio_root / str(source["唤醒音频"])).resolve()
        source_command = (neutral_audio_root / str(source["识别音频"])).resolve()
        wake_hash = sha256_file(source_wake)
        command_hash = sha256_file(source_command)
        key = (wake_hash, command_hash)
        if key in neutral_lookup:
            raise V41cFailure(f"neutral input contains a duplicate audio pair: {key}")
        neutral_lookup[key] = {
            "original_id": source["id"],
            "wake_text": str(source["唤醒文本"]),
            "wake_audio": str(source_wake),
            "command_audio": str(source_command),
        }
    if len(neutral_lookup) != expected:
        raise V41cFailure("neutral audio-pair lookup coverage drift")
    rejected: list[dict[str, Any]] = []
    wakes: dict[str, dict[str, Any]] = {}
    candidates: list[dict[str, Any]] = []
    for index, row_id in enumerate(row_ids):
        pair = paired[index]
        base = v5[index]
        fire = firered[index]
        wake_audio = (pair_root / str(pair["wake_audio_path"])).resolve()
        command_audio = (pair_root / str(pair["command_audio_path"])).resolve()
        pair_key = (str(pair["wake_sha256"]), str(pair["command_sha256"]))
        if pair_key not in neutral_lookup:
            raise V41cFailure(f"paired manifest row is absent from neutral input: {row_id}")
        source = neutral_lookup[pair_key]
        wake_text = str(source["wake_text"])
        for path, expected_hash, label in (
            (wake_audio, pair["wake_sha256"], "paired wake"),
            (command_audio, pair["command_sha256"], "paired command"),
        ):
            require_hash(path, str(expected_hash), label)
        candidates.append(
            {
                "row_id": row_id,
                "original_id": source["original_id"],
                "v5_rejected": bool(base["v5_rejected"]),
                "v5_text": str(base.get("v5_text", "")),
                "firered_status": str(fire.get("status", "")),
                "firered_text": str(fire.get("text", "")),
            }
        )
        if not bool(base["v5_rejected"]):
            continue
        wake_key = hashlib.sha256(
            (str(wake_audio) + "\0" + str(pair["wake_sha256"]) + "\0" + wake_text).encode("utf-8")
        ).hexdigest()[:24]
        wake_id = f"v41c_wake_{wake_key}"
        wakes.setdefault(
            wake_id,
            {
                "wake_id": wake_id,
                "wake_audio": str(wake_audio),
                "wake_audio_sha256": str(pair["wake_sha256"]),
                "wake_text": wake_text,
            },
        )
        rejected.append(
            {
                "row_id": row_id,
                "wake_id": wake_id,
                "wake_audio": str(wake_audio),
                "wake_audio_sha256": str(pair["wake_sha256"]),
                "wake_text": wake_text,
                "command_audio": str(command_audio),
                "command_audio_sha256": str(pair["command_sha256"]),
            }
        )
    expected_rejected = int(inputs["expected_v5_rejected_rows"])
    if len(rejected) != expected_rejected:
        raise V41cFailure(f"unexpected V5 rejected rows: {len(rejected)}")
    cached_ids, cached_paths = _v30_separation_rows(cfg, verify_shards=True)
    if cached_ids != [row["row_id"] for row in rejected]:
        raise V41cFailure("V30 separation cache does not exactly match the V5-rejected rows")
    forbidden_hits = sorted(
        {key for row in [*rejected, *wakes.values(), *candidates] for key in row if key in FORBIDDEN_NEUTRAL_FIELDS}
    )
    if forbidden_hits:
        raise V41cFailure(f"forbidden pre-seal fields: {forbidden_hits}")
    rejected_path = root / "a_rejected_neutral_manifest.jsonl"
    wake_path = root / "a_rejected_wakes.jsonl"
    candidates_path = root / "a_full_neutral_candidates.jsonl"
    atomic_jsonl_new(rejected_path, rejected)
    atomic_jsonl_new(wake_path, sorted(wakes.values(), key=lambda row: row["wake_id"]))
    atomic_jsonl_new(candidates_path, candidates)
    receipt = {
        "schema_version": 1,
        "artifact_type": "V41C_A_NEUTRAL_PREPARE_RECEIPT",
        "status": "V41C_A_NEUTRAL_INPUTS_FROZEN_BEFORE_FEATURE_INFERENCE",
        "rows": expected,
        "v5_rejected_rows": len(rejected),
        "unique_wakes": len(wakes),
        "v30_command_separation_shards": len(cached_paths),
        "forbidden_field_hits": forbidden_hits,
        "artifacts": {
            "rejected_manifest": {"path": str(rejected_path), "sha256": sha256_file(rejected_path)},
            "wake_manifest": {"path": str(wake_path), "sha256": sha256_file(wake_path)},
            "full_candidates": {"path": str(candidates_path), "sha256": sha256_file(candidates_path)},
        },
        "dataset_a_audio_access": 1,
        "dataset_a_label_access": 0,
        "evaluation_key_read": False,
        **receipt_base(cfg, protocol_path),
    }
    atomic_json_new(receipt_path, receipt)
    return receipt


def _rejected_rows(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    path = output_root(cfg) / "a_rejected_neutral_manifest.jsonl"
    if not path.is_file():
        raise V41cFailure("V41c prepare is required")
    return read_jsonl(path)


def _wake_rows(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    path = output_root(cfg) / "a_rejected_wakes.jsonl"
    if not path.is_file():
        raise V41cFailure("V41c prepare is required")
    return read_jsonl(path)


def wake_separate(protocol_path: Path) -> dict[str, Any]:
    cfg = load_protocol(protocol_path)
    root = output_root(cfg)
    stage = root / "wake"
    receipt_path = stage / "SEPARATION_RECEIPT.json"
    if receipt_path.exists():
        return read_json(receipt_path)
    rows = _wake_rows(cfg)
    audio_cfg = cfg["audio"]
    sample_rate = int(audio_cfg["sample_rate_hz"])
    canonical_samples = int(round(float(audio_cfg["canonical_seconds"]) * sample_rate))
    chunk_samples = int(audio_cfg["chunk_samples"])
    starts = list(map(int, audio_cfg["chunk_start_samples"]))
    shard_rows = int(audio_cfg["shard_rows"])
    shard_dir = stage / "separation_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    import psutil
    import torch
    from src.v30_waketrack_p0h_raw_chunk_identity import load_separator_model

    if not torch.cuda.is_available():
        raise V41cFailure("V41c wake separation requires CUDA")
    usage: Counter[int] = Counter()
    started = time.perf_counter()
    with core.writer_lock(root / "WRITER_WAKE_SEPARATE.lock", "v41c-wake-separate"):
        wrapper, model = load_separator_model(resolve(cfg["models"]["clearvoice_runtime"]))
        torch.cuda.reset_peak_memory_stats()
        for offset in range(0, len(rows), shard_rows):
            end = min(offset + shard_rows, len(rows))
            path = shard_dir / f"{offset:05d}_{end - 1:05d}.npz"
            ids = [str(row["wake_id"]) for row in rows[offset:end]]
            if path.exists():
                with np.load(path, allow_pickle=False) as prior:
                    if prior["ids"].astype(str).tolist() != ids:
                        raise V41cFailure(f"wake separation shard ID drift: {path}")
                continue
            audio = np.stack(
                [core.load_audio(Path(str(row["wake_audio"])), sample_rate, canonical_samples) for row in rows[offset:end]]
            ).astype(np.float32)
            chunks = np.stack([wave[start : start + chunk_samples] for wave in audio for start in starts]).astype(
                np.float32
            )
            tracks, used = core._separator_batches(model, chunks, int(cfg["models"]["separation_batch_size"]))
            usage.update(used)
            atomic_npz_new(
                path,
                ids=np.asarray(ids),
                starts=np.asarray(starts, dtype=np.int32),
                tracks=tracks.reshape(len(ids), len(starts), 2, chunk_samples).astype(np.float32),
            )
            print(f"V41c A wake separation {end}/{len(rows)}", flush=True)
        del model, wrapper
        gc.collect()
        torch.cuda.empty_cache()
        paths = sorted(shard_dir.glob("*.npz"))
        covered: list[str] = []
        for path in paths:
            with np.load(path, allow_pickle=False) as payload:
                covered.extend(payload["ids"].astype(str).tolist())
        if covered != [str(row["wake_id"]) for row in rows]:
            raise V41cFailure("wake separation coverage mismatch")
        receipt = {
            "schema_version": 1,
            "artifact_type": "V41C_WAKE_SEPARATION_RECEIPT",
            "status": "COMPLETE",
            "rows": len(rows),
            "shards": [{"path": str(path), "sha256": sha256_file(path)} for path in paths],
            "microbatches": {str(key): value for key, value in sorted(usage.items())},
            "runtime_seconds": time.perf_counter() - started,
            "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / 1048576,
            "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / 1048576,
            "rss_mb": psutil.Process().memory_info().rss / 1048576,
            "dataset_a_audio_access": 1,
            "dataset_a_label_access": 0,
            **receipt_base(cfg, protocol_path),
        }
        atomic_json_new(receipt_path, receipt)
        return receipt


def wake_reconstruct(protocol_path: Path) -> dict[str, Any]:
    cfg = load_protocol(protocol_path)
    root = output_root(cfg)
    stage = root / "wake"
    separation_receipt = stage / "SEPARATION_RECEIPT.json"
    if not separation_receipt.is_file():
        raise V41cFailure("wake separation is incomplete")
    receipt_path = stage / "RECONSTRUCTION_RECEIPT.json"
    if receipt_path.exists():
        return read_json(receipt_path)
    starts = list(map(int, cfg["audio"]["chunk_start_samples"]))
    sample_rate = int(cfg["audio"]["sample_rate_hz"])
    canonical_samples = int(round(float(cfg["audio"]["canonical_seconds"]) * sample_rate))
    peak_limit = float(cfg["audio"]["peak_limit"])
    output_dir = stage / "reconstructed_tracks"
    output: list[dict[str, Any]] = []
    started = time.perf_counter()
    with core.writer_lock(root / "WRITER_WAKE_RECONSTRUCT.lock", "v41c-wake-reconstruct"):
        for path in sorted((stage / "separation_shards").glob("*.npz")):
            with np.load(path, allow_pickle=False) as payload:
                ids = payload["ids"].astype(str)
                tracks = payload["tracks"].astype(np.float32)
            for wake_id, row_tracks in zip(ids, tracks, strict=True):
                directory = output_dir / wake_id
                paths = [directory / "track_0.wav", directory / "track_1.wav"]
                reconstructed, orders, matrices = core.overlap_add_physical_tracks(
                    row_tracks, starts, canonical_samples, peak_limit
                )
                directory.mkdir(parents=True, exist_ok=True)
                for index, destination in enumerate(paths):
                    if not destination.is_file():
                        temporary = destination.with_name(destination.name + f".tmp.{os.getpid()}.wav")
                        sf.write(temporary, reconstructed[index], sample_rate, subtype="PCM_16")
                        os.replace(temporary, destination)
                output.append(
                    {
                        "wake_id": wake_id,
                        "track_0": str(paths[0]),
                        "track_0_sha256": sha256_file(paths[0]),
                        "track_1": str(paths[1]),
                        "track_1_sha256": sha256_file(paths[1]),
                        "anonymous_track_orders": orders.tolist(),
                        "continuity": matrices.tolist(),
                    }
                )
        if len(output) != len(_wake_rows(cfg)):
            raise V41cFailure("wake reconstruction coverage mismatch")
        manifest = stage / "reconstructed_wakes.jsonl"
        atomic_jsonl_new(manifest, output)
        receipt = {
            "schema_version": 1,
            "artifact_type": "V41C_WAKE_RECONSTRUCTION_RECEIPT",
            "status": "COMPLETE",
            "rows": len(output),
            "manifest": {"path": str(manifest), "sha256": sha256_file(manifest)},
            "separation_receipt_sha256": sha256_file(separation_receipt),
            "runtime_seconds": time.perf_counter() - started,
            "dataset_a_audio_access": 1,
            "dataset_a_label_access": 0,
            **receipt_base(cfg, protocol_path),
        }
        atomic_json_new(receipt_path, receipt)
        return receipt


def _git_commit(path: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def wake_asr(protocol_path: Path) -> dict[str, Any]:
    cfg = load_protocol(protocol_path)
    root = output_root(cfg)
    stage = root / "wake"
    reconstruction_receipt = stage / "RECONSTRUCTION_RECEIPT.json"
    if not reconstruction_receipt.is_file():
        raise V41cFailure("wake reconstruction is incomplete")
    receipt_path = stage / "WAKE_TRACK_ASR_RECEIPT.json"
    if receipt_path.exists():
        return read_json(receipt_path)
    import psutil
    import torch
    from src.v30_waketrack_p0l_separated_asr import prepare_firered, transcribe_batch

    models = cfg["models"]
    code_root = resolve(models["firered_code_root"])
    model_root = resolve(models["firered_model_root"])
    if _git_commit(code_root) not in (None, models["firered_code_commit"]):
        raise V41cFailure("FireRed code commit drift")
    if _git_commit(model_root) not in (None, models["firered_model_commit"]):
        raise V41cFailure("FireRed model commit drift")
    prepare_firered(code_root)
    from fireredasr2.asr import FireRedAsr2, FireRedAsr2Config

    reconstructed = read_jsonl(stage / "reconstructed_wakes.jsonl")
    ids = [f"{row['wake_id']}::{track}" for row in reconstructed for track in range(2)]
    paths = [str(row[f"track_{track}"]) for row in reconstructed for track in range(2)]
    batch_sizes = [int(models["firered_preferred_batch_size"]), *map(int, models["firered_fallback_batch_sizes"])]
    batch_sizes = list(dict.fromkeys(batch_sizes))
    with core.writer_lock(root / "WRITER_WAKE_ASR.lock", "v41c-wake-asr"):
        torch.manual_seed(20260820)
        torch.cuda.manual_seed_all(20260820)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        load_started = time.perf_counter()
        model = FireRedAsr2.from_pretrained("aed", str(model_root), FireRedAsr2Config(**models["firered_decode"]))
        torch.cuda.synchronize()
        load_seconds = time.perf_counter() - load_started
        smoke = model.transcribe(["v41c_warmup"], [str(resolve(models["firered_smoke_wav"]))])
        if not smoke or str(smoke[0].get("text", "")) != "你好世界":
            raise V41cFailure(f"FireRed smoke mismatch: {smoke}")
        started = time.perf_counter()
        raw: dict[str, str] = {}
        usage: Counter[int] = Counter()
        torch.cuda.reset_peak_memory_stats()
        block = max(batch_sizes) * 8
        for offset in range(0, len(ids), block):
            current_ids = ids[offset : offset + block]
            values, used = transcribe_batch(model, current_ids, paths[offset : offset + block], batch_sizes)
            usage.update(used)
            raw.update((item_id, str(value.get("text", ""))) for item_id, value in zip(current_ids, values, strict=True))
            print(f"V41c A wake FireRed {min(offset + block, len(ids))}/{len(ids)}", flush=True)
        output = [
            {
                "wake_id": str(row["wake_id"]),
                "track_0_text": raw[f"{row['wake_id']}::0"],
                "track_1_text": raw[f"{row['wake_id']}::1"],
            }
            for row in reconstructed
        ]
        output_path = stage / "wake_track_asr.jsonl"
        atomic_jsonl_new(output_path, output)
        receipt = {
            "schema_version": 1,
            "artifact_type": "V41C_WAKE_TRACK_ASR_RECEIPT",
            "status": "COMPLETE",
            "rows": len(output),
            "track_transcriptions": len(ids),
            "output": {"path": str(output_path), "sha256": sha256_file(output_path)},
            "reconstruction_receipt_sha256": sha256_file(reconstruction_receipt),
            "load_seconds": load_seconds,
            "runtime_seconds": time.perf_counter() - started,
            "batch_usage": {str(key): value for key, value in sorted(usage.items())},
            "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / 1048576,
            "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / 1048576,
            "rss_mb": psutil.Process().memory_info().rss / 1048576,
            "dataset_a_audio_access": 1,
            "dataset_a_label_access": 0,
            **receipt_base(cfg, protocol_path),
        }
        atomic_json_new(receipt_path, receipt)
        del model
        gc.collect()
        torch.cuda.empty_cache()
        return receipt


def score_wakes(protocol_path: Path, backbone: str) -> dict[str, Any]:
    cfg = load_protocol(protocol_path)
    root = output_root(cfg)
    stage = root / "wake"
    if not (stage / "WAKE_TRACK_ASR_RECEIPT.json").is_file():
        raise V41cFailure("wake ASR is incomplete")
    receipt_path = stage / f"{backbone.upper()}_WAKE_EMBEDDING_RECEIPT.json"
    if receipt_path.exists():
        return read_json(receipt_path)
    import psutil
    import torch
    from src.batched_speaker import FunASRBatchSpeakerScorer
    from src.v30_waketrack_p0c_campp_temporal import embed_paths_true_batch

    rows = _wake_rows(cfg)
    reconstructed = {str(row["wake_id"]): row for row in read_jsonl(stage / "reconstructed_wakes.jsonl")}
    asr = {str(row["wake_id"]): row for row in read_jsonl(stage / "wake_track_asr.jsonl")}
    ids = [str(row["wake_id"]) for row in rows]
    raw_paths = [Path(str(row["wake_audio"])) for row in rows]
    track_paths = [Path(str(reconstructed[wake_id][f"track_{track}"])) for wake_id in ids for track in range(2)]
    model_key = "eres_model" if backbone == "eres" else "campp_model"
    batch_key = "eres_batch_size" if backbone == "eres" else "campp_batch_size"
    with core.writer_lock(root / f"WRITER_{backbone.upper()}_WAKE_SCORE.lock", f"v41c-{backbone}-wake"):
        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        scorer = FunASRBatchSpeakerScorer(model=cfg["models"][model_key], device="cuda", batch_input=True)
        batch = int(cfg["models"][batch_key])
        embedded: dict[str, np.ndarray] = {}
        all_paths = raw_paths + track_paths
        block = max(batch, 256)
        for offset in range(0, len(all_paths), block):
            current = all_paths[offset : offset + block]
            embedded.update(embed_paths_true_batch(scorer, current, batch))
            print(f"V41c A {backbone} wake embeddings {min(offset + block, len(all_paths))}/{len(all_paths)}", flush=True)
        raw_matrix = core._embedding_matrix(embedded, raw_paths)
        track_matrix = core._embedding_matrix(embedded, track_paths).reshape(len(ids), 2, -1)
        content = np.asarray(
            [
                [
                    core.normalized_text_similarity(str(row["wake_text"]), str(asr[row["wake_id"]]["track_0_text"])),
                    core.normalized_text_similarity(str(row["wake_text"]), str(asr[row["wake_id"]]["track_1_text"])),
                ]
                for row in rows
            ],
            dtype=np.float32,
        )
        selected = content.argmax(axis=1).astype(np.int8)
        margins = np.abs(content[:, 0] - content[:, 1]).astype(np.float32)
        output_path = stage / f"{backbone}_wake_embeddings.npz"
        atomic_npz_new(
            output_path,
            wake_ids=np.asarray(ids),
            wake_audio_keys=np.asarray([str(path.resolve()) for path in raw_paths]),
            raw_embeddings=raw_matrix,
            track_embeddings=track_matrix,
            content_similarity=content,
            content_selected_track=selected,
            content_margin=margins,
            raw_track_similarity=np.einsum("rtd,rd->rt", track_matrix, raw_matrix).astype(np.float32),
        )
        del scorer
        gc.collect()
        torch.cuda.empty_cache()
        receipt = {
            "schema_version": 1,
            "artifact_type": "V41C_WAKE_EMBEDDING_RECEIPT",
            "status": "COMPLETE",
            "backbone": backbone,
            "rows": len(ids),
            "embedding_dimension": int(raw_matrix.shape[1]),
            "content_selected_track_counts": dict(Counter(map(str, selected.tolist()))),
            "output": {"path": str(output_path), "sha256": sha256_file(output_path)},
            "runtime_seconds": time.perf_counter() - started,
            "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / 1048576,
            "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / 1048576,
            "rss_mb": psutil.Process().memory_info().rss / 1048576,
            "dataset_a_audio_access": 1,
            "dataset_a_label_access": 0,
            **receipt_base(cfg, protocol_path),
        }
        atomic_json_new(receipt_path, receipt)
        return receipt


def score_commands(protocol_path: Path, backbone: str) -> dict[str, Any]:
    cfg = load_protocol(protocol_path)
    root = output_root(cfg)
    stage = root / "command"
    wake_embedding_path = root / "wake" / f"{backbone}_wake_embeddings.npz"
    if not wake_embedding_path.is_file():
        raise V41cFailure(f"{backbone} wake embeddings are incomplete")
    receipt_path = stage / f"{backbone.upper()}_COMMAND_SCORE_RECEIPT.json"
    if receipt_path.exists():
        return read_json(receipt_path)
    import psutil
    import torch
    from src.batched_speaker import FunASRBatchSpeakerScorer
    from src.v30_waketrack_p0c_campp_temporal import embed_paths_true_batch
    from src.v41_enrollment_anchored_tracker import overlap_continuity

    rows = _rejected_rows(cfg)
    row_by_id = {str(row["row_id"]): row for row in rows}
    wake_embeddings = core._load_wake_embedding_map(wake_embedding_path)
    _, separation_paths = _v30_separation_rows(cfg, verify_shards=True)
    output_dir = stage / f"{backbone}_score_shards"
    output_dir.mkdir(parents=True, exist_ok=True)
    model_key = "eres_model" if backbone == "eres" else "campp_model"
    batch_key = "eres_batch_size" if backbone == "eres" else "campp_batch_size"
    batch = int(cfg["models"][batch_key])
    sample_rate = int(cfg["audio"]["sample_rate_hz"])
    starts = list(map(int, cfg["audio"]["chunk_start_samples"]))
    with core.writer_lock(root / f"WRITER_{backbone.upper()}_COMMAND_SCORE.lock", f"v41c-{backbone}-command"):
        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        scorer = FunASRBatchSpeakerScorer(model=cfg["models"][model_key], device="cuda", batch_input=True)
        completed = 0
        for separation_path in separation_paths:
            destination = output_dir / separation_path.name
            with np.load(separation_path, allow_pickle=False) as payload:
                ids = payload["row_ids"].astype(str)
                tracks = payload["tracks"].astype(np.float32)
            if destination.exists():
                with np.load(destination, allow_pickle=False) as prior:
                    if prior["ids"].astype(str).tolist() != ids.tolist():
                        raise V41cFailure(f"existing score shard ID drift: {destination}")
                completed += len(ids)
                continue
            current_rows = [row_by_id[row_id] for row_id in ids]
            wake_values = []
            for row in current_rows:
                key = str(Path(str(row["wake_audio"])).resolve())
                if key not in wake_embeddings:
                    raise V41cFailure(f"missing wake embedding: {key}")
                wake_values.append(wake_embeddings[key])
            raw_paths = [Path(str(row["command_audio"])) for row in current_rows]
            stage.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=f"v41c_{backbone}_", dir=stage) as temporary_name:
                temporary = Path(temporary_name)
                track_paths: list[Path] = []
                for row_index in range(len(ids)):
                    for window in range(tracks.shape[1]):
                        for track in range(2):
                            path = temporary / f"{row_index:03d}_{window}_{track}.wav"
                            sf.write(path, tracks[row_index, window, track], sample_rate, subtype="PCM_16")
                            track_paths.append(path)
                embedded: dict[str, np.ndarray] = {}
                all_paths = raw_paths + track_paths
                block = max(batch, 256)
                for offset in range(0, len(all_paths), block):
                    current = all_paths[offset : offset + block]
                    embedded.update(embed_paths_true_batch(scorer, current, batch))
                raw_matrix = core._embedding_matrix(embedded, raw_paths)
                track_matrix = core._embedding_matrix(embedded, track_paths).reshape(len(ids), tracks.shape[1], 2, -1)
            wake_raw = np.stack([np.asarray(value["raw"], dtype=np.float32) for value in wake_values])
            wake_tracks = np.stack([np.asarray(value["tracks"], dtype=np.float32) for value in wake_values])
            content = np.stack([np.asarray(value["content"], dtype=np.float32) for value in wake_values])
            selected = np.asarray([int(value["selected"]) for value in wake_values], dtype=np.int8)
            margin = np.asarray([float(value["margin"]) for value in wake_values], dtype=np.float32)
            atomic_npz_new(
                destination,
                ids=ids,
                raw_to_raw=np.einsum("rd,rd->r", raw_matrix, wake_raw).astype(np.float32),
                raw_to_wake_tracks=np.einsum("rd,rtd->rt", raw_matrix, wake_tracks).astype(np.float32),
                tracks_to_raw=np.einsum("rctd,rd->rct", track_matrix, wake_raw).astype(np.float32),
                tracks_to_wake_tracks=np.einsum("rctd,rkd->rctk", track_matrix, wake_tracks).astype(np.float32),
                wake_content_similarity=content,
                wake_content_selected_track=selected,
                wake_content_margin=margin,
                activity=np.sqrt(np.mean(tracks * tracks, axis=-1) + 1e-12).astype(np.float32),
                continuity=np.stack([overlap_continuity(value, starts) for value in tracks]).astype(np.float32),
            )
            completed += len(ids)
            print(f"V41c A {backbone} command scores {completed}/{len(rows)}", flush=True)
        del scorer
        gc.collect()
        torch.cuda.empty_cache()
        paths = sorted(output_dir.glob("*.npz"))
        covered: list[str] = []
        for path in paths:
            with np.load(path, allow_pickle=False) as payload:
                covered.extend(payload["ids"].astype(str).tolist())
        if covered != [str(row["row_id"]) for row in rows]:
            raise V41cFailure(f"{backbone} command-score coverage mismatch")
        receipt = {
            "schema_version": 1,
            "artifact_type": "V41C_COMMAND_SCORE_RECEIPT",
            "status": "COMPLETE",
            "backbone": backbone,
            "rows": len(rows),
            "shards": [{"path": str(path), "sha256": sha256_file(path)} for path in paths],
            "v30_separation_receipt_sha256": sha256_file(resolve(cfg["inputs"]["v30_command_separation_receipt"])),
            "wake_embedding_sha256": sha256_file(wake_embedding_path),
            "runtime_seconds": time.perf_counter() - started,
            "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / 1048576,
            "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / 1048576,
            "rss_mb": psutil.Process().memory_info().rss / 1048576,
            "dataset_a_audio_access": 1,
            "dataset_a_label_access": 0,
            **receipt_base(cfg, protocol_path),
        }
        atomic_json_new(receipt_path, receipt)
        return receipt


def features(protocol_path: Path) -> dict[str, Any]:
    cfg = load_protocol(protocol_path)
    root = output_root(cfg)
    stage = root / "command"
    receipts = [stage / f"{name.upper()}_COMMAND_SCORE_RECEIPT.json" for name in ("eres", "campp")]
    if not all(path.is_file() for path in receipts):
        raise V41cFailure("dual-backbone command scores are incomplete")
    receipt_path = stage / "FEATURE_RECEIPT.json"
    if receipt_path.exists():
        return read_json(receipt_path)
    started = time.perf_counter()
    ids: list[str] = []
    rows: list[dict[str, float]] = []
    diagnostics: list[dict[str, Any]] = []
    eres_paths = sorted((stage / "eres_score_shards").glob("*.npz"))
    campp_paths = sorted((stage / "campp_score_shards").glob("*.npz"))
    if [path.name for path in eres_paths] != [path.name for path in campp_paths]:
        raise V41cFailure("dual-backbone score shard names differ")
    for eres_path, campp_path in zip(eres_paths, campp_paths, strict=True):
        with np.load(eres_path, allow_pickle=False) as eres, np.load(campp_path, allow_pickle=False) as campp:
            shard_ids = eres["ids"].astype(str)
            if shard_ids.tolist() != campp["ids"].astype(str).tolist():
                raise V41cFailure(f"dual-backbone row mismatch: {eres_path.name}")
            for index, row_id in enumerate(shard_ids):
                value, detail = core.v41b_feature_row(
                    core._row_from_score_payload(eres, index), core._row_from_score_payload(campp, index), cfg
                )
                ids.append(row_id)
                rows.append(value)
                diagnostics.append({"row_id": row_id, **detail})
    expected_ids = [str(row["row_id"]) for row in _rejected_rows(cfg)]
    if ids != expected_ids:
        raise V41cFailure("V41c feature coverage mismatch")
    names = sorted(rows[0])
    matrix = np.asarray([[row[name] for name in names] for row in rows], dtype=np.float32)
    if not np.isfinite(matrix).all() or any(sorted(row) != names for row in rows):
        raise V41cFailure("V41c feature schema or finite-value failure")
    feature_path = stage / "v41c_features.npz"
    diagnostic_path = stage / "v41c_neutral_diagnostics.jsonl"
    atomic_npz_new(feature_path, ids=np.asarray(ids), feature_names=np.asarray(names), features=matrix)
    atomic_jsonl_new(diagnostic_path, diagnostics)
    receipt = {
        "schema_version": 1,
        "artifact_type": "V41C_FEATURE_RECEIPT",
        "status": "COMPLETE",
        "rows": len(ids),
        "feature_dimension": len(names),
        "features": {"path": str(feature_path), "sha256": sha256_file(feature_path)},
        "neutral_diagnostics": {"path": str(diagnostic_path), "sha256": sha256_file(diagnostic_path)},
        "score_receipts": {path.name: sha256_file(path) for path in receipts},
        "runtime_seconds": time.perf_counter() - started,
        "dataset_a_audio_access": 1,
        "dataset_a_label_access": 0,
        **receipt_base(cfg, protocol_path),
    }
    atomic_json_new(receipt_path, receipt)
    return receipt


def guard_firered(text: Any, status: str) -> tuple[str, list[str]]:
    from src.v29_p1b6_v5_firered_joint import text_guard

    result = text_guard(None if text is None else str(text), status=status)
    return str(result["text"]), list(result["reasons"])


def select_output(
    *, v5_rejected: bool, v5_text: str, firered_text: str, firered_status: str, gate: bool
) -> tuple[str, str, list[str]]:
    safe, reasons = guard_firered(firered_text, firered_status)
    if not v5_rejected:
        return (safe, "firered_guarded_v5_accepted", reasons) if not reasons else (
            str(v5_text),
            "v5_fallback_guard_failure",
            reasons,
        )
    if gate and not reasons:
        return safe, "v41b_presence_rescue_firered_guarded", reasons
    return "", "v5_reject_preserved" if not gate else "v5_reject_guard_failure", reasons


def seal(protocol_path: Path) -> dict[str, Any]:
    cfg = load_protocol(protocol_path)
    root = output_root(cfg)
    receipt_path = root / "V41C_A_PREDICTION_SEAL_RECEIPT.json"
    if receipt_path.exists():
        return read_json(receipt_path)
    feature_receipt_path = root / "command" / "FEATURE_RECEIPT.json"
    if not feature_receipt_path.is_file():
        raise V41cFailure("V41c features are incomplete")
    frozen = cfg["frozen_v41b"]
    require_hash(resolve(frozen["head"]), frozen["head_sha256"], "V41b head")
    with resolve(frozen["head"]).open("rb") as handle:
        head = pickle.load(handle)
    with np.load(root / "command" / "v41c_features.npz", allow_pickle=False) as payload:
        ids = payload["ids"].astype(str)
        names = payload["feature_names"].astype(str).tolist()
        matrix = payload["features"].astype(np.float32)
    if names != list(head["feature_names"]):
        raise V41cFailure("V41c feature schema differs from frozen V41b head")
    threshold = float(head["threshold"])
    if abs(threshold - float(frozen["threshold"])) > 1e-12:
        raise V41cFailure("frozen threshold differs from protocol")
    probabilities = head["model"].predict_proba(matrix)[:, 1]
    gates = {row_id: (float(score), bool(score >= threshold)) for row_id, score in zip(ids, probabilities, strict=True)}
    candidates = read_jsonl(root / "a_full_neutral_candidates.jsonl")
    predictions: list[dict[str, Any]] = []
    trace: list[dict[str, Any]] = []
    official: list[dict[str, Any]] = []
    source_counts: Counter[str] = Counter()
    for row in candidates:
        row_id = str(row["row_id"])
        rejected = bool(row["v5_rejected"])
        probability, accepted = gates.get(row_id, (float("nan"), False))
        if rejected and not np.isfinite(probability):
            raise V41cFailure(f"missing V41c gate for rejected row: {row_id}")
        text, source, reasons = select_output(
            v5_rejected=rejected,
            v5_text=str(row["v5_text"]),
            firered_text=str(row["firered_text"]),
            firered_status=str(row["firered_status"]),
            gate=accepted,
        )
        source_counts[source] += 1
        predictions.append({"row_id": row_id, "content": text})
        official.append({"id": row["original_id"], "content": text})
        trace.append(
            {
                "row_id": row_id,
                "v5_rejected": rejected,
                "presence_probability": None if not rejected else probability,
                "presence_accepted": False if not rejected else accepted,
                "output_source": source,
                "guard_reasons": reasons,
            }
        )
    forbidden_hits = sorted({key for row in [*predictions, *trace] for key in row if key in FORBIDDEN_NEUTRAL_FIELDS})
    if forbidden_hits:
        raise V41cFailure(f"forbidden sealed prediction fields: {forbidden_hits}")
    prediction_path = root / "testA_predictions_v41c_sealed.jsonl"
    trace_path = root / "testA_decision_trace_v41c_sealed.jsonl"
    official_path = root / "testA_result_v41c_sealed.json"
    atomic_jsonl_new(prediction_path, predictions)
    atomic_jsonl_new(trace_path, trace)
    atomic_json_new(official_path, {"result": {"results": official, "final_cer": "", "duration": ""}})
    receipt = {
        "schema_version": 1,
        "artifact_type": "V41C_A_PREDICTION_SEAL_RECEIPT",
        "status": "V41C_A_PREDICTIONS_SEALED_BEFORE_LABEL_JOIN",
        "candidate_count": 1,
        "rows": len(predictions),
        "v5_rejected_rows": len(ids),
        "presence_accepted_rejected_rows": int(sum(value[1] for value in gates.values())),
        "threshold": threshold,
        "source_counts": dict(source_counts),
        "forbidden_field_hits": forbidden_hits,
        "prediction": {"path": str(prediction_path), "sha256": sha256_file(prediction_path)},
        "decision_trace": {"path": str(trace_path), "sha256": sha256_file(trace_path)},
        "official_result": {"path": str(official_path), "sha256": sha256_file(official_path)},
        "feature_receipt_sha256": sha256_file(feature_receipt_path),
        "frozen_head_sha256": sha256_file(resolve(frozen["head"])),
        "evaluation_key_read": False,
        "dataset_a_label_access": 0,
        **receipt_base(cfg, protocol_path),
    }
    atomic_json_new(receipt_path, receipt)
    return receipt


def _metrics(
    baseline: dict[str, dict[str, Any]], candidate: dict[str, dict[str, Any]], positives: list[str], negatives: list[str]
) -> dict[str, Any]:
    baseline_errors = sum(int(baseline[row_id]["errors"]) for row_id in positives)
    candidate_errors = sum(int(candidate[row_id]["errors"]) for row_id in positives)
    reference_characters = sum(int(candidate[row_id]["characters"]) for row_id in positives)
    baseline_false_accepts = sum(bool(normalize_text(str(baseline[row_id]["text"]))) for row_id in negatives)
    false_accepts = sum(bool(normalize_text(str(candidate[row_id]["text"]))) for row_id in negatives)
    baseline_cer = baseline_errors / reference_characters
    cer = candidate_errors / reference_characters
    baseline_rr = 1.0 - baseline_false_accepts / len(negatives)
    rr = 1.0 - false_accepts / len(negatives)
    return {
        "cer": cer,
        "errors": candidate_errors,
        "reference_characters": reference_characters,
        "rr": rr,
        "false_accepts": false_accepts,
        "quality_equal": 0.5 * (1.0 - cer) + 0.5 * rr,
        "quality_weighted_80": 0.4 * (1.0 - cer) + 0.4 * rr,
        "baseline_cer": baseline_cer,
        "baseline_errors": baseline_errors,
        "baseline_rr": baseline_rr,
        "baseline_false_accepts": baseline_false_accepts,
        "baseline_quality_equal": 0.5 * (1.0 - baseline_cer) + 0.5 * baseline_rr,
    }


def _bootstrap_summary(values: list[float], higher_is_better: bool) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "replicates": int(len(array)),
        "median": float(np.median(array)),
        "ci95": [float(np.quantile(array, 0.025)), float(np.quantile(array, 0.975))],
        "p_not_better": float(np.mean(array <= 0.0) if higher_is_better else np.mean(array >= 0.0)),
    }


def evaluate(protocol_path: Path) -> dict[str, Any]:
    cfg = load_protocol(protocol_path)
    root = output_root(cfg)
    receipt_path = root / "V41C_A_EVALUATION_RECEIPT.json"
    if receipt_path.exists():
        raise V41cFailure("V41c Dataset A evaluation was already performed")
    seal_receipt_path = root / "V41C_A_PREDICTION_SEAL_RECEIPT.json"
    if not seal_receipt_path.is_file():
        raise V41cFailure("sealed V41c predictions are required")
    sealed = read_json(seal_receipt_path)
    prediction_path = Path(str(sealed["prediction"]["path"]))
    require_hash(prediction_path, sealed["prediction"]["sha256"], "sealed V41c prediction")
    evaluation = cfg["evaluation"]
    key_path = resolve(evaluation["evaluation_key"])
    cluster_path = resolve(evaluation["cluster_assignments"])
    require_hash(key_path, evaluation["evaluation_key_sha256"], "Dataset A evaluation key")
    require_hash(cluster_path, evaluation["cluster_assignments_sha256"], "Dataset A cluster assignments")
    predictions = read_jsonl(prediction_path)
    key = read_jsonl(key_path)
    v5 = read_jsonl(resolve(cfg["inputs"]["v5_neutral"]))
    trace = read_jsonl(Path(str(sealed["decision_trace"]["path"])))
    ids = [str(row["row_id"]) for row in predictions]
    if ids != [str(row["row_id"]) for row in key] or ids != [str(row["row_id"]) for row in v5]:
        raise V41cFailure("sealed prediction/evaluation-key/V5 order mismatch")
    by_key = {str(row["row_id"]): row for row in key}
    by_prediction = {str(row["row_id"]): row for row in predictions}
    by_v5 = {str(row["row_id"]): row for row in v5}
    by_trace = {str(row["row_id"]): row for row in trace}
    positives = [row_id for row_id in ids if str(by_key[row_id]["split"]) == "pos"]
    negatives = [row_id for row_id in ids if str(by_key[row_id]["split"]) == "neg"]
    baseline: dict[str, dict[str, Any]] = {}
    candidate: dict[str, dict[str, Any]] = {}
    details: list[dict[str, Any]] = []
    for row_id in ids:
        base_text = str(by_v5[row_id].get("v5_text", ""))
        candidate_text = str(by_prediction[row_id].get("content", ""))
        base_errors = candidate_errors = characters = 0
        if row_id in positives:
            base_errors, characters = cer_counts(str(by_key[row_id]["reference_text"]), base_text)
            candidate_errors, candidate_characters = cer_counts(str(by_key[row_id]["reference_text"]), candidate_text)
            if candidate_characters != characters:
                raise V41cFailure("reference character denominator drift")
        baseline[row_id] = {"text": base_text, "errors": base_errors, "characters": characters}
        candidate[row_id] = {"text": candidate_text, "errors": candidate_errors, "characters": characters}
        details.append(
            {
                "row_id": row_id,
                "original_id": by_key[row_id]["original_id"],
                "split": by_key[row_id]["split"],
                "reference_text": str(by_key[row_id].get("reference_text") or "") if row_id in positives else "",
                "v5_text": base_text,
                "v41c_text": candidate_text,
                "v5_errors": base_errors if row_id in positives else "",
                "v41c_errors": candidate_errors if row_id in positives else "",
                "error_delta_v41c_minus_v5": candidate_errors - base_errors if row_id in positives else "",
                "helped": bool(row_id in positives and candidate_errors < base_errors),
                "harmed": bool(row_id in positives and candidate_errors > base_errors),
                "v5_rejected": bool(by_v5[row_id]["v5_rejected"]),
                "presence_probability": by_trace[row_id]["presence_probability"],
                "presence_accepted": by_trace[row_id]["presence_accepted"],
                "output_source": by_trace[row_id]["output_source"],
            }
        )
    metrics = _metrics(baseline, candidate, positives, negatives)
    cluster_rows = read_jsonl(cluster_path)
    clusters: dict[str, str] = {}
    for row in cluster_rows:
        row_id = str(row["row_id"])
        value = row.get("cluster_id", row.get("cluster", row.get("speaker_cluster")))
        if value is None:
            raise V41cFailure("cluster assignment schema lacks a cluster field")
        clusters[row_id] = str(value)
    if set(clusters) != set(ids):
        raise V41cFailure("cluster assignments do not cover exact Dataset A rows")
    grouped: dict[str, list[str]] = defaultdict(list)
    for row_id in ids:
        grouped[clusters[row_id]].append(row_id)
    rng = random.Random(int(evaluation["bootstrap_seed"]))
    group_ids = sorted(grouped)
    cer_delta: list[float] = []
    rr_delta: list[float] = []
    quality_delta: list[float] = []
    positive_set, negative_set = set(positives), set(negatives)
    for _ in range(int(evaluation["bootstrap_replicates"])):
        sampled_groups = [rng.choice(group_ids) for _ in group_ids]
        sampled = [row_id for group in sampled_groups for row_id in grouped[group]]
        sampled_pos = [row_id for row_id in sampled if row_id in positive_set]
        sampled_neg = [row_id for row_id in sampled if row_id in negative_set]
        if not sampled_pos or not sampled_neg:
            continue
        denominator = sum(int(candidate[row_id]["characters"]) for row_id in sampled_pos)
        base_cer = sum(int(baseline[row_id]["errors"]) for row_id in sampled_pos) / denominator
        cand_cer = sum(int(candidate[row_id]["errors"]) for row_id in sampled_pos) / denominator
        base_rr = np.mean([not bool(normalize_text(str(baseline[row_id]["text"]))) for row_id in sampled_neg])
        cand_rr = np.mean([not bool(normalize_text(str(candidate[row_id]["text"]))) for row_id in sampled_neg])
        cer_delta.append(float(cand_cer - base_cer))
        rr_delta.append(float(cand_rr - base_rr))
        quality_delta.append(float(0.5 * (1.0 - cand_cer) + 0.5 * cand_rr - (0.5 * (1.0 - base_cer) + 0.5 * base_rr)))
    bootstrap = {
        "seed": int(evaluation["bootstrap_seed"]),
        "requested_replicates": int(evaluation["bootstrap_replicates"]),
        "clusters": len(group_ids),
        "cer_delta_candidate_minus_v5": _bootstrap_summary(cer_delta, higher_is_better=False),
        "rr_delta_candidate_minus_v5": _bootstrap_summary(rr_delta, higher_is_better=True),
        "quality_delta_candidate_minus_v5": _bootstrap_summary(quality_delta, higher_is_better=True),
    }
    from scipy.stats import binomtest

    positive_better = sum(candidate[row_id]["errors"] < baseline[row_id]["errors"] for row_id in positives)
    positive_worse = sum(candidate[row_id]["errors"] > baseline[row_id]["errors"] for row_id in positives)
    negative_base_only_correct = sum(
        (not bool(normalize_text(str(baseline[row_id]["text"]))))
        and bool(normalize_text(str(candidate[row_id]["text"])))
        for row_id in negatives
    )
    negative_candidate_only_correct = sum(
        bool(normalize_text(str(baseline[row_id]["text"])))
        and (not bool(normalize_text(str(candidate[row_id]["text"]))))
        for row_id in negatives
    )
    mcnemar = {
        "positive_error_better_rows": positive_better,
        "positive_error_worse_rows": positive_worse,
        "positive_two_sided_sign_test_p": float(
            binomtest(positive_better, positive_better + positive_worse, 0.5).pvalue
            if positive_better + positive_worse
            else 1.0
        ),
        "negative_v5_only_correct": negative_base_only_correct,
        "negative_v41c_only_correct": negative_candidate_only_correct,
        "negative_exact_mcnemar_p": float(
            binomtest(
                negative_base_only_correct,
                negative_base_only_correct + negative_candidate_only_correct,
                0.5,
            ).pvalue
            if negative_base_only_correct + negative_candidate_only_correct
            else 1.0
        ),
    }
    new_false_accepts = int(metrics["false_accepts"] - metrics["baseline_false_accepts"])
    error_reduction = int(metrics["baseline_errors"] - metrics["errors"])
    error_reduction_per_new_fa = None if new_false_accepts <= 0 else error_reduction / new_false_accepts
    quality_boot = bootstrap["quality_delta_candidate_minus_v5"]
    gates = {
        "cer_improvement_ge_0_03": float(metrics["baseline_cer"] - metrics["cer"])
        >= float(evaluation["minimum_cer_absolute_improvement"]),
        "rr_ge_0_92": float(metrics["rr"]) >= float(evaluation["minimum_rr"]),
        "quality_ci_positive": float(quality_boot["ci95"][0]) > 0.0,
        "quality_p_lt_0_05": float(quality_boot["p_not_better"]) < 0.05,
        "false_accept_cost_gate": new_false_accepts <= 0
        or float(error_reduction_per_new_fa or 0.0)
        >= float(evaluation["minimum_error_reduction_per_new_false_accept"]),
    }
    decision = "V41C_A_SHADOW_GO" if all(gates.values()) else "V41C_A_SHADOW_NO_GO"
    detail_path = root / "v41c_a_evaluation_rows.csv"
    with detail_path.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(details[0]))
        writer.writeheader()
        writer.writerows(details)
    receipt = {
        "schema_version": 1,
        "artifact_type": "V41C_A_SHADOW_EVALUATION_RECEIPT",
        "status": decision,
        "candidate_count": 1,
        "labels_joined_only_after_prediction_seal": True,
        "dataset_a_label_access": 1,
        "metrics": {"v5": {key: value for key, value in metrics.items() if key.startswith("baseline_")}, "v41c": metrics},
        "cer_absolute_improvement": float(metrics["baseline_cer"] - metrics["cer"]),
        "rr_delta": float(metrics["rr"] - metrics["baseline_rr"]),
        "quality_equal_delta": float(metrics["quality_equal"] - metrics["baseline_quality_equal"]),
        "new_false_accepts": new_false_accepts,
        "net_cer_error_reduction": error_reduction,
        "error_reduction_per_new_false_accept": error_reduction_per_new_fa,
        "paired_cluster_bootstrap": bootstrap,
        "mcnemar_and_sign_tests": mcnemar,
        "gates": gates,
        "helped_rows": [row["row_id"] for row in details if row["helped"]],
        "harmed_rows": [row["row_id"] for row in details if row["harmed"]],
        "sealed_prediction": sealed["prediction"],
        "evaluation_key": {"path": str(key_path), "sha256": sha256_file(key_path)},
        "cluster_assignments": {"path": str(cluster_path), "sha256": sha256_file(cluster_path)},
        "detail_rows": {"path": str(detail_path), "sha256": sha256_file(detail_path), "rows": len(details)},
        **receipt_base(cfg, protocol_path),
    }
    atomic_json_new(receipt_path, receipt)
    atomic_json_new(root / ("V41C_A_SHADOW_GO.json" if decision == "V41C_A_SHADOW_GO" else "V41C_A_SHADOW_NO_GO.json"), receipt)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument(
        "stage",
        choices=[
            "verify",
            "prepare",
            "wake-separate",
            "wake-reconstruct",
            "wake-asr",
            "wake-score-eres",
            "wake-score-campp",
            "command-score-eres",
            "command-score-campp",
            "features",
            "seal",
            "evaluate",
        ],
    )
    args = parser.parse_args()
    actions = {
        "verify": lambda: verify(args.protocol),
        "prepare": lambda: prepare(args.protocol),
        "wake-separate": lambda: wake_separate(args.protocol),
        "wake-reconstruct": lambda: wake_reconstruct(args.protocol),
        "wake-asr": lambda: wake_asr(args.protocol),
        "wake-score-eres": lambda: score_wakes(args.protocol, "eres"),
        "wake-score-campp": lambda: score_wakes(args.protocol, "campp"),
        "command-score-eres": lambda: score_commands(args.protocol, "eres"),
        "command-score-campp": lambda: score_commands(args.protocol, "campp"),
        "features": lambda: features(args.protocol),
        "seal": lambda: seal(args.protocol),
        "evaluate": lambda: evaluate(args.protocol),
    }
    print(json.dumps(actions[args.stage](), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
