"""V30 P0f: dev-only MossFormer2 gray-band presence cascade.

The runner is intentionally isolated from Dataset A, the external evaluation
split, V5, FireRed, and the formal inference entry points.  It reuses only the
frozen P0c train/dev features and the frozen P0e No-Go checkpoint.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.batched_speaker import FunASRBatchSpeakerScorer
from src.v30_waketrack_p0b_train import build_lazy_mixture
from src.v30_waketrack_p0c_campp_temporal import (
    CAMPPTemporalHead,
    atomic_json,
    atomic_npz,
    atomic_torch,
    cp_upper,
    embed_paths_true_batch,
    git_provenance,
    load_feature_split,
    read_json,
    read_jsonl,
    sha256_file,
    split_dev_by_speaker,
    utc_now,
    window_arrays,
    writer_lock,
)
from src.v30_waketrack_p0d_dev_score_analysis import collect


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = REPO_ROOT / "configs" / "v30_waketrack_p0f_mossformer_gray_cascade.json"
POSITIVE_CONDITIONS = {
    "clean_target_present", "sequential_two_speaker", "partial_overlap", "strong_overlap",
}
COMPLEX_CONDITIONS = {"sequential_two_speaker", "partial_overlap", "strong_overlap"}
NEGATIVE_CONDITIONS = {"target_absent", "wrong_enrollment"}


def verify_protocol(protocol_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    protocol = read_json(protocol_path)
    if protocol.get("protocol_id") != "XH-202615-V30-WakeTrack-P0f-MossFormer-gray-cascade-v1":
        raise RuntimeError("unexpected P0f protocol")
    if set(protocol["data"]["allowed_splits"]) != {"train", "dev"}:
        raise RuntimeError("P0f is train/dev-only")
    boundary = protocol["boundary"]
    for key in ("dataset_a_audio_access", "dataset_a_label_access", "evaluation_audio_decode", "evaluation_embedding"):
        if int(boundary[key]) != 0:
            raise RuntimeError(f"forbidden access in protocol: {key}")
    parents = protocol["parents"]
    checks = {
        (REPO_ROOT / parents["feature_protocol"]).resolve(): parents["feature_protocol_sha256"],
        Path(parents["feature_receipt"]): parents["feature_receipt_sha256"],
        (REPO_ROOT / parents["p0e_protocol"]).resolve(): parents["p0e_protocol_sha256"],
        Path(parents["p0e_no_go_receipt"]): parents["p0e_no_go_receipt_sha256"],
        Path(parents["p0e_checkpoint"]): parents["p0e_checkpoint_sha256"],
        (REPO_ROOT / parents["recipes"]).resolve(): parents["recipes_sha256"],
        Path(parents["source_manifest"]): parents["source_manifest_sha256"],
        Path(parents["enrollment_npz"]): parents["enrollment_npz_sha256"],
        Path(protocol["mossformer"]["checkpoint"]): protocol["mossformer"]["checkpoint_sha256"],
        Path(protocol["mossformer"]["decode_batch_source"]): protocol["mossformer"]["decode_batch_source_sha256"],
        Path(protocol["campp"]["checkpoint"]): protocol["campp"]["checkpoint_sha256"],
    }
    for path, expected in checks.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        actual = sha256_file(path)
        if actual != expected:
            raise RuntimeError(f"parent hash mismatch: {path}: {actual} != {expected}")
    checkpoint = Path(protocol["mossformer"]["checkpoint"])
    if checkpoint.stat().st_size != int(protocol["mossformer"]["checkpoint_size"]):
        raise RuntimeError("MossFormer2 checkpoint size mismatch")
    feature_protocol = read_json((REPO_ROOT / parents["feature_protocol"]).resolve())
    return protocol, feature_protocol


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(value, encoding="utf-8")
    os.replace(temporary, path)


def prepare_clearvoice_runtime(protocol: dict[str, Any], root: Path) -> Path:
    source = Path(protocol["mossformer"]["checkpoint"])
    runtime = root / protocol["output"]["runtime_dir"]
    checkpoint_dir = runtime / "checkpoints" / protocol["mossformer"]["model"]
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    target = checkpoint_dir / "last_best_checkpoint.pt"
    if target.exists():
        if sha256_file(target) != protocol["mossformer"]["checkpoint_sha256"]:
            raise RuntimeError("runtime MossFormer2 checkpoint mismatch")
    else:
        temporary = target.with_name(target.name + f".tmp.{os.getpid()}")
        try:
            os.link(source, temporary)
        except OSError:
            shutil.copy2(source, temporary)
        if sha256_file(temporary) != protocol["mossformer"]["checkpoint_sha256"]:
            temporary.unlink(missing_ok=True)
            raise RuntimeError("copied MossFormer2 checkpoint mismatch")
        os.replace(temporary, target)
    pointer = checkpoint_dir / "last_best_checkpoint"
    expected_pointer = "last_best_checkpoint.pt\n"
    if pointer.exists() and pointer.read_text(encoding="utf-8") != expected_pointer:
        raise RuntimeError("unexpected ClearVoice checkpoint pointer")
    if not pointer.exists():
        atomic_text(pointer, expected_pointer)
    return runtime


def normalize_tracks_batch(value: Any, inputs: np.ndarray) -> np.ndarray:
    """Convert ClearVoice [2,B,T] to [B,2,T] and remove batch RMS coupling."""
    tracks = np.asarray(value, dtype=np.float32)
    inputs = np.asarray(inputs, dtype=np.float32)
    if tracks.ndim != 3 or tracks.shape[0] != 2 or tracks.shape[1] != inputs.shape[0]:
        raise RuntimeError(f"unexpected MossFormer2 batch output: {tracks.shape}")
    tracks = tracks.transpose(1, 0, 2)[:, :, : inputs.shape[1]]
    if not np.isfinite(tracks).all():
        raise RuntimeError("MossFormer2 output contains NaN/Inf")
    rms = np.sqrt(np.mean(tracks * tracks, axis=2, keepdims=True) + 1e-12)
    if np.any(rms <= 1e-8):
        raise RuntimeError("MossFormer2 returned an empty track")
    tracks = tracks * (0.05 / rms)
    peak = np.max(np.abs(tracks), axis=2, keepdims=True)
    tracks = tracks * np.minimum(1.0, 0.98 / np.maximum(peak, 1e-8))
    return tracks.astype(np.float32)


def permutation_equivalence(batch_tracks: np.ndarray, single_tracks: np.ndarray) -> dict[str, Any]:
    costs = np.asarray([
        [np.max(np.abs(batch_tracks[left] - single_tracks[right])) for right in range(2)]
        for left in range(2)
    ])
    same = float(costs[0, 0] + costs[1, 1])
    swapped = float(costs[0, 1] + costs[1, 0])
    permutation = [0, 1] if same <= swapped else [1, 0]
    maximum = max(float(costs[0, permutation[0]]), float(costs[1, permutation[1]]))
    return {"permutation": permutation, "max_abs": maximum, "costs": costs.tolist()}


def safe_name(split: str, index: int, recipe_id: str) -> str:
    suffix = hashlib.sha256(recipe_id.encode("utf-8")).hexdigest()[:12]
    return f"{split}_{index:05d}_{suffix}"


def track_paths(root: Path, split: str, index: int, recipe_id: str) -> list[Path]:
    directory = root / "separated_tracks" / split / safe_name(split, index, recipe_id)
    return [directory / "track_0.wav", directory / "track_1.wav"]


def valid_track_file(path: Path, sample_rate: int, samples: int) -> bool:
    if not path.is_file():
        return False
    info = sf.info(path)
    return info.samplerate == sample_rate and info.frames == samples and info.channels == 1


def load_p0e_model(protocol: dict[str, Any], feature_protocol: dict[str, Any], device: torch.device) -> CAMPPTemporalHead:
    cfg = feature_protocol["model"]
    model = CAMPPTemporalHead(
        int(feature_protocol["speaker_model"]["embedding_dimension"]), int(cfg["frame_dimension"]),
        int(cfg["hidden_dimension"]), int(cfg["recurrent_layers"]), float(cfg["dropout"]),
    ).to(device)
    checkpoint = torch.load(Path(protocol["parents"]["p0e_checkpoint"]), map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -30.0, 30.0)))


def load_recipe_inputs(protocol: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, Path]]:
    recipes = read_jsonl((REPO_ROOT / protocol["parents"]["recipes"]).resolve())
    recipe_map = {row["recipe_id"]: row for row in recipes if row["split"] in {"train", "dev"}}
    source_rows = read_jsonl(Path(protocol["parents"]["source_manifest"]))
    source_paths = {row["archive_member"]: Path(row["local_path"]) for row in source_rows}
    return recipe_map, source_paths


def load_separator(protocol: dict[str, Any], root: Path) -> Any:
    runtime = prepare_clearvoice_runtime(protocol, root)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["MODELSCOPE_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    previous = Path.cwd()
    os.chdir(runtime)
    try:
        from clearvoice import ClearVoice

        return ClearVoice("speech_separation", [protocol["mossformer"]["model"]])
    finally:
        os.chdir(previous)


def separate_dynamic(separator: Any, inputs: np.ndarray, preferred: int, fallbacks: list[int]) -> tuple[np.ndarray, list[int]]:
    batches = [preferred, *fallbacks]
    batches = list(dict.fromkeys(int(value) for value in batches if int(value) > 0))
    outputs: list[np.ndarray] = []
    used: list[int] = []
    offset = 0
    current_index = 0
    while offset < inputs.shape[0]:
        requested = min(batches[current_index], inputs.shape[0] - offset)
        try:
            with torch.inference_mode():
                value = separator(inputs[offset: offset + requested])
            normalized = normalize_tracks_batch(value, inputs[offset: offset + requested])
            outputs.append(normalized)
            used.append(requested)
            offset += requested
            current_index = 0
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            current_index += 1
            if current_index >= len(batches):
                raise
    return np.concatenate(outputs, axis=0), used


def si_sdr(estimate: np.ndarray, reference: np.ndarray) -> float:
    estimate = np.asarray(estimate, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if np.sum(reference * reference) <= 1e-10:
        return float("nan")
    scale = np.dot(estimate, reference) / (np.dot(reference, reference) + 1e-10)
    target = scale * reference
    noise = estimate - target
    return float(10.0 * np.log10((np.sum(target * target) + 1e-10) / (np.sum(noise * noise) + 1e-10)))


def longest_run(values: np.ndarray, threshold: float = 0.25) -> float:
    best = current = 0
    for value in values:
        current = current + 1 if float(value) >= threshold else 0
        best = max(best, current)
    return best / max(len(values), 1)


def derive_features(
    full_embeddings: np.ndarray,
    window_embeddings: np.ndarray,
    enrollment: np.ndarray,
    track_rms: np.ndarray,
    original_values: dict[str, float],
) -> tuple[np.ndarray, int, dict[str, Any]]:
    full_cosine = full_embeddings @ enrollment
    window_cosine = np.einsum("twd,d->tw", window_embeddings, enrollment)
    adjacent = (window_cosine[:, :-1] + window_cosine[:, 1:]) / 2.0
    top2 = np.sort(window_cosine, axis=1)[:, -2:].mean(axis=1)
    selector = (
        0.35 * full_cosine + 0.25 * window_cosine.max(axis=1)
        + 0.25 * top2 + 0.15 * adjacent.max(axis=1)
    )
    order = np.argsort(-selector)
    rows = []
    for track in order:
        values = window_cosine[track]
        rows.extend([
            float(full_cosine[track]), float(values.max()), float(np.sort(values)[-2:].mean()),
            float(values.mean()), float(values.std()), float(adjacent[track].max()),
            float(longest_run(values)), float(track_rms[track]),
        ])
    gaps = [
        float(full_cosine[order[0]] - full_cosine[order[1]]),
        float(window_cosine[order[0]].max() - window_cosine[order[1]].max()),
        float(top2[order[0]] - top2[order[1]]),
        float(adjacent[order[0]].max() - adjacent[order[1]].max()),
    ]
    original = [
        float(original_values["presence_logit"]), float(original_values["activity_max_logit"]),
        float(original_values["activity_top2_logit"]), float(original_values["cosine_max"]),
        float(original_values["cosine_top2"]),
    ]
    vector = np.asarray(original + rows + gaps, dtype=np.float32)
    detail = {
        "full_cosine": full_cosine.tolist(), "window_cosine": window_cosine.tolist(),
        "selector": selector.tolist(), "order": order.tolist(), "feature_dimension": int(vector.size),
    }
    return vector, int(order[0]), detail


def extract_features(protocol_path: Path) -> dict[str, Any]:
    protocol_path = protocol_path.resolve()
    protocol, feature_protocol = verify_protocol(protocol_path)
    root = Path(protocol["output"]["root"])
    receipt_path = root / protocol["output"]["feature_receipt"]
    if receipt_path.exists():
        receipt = read_json(receipt_path)
        if receipt.get("status") != "V30_P0F_GRAY_FEATURES_COMPLETE":
            raise RuntimeError("existing P0f feature receipt is incomplete")
        return receipt
    root.mkdir(parents=True, exist_ok=True)
    lock = root / protocol["output"]["writer_lock"]
    started = time.perf_counter()
    process = psutil.Process(os.getpid())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("P0f feature extraction requires CUDA")
    torch.cuda.reset_peak_memory_stats()
    recipe_map, source_paths = load_recipe_inputs(protocol)
    split_payloads: dict[str, dict[str, Any]] = {}
    p0e = load_p0e_model(protocol, feature_protocol, device)
    for split in ("train", "dev"):
        arrays = load_feature_split(feature_protocol, split)
        values = collect(p0e, arrays, device)
        probability = sigmoid(values["presence_logit"])
        low = float(protocol["cascade"]["low_probability"])
        high = float(protocol["cascade"]["high_probability"])
        gray = (probability >= low) & (probability < high)
        split_payloads[split] = {"arrays": arrays, "values": values, "probability": probability, "gray": gray}
    del p0e
    gc.collect()
    torch.cuda.empty_cache()

    equivalence_path = root / "BATCH_EQUIVALENCE.json"
    separation_counts: Counter[int] = Counter()
    with writer_lock(lock):
        separator = load_separator(protocol, root)
        previous = Path.cwd()
        os.chdir(root / protocol["output"]["runtime_dir"])
        try:
            for split in ("train", "dev"):
                payload = split_payloads[split]
                indices = np.flatnonzero(payload["gray"])
                arrays = payload["arrays"]
                pending: list[int] = []
                for index in indices:
                    recipe_id = str(arrays["recipe_ids"][index])
                    paths = track_paths(root, split, int(index), recipe_id)
                    if not all(valid_track_file(path, int(protocol["data"]["sample_rate_hz"]), int(4.5 * 16000)) for path in paths):
                        pending.append(int(index))
                preferred = int(protocol["mossformer"]["preferred_batch_size"])
                for offset in range(0, len(pending), preferred):
                    chunk_indices = pending[offset: offset + preferred]
                    waveforms = []
                    for index in chunk_indices:
                        row = recipe_map[str(arrays["recipe_ids"][index])]
                        mixture, _target, _other, _present = build_lazy_mixture(
                            row, source_paths, int(protocol["data"]["sample_rate_hz"]),
                            float(protocol["data"]["source_segment_seconds"]), float(protocol["data"]["mixture_seconds"]),
                        )
                        waveforms.append(mixture)
                    inputs = np.stack(waveforms).astype(np.float32)
                    tracks, used = separate_dynamic(
                        separator, inputs, preferred, list(protocol["mossformer"]["fallback_batch_sizes"]),
                    )
                    separation_counts.update(used)
                    if not equivalence_path.exists() and len(chunk_indices) >= 1:
                        rows = []
                        for local_index in range(min(4, len(chunk_indices))):
                            with torch.inference_mode():
                                single = separator(inputs[local_index: local_index + 1])
                            single_tracks = normalize_tracks_batch(single, inputs[local_index: local_index + 1])[0]
                            rows.append(permutation_equivalence(tracks[local_index], single_tracks))
                        atomic_json(equivalence_path, {
                            "schema_version": 1, "artifact_type": "V30_P0F_BATCH_EQUIVALENCE",
                            "created_at": utc_now(), "preferred_batch": preferred, "rows": rows,
                            "permutation_rate": float(np.mean([row["permutation"] in ([0, 1], [1, 0]) for row in rows])),
                            "max_abs": max(row["max_abs"] for row in rows),
                        }, refuse_existing=True)
                    for local_index, index in enumerate(chunk_indices):
                        recipe_id = str(arrays["recipe_ids"][index])
                        paths = track_paths(root, split, index, recipe_id)
                        for track_index, path in enumerate(paths):
                            path.parent.mkdir(parents=True, exist_ok=True)
                            sf.write(path, tracks[local_index, track_index], int(protocol["data"]["sample_rate_hz"]), subtype="PCM_16")
                    print(f"P0f separation {split} {min(offset + len(chunk_indices), len(pending))}/{len(pending)}", flush=True)
        finally:
            os.chdir(previous)
            del separator
            gc.collect()
            torch.cuda.empty_cache()

        scorer = FunASRBatchSpeakerScorer(
            model=protocol["campp"]["model_argument"], device=protocol["campp"]["device"], batch_input=True,
        )
        feature_dir = root / protocol["output"]["feature_dir"]
        feature_dir.mkdir(parents=True, exist_ok=True)
        shard_rows = int(protocol["data"]["feature_shard_rows"])
        sample_rate = int(protocol["data"]["sample_rate_hz"])
        window_count = int(protocol["data"]["window_count"])
        dimension = int(protocol["campp"]["embedding_dimension"])
        for split in ("train", "dev"):
            payload = split_payloads[split]
            arrays = payload["arrays"]
            values = payload["values"]
            indices = np.flatnonzero(payload["gray"])
            for shard_offset in range(0, len(indices), shard_rows):
                chunk_indices = indices[shard_offset: shard_offset + shard_rows]
                shard = feature_dir / f"{split}_{shard_offset:05d}_{shard_offset + len(chunk_indices) - 1:05d}.npz"
                if shard.exists():
                    continue
                paths: list[Path] = []
                path_roles: list[tuple[int, int, int]] = []
                with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=False):
                    import tempfile

                    with tempfile.TemporaryDirectory(prefix="p0f_campp_", dir=root) as temporary_name:
                        temporary = Path(temporary_name)
                        track_waves: dict[tuple[int, int], np.ndarray] = {}
                        for local_index, index_value in enumerate(chunk_indices):
                            index = int(index_value)
                            recipe_id = str(arrays["recipe_ids"][index])
                            for track_index, path in enumerate(track_paths(root, split, index, recipe_id)):
                                waveform, rate = sf.read(path, dtype="float32")
                                if rate != sample_rate:
                                    raise RuntimeError("cached track sample rate mismatch")
                                track_waves[(local_index, track_index)] = waveform
                                paths.append(path)
                                path_roles.append((local_index, track_index, -1))
                                windows, *_ = window_arrays(
                                    waveform, waveform, np.zeros_like(waveform), sample_rate,
                                    float(protocol["data"]["window_seconds"]), float(protocol["data"]["hop_seconds"]),
                                )
                                if len(windows) != window_count:
                                    raise RuntimeError("separated track window count mismatch")
                                for window_index, window in enumerate(windows):
                                    window_path = temporary / f"r{local_index:03d}_t{track_index}_w{window_index}.wav"
                                    sf.write(window_path, window, sample_rate, subtype="PCM_16")
                                    paths.append(window_path)
                                    path_roles.append((local_index, track_index, window_index))
                        embedded: dict[str, np.ndarray] = {}
                        subbatch = int(protocol["campp"]["inference_subbatch"])
                        for start in range(0, len(paths), subbatch):
                            batch_paths = paths[start: start + subbatch]
                            embedded.update(embed_paths_true_batch(scorer, batch_paths, int(protocol["campp"]["model_batch_size"])))
                        full = np.zeros((len(chunk_indices), 2, dimension), dtype=np.float32)
                        windows = np.zeros((len(chunk_indices), 2, window_count, dimension), dtype=np.float32)
                        for path, role in zip(paths, path_roles, strict=True):
                            local_index, track_index, window_index = role
                            vector = embedded[str(path.resolve())]
                            if window_index < 0:
                                full[local_index, track_index] = vector
                            else:
                                windows[local_index, track_index, window_index] = vector

                        feature_rows = []
                        selected_tracks = []
                        oracle_tracks = []
                        selected_correct = []
                        details = []
                        for local_index, index_value in enumerate(chunk_indices):
                            index = int(index_value)
                            recipe_id = str(arrays["recipe_ids"][index])
                            row = recipe_map[recipe_id]
                            _mixture, target, other, present = build_lazy_mixture(
                                row, source_paths, sample_rate, float(protocol["data"]["source_segment_seconds"]),
                                float(protocol["data"]["mixture_seconds"]),
                            )
                            rms_values = np.asarray([
                                np.sqrt(np.mean(track_waves[(local_index, track)] ** 2) + 1e-12) for track in range(2)
                            ], dtype=np.float32)
                            original = {key: float(values[key][index]) for key in values}
                            vector, selected, detail = derive_features(
                                full[local_index], windows[local_index], arrays["enrollment_embeddings"][index], rms_values, original,
                            )
                            if present > 0.5:
                                quality = [si_sdr(track_waves[(local_index, track)], target) - si_sdr(track_waves[(local_index, track)], other) for track in range(2)]
                                oracle = int(np.argmax(quality))
                                correct = int(selected == oracle)
                            else:
                                oracle = -1
                                correct = -1
                            feature_rows.append(vector)
                            selected_tracks.append(selected)
                            oracle_tracks.append(oracle)
                            selected_correct.append(correct)
                            details.append(json.dumps(detail, separators=(",", ":")))
                        atomic_npz(
                            shard,
                            recipe_ids=arrays["recipe_ids"][chunk_indices], conditions=arrays["conditions"][chunk_indices],
                            enrolled_speaker_ids=arrays["enrolled_speaker_ids"][chunk_indices],
                            presence=arrays["presence"][chunk_indices].astype(np.float32),
                            p0e_probability=payload["probability"][chunk_indices].astype(np.float32),
                            features=np.stack(feature_rows).astype(np.float32),
                            selected_track=np.asarray(selected_tracks, dtype=np.int8),
                            oracle_track=np.asarray(oracle_tracks, dtype=np.int8),
                            selected_correct=np.asarray(selected_correct, dtype=np.int8),
                            detail_json=np.asarray(details),
                        )
                print(f"P0f CAM++ features {split} {min(shard_offset + len(chunk_indices), len(indices))}/{len(indices)}", flush=True)

        equivalence = read_json(equivalence_path)
        elapsed = time.perf_counter() - started
        trigger = {}
        total_gray = 0
        for split, payload in split_payloads.items():
            conditions = payload["arrays"]["conditions"].astype(str)
            gray = payload["gray"]
            total_gray += int(gray.sum())
            trigger[split] = {
                "rows": int(gray.sum()), "total": int(gray.size), "rate": float(gray.mean()),
                "by_condition": {condition: int(np.sum(gray & (conditions == condition))) for condition in sorted(set(conditions.tolist()))},
            }
        shards = sorted(feature_dir.glob("*.npz"))
        receipt = {
            "schema_version": 1, "artifact_type": "V30_P0F_GRAY_FEATURE_RECEIPT",
            "created_at": utc_now(), "status": "V30_P0F_GRAY_FEATURES_COMPLETE",
            "protocol_id": protocol["protocol_id"], "protocol_sha256": sha256_file(protocol_path),
            "runner_sha256": sha256_file(Path(__file__).resolve()), "git": git_provenance(),
            "gray_rows": total_gray, "trigger": trigger,
            "separation_microbatches": {str(key): value for key, value in sorted(separation_counts.items())},
            "batch_equivalence": equivalence,
            "shards": [{"path": str(path), "sha256": sha256_file(path)} for path in shards],
            "runtime_seconds": elapsed,
            "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / 1048576,
            "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / 1048576,
            "rss_mb": process.memory_info().rss / 1048576,
            "dataset_a_audio_passes": 0, "dataset_a_label_joins": 0,
            "evaluation_audio_reads": 0, "evaluation_embeddings": 0,
        }
        atomic_json(receipt_path, receipt, refuse_existing=True)
        return receipt


def load_gray_split(protocol: dict[str, Any], split: str) -> dict[str, np.ndarray]:
    feature_dir = Path(protocol["output"]["root"]) / protocol["output"]["feature_dir"]
    pieces: dict[str, list[np.ndarray]] = defaultdict(list)
    for path in sorted(feature_dir.glob(f"{split}_*.npz")):
        with np.load(path, allow_pickle=False) as payload:
            for key in payload.files:
                pieces[key].append(payload[key])
    if not pieces:
        raise RuntimeError(f"missing P0f gray features: {split}")
    return {key: np.concatenate(values, axis=0) for key, values in pieces.items()}


class GrayDataset(Dataset):
    def __init__(self, features: np.ndarray, labels: np.ndarray) -> None:
        self.features = torch.from_numpy(features.astype(np.float32))
        self.labels = torch.from_numpy(labels.astype(np.float32))

    def __len__(self) -> int:
        return int(self.labels.numel())

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.features[index], self.labels[index]


class GrayPresenceHead(nn.Module):
    def __init__(self, dimension: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(dimension, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(-1)


@torch.no_grad()
def head_scores(model: nn.Module, features: np.ndarray, device: torch.device) -> np.ndarray:
    loader = DataLoader(GrayDataset(features, np.zeros(features.shape[0], dtype=np.float32)), batch_size=512, shuffle=False)
    values = []
    model.eval()
    for batch, _ in loader:
        values.append(model(batch.to(device)).cpu().numpy())
    return np.concatenate(values)


def cascade_metrics(
    full: dict[str, np.ndarray], gray: dict[str, np.ndarray], scores: np.ndarray,
    full_mask: np.ndarray, gray_mask: np.ndarray, high: float, threshold: float | None,
) -> tuple[dict[str, Any], float]:
    gray_conditions = gray["conditions"].astype(str)
    if threshold is None:
        negative = gray_mask & np.isin(gray_conditions, list(NEGATIVE_CONDITIONS))
        if not np.any(negative):
            raise RuntimeError("calibration gray set has no negative rows")
        threshold = float(np.nextafter(scores[negative].max(), np.inf))
    accepted_by_id = {
        str(recipe_id): bool(score >= threshold)
        for recipe_id, score, enabled in zip(gray["recipe_ids"], scores, gray_mask, strict=True) if enabled
    }
    conditions = full["conditions"].astype(str)
    probability = full["p0e_probability"]
    accepted = probability >= high
    for index, recipe_id in enumerate(full["recipe_ids"]):
        if full_mask[index] and str(recipe_id) in accepted_by_id:
            accepted[index] = accepted_by_id[str(recipe_id)]
    mask = full_mask
    result: dict[str, Any] = {"threshold_logit": threshold, "by_condition": {}}
    for condition in sorted(set(conditions[mask].tolist())):
        current = mask & (conditions == condition)
        count = int(current.sum())
        accepted_count = int(np.sum(accepted[current]))
        row: dict[str, Any] = {"count": count, "accepted": accepted_count, "rate": accepted_count / count}
        if condition in NEGATIVE_CONDITIONS:
            row["cp_upper_95"] = cp_upper(accepted_count, count)
        result["by_condition"][condition] = row
    positive = mask & np.isin(conditions, list(POSITIVE_CONDITIONS))
    complex_mask = mask & np.isin(conditions, list(COMPLEX_CONDITIONS))
    clean = mask & (conditions == "clean_target_present")
    result["overall_present_recall"] = float(np.mean(accepted[positive]))
    result["complex_target_recall"] = float(np.mean(accepted[complex_mask]))
    result["clean_target_recall"] = float(np.mean(accepted[clean]))
    gray_positive = gray_mask & (gray["presence"] > 0.5) & (scores >= threshold)
    correct = gray["selected_correct"][gray_positive]
    result["gray_selected_track_attribution"] = float(np.mean(correct == 1)) if correct.size else 0.0
    result["gray_accepted_positive_rows"] = int(correct.size)
    return result, threshold


def train(protocol_path: Path) -> dict[str, Any]:
    protocol_path = protocol_path.resolve()
    protocol, feature_protocol = verify_protocol(protocol_path)
    root = Path(protocol["output"]["root"])
    feature_receipt = root / protocol["output"]["feature_receipt"]
    if not feature_receipt.is_file() or read_json(feature_receipt).get("status") != "V30_P0F_GRAY_FEATURES_COMPLETE":
        raise RuntimeError("P0f features are not complete")
    training_root = root / protocol["output"]["training_dir"]
    receipt_path = training_root / protocol["output"]["training_receipt"]
    if receipt_path.exists():
        return read_json(receipt_path)
    training_root.mkdir(parents=True, exist_ok=True)
    seed = int(protocol["head"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_gray = load_gray_split(protocol, "train")
    dev_gray = load_gray_split(protocol, "dev")
    mean = train_gray["features"].mean(axis=0).astype(np.float32)
    std = train_gray["features"].std(axis=0).astype(np.float32)
    std = np.maximum(std, 1e-4)
    train_features = (train_gray["features"] - mean) / std
    dev_features = (dev_gray["features"] - mean) / std
    full_dev = load_feature_split(feature_protocol, "dev")
    p0e = load_p0e_model(protocol, feature_protocol, device)
    original = collect(p0e, full_dev, device)
    del p0e
    torch.cuda.empty_cache()
    full_dev = dict(full_dev)
    full_dev["p0e_probability"] = sigmoid(original["presence_logit"])
    calibration, holdout, partition = split_dev_by_speaker(
        full_dev, int(protocol["dev_partition"]["seed"]), int(protocol["dev_partition"]["calibration_speakers"]),
    )
    calibration_speakers = set(partition["calibration_speakers"])
    holdout_speakers = set(partition["holdout_speakers"])
    full_ids = full_dev["enrolled_speaker_ids"].astype(str)
    gray_ids = dev_gray["enrolled_speaker_ids"].astype(str)
    full_cal_mask = np.isin(full_ids, list(calibration_speakers))
    full_hold_mask = np.isin(full_ids, list(holdout_speakers))
    gray_cal_mask = np.isin(gray_ids, list(calibration_speakers))
    gray_hold_mask = np.isin(gray_ids, list(holdout_speakers))
    dimension = int(train_features.shape[1])
    model = GrayPresenceHead(dimension, int(protocol["head"]["hidden_dimension"]), float(protocol["head"]["dropout"])).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(protocol["head"]["learning_rate"]), weight_decay=float(protocol["head"]["weight_decay"]))
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        GrayDataset(train_features, train_gray["presence"]), batch_size=int(protocol["head"]["batch_size"]),
        shuffle=True, generator=generator,
    )
    best_key = (-math.inf, -math.inf, -math.inf, -math.inf)
    best_epoch = 0
    history = []
    started = time.perf_counter()
    with writer_lock(root / protocol["output"]["writer_lock"]):
        for epoch in range(1, int(protocol["head"]["epochs"]) + 1):
            model.train()
            losses = []
            for features, labels in loader:
                features = features.to(device)
                labels = labels.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(features)
                positive_weight = torch.tensor(1.5, device=device)
                loss = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=positive_weight)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                losses.append(float(loss.detach().item()))
            scores = head_scores(model, dev_features, device)
            metrics, threshold = cascade_metrics(
                full_dev, dev_gray, scores, full_cal_mask, gray_cal_mask,
                float(protocol["cascade"]["high_probability"]), None,
            )
            key = (
                min(metrics["clean_target_recall"], metrics["complex_target_recall"]),
                metrics["overall_present_recall"], metrics["gray_selected_track_attribution"], -float(np.mean(losses)),
            )
            history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "selection_key": list(key), "calibration": metrics})
            atomic_torch(training_root / f"epoch_{epoch:02d}.pt", {
                "model": model.state_dict(), "epoch": epoch, "threshold_logit": threshold, "mean": mean, "std": std,
            })
            if key > best_key:
                best_key = key
                best_epoch = epoch
                atomic_torch(training_root / "best.pt", {
                    "model": model.state_dict(), "epoch": epoch, "threshold_logit": threshold, "mean": mean, "std": std,
                })
            print(
                f"P0f epoch {epoch}/{protocol['head']['epochs']} clean={metrics['clean_target_recall']:.4f} "
                f"complex={metrics['complex_target_recall']:.4f} attr={metrics['gray_selected_track_attribution']:.4f}", flush=True,
            )
        selected = torch.load(training_root / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(selected["model"])
        scores = head_scores(model, dev_features, device)
        calibration_metrics, _ = cascade_metrics(
            full_dev, dev_gray, scores, full_cal_mask, gray_cal_mask,
            float(protocol["cascade"]["high_probability"]), float(selected["threshold_logit"]),
        )
        holdout_metrics, _ = cascade_metrics(
            full_dev, dev_gray, scores, full_hold_mask, gray_hold_mask,
            float(protocol["cascade"]["high_probability"]), float(selected["threshold_logit"]),
        )
        feature_receipt_value = read_json(feature_receipt)
        equivalence = feature_receipt_value["batch_equivalence"]
        gate = protocol["dev_gate"]
        checks = {
            "target_absent_cp_upper": holdout_metrics["by_condition"]["target_absent"]["cp_upper_95"] <= float(gate["target_absent_cp_upper_95_le"]),
            "wrong_enrollment_cp_upper": holdout_metrics["by_condition"]["wrong_enrollment"]["cp_upper_95"] <= float(gate["wrong_enrollment_cp_upper_95_le"]),
            "clean_target_recall": holdout_metrics["clean_target_recall"] >= float(gate["clean_target_recall_ge"]),
            "complex_target_recall": holdout_metrics["complex_target_recall"] >= float(gate["complex_target_recall_ge"]),
            "overall_present_recall": holdout_metrics["overall_present_recall"] >= float(gate["overall_present_recall_ge"]),
            "gray_selected_track_attribution": holdout_metrics["gray_selected_track_attribution"] >= float(gate["gray_selected_track_attribution_ge"]),
            "trigger_rate": feature_receipt_value["trigger"]["dev"]["rate"] <= float(gate["trigger_rate_le"]),
            "batch_equivalence_max_abs": equivalence["max_abs"] <= float(gate["batch_equivalence_max_abs_le"]),
            "batch_equivalence_permutation": equivalence["permutation_rate"] >= float(gate["batch_equivalence_permutation_rate_ge"]),
        }
        passed = all(checks.values())
        decision = "GO_FREEZE_ONE_TIME_EXTERNAL_EVALUATION" if passed else "NO_GO_STOP_BEFORE_EVALUATION"
        receipt = {
            "schema_version": 1, "artifact_type": "V30_P0F_GRAY_DEV_RECEIPT", "created_at": utc_now(),
            "status": "V30_P0F_GRAY_DEV_PASS" if passed else "V30_P0F_GRAY_DEV_NO_GO",
            "decision": decision, "protocol_id": protocol["protocol_id"], "protocol_sha256": sha256_file(protocol_path),
            "runner_sha256": sha256_file(Path(__file__).resolve()), "feature_receipt_sha256": sha256_file(feature_receipt),
            "selected_checkpoint": {"path": str(training_root / "best.pt"), "sha256": sha256_file(training_root / "best.pt")},
            "best_epoch": best_epoch, "threshold_logit": float(selected["threshold_logit"]),
            "dev_partition": partition, "dev_metrics": {"calibration": calibration_metrics, "holdout": holdout_metrics},
            "gate_checks": checks, "history": history, "batch_equivalence": equivalence,
            "runtime_seconds": time.perf_counter() - started,
            "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / 1048576 if torch.cuda.is_available() else None,
            "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / 1048576 if torch.cuda.is_available() else None,
            "rss_mb": psutil.Process(os.getpid()).memory_info().rss / 1048576,
            "git": git_provenance(), "dataset_a_audio_passes": 0, "dataset_a_label_joins": 0,
            "evaluation_audio_reads": 0, "evaluation_embeddings": 0,
        }
        atomic_json(receipt_path, receipt, refuse_existing=True)
        return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("features", "train"))
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    args = parser.parse_args()
    result = extract_features(args.protocol) if args.stage == "features" else train(args.protocol)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
