"""V30 P0i: dual-backbone chunk identity consensus for the P0h gray cascade.

This successor remains external train/dev only.  It reuses P0h's frozen
ERes2NetV2 raw-chunk evidence, computes CAM++ evidence on the same separated
chunks, learns a permutation-equivariant track selector, and then trains a
small presence head.  Dataset A and the untouched external evaluation split
are deliberately out of scope for this runner.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import tempfile
import time
from collections import defaultdict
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
    atomic_json,
    atomic_npz,
    atomic_torch,
    embed_paths_true_batch,
    git_provenance,
    load_feature_split,
    read_json,
    read_jsonl,
    sha256_file,
    split_dev_by_speaker,
    utc_now,
    writer_lock,
)
from src.v30_waketrack_p0d_dev_score_analysis import collect
from src.v30_waketrack_p0f_mossformer_gray_cascade import (
    GrayDataset,
    GrayPresenceHead,
    cascade_metrics,
    head_scores,
    load_gray_split,
    load_p0e_model,
    si_sdr,
    sigmoid,
)
from src.v30_waketrack_p0h_raw_chunk_identity import (
    load_separator_model,
    normalize_raw,
    verify as verify_p0h,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = REPO_ROOT / "configs" / "v30_waketrack_p0i_dual_speaker_consensus.json"


def verify(protocol_path: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    protocol = read_json(protocol_path)
    if protocol.get("protocol_id") != "XH-202615-V30-WakeTrack-P0i-dual-speaker-consensus-v1":
        raise RuntimeError("unexpected P0i protocol")
    for key in ("dataset_a_audio_access", "dataset_a_label_access", "evaluation_audio_decode", "evaluation_embedding"):
        if int(protocol["boundary"][key]) != 0:
            raise RuntimeError(f"forbidden access: {key}")
    parents = protocol["parents"]
    checks = {
        Path(parents["quarantined_v1_receipt"]): parents["quarantined_v1_receipt_sha256"],
        (REPO_ROOT / parents["p0h_protocol"]).resolve(): parents["p0h_protocol_sha256"],
        Path(parents["p0h_feature_receipt"]): parents["p0h_feature_receipt_sha256"],
        Path(parents["p0h_no_go_receipt"]): parents["p0h_no_go_receipt_sha256"],
        (REPO_ROOT / parents["campp_batch_protocol"]).resolve(): parents["campp_batch_protocol_sha256"],
        Path(protocol["models"]["campp_checkpoint"]): protocol["models"]["campp_checkpoint_sha256"],
    }
    if "v2_no_go_receipt" in parents:
        checks[Path(parents["v2_no_go_receipt"])] = parents["v2_no_go_receipt_sha256"]
    if "batch_postmortem" in parents:
        checks[Path(parents["batch_postmortem"])] = parents["batch_postmortem_sha256"]
    for path, expected in checks.items():
        if not path.is_file() or sha256_file(path) != expected:
            raise RuntimeError(f"P0i parent mismatch: {path}")
    p0h_protocol, _p0f, feature_protocol = verify_p0h((REPO_ROOT / parents["p0h_protocol"]).resolve())
    return protocol, p0h_protocol, feature_protocol


def track_pair_features(scores: np.ndarray) -> np.ndarray:
    """Create per-track features; swapping tracks swaps rows exactly."""
    value = np.asarray(scores, dtype=np.float32)
    if value.shape[-2:] != (2, 2):
        raise ValueError(f"expected [..., 2 tracks, 2 backbones], got {value.shape}")
    eres = value[..., 0]
    campp = value[..., 1]
    return np.stack([eres, campp, eres * campp, np.abs(eres - campp)], axis=-1).astype(np.float32)


class TrackSelector(nn.Module):
    """A shared scorer makes the two-track selector permutation equivariant."""

    def __init__(self, dimension: int, hidden: int) -> None:
        super().__init__()
        self.scorer = nn.Sequential(
            nn.Linear(dimension, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 3 or features.shape[1] != 2:
            raise ValueError("TrackSelector expects [batch, 2, feature]")
        return self.scorer(features).squeeze(-1)


class ChunkDataset(Dataset):
    def __init__(self, features: np.ndarray, labels: np.ndarray, weights: np.ndarray) -> None:
        self.features = torch.from_numpy(features.astype(np.float32))
        self.labels = torch.from_numpy(labels.astype(np.int64))
        self.weights = torch.from_numpy(weights.astype(np.float32))

    def __len__(self) -> int:
        return int(self.labels.numel())

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.features[index], self.labels[index], self.weights[index]


@torch.no_grad()
def selector_probabilities(model: nn.Module, pair_features: np.ndarray, device: torch.device) -> np.ndarray:
    flat = pair_features.reshape(-1, 2, pair_features.shape[-1]).astype(np.float32)
    values = []
    model.eval()
    for start in range(0, len(flat), 1024):
        logits = model(torch.from_numpy(flat[start:start + 1024]).to(device))
        values.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(values, axis=0).reshape(*pair_features.shape[:-2], 2).astype(np.float32)


def consensus_feature_vector(
    p0h_features: np.ndarray,
    eres_scores: np.ndarray,
    campp_scores: np.ndarray,
    selector_probability: np.ndarray,
) -> np.ndarray:
    """Build a track-order invariant recipe vector from three chunks."""
    if eres_scores.shape != (3, 2) or campp_scores.shape != (3, 2) or selector_probability.shape != (3, 2):
        raise ValueError("P0i expects three chunks and two tracks")
    winner = selector_probability.argmax(axis=1)
    row = np.arange(3)
    selected_eres = eres_scores[row, winner]
    selected_campp = campp_scores[row, winner]
    selected_mean = (selected_eres + selected_campp) / 2.0
    confidence = selector_probability.max(axis=1)
    agreement = (eres_scores.argmax(axis=1) == campp_scores.argmax(axis=1)).astype(np.float32)
    campp_high = campp_scores.max(axis=1)
    campp_low = campp_scores.min(axis=1)
    campp_margin = campp_high - campp_low
    summaries = np.asarray([
        selected_eres.max(), selected_eres.mean(), selected_eres.min(), selected_eres.std(),
        selected_campp.max(), selected_campp.mean(), selected_campp.min(), selected_campp.std(),
        selected_mean.max(), selected_mean.mean(), selected_mean.min(), selected_mean.std(),
        confidence.mean(), confidence.min(), agreement.mean(),
        np.mean(winner[1:] != winner[:-1]),
    ], dtype=np.float32)
    return np.concatenate([
        np.asarray(p0h_features, dtype=np.float32),
        campp_high, campp_low, campp_margin,
        selected_eres, selected_campp, selected_mean, confidence, agreement,
        summaries,
    ]).astype(np.float32)


def _embedding_matrix(result: dict[str, np.ndarray], paths: list[Path]) -> np.ndarray:
    return np.stack([result[str(path.resolve())] for path in paths]).astype(np.float32)


def batch_equivalence_ladder(
    scorer: FunASRBatchSpeakerScorer,
    paths: list[Path],
    protocol: dict[str, Any],
) -> dict[str, Any]:
    gate = protocol["batch_equivalence"]
    probe_rows = int(gate["probe_rows"])
    if len(paths) < max(map(int, gate["tested_batch_sizes"])):
        raise RuntimeError("P0i batch ladder does not have enough fixed paths")
    reference_paths = paths[:probe_rows]
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    reference = _embedding_matrix(
        embed_paths_true_batch(scorer, reference_paths, int(gate["reference_batch_size"])),
        reference_paths,
    )
    reference_seconds = time.perf_counter() - started
    results = []
    previous_throughput = None
    low_gain_streak = 0
    for batch_size in map(int, gate["tested_batch_sizes"]):
        current_paths = paths[:batch_size]
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        output = embed_paths_true_batch(scorer, current_paths, batch_size)
        elapsed = time.perf_counter() - started
        matrix = _embedding_matrix(output, current_paths)
        compared = matrix[:probe_rows]
        max_abs = float(np.max(np.abs(compared - reference)))
        row_cosine = np.sum(compared * reference, axis=1)
        pair_delta = float(np.max(np.abs(compared @ compared.T - reference @ reference.T)))
        allocated = torch.cuda.max_memory_allocated() / 1048576
        reserved = torch.cuda.max_memory_reserved() / 1048576
        total = torch.cuda.get_device_properties(0).total_memory / 1048576
        free, _total = torch.cuda.mem_get_info()
        free_mb = free / 1048576
        throughput = batch_size / max(elapsed, 1e-9)
        gain = None if previous_throughput is None else throughput / previous_throughput - 1.0
        if gain is not None and gain < float(gate["stop_if_two_consecutive_throughput_gains_lt"]):
            low_gain_streak += 1
        else:
            low_gain_streak = 0
        previous_throughput = throughput
        checks = {
            "shape_and_order": matrix.shape == (batch_size, int(protocol["models"]["campp_embedding_dimension"])),
            "finite": bool(np.isfinite(matrix).all()),
            "max_abs": max_abs <= float(gate["max_abs_delta_le"]),
            "row_cosine": float(row_cosine.min()) >= float(gate["min_row_cosine_ge"]),
            "pairwise_cosine": pair_delta <= float(gate["max_pairwise_cosine_delta_le"]),
            "reserved_fraction": reserved / total <= float(gate["peak_reserved_fraction_le"]),
            "free_vram": free_mb >= float(gate["minimum_free_vram_mb"]),
        }
        results.append({
            "batch_size": batch_size, "seconds": elapsed, "rows_per_second": throughput,
            "throughput_gain": gain, "max_abs_delta": max_abs,
            "min_row_cosine": float(row_cosine.min()), "max_pairwise_cosine_delta": pair_delta,
            "peak_allocated_mb": allocated, "peak_reserved_mb": reserved,
            "total_vram_mb": total, "free_vram_mb": free_mb, "checks": checks,
        })
        if not all(checks.values()):
            raise RuntimeError(f"CAM++ batch equivalence failed at batch={batch_size}: {checks}")
        if low_gain_streak >= 2:
            break
    required = set(map(int, gate["tested_batch_sizes"]))
    observed = {int(row["batch_size"]) for row in results}
    if required != observed:
        raise RuntimeError(f"batch ladder stopped before required levels: {sorted(observed)}")
    return {
        "schema_version": 1, "artifact_type": "V30_P0I_BATCH_EQUIVALENCE_RECEIPT",
        "created_at": utc_now(), "status": "V30_P0I_BATCH_EQUIVALENCE_PASS",
        "reference_batch_size": int(gate["reference_batch_size"]),
        "reference_rows": probe_rows, "reference_seconds": reference_seconds,
        "levels": results,
    }


def _oracle_track(
    separated: np.ndarray,
    target: np.ndarray,
    other: np.ndarray,
) -> int:
    if np.sqrt(np.mean(target * target) + 1e-12) < 0.005:
        return -1
    if np.sqrt(np.mean(other * other) + 1e-12) < 0.005:
        quality = [si_sdr(separated[track], target) for track in range(2)]
    else:
        quality = [si_sdr(separated[track], target) - si_sdr(separated[track], other) for track in range(2)]
    return int(np.argmax(quality))


def extract(protocol_path: Path) -> dict[str, Any]:
    protocol_path = protocol_path.resolve()
    protocol, p0h, _feature_protocol = verify(protocol_path)
    root = Path(protocol["output"]["root"])
    receipt_path = root / protocol["output"]["feature_receipt"]
    if receipt_path.exists():
        return read_json(receipt_path)
    root.mkdir(parents=True, exist_ok=True)
    feature_dir = root / protocol["output"]["feature_dir"]
    feature_dir.mkdir(parents=True, exist_ok=True)
    recipes = {row["recipe_id"]: row for row in read_jsonl((REPO_ROOT / p0h["parents"]["recipes"]).resolve())}
    source_paths = {
        row["archive_member"]: Path(row["local_path"])
        for row in read_jsonl(Path(p0h["parents"]["source_manifest"]))
    }
    sample_rate = int(protocol["data"]["sample_rate_hz"])
    starts = list(map(int, protocol["data"]["chunk_start_samples"]))
    chunk_samples = int(float(protocol["data"]["chunk_seconds"]) * sample_rate)
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    batch_receipt: dict[str, Any] | None = None
    with writer_lock(root / protocol["output"]["writer_lock"]):
        wrapper, separator = load_separator_model(Path(p0h["models"]["clearvoice_runtime"]))
        scorer = FunASRBatchSpeakerScorer(
            model=protocol["models"]["campp_model_argument"], device="cuda", batch_input=True,
        )
        for split in ("train", "dev"):
            source = load_gray_split(p0h, split)
            shard_rows = int(protocol["data"]["feature_shard_rows"])
            for offset in range(0, len(source["presence"]), shard_rows):
                end = min(offset + shard_rows, len(source["presence"]))
                shard = feature_dir / f"{split}_{offset:05d}_{end - 1:05d}.npz"
                if shard.exists():
                    continue
                mixtures: list[np.ndarray] = []
                targets: list[np.ndarray] = []
                others: list[np.ndarray] = []
                enrollments: list[np.ndarray] = []
                for global_index in range(offset, end):
                    row = recipes[str(source["recipe_ids"][global_index])]
                    mixture, target, other, _present = build_lazy_mixture(
                        row, source_paths, sample_rate, float(p0h["data"]["source_segment_seconds"]),
                        float(p0h["data"]["mixture_seconds"]),
                    )
                    mixtures.append(mixture); targets.append(target); others.append(other)
                    audio, rate = sf.read(source_paths[row["enrollment_archive_member"]], dtype="float32")
                    if audio.ndim == 2:
                        audio = audio.mean(axis=1)
                    if rate != sample_rate:
                        import librosa
                        audio = librosa.resample(audio, orig_sr=rate, target_sr=sample_rate)
                    enrollments.append(np.pad(audio[:chunk_samples], (0, max(0, chunk_samples - len(audio)))))
                chunks = np.stack([
                    mixture[start:start + chunk_samples]
                    for mixture in mixtures for start in starts
                ]).astype(np.float32)
                separated_parts = []
                separation_batch = int(protocol["models"]["separation_true_batch"])
                for batch_start in range(0, len(chunks), separation_batch):
                    tensor = torch.from_numpy(chunks[batch_start:batch_start + separation_batch]).cuda()
                    with torch.inference_mode():
                        separated_parts.append(normalize_raw(separator(tensor)))
                separated = np.concatenate(separated_parts, axis=0)
                with tempfile.TemporaryDirectory(prefix="p0i_", dir=root) as temporary_name:
                    temporary = Path(temporary_name)
                    enrollment_paths = []
                    track_paths = []
                    mixture_paths = []
                    for local, audio in enumerate(enrollments):
                        path = temporary / f"r{local:03d}_enroll.wav"
                        sf.write(path, audio, sample_rate, subtype="PCM_16")
                        enrollment_paths.append(path)
                    for chunk_index in range(len(chunks)):
                        for track in range(2):
                            path = temporary / f"c{chunk_index:04d}_t{track}.wav"
                            sf.write(path, separated[chunk_index, track], sample_rate, subtype="PCM_16")
                            track_paths.append(path)
                    if batch_receipt is None:
                        for local, audio in enumerate(chunks[:64]):
                            path = temporary / f"m{local:03d}.wav"
                            sf.write(path, audio, sample_rate, subtype="PCM_16")
                            mixture_paths.append(path)
                        ladder_paths = enrollment_paths + track_paths + mixture_paths
                        if len(ladder_paths) < 512:
                            raise RuntimeError("first P0i shard cannot furnish 512 distinct batch-ladder paths")
                        batch_receipt = batch_equivalence_ladder(scorer, ladder_paths, protocol)
                        batch_receipt.update({
                            "protocol_id": protocol["protocol_id"],
                            "protocol_sha256": sha256_file(protocol_path),
                            "runner_sha256": sha256_file(Path(__file__).resolve()),
                            "dataset_a_audio_passes": 0, "dataset_a_label_joins": 0,
                            "evaluation_audio_reads": 0, "evaluation_embeddings": 0,
                        })
                        atomic_json(root / protocol["output"]["batch_receipt"], batch_receipt, refuse_existing=True)
                    paths = enrollment_paths + track_paths
                    embedded = embed_paths_true_batch(
                        scorer, paths, int(protocol["models"]["campp_true_batch"]),
                    )
                    enrollment_vectors = _embedding_matrix(embedded, enrollment_paths)
                    track_vectors = _embedding_matrix(embedded, track_paths).reshape(len(enrollments), len(starts), 2, -1)
                    campp_scores = np.einsum("rcd,rd->rc", track_vectors.reshape(-1, 2, track_vectors.shape[-1]), np.repeat(enrollment_vectors, len(starts), axis=0)).reshape(len(enrollments), len(starts), 2)
                    eres_scores = np.stack([
                        np.asarray(json.loads(str(value))["cosine"], dtype=np.float32)
                        for value in source["detail_json"][offset:end]
                    ])
                    if eres_scores.shape != campp_scores.shape:
                        raise RuntimeError(f"P0i backbone score shape mismatch: {eres_scores.shape} vs {campp_scores.shape}")
                    oracle = np.full((len(enrollments), len(starts)), -1, dtype=np.int8)
                    for local, global_index in enumerate(range(offset, end)):
                        if source["presence"][global_index] <= 0.5:
                            continue
                        for position, start in enumerate(starts):
                            chunk_index = local * len(starts) + position
                            oracle[local, position] = _oracle_track(
                                separated[chunk_index], targets[local][start:start + chunk_samples],
                                others[local][start:start + chunk_samples],
                            )
                    atomic_npz(
                        shard,
                        recipe_ids=source["recipe_ids"][offset:end],
                        conditions=source["conditions"][offset:end],
                        enrolled_speaker_ids=source["enrolled_speaker_ids"][offset:end],
                        presence=source["presence"][offset:end].astype(np.float32),
                        p0e_probability=source["p0e_probability"][offset:end].astype(np.float32),
                        p0h_features=source["features"][offset:end].astype(np.float32),
                        eres_scores=eres_scores.astype(np.float32),
                        campp_scores=campp_scores.astype(np.float32),
                        oracle_track=oracle,
                    )
                print(f"P0i dual features {split} {end}/{len(source['presence'])}", flush=True)
        del scorer, separator, wrapper
        gc.collect(); torch.cuda.empty_cache()
        shards = sorted(feature_dir.glob("*.npz"))
        receipt = {
            "schema_version": 1, "artifact_type": "V30_P0I_DUAL_SPEAKER_FEATURE_RECEIPT",
            "created_at": utc_now(), "status": "V30_P0I_DUAL_SPEAKER_FEATURES_COMPLETE",
            "protocol_id": protocol["protocol_id"], "protocol_sha256": sha256_file(protocol_path),
            "runner_sha256": sha256_file(Path(__file__).resolve()),
            "p0h_feature_receipt_sha256": sha256_file(Path(protocol["parents"]["p0h_feature_receipt"])),
            "batch_receipt_sha256": sha256_file(root / protocol["output"]["batch_receipt"]),
            "rows": sum(len(load_consensus_split(protocol, split)["presence"]) for split in ("train", "dev")),
            "shards": [{"path": str(path), "sha256": sha256_file(path)} for path in shards],
            "runtime_seconds": time.perf_counter() - started,
            "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / 1048576,
            "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / 1048576,
            "rss_mb": psutil.Process(os.getpid()).memory_info().rss / 1048576,
            "git": git_provenance(), "dataset_a_audio_passes": 0, "dataset_a_label_joins": 0,
            "evaluation_audio_reads": 0, "evaluation_embeddings": 0,
        }
        atomic_json(receipt_path, receipt, refuse_existing=True)
        return receipt


def load_consensus_split(protocol: dict[str, Any], split: str) -> dict[str, np.ndarray]:
    feature_dir = Path(protocol["output"]["root"]) / protocol["output"]["feature_dir"]
    pieces: dict[str, list[np.ndarray]] = defaultdict(list)
    for path in sorted(feature_dir.glob(f"{split}_*.npz")):
        with np.load(path, allow_pickle=False) as payload:
            for key in payload.files:
                pieces[key].append(payload[key])
    if not pieces:
        raise RuntimeError(f"missing P0i features: {split}")
    return {key: np.concatenate(values, axis=0) for key, values in pieces.items()}


def _selector_training_arrays(data: dict[str, np.ndarray], row_mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pair = track_pair_features(np.stack([data["eres_scores"], data["campp_scores"]], axis=-1))
    oracle = data["oracle_track"]
    valid = oracle >= 0
    if row_mask is not None:
        valid &= row_mask[:, None]
    features = pair[valid]
    labels = oracle[valid]
    disagreement = data["eres_scores"].argmax(axis=2) != data["campp_scores"].argmax(axis=2)
    weights = disagreement[valid].astype(np.float32)
    return features, labels, weights


def dual_metrics(
    full: dict[str, np.ndarray], gray: dict[str, np.ndarray], presence_scores: np.ndarray,
    selector_prob: np.ndarray, full_mask: np.ndarray, gray_mask: np.ndarray,
    high: float, threshold: float | None,
) -> tuple[dict[str, Any], float]:
    placeholder = dict(gray)
    placeholder["selected_correct"] = np.ones(len(gray["presence"]), dtype=np.int8)
    metrics, selected_threshold = cascade_metrics(
        full, placeholder, presence_scores, full_mask, gray_mask, high, threshold,
    )
    metrics.pop("gray_selected_track_attribution", None)
    predicted = selector_prob.argmax(axis=2)
    oracle = gray["oracle_track"]
    valid = (oracle >= 0) & gray_mask[:, None] & (gray["presence"][:, None] > 0.5)
    all_count = int(valid.sum())
    all_correct = int(np.sum((predicted == oracle) & valid))
    accepted_rows = gray_mask & (gray["presence"] > 0.5) & (presence_scores >= selected_threshold)
    accepted_valid = (oracle >= 0) & accepted_rows[:, None]
    accepted_count = int(accepted_valid.sum())
    accepted_correct = int(np.sum((predicted == oracle) & accepted_valid))
    metrics.update({
        "all_dynamic_chunk_attribution": all_correct / all_count if all_count else 0.0,
        "all_dynamic_chunk_correct": all_correct, "all_dynamic_chunk_valid": all_count,
        "accepted_dynamic_chunk_attribution": accepted_correct / accepted_count if accepted_count else 0.0,
        "accepted_dynamic_chunk_correct": accepted_correct,
        "accepted_dynamic_chunk_valid": accepted_count,
    })
    return metrics, selected_threshold


def train(protocol_path: Path) -> dict[str, Any]:
    protocol_path = protocol_path.resolve()
    protocol, p0h, feature_protocol = verify(protocol_path)
    root = Path(protocol["output"]["root"])
    feature_receipt = root / protocol["output"]["feature_receipt"]
    if not feature_receipt.is_file():
        raise RuntimeError("P0i features missing")
    training_root = root / protocol["output"]["training_dir"]
    receipt_path = training_root / protocol["output"]["training_receipt"]
    if receipt_path.exists():
        return read_json(receipt_path)
    training_root.mkdir(parents=True, exist_ok=True)
    train_data = load_consensus_split(protocol, "train")
    dev_data = load_consensus_split(protocol, "dev")
    seed = int(protocol["track_selector"]["seed"])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.cuda.reset_peak_memory_stats()
    device = torch.device("cuda")
    full_dev = load_feature_split(feature_protocol, "dev")
    p0e = load_p0e_model(p0h, feature_protocol, device)
    original = collect(p0e, full_dev, device)
    del p0e; torch.cuda.empty_cache()
    full_dev = dict(full_dev); full_dev["p0e_probability"] = sigmoid(original["presence_logit"])
    _cal, _hold, partition = split_dev_by_speaker(
        full_dev, int(protocol["dev_partition"]["seed"]), int(protocol["dev_partition"]["calibration_speakers"]),
    )
    calibration_speakers = set(partition["calibration_speakers"])
    holdout_speakers = set(partition["holdout_speakers"])
    full_ids = full_dev["enrolled_speaker_ids"].astype(str)
    gray_ids = dev_data["enrolled_speaker_ids"].astype(str)
    full_cal = np.isin(full_ids, list(calibration_speakers)); full_hold = np.isin(full_ids, list(holdout_speakers))
    gray_cal = np.isin(gray_ids, list(calibration_speakers)); gray_hold = np.isin(gray_ids, list(holdout_speakers))

    selector = TrackSelector(4, int(protocol["track_selector"]["hidden_dimension"])).to(device)
    optimizer = torch.optim.AdamW(
        selector.parameters(), lr=float(protocol["track_selector"]["learning_rate"]),
        weight_decay=float(protocol["track_selector"]["weight_decay"]),
    )
    selector_x, selector_y, selector_w = _selector_training_arrays(train_data)
    selector_w = 1.0 + selector_w * (float(protocol["track_selector"]["disagreement_weight"]) - 1.0)
    loader = DataLoader(
        ChunkDataset(selector_x, selector_y, selector_w),
        batch_size=int(protocol["track_selector"]["batch_size"]), shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    dev_pair = track_pair_features(np.stack([dev_data["eres_scores"], dev_data["campp_scores"]], axis=-1))
    selector_history = []
    best_selector = (-math.inf, -math.inf)
    selector_checkpoint = training_root / "track_selector.pt"
    started = time.perf_counter()
    with writer_lock(root / protocol["output"]["writer_lock"]):
        for epoch in range(1, int(protocol["track_selector"]["epochs"]) + 1):
            selector.train(); losses = []
            for features, labels, weights in loader:
                features = features.to(device); labels = labels.to(device); weights = weights.to(device)
                optimizer.zero_grad(set_to_none=True)
                raw = F.cross_entropy(selector(features), labels, reduction="none")
                loss = torch.sum(raw * weights) / torch.sum(weights)
                loss.backward(); torch.nn.utils.clip_grad_norm_(selector.parameters(), 5.0); optimizer.step()
                losses.append(float(loss.item()))
            probability = selector_probabilities(selector, dev_pair, device)
            predicted = probability.argmax(axis=2)
            valid = (dev_data["oracle_track"] >= 0) & gray_cal[:, None]
            accuracy = float(np.mean(predicted[valid] == dev_data["oracle_track"][valid]))
            mean_loss = float(np.mean(losses))
            selector_history.append({"epoch": epoch, "loss": mean_loss, "calibration_attribution": accuracy})
            key = (accuracy, -mean_loss)
            if key > best_selector:
                best_selector = key
                atomic_torch(selector_checkpoint, {"model": selector.state_dict(), "epoch": epoch})
        selector_state = torch.load(selector_checkpoint, map_location=device, weights_only=False)
        selector.load_state_dict(selector_state["model"])
        train_pair = track_pair_features(np.stack([train_data["eres_scores"], train_data["campp_scores"]], axis=-1))
        train_selector_probability = selector_probabilities(selector, train_pair, device)
        dev_selector_probability = selector_probabilities(selector, dev_pair, device)
        train_features = np.stack([
            consensus_feature_vector(a, b, c, d)
            for a, b, c, d in zip(
                train_data["p0h_features"], train_data["eres_scores"], train_data["campp_scores"],
                train_selector_probability, strict=True,
            )
        ])
        dev_features = np.stack([
            consensus_feature_vector(a, b, c, d)
            for a, b, c, d in zip(
                dev_data["p0h_features"], dev_data["eres_scores"], dev_data["campp_scores"],
                dev_selector_probability, strict=True,
            )
        ])
        mean = train_features.mean(axis=0).astype(np.float32)
        std = np.maximum(train_features.std(axis=0).astype(np.float32), 1e-4)
        x_train = (train_features - mean) / std
        x_dev = (dev_features - mean) / std
        head = GrayPresenceHead(
            x_train.shape[1], int(protocol["presence_head"]["hidden_dimension"]),
            float(protocol["presence_head"]["dropout"]),
        ).to(device)
        optimizer = torch.optim.AdamW(
            head.parameters(), lr=float(protocol["presence_head"]["learning_rate"]),
            weight_decay=float(protocol["presence_head"]["weight_decay"]),
        )
        presence_loader = DataLoader(
            GrayDataset(x_train, train_data["presence"]),
            batch_size=int(protocol["presence_head"]["batch_size"]), shuffle=True,
            generator=torch.Generator().manual_seed(int(protocol["presence_head"]["seed"])),
        )
        best_head = (-math.inf, -math.inf, -math.inf, -math.inf, -math.inf)
        best_epoch = 0
        history = []
        best_path = training_root / "best.pt"
        for epoch in range(1, int(protocol["presence_head"]["epochs"]) + 1):
            head.train(); losses = []
            for features, labels in presence_loader:
                features = features.to(device); labels = labels.to(device)
                optimizer.zero_grad(set_to_none=True)
                raw = F.binary_cross_entropy_with_logits(head(features), labels, reduction="none")
                weights = torch.where(
                    labels > 0.5,
                    torch.full_like(labels, float(protocol["presence_head"]["positive_weight"])),
                    torch.full_like(labels, float(protocol["presence_head"]["hard_negative_weight"])),
                )
                loss = torch.sum(raw * weights) / torch.sum(weights)
                loss.backward(); torch.nn.utils.clip_grad_norm_(head.parameters(), 5.0); optimizer.step()
                losses.append(float(loss.item()))
            scores = head_scores(head, x_dev, device)
            metrics, threshold = dual_metrics(
                full_dev, dev_data, scores, dev_selector_probability, full_cal, gray_cal,
                float(protocol["cascade"]["high_probability"]), None,
            )
            key = (
                min(metrics["clean_target_recall"], metrics["complex_target_recall"]),
                metrics["overall_present_recall"], metrics["accepted_dynamic_chunk_attribution"],
                metrics["all_dynamic_chunk_attribution"], -float(np.mean(losses)),
            )
            history.append({"epoch": epoch, "loss": float(np.mean(losses)), "selection_key": list(key), "calibration": metrics})
            if key > best_head:
                best_head = key; best_epoch = epoch
                atomic_torch(best_path, {
                    "presence_model": head.state_dict(), "track_selector": selector.state_dict(),
                    "epoch": epoch, "selector_epoch": int(selector_state["epoch"]),
                    "threshold_logit": threshold, "mean": mean, "std": std,
                })
            if epoch % 10 == 0:
                print(
                    f"P0i epoch {epoch} clean={metrics['clean_target_recall']:.4f} "
                    f"complex={metrics['complex_target_recall']:.4f} "
                    f"attr={metrics['accepted_dynamic_chunk_attribution']:.4f}", flush=True,
                )
        selected = torch.load(best_path, map_location=device, weights_only=False)
        head.load_state_dict(selected["presence_model"])
        scores = head_scores(head, x_dev, device)
        cal_metrics, _ = dual_metrics(
            full_dev, dev_data, scores, dev_selector_probability, full_cal, gray_cal,
            float(protocol["cascade"]["high_probability"]), float(selected["threshold_logit"]),
        )
        hold_metrics, _ = dual_metrics(
            full_dev, dev_data, scores, dev_selector_probability, full_hold, gray_hold,
            float(protocol["cascade"]["high_probability"]), float(selected["threshold_logit"]),
        )
        gate = protocol["dev_gate"]
        p0f_protocol = read_json((REPO_ROOT / read_json((REPO_ROOT / protocol["parents"]["p0h_protocol"]).resolve())["parents"]["p0f_protocol"]).resolve())
        p0f_receipt = read_json(Path(p0f_protocol["output"]["root"]) / p0f_protocol["output"]["feature_receipt"])
        checks = {
            "target_absent_cp_upper": hold_metrics["by_condition"]["target_absent"]["cp_upper_95"] <= float(gate["target_absent_cp_upper_95_le"]),
            "wrong_enrollment_cp_upper": hold_metrics["by_condition"]["wrong_enrollment"]["cp_upper_95"] <= float(gate["wrong_enrollment_cp_upper_95_le"]),
            "clean_target_recall": hold_metrics["clean_target_recall"] >= float(gate["clean_target_recall_ge"]),
            "complex_target_recall": hold_metrics["complex_target_recall"] >= float(gate["complex_target_recall_ge"]),
            "overall_present_recall": hold_metrics["overall_present_recall"] >= float(gate["overall_present_recall_ge"]),
            "all_dynamic_chunk_attribution": hold_metrics["all_dynamic_chunk_attribution"] >= float(gate["all_dynamic_chunk_attribution_ge"]),
            "accepted_dynamic_chunk_attribution": hold_metrics["accepted_dynamic_chunk_attribution"] >= float(gate["accepted_dynamic_chunk_attribution_ge"]),
            "trigger_rate": p0f_receipt["trigger"]["dev"]["rate"] <= float(gate["trigger_rate_le"]),
        }
        passed = all(checks.values())
        receipt = {
            "schema_version": 1, "artifact_type": "V30_P0I_DUAL_SPEAKER_DEV_RECEIPT",
            "created_at": utc_now(),
            "status": "V30_P0I_DUAL_SPEAKER_DEV_PASS" if passed else "V30_P0I_DUAL_SPEAKER_DEV_NO_GO",
            "decision": "GO_FREEZE_ONE_TIME_EXTERNAL_EVALUATION" if passed else "NO_GO_STOP_BEFORE_EVALUATION",
            "protocol_id": protocol["protocol_id"], "protocol_sha256": sha256_file(protocol_path),
            "runner_sha256": sha256_file(Path(__file__).resolve()),
            "feature_receipt_sha256": sha256_file(feature_receipt),
            "selected_checkpoint": {"path": str(best_path), "sha256": sha256_file(best_path)},
            "selector_checkpoint": {"path": str(selector_checkpoint), "sha256": sha256_file(selector_checkpoint)},
            "selector_best_epoch": int(selector_state["epoch"]), "best_epoch": best_epoch,
            "threshold_logit": float(selected["threshold_logit"]), "dev_partition": partition,
            "dev_metrics": {"calibration": cal_metrics, "holdout": hold_metrics},
            "gate_checks": checks, "selector_history": selector_history, "history": history,
            "runtime_seconds": time.perf_counter() - started,
            "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / 1048576,
            "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / 1048576,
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
    result = extract(args.protocol) if args.stage == "features" else train(args.protocol)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
