"""V30 P0c: frozen CAM++ mixture-window features plus temporal target tracking.

This successor is intentionally isolated from competition inference.  It only
reads the frozen P0b train/dev recipes.  Evaluation and Dataset A are rejected
by construction.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import math
import os
import random
import subprocess
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import psutil
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import beta
from torch.utils.data import DataLoader, Dataset

from src.batched_speaker import FunASRBatchSpeakerScorer
from src.v30_waketrack_p0b_train import build_lazy_mixture


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = REPO_ROOT / "configs" / "v30_waketrack_p0c_campp_temporal_protocol.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def atomic_json(path: Path, value: Any, *, refuse_existing: bool = False) -> None:
    if refuse_existing and path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_torch(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    torch.save(value, temporary)
    os.replace(temporary, path)


def atomic_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temporary, path)


@contextlib.contextmanager
def writer_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        prior = read_json(path)
        pid = int(prior.get("pid", -1))
        if pid > 0 and psutil.pid_exists(pid):
            raise RuntimeError(f"active V30 P0c writer exists: pid={pid}")
        archived = path.with_name(path.name + ".stale." + utc_now().replace(":", "-"))
        os.replace(path, archived)
    atomic_json(path, {"pid": os.getpid(), "created_at": utc_now()})
    try:
        yield
    finally:
        if path.exists():
            path.unlink()


def git_provenance() -> dict[str, Any]:
    def run(*args: str) -> str:
        value = subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True,
            encoding="utf-8", errors="replace", check=False,
        )
        return value.stdout.strip()

    status = run("status", "--short")
    return {
        "commit": run("rev-parse", "HEAD"),
        "dirty": bool(status),
        "status_entry_count": len(status.splitlines()) if status else 0,
        "status_sha256": hashlib.sha256(status.encode("utf-8")).hexdigest().upper(),
        "tracked_diff_stat": run("diff", "--stat"),
        "v30_status": run("status", "--short", "--", "configs/v30*", "src/v30*", "tests/test_v30*", "docs/v30*"),
    }


def append_matrix(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def verify_protocol(protocol_path: Path) -> dict[str, Any]:
    protocol = read_json(protocol_path)
    if protocol.get("protocol_id") not in {
        "XH-202615-V30-WakeTrack-P0c-CAMPP-temporal-v1",
        "XH-202615-V30-WakeTrack-P0c-CAMPP-temporal-v1b-batch512",
        "XH-202615-V30-WakeTrack-P0c-CAMPP-temporal-v1c-truebatch512",
    }:
        raise RuntimeError("unexpected protocol id")
    if set(protocol["data"]["allowed_splits"]) != {"train", "dev"}:
        raise RuntimeError("P0c feature protocol must be train/dev only")
    if int(protocol["boundary"]["evaluation_audio_decode"]) != 0:
        raise RuntimeError("evaluation access must remain zero")
    checks = {
        Path(protocol["parents"]["v1_no_go_receipt"]): protocol["parents"]["v1_no_go_receipt_sha256"],
        (REPO_ROOT / protocol["parents"]["recipes"]).resolve(): protocol["parents"]["recipes_sha256"],
        Path(protocol["parents"]["source_manifest"]): protocol["parents"]["source_manifest_sha256"],
        Path(protocol["parents"]["enrollment_npz"]): protocol["parents"]["enrollment_npz_sha256"],
        Path(protocol["parents"]["enrollment_receipt"]): protocol["parents"]["enrollment_receipt_sha256"],
        Path(protocol["speaker_model"]["checkpoint"]): protocol["speaker_model"]["checkpoint_sha256"],
    }
    for path, expected in checks.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        actual = sha256_file(path)
        if actual != expected:
            raise RuntimeError(f"SHA256 mismatch: {path}: {actual} != {expected}")
    return protocol


def load_inputs(protocol: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Path], dict[str, np.ndarray]]:
    recipes = read_jsonl((REPO_ROOT / protocol["parents"]["recipes"]).resolve())
    allowed = set(protocol["data"]["allowed_splits"])
    rows = [row for row in recipes if row["split"] in allowed]
    counts = defaultdict(int)
    for row in rows:
        counts[row["split"]] += 1
    expected = int(protocol["data"]["expected_rows_per_split"])
    if counts != {"train": expected, "dev": expected}:
        raise RuntimeError(f"unexpected train/dev rows: {dict(counts)}")
    source_rows = read_jsonl(Path(protocol["parents"]["source_manifest"]))
    source_paths = {row["archive_member"]: Path(row["local_path"]) for row in source_rows}
    with np.load(Path(protocol["parents"]["enrollment_npz"]), allow_pickle=False) as payload:
        members = payload["archive_members"].astype(str).tolist()
        matrix = payload["embeddings"].astype(np.float32)
    dimension = int(protocol["speaker_model"]["embedding_dimension"])
    if matrix.shape != (len(members), dimension) or not np.isfinite(matrix).all():
        raise RuntimeError(f"invalid enrollment array: {matrix.shape}")
    if not np.allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=1e-4):
        raise RuntimeError("enrollment embeddings are not normalized")
    embeddings = dict(zip(members, matrix, strict=True))
    for row in rows:
        if row["enrollment_archive_member"] not in embeddings:
            raise RuntimeError(f"missing enrollment embedding: {row['recipe_id']}")
        for key in ("target_archive_member", "interferer_archive_member"):
            member = row.get(key)
            if member and (member not in source_paths or not source_paths[member].is_file()):
                raise FileNotFoundError(member)
    return rows, source_paths, embeddings


def window_arrays(
    mixture: np.ndarray,
    target: np.ndarray,
    other: np.ndarray,
    sample_rate: int,
    window_seconds: float,
    hop_seconds: float,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    window = int(round(sample_rate * window_seconds))
    hop = int(round(sample_rate * hop_seconds))
    starts = list(range(0, mixture.size - window + 1, hop))
    windows = [mixture[start:start + window] for start in starts]
    energy = np.asarray([np.sqrt(np.mean(value * value) + 1e-8) for value in windows], dtype=np.float32)
    target_rms = np.asarray([
        np.sqrt(np.mean(target[start:start + window] ** 2) + 1e-8) for start in starts
    ], dtype=np.float32)
    other_rms = np.asarray([
        np.sqrt(np.mean(other[start:start + window] ** 2) + 1e-8) for start in starts
    ], dtype=np.float32)
    dominance = np.zeros(len(starts), dtype=np.int8)
    dominance[target_rms > other_rms * 1.05] = 1
    dominance[other_rms > target_rms * 1.05] = -1
    return windows, energy, target_rms, other_rms, dominance


def embed_paths_true_batch(
    scorer: FunASRBatchSpeakerScorer,
    paths: list[Path],
    model_batch_size: int,
) -> dict[str, np.ndarray]:
    """Parse CAM++'s one-result-per-internal-batch output without fallback."""
    output = scorer.model.generate(
        input=[str(path) for path in paths],
        disable_pbar=True,
        batch_size=int(model_batch_size),
    )
    matrices: list[torch.Tensor] = []
    for item in output:
        if not isinstance(item, dict) or "spk_embedding" not in item:
            raise RuntimeError("CAM++ true-batch output lacks spk_embedding")
        matrix = item["spk_embedding"].detach().float()
        if matrix.ndim == 1:
            matrix = matrix.unsqueeze(0)
        if matrix.ndim != 2:
            raise RuntimeError(f"unexpected CAM++ true-batch shape: {tuple(matrix.shape)}")
        matrices.append(matrix)
    combined = torch.cat(matrices, dim=0)
    if combined.shape[0] != len(paths):
        raise RuntimeError(f"CAM++ true-batch row mismatch: {combined.shape[0]} != {len(paths)}")
    combined = F.normalize(combined, p=2, dim=1).cpu().numpy().astype(np.float32)
    if not np.isfinite(combined).all():
        raise RuntimeError("CAM++ true-batch embeddings contain NaN/Inf")
    return {str(path.resolve()): vector for path, vector in zip(paths, combined, strict=True)}


def validate_shard(path: Path, rows: int, windows: int, dimension: int) -> None:
    with np.load(path, allow_pickle=False) as payload:
        if payload["window_embeddings"].shape != (rows, windows, dimension):
            raise RuntimeError(f"invalid feature shard shape: {path}")
        if payload["enrollment_embeddings"].shape != (rows, dimension):
            raise RuntimeError(f"invalid enrollment shard shape: {path}")
        if not np.isfinite(payload["window_embeddings"]).all():
            raise RuntimeError(f"non-finite embeddings: {path}")


def extract_features(protocol_path: Path) -> dict[str, Any]:
    protocol_path = protocol_path.resolve()
    protocol = verify_protocol(protocol_path)
    root = Path(protocol["output"]["root"])
    receipt_path = root / protocol["output"]["feature_receipt"]
    if receipt_path.exists():
        receipt = read_json(receipt_path)
        if receipt.get("status") != "V30_P0C_CAMPP_TEMPORAL_FEATURES_COMPLETE":
            raise RuntimeError("existing P0c feature receipt is not complete")
        return receipt
    root.mkdir(parents=True, exist_ok=True)
    rows, source_paths, enrollment_embeddings = load_inputs(protocol)
    feature_dir = root / protocol["output"]["feature_dir"]
    feature_dir.mkdir(parents=True, exist_ok=True)
    lock = root / protocol["output"]["writer_lock"]
    sample_rate = int(protocol["data"]["sample_rate_hz"])
    window_count = int(protocol["data"]["window_count"])
    dimension = int(protocol["speaker_model"]["embedding_dimension"])
    shard_rows = int(protocol["data"]["feature_shard_rows"])
    process = psutil.Process(os.getpid())
    started = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    with writer_lock(lock):
        scorer = FunASRBatchSpeakerScorer(
            model=protocol["speaker_model"]["model_argument"],
            device=protocol["speaker_model"]["device"], batch_input=True,
        )
        completed = 0
        for split in ("train", "dev"):
            split_rows = sorted((row for row in rows if row["split"] == split), key=lambda row: row["recipe_id"])
            for offset in range(0, len(split_rows), shard_rows):
                chunk = split_rows[offset:offset + shard_rows]
                shard = feature_dir / f"{split}_{offset:05d}_{offset + len(chunk) - 1:05d}.npz"
                if shard.exists():
                    validate_shard(shard, len(chunk), window_count, dimension)
                    completed += len(chunk)
                    continue
                all_windows: list[np.ndarray] = []
                energies: list[np.ndarray] = []
                activities: list[np.ndarray] = []
                dominances: list[np.ndarray] = []
                enrollments: list[np.ndarray] = []
                presences: list[float] = []
                conditions: list[str] = []
                enrolled_speaker_ids: list[str] = []
                recipe_ids: list[str] = []
                with tempfile.TemporaryDirectory(prefix="p0c_", dir=root) as temporary_name:
                    temporary = Path(temporary_name)
                    paths: list[Path] = []
                    for row_index, row in enumerate(chunk):
                        mixture, target, other, present = build_lazy_mixture(
                            row, source_paths, sample_rate,
                            float(protocol["data"]["source_segment_seconds"]),
                            float(protocol["data"]["mixture_seconds"]),
                        )
                        windows, energy, target_rms, _other_rms, dominance = window_arrays(
                            mixture, target, other, sample_rate,
                            float(protocol["data"]["window_seconds"]),
                            float(protocol["data"]["hop_seconds"]),
                        )
                        if len(windows) != window_count:
                            raise RuntimeError(f"window count mismatch: {row['recipe_id']}: {len(windows)}")
                        for window_index, waveform in enumerate(windows):
                            path = temporary / f"r{row_index:03d}_w{window_index:02d}.wav"
                            sf.write(path, waveform, sample_rate, subtype="PCM_16")
                            paths.append(path)
                        energies.append(energy)
                        activities.append((target_rms >= float(protocol["data"]["activity_rms_threshold"])).astype(np.float32))
                        dominances.append(dominance)
                        enrollments.append(enrollment_embeddings[row["enrollment_archive_member"]])
                        presences.append(present)
                        conditions.append(row["condition"])
                        enrolled_speaker_ids.append(str(row["enrolled_speaker_id"]))
                        recipe_ids.append(row["recipe_id"])
                    subbatch = int(protocol["speaker_model"]["inference_subbatch"])
                    embedded: dict[str, np.ndarray] = {}
                    for start in range(0, len(paths), subbatch):
                        batch_paths = paths[start:start + subbatch]
                        embedded.update(embed_paths_true_batch(
                            scorer,
                            batch_paths,
                            int(protocol["speaker_model"]["model_batch_size"]),
                        ))
                    for row_index in range(len(chunk)):
                        all_windows.append(np.stack([
                            embedded[str((temporary / f"r{row_index:03d}_w{window_index:02d}.wav").resolve())]
                            for window_index in range(window_count)
                        ]))
                atomic_npz(
                    shard,
                    recipe_ids=np.asarray(recipe_ids), conditions=np.asarray(conditions),
                    enrolled_speaker_ids=np.asarray(enrolled_speaker_ids),
                    window_embeddings=np.stack(all_windows).astype(np.float32),
                    enrollment_embeddings=np.stack(enrollments).astype(np.float32),
                    log_energy=np.log(np.stack(energies).astype(np.float32) + 1e-5),
                    target_activity=np.stack(activities).astype(np.float32),
                    dominance=np.stack(dominances).astype(np.int8),
                    presence=np.asarray(presences, dtype=np.float32),
                )
                validate_shard(shard, len(chunk), window_count, dimension)
                completed += len(chunk)
                print(f"P0c CAM++ features {completed}/{len(rows)}", flush=True)
        elapsed = time.perf_counter() - started
        shards = sorted(feature_dir.glob("*.npz"))
        receipt = {
            "schema_version": 1,
            "artifact_type": "V30_P0C_CAMPP_TEMPORAL_FEATURE_RECEIPT",
            "protocol_id": protocol["protocol_id"],
            "created_at": utc_now(),
            "status": "V30_P0C_CAMPP_TEMPORAL_FEATURES_COMPLETE",
            "rows": completed,
            "shards": [{"path": str(path), "sha256": sha256_file(path)} for path in shards],
            "runtime_seconds": elapsed,
            "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / 1048576 if torch.cuda.is_available() else None,
            "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / 1048576 if torch.cuda.is_available() else None,
            "rss_mb": process.memory_info().rss / 1048576,
            "protocol_sha256": sha256_file(protocol_path),
            "runner_sha256": sha256_file(Path(__file__).resolve()),
            "git": git_provenance(),
            "dataset_a_audio_passes": 0,
            "dataset_a_label_joins": 0,
            "evaluation_audio_reads": 0,
            "evaluation_embeddings": 0,
        }
        atomic_json(receipt_path, receipt, refuse_existing=True)
        return receipt


def load_feature_split(protocol: dict[str, Any], split: str) -> dict[str, np.ndarray]:
    feature_dir = Path(protocol["output"]["root"]) / protocol["output"]["feature_dir"]
    pieces: dict[str, list[np.ndarray]] = defaultdict(list)
    for path in sorted(feature_dir.glob(f"{split}_*.npz")):
        with np.load(path, allow_pickle=False) as payload:
            for key in payload.files:
                pieces[key].append(payload[key])
    if not pieces:
        raise RuntimeError(f"no feature shards for {split}")
    result = {key: np.concatenate(values, axis=0) for key, values in pieces.items()}
    expected = int(protocol["data"]["expected_rows_per_split"])
    if result["presence"].shape[0] != expected:
        raise RuntimeError(f"incomplete {split} features")
    return result


class FeatureDataset(Dataset):
    def __init__(self, arrays: dict[str, np.ndarray]) -> None:
        self.arrays = arrays

    def __len__(self) -> int:
        return int(self.arrays["presence"].shape[0])

    def __getitem__(self, index: int) -> dict[str, Any]:
        return {
            "window": torch.from_numpy(self.arrays["window_embeddings"][index]),
            "enrollment": torch.from_numpy(self.arrays["enrollment_embeddings"][index]),
            "energy": torch.from_numpy(self.arrays["log_energy"][index]),
            "activity": torch.from_numpy(self.arrays["target_activity"][index]),
            "dominance": torch.from_numpy(self.arrays["dominance"][index].astype(np.int64)),
            "presence": torch.tensor(self.arrays["presence"][index], dtype=torch.float32),
            "condition": str(self.arrays["conditions"][index]),
            "speaker_id": str(self.arrays["enrolled_speaker_ids"][index]),
            "recipe_id": str(self.arrays["recipe_ids"][index]),
        }


class CAMPPTemporalHead(nn.Module):
    def __init__(self, embedding_dim: int, frame_dim: int, hidden: int, layers: int, dropout: float) -> None:
        super().__init__()
        pair_dim = embedding_dim * 4 + 2
        self.frame = nn.Sequential(
            nn.Linear(pair_dim, frame_dim), nn.LayerNorm(frame_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(frame_dim, frame_dim), nn.GELU(),
        )
        self.temporal = nn.GRU(
            frame_dim, hidden, num_layers=layers, batch_first=True,
            bidirectional=True, dropout=dropout if layers > 1 else 0.0,
        )
        self.activity = nn.Linear(hidden * 2, 1)
        self.presence = nn.Sequential(nn.Linear(hidden * 4 + 2, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, window: torch.Tensor, enrollment: torch.Tensor, energy: torch.Tensor) -> dict[str, torch.Tensor]:
        anchor = enrollment[:, None, :].expand_as(window)
        cosine = (window * anchor).sum(dim=-1, keepdim=True)
        pair = torch.cat((window, anchor, window * anchor, torch.abs(window - anchor), cosine, energy[..., None]), dim=-1)
        frame = self.frame(pair)
        encoded, _ = self.temporal(frame)
        activity_logits = self.activity(encoded).squeeze(-1)
        top2 = torch.topk(activity_logits, k=min(2, activity_logits.shape[1]), dim=1).values.mean(dim=1, keepdim=True)
        summary = torch.cat((encoded.max(dim=1).values, encoded.mean(dim=1), top2, cosine.max(dim=1).values), dim=-1)
        presence_logits = self.presence(summary).squeeze(-1)
        return {"activity_logits": activity_logits, "presence_logits": presence_logits, "cosine": cosine.squeeze(-1)}


def ranking_loss(logits: torch.Tensor, dominance: torch.Tensor, margin: float) -> torch.Tensor:
    losses: list[torch.Tensor] = []
    for row_logits, row_dominance in zip(logits, dominance, strict=True):
        target_values = row_logits[row_dominance > 0]
        other_values = row_logits[row_dominance < 0]
        if target_values.numel() and other_values.numel():
            losses.append(F.relu(float(margin) - target_values.mean() + other_values.mean()))
    return torch.stack(losses).mean() if losses else logits.sum() * 0.0


def loss_terms(outputs: dict[str, torch.Tensor], batch: dict[str, Any], config: dict[str, Any]) -> dict[str, torch.Tensor]:
    activity = F.binary_cross_entropy_with_logits(outputs["activity_logits"], batch["activity"])
    presence = F.binary_cross_entropy_with_logits(outputs["presence_logits"], batch["presence"])
    ranking = ranking_loss(outputs["activity_logits"], batch["dominance"], float(config["ranking_margin"]))
    total = (
        float(config["activity_loss_weight"]) * activity
        + float(config["presence_loss_weight"]) * presence
        + float(config["ranking_loss_weight"]) * ranking
    )
    return {"total": total, "activity": activity, "presence": presence, "ranking": ranking}


def cp_upper(errors: int, total: int, alpha: float = 0.05) -> float:
    if total <= 0:
        return 1.0
    if errors >= total:
        return 1.0
    return float(beta.ppf(1.0 - alpha, errors + 1, total - errors))


def select_threshold(scores: np.ndarray, labels: np.ndarray, cp_limit: float) -> tuple[float, dict[str, float]]:
    negatives = scores[labels == 0]
    candidates = np.unique(np.concatenate((
        [np.nextafter(scores.max(), np.inf)],
        negatives,
        np.nextafter(negatives, np.inf),
        [np.nextafter(negatives.min(), -np.inf)],
    )))
    best: tuple[float, float, int, float] | None = None
    positives = labels == 1
    for threshold in candidates:
        false_accepts = int(np.sum(negatives >= threshold))
        upper = cp_upper(false_accepts, len(negatives))
        if upper > cp_limit:
            continue
        recall = float(np.mean(scores[positives] >= threshold))
        candidate = (recall, -float(threshold), false_accepts, upper)
        if best is None or candidate[:2] > best[:2]:
            best = candidate
    if best is None:
        raise RuntimeError("no threshold satisfies CP upper bound")
    recall, negative_threshold, false_accepts, upper = best
    threshold = -negative_threshold
    return threshold, {
        "recall": recall, "false_accepts": false_accepts,
        "negative_count": int(len(negatives)), "fpr": false_accepts / len(negatives), "cp_upper_95": upper,
    }


def move_numeric(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}


@torch.no_grad()
def dev_loss(model: nn.Module, loader: DataLoader, device: torch.device, config: dict[str, Any]) -> float:
    model.eval()
    values = []
    for batch in loader:
        batch = move_numeric(batch, device)
        values.append(float(loss_terms(model(batch["window"], batch["enrollment"], batch["energy"]), batch, config)["total"].item()))
    return float(np.mean(values))


@torch.no_grad()
def dev_metrics(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    gate: dict[str, Any],
    fixed_threshold: float | None = None,
) -> dict[str, Any]:
    model.eval()
    scores: list[float] = []
    labels: list[int] = []
    conditions: list[str] = []
    attribution: list[bool] = []
    for batch in loader:
        batch = move_numeric(batch, device)
        outputs = model(batch["window"], batch["enrollment"], batch["energy"])
        probability = torch.sigmoid(outputs["presence_logits"]).cpu().numpy()
        activity = torch.sigmoid(outputs["activity_logits"]).cpu().numpy()
        dominance = batch["dominance"].cpu().numpy()
        scores.extend(probability.tolist())
        labels.extend(batch["presence"].cpu().numpy().astype(int).tolist())
        conditions.extend(list(batch["condition"]))
        for row_activity, row_dominance in zip(activity, dominance, strict=True):
            target_values = row_activity[row_dominance > 0]
            other_values = row_activity[row_dominance < 0]
            if target_values.size and other_values.size:
                attribution.append(bool(target_values.mean() > other_values.mean()))
    score_array = np.asarray(scores)
    label_array = np.asarray(labels)
    cp_limit = min(float(gate["target_absent_cp_upper_95_le"]), float(gate["wrong_enrollment_cp_upper_95_le"]))
    if fixed_threshold is None:
        threshold, operating = select_threshold(score_array, label_array, cp_limit)
    else:
        threshold = float(fixed_threshold)
        negative_mask = label_array == 0
        false_accepts = int(np.sum(score_array[negative_mask] >= threshold))
        negative_count = int(negative_mask.sum())
        operating = {
            "recall": float(np.mean(score_array[label_array == 1] >= threshold)),
            "false_accepts": false_accepts,
            "negative_count": negative_count,
            "fpr": false_accepts / negative_count,
            "cp_upper_95": cp_upper(false_accepts, negative_count),
        }
    condition_metrics: dict[str, Any] = {}
    for condition in sorted(set(conditions)):
        mask = np.asarray([value == condition for value in conditions])
        condition_metrics[condition] = {
            "count": int(mask.sum()), "presence_rate": float(np.mean(score_array[mask] >= threshold)),
            "mean_score": float(np.mean(score_array[mask])),
        }
    complex_conditions = {"sequential_two_speaker", "partial_overlap", "strong_overlap"}
    complex_mask = np.asarray([value in complex_conditions for value in conditions]) & (label_array == 1)
    clean_mask = np.asarray([value == "clean_target_present" for value in conditions])
    negative_by_condition: dict[str, Any] = {}
    for condition in ("target_absent", "wrong_enrollment"):
        mask = np.asarray([value == condition for value in conditions])
        errors = int(np.sum(score_array[mask] >= threshold))
        total = int(mask.sum())
        negative_by_condition[condition] = {
            "false_accepts": errors,
            "count": total,
            "fpr": errors / total if total else 1.0,
            "cp_upper_95": cp_upper(errors, total),
        }
    return {
        "presence_threshold": threshold,
        "presence": operating,
        "clean_target_recall": float(np.mean(score_array[clean_mask] >= threshold)),
        "complex_target_recall": float(np.mean(score_array[complex_mask] >= threshold)),
        "separable_window_attribution_accuracy": float(np.mean(attribution)) if attribution else 0.0,
        "separable_window_attribution_rows": len(attribution),
        "negative_by_condition": negative_by_condition,
        "condition_metrics": condition_metrics,
    }


def subset_arrays(arrays: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, np.ndarray]:
    return {key: value[mask] for key, value in arrays.items()}


def split_dev_by_speaker(
    arrays: dict[str, np.ndarray], seed: int, calibration_count: int
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    speakers = sorted(set(arrays["enrolled_speaker_ids"].astype(str).tolist()))
    ranked = sorted(
        speakers,
        key=lambda speaker: hashlib.sha256(f"{seed}:{speaker}".encode("utf-8")).hexdigest(),
    )
    calibration = set(ranked[:calibration_count])
    holdout = set(ranked[calibration_count:])
    if not calibration or not holdout or calibration & holdout:
        raise RuntimeError("invalid dev speaker partition")
    calibration_mask = np.asarray([str(value) in calibration for value in arrays["enrolled_speaker_ids"]])
    holdout_mask = np.asarray([str(value) in holdout for value in arrays["enrolled_speaker_ids"]])
    if np.any(calibration_mask & holdout_mask) or not np.all(calibration_mask | holdout_mask):
        raise RuntimeError("dev speaker partition row mismatch")
    return (
        subset_arrays(arrays, calibration_mask),
        subset_arrays(arrays, holdout_mask),
        {"calibration_speakers": sorted(calibration), "holdout_speakers": sorted(holdout)},
    )


def counterfactual_loss(model: nn.Module, batch: dict[str, Any]) -> torch.Tensor:
    count = int(batch["enrollment"].shape[0])
    if count < 2:
        return batch["enrollment"].sum() * 0.0
    speaker_ids = list(batch["speaker_id"])
    swapped = torch.roll(batch["enrollment"], shifts=1, dims=0)
    swapped_ids = speaker_ids[-1:] + speaker_ids[:-1]
    valid = torch.tensor(
        [left != right for left, right in zip(speaker_ids, swapped_ids, strict=True)],
        device=swapped.device,
        dtype=torch.bool,
    )
    if not bool(valid.any()):
        return swapped.sum() * 0.0
    outputs = model(batch["window"], swapped, batch["energy"])
    presence = F.binary_cross_entropy_with_logits(
        outputs["presence_logits"][valid], torch.zeros_like(outputs["presence_logits"][valid])
    )
    activity = F.binary_cross_entropy_with_logits(
        outputs["activity_logits"][valid], torch.zeros_like(outputs["activity_logits"][valid])
    )
    return presence + activity


def train(protocol_path: Path, smoke: bool = False) -> dict[str, Any]:
    protocol_path = protocol_path.resolve()
    protocol = verify_protocol(protocol_path)
    root = Path(protocol["output"]["root"])
    feature_receipt = root / protocol["output"]["feature_receipt"]
    if not feature_receipt.is_file() or read_json(feature_receipt).get("status") != "V30_P0C_CAMPP_TEMPORAL_FEATURES_COMPLETE":
        raise RuntimeError("complete P0c features required")
    training_root = root / protocol["output"]["training_dir"] / ("smoke" if smoke else "full")
    receipt_path = training_root / ("SMOKE_RECEIPT.json" if smoke else protocol["output"]["training_receipt"])
    if receipt_path.exists():
        return read_json(receipt_path)
    lock = root / protocol["output"]["writer_lock"]
    train_arrays = load_feature_split(protocol, "train")
    dev_arrays = load_feature_split(protocol, "dev")
    if smoke:
        for arrays in (train_arrays, dev_arrays):
            for key in list(arrays):
                arrays[key] = arrays[key][:128]
    seed = int(protocol["training"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_config = protocol["model"]
    model = CAMPPTemporalHead(
        int(protocol["speaker_model"]["embedding_dimension"]), int(model_config["frame_dimension"]),
        int(model_config["hidden_dimension"]), int(model_config["recurrent_layers"]), float(model_config["dropout"]),
    ).to(device)
    train_dataset = FeatureDataset(train_arrays)
    dev_calibration_arrays, dev_holdout_arrays, dev_partition = split_dev_by_speaker(
        dev_arrays, seed, int(protocol["dev_partition"]["calibration_speakers"])
    )
    dev_dataset = FeatureDataset(dev_calibration_arrays)
    dev_holdout_dataset = FeatureDataset(dev_holdout_arrays)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_dataset, batch_size=int(protocol["training"]["batch_size"]), shuffle=True, generator=generator)
    eval_loader = DataLoader(dev_dataset, batch_size=256, shuffle=False)
    holdout_loader = DataLoader(dev_holdout_dataset, batch_size=256, shuffle=False)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(protocol["training"]["learning_rate"]),
        weight_decay=float(protocol["training"]["weight_decay"]),
    )
    epochs = 1 if smoke else int(protocol["training"]["epochs"])
    history: list[dict[str, Any]] = []
    best_loss = math.inf
    best_epoch = 0
    training_root.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    process = psutil.Process(os.getpid())
    with writer_lock(lock):
        for epoch in range(1, epochs + 1):
            model.train()
            sums = defaultdict(float)
            batches = 0
            for batch in train_loader:
                batch = move_numeric(batch, device)
                optimizer.zero_grad(set_to_none=True)
                outputs = model(batch["window"], batch["enrollment"], batch["energy"])
                terms = loss_terms(outputs, batch, protocol["training"])
                counterfactual = counterfactual_loss(model, batch)
                optimized_total = terms["total"] + float(protocol["training"]["counterfactual_loss_weight"]) * counterfactual
                optimized_total.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(protocol["training"]["gradient_clip_norm"]))
                optimizer.step()
                for key, value in terms.items():
                    sums[key] += float(value.detach().item())
                sums["counterfactual"] += float(counterfactual.detach().item())
                sums["optimized_total"] += float(optimized_total.detach().item())
                batches += 1
            current_dev_loss = dev_loss(model, eval_loader, device, protocol["training"])
            row = {"epoch": epoch, "dev_loss": current_dev_loss, **{f"train_{key}": value / batches for key, value in sums.items()}}
            history.append(row)
            checkpoint = training_root / f"epoch_{epoch:02d}.pt"
            atomic_torch(checkpoint, {"model": model.state_dict(), "epoch": epoch, "dev_loss": current_dev_loss, "protocol_sha256": sha256_file(protocol_path)})
            if current_dev_loss < best_loss:
                best_loss = current_dev_loss
                best_epoch = epoch
                atomic_torch(training_root / "best.pt", {"model": model.state_dict(), "epoch": epoch, "dev_loss": current_dev_loss, "protocol_sha256": sha256_file(protocol_path)})
            print(f"P0c epoch {epoch}/{epochs} dev_loss={current_dev_loss:.6f}", flush=True)
        best_path = training_root / "best.pt"
        selected = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(selected["model"])
        metrics = None
        if not smoke:
            calibration_metrics = dev_metrics(model, eval_loader, device, protocol["dev_gate"])
            holdout_metrics = dev_metrics(
                model,
                holdout_loader,
                device,
                protocol["dev_gate"],
                fixed_threshold=float(calibration_metrics["presence_threshold"]),
            )
            metrics = {"calibration": calibration_metrics, "holdout": holdout_metrics}
        gate_checks = None
        decision = "ENGINEERING_SMOKE_PASS"
        status = "V30_P0C_CAMPP_TEMPORAL_SMOKE_PASS"
        if metrics is not None:
            gate = protocol["dev_gate"]
            gate_checks = {
                "target_absent_cp_upper": metrics["holdout"]["negative_by_condition"]["target_absent"]["cp_upper_95"] <= float(gate["target_absent_cp_upper_95_le"]),
                "wrong_enrollment_cp_upper": metrics["holdout"]["negative_by_condition"]["wrong_enrollment"]["cp_upper_95"] <= float(gate["wrong_enrollment_cp_upper_95_le"]),
                "overall_present_recall": metrics["holdout"]["presence"]["recall"] >= float(gate["overall_present_recall_ge"]),
                "clean_target_recall": metrics["holdout"]["clean_target_recall"] >= float(gate["clean_target_recall_ge"]),
                "complex_target_recall": metrics["holdout"]["complex_target_recall"] >= float(gate["complex_target_recall_ge"]),
                "separable_window_attribution": metrics["holdout"]["separable_window_attribution_accuracy"] >= float(gate["separable_window_attribution_ge"]),
            }
            passed = all(gate_checks.values())
            decision = "GO_TO_SEPARATELY_FROZEN_ONE_TIME_EVALUATION" if passed else "NO_GO_STOP_BEFORE_EVALUATION"
            status = "V30_P0C_CAMPP_TEMPORAL_DEV_PASS" if passed else "V30_P0C_CAMPP_TEMPORAL_DEV_NO_GO"
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        receipt = {
            "schema_version": 1,
            "artifact_type": "V30_P0C_CAMPP_TEMPORAL_DEV_RECEIPT",
            "protocol_id": protocol["protocol_id"], "created_at": utc_now(),
            "status": status, "decision": decision, "best_epoch": best_epoch, "best_dev_loss": best_loss,
            "history": history, "dev_metrics": metrics, "gate_checks": gate_checks,
            "dev_partition": dev_partition,
            "selected_checkpoint": {"path": str(best_path), "sha256": sha256_file(best_path)},
            "runtime_seconds": elapsed,
            "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / 1048576 if torch.cuda.is_available() else None,
            "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / 1048576 if torch.cuda.is_available() else None,
            "rss_mb": process.memory_info().rss / 1048576,
            "protocol_sha256": sha256_file(protocol_path), "runner_sha256": sha256_file(Path(__file__).resolve()),
            "feature_receipt_sha256": sha256_file(feature_receipt), "git": git_provenance(),
            "dataset_a_audio_passes": 0, "dataset_a_label_joins": 0,
            "evaluation_audio_reads": 0, "evaluation_embeddings": 0,
        }
        atomic_json(receipt_path, receipt, refuse_existing=True)
        matrix = root / protocol["output"]["experiment_matrix"]
        append_matrix(matrix, {
            "created_at": receipt["created_at"], "protocol_id": protocol["protocol_id"],
            "run_type": "smoke" if smoke else "full_dev", "git_commit": receipt["git"]["commit"],
            "seed": seed, "checkpoint_sha256": receipt["selected_checkpoint"]["sha256"],
            "dev_recall": "not_applicable" if metrics is None else metrics["holdout"]["presence"]["recall"],
            "dev_fpr_cp_upper_95": "not_applicable" if metrics is None else metrics["holdout"]["presence"]["cp_upper_95"],
            "dev_complex_recall": "not_applicable" if metrics is None else metrics["holdout"]["complex_target_recall"],
            "dev_attribution": "not_applicable" if metrics is None else metrics["holdout"]["separable_window_attribution_accuracy"],
            "runtime_seconds": elapsed, "peak_vram_allocated_mb": receipt["peak_vram_allocated_mb"], "decision": decision,
        })
        return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("features", "smoke", "train"))
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    args = parser.parse_args()
    if args.stage == "features":
        result = extract_features(args.protocol)
    else:
        result = train(args.protocol, smoke=args.stage == "smoke")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
