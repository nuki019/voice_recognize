"""Train and dev-evaluate the V30 P0b target-track/no-target network."""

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
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import psutil
from scipy.stats import beta
from torch.utils.data import DataLoader, Dataset


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = REPO_ROOT / "configs" / "v30_waketrack_p0b_train_v1.json"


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


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_torch_save(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    torch.save(value, temporary)
    os.replace(temporary, path)


@contextlib.contextmanager
def single_writer_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        try:
            prior = read_json(path)
            pid = int(prior.get("pid", -1))
        except Exception:
            pid = -1
        if pid > 0 and psutil.pid_exists(pid):
            raise RuntimeError(f"active training writer exists: pid={pid}")
        stale = path.with_name(path.name + ".stale." + utc_now().replace(":", "-"))
        os.replace(path, stale)
    atomic_write_json(path, {"pid": os.getpid(), "created_at": utc_now()})
    try:
        yield
    finally:
        if path.exists():
            path.unlink()


def git_provenance() -> dict[str, Any]:
    def run_git(*args: str) -> str:
        result = subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False
        )
        return result.stdout.strip()

    status = run_git("status", "--short")
    return {
        "commit": run_git("rev-parse", "HEAD"),
        "dirty": bool(status),
        "status_entry_count": len(status.splitlines()) if status else 0,
        "status_sha256": hashlib.sha256(status.encode("utf-8")).hexdigest().upper(),
        "tracked_diff_stat": run_git("diff", "--stat"),
        "v30_status": run_git("status", "--short", "--", "configs/v30*", "src/v30*", "tests/test_v30*", "docs/v30*"),
    }


def append_experiment_matrix(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def deterministic_int(*parts: object) -> int:
    value = ":".join(str(part) for part in parts)
    return int(hashlib.sha256(value.encode("utf-8")).hexdigest()[:16], 16)


def load_segment(path: Path, samples: int, seed: int) -> np.ndarray:
    audio, rate = sf.read(str(path), dtype="float32", always_2d=False)
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if rate != 16000:
        raise RuntimeError(f"unexpected sample rate: {path}: {rate}")
    if audio.size >= samples:
        start = seed % (audio.size - samples + 1)
        audio = audio[start : start + samples]
    else:
        audio = np.pad(audio, (0, samples - audio.size))
    audio = audio - float(audio.mean())
    rms = float(np.sqrt(np.mean(audio * audio) + 1e-8))
    if rms > 1e-5:
        audio = audio * (0.08 / rms)
    return audio.astype(np.float32)


def place_signal(signal: np.ndarray, total_samples: int, start: int) -> np.ndarray:
    result = np.zeros(total_samples, dtype=np.float32)
    if start >= total_samples:
        return result
    end = min(total_samples, start + signal.size)
    result[start:end] = signal[: end - start]
    return result


def build_lazy_mixture(
    row: dict[str, Any], source_paths: dict[str, Path], sample_rate: int, source_seconds: float, mixture_seconds: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    source_samples = int(round(sample_rate * source_seconds))
    total_samples = int(round(sample_rate * mixture_seconds))
    recipe_id = row["recipe_id"]
    target_source = None
    if row.get("target_archive_member"):
        target_source = load_segment(
            source_paths[row["target_archive_member"]], source_samples, deterministic_int(recipe_id, "target")
        )
    other_source = None
    if row.get("interferer_archive_member"):
        other_source = load_segment(
            source_paths[row["interferer_archive_member"]], source_samples, deterministic_int(recipe_id, "other")
        )
    condition = row["condition"]
    primary_start = int(0.5 * sample_rate)
    if condition == "sequential_two_speaker":
        primary_start = 0
        other_start = source_samples + int(float(row["sequential_gap_seconds"]) * sample_rate)
    elif condition in {"partial_overlap", "strong_overlap", "wrong_enrollment"}:
        other_start = primary_start + int((1.0 - float(row["overlap_fraction"])) * source_samples)
    else:
        other_start = int(1.0 * sample_rate)
    primary = place_signal(target_source, total_samples, primary_start) if target_source is not None else np.zeros(total_samples, dtype=np.float32)
    other = place_signal(other_source, total_samples, other_start) if other_source is not None else np.zeros(total_samples, dtype=np.float32)
    if target_source is not None and other_source is not None and row.get("sir_db") is not None:
        primary_rms = float(np.sqrt(np.mean(primary * primary) + 1e-8))
        other_rms = float(np.sqrt(np.mean(other * other) + 1e-8))
        desired_other = primary_rms * (10.0 ** (-float(row["sir_db"]) / 20.0))
        if other_rms > 1e-6:
            other *= desired_other / other_rms
    mixture = primary + other
    peak = float(np.max(np.abs(mixture)))
    if peak > float(row["peak_limit"]):
        scale = float(row["peak_limit"]) / peak
        mixture *= scale
        primary *= scale
        other *= scale
    present = float(bool(row["enrolled_speaker_present"]))
    enrolled_target = primary if present else np.zeros_like(primary)
    non_target = mixture - enrolled_target
    return mixture.astype(np.float32), enrolled_target.astype(np.float32), non_target.astype(np.float32), present


class WakeTrackDataset(Dataset):
    def __init__(
        self,
        rows: list[dict[str, Any]],
        source_paths: dict[str, Path],
        embeddings: dict[str, np.ndarray],
        data_config: dict[str, Any],
    ) -> None:
        self.rows = rows
        self.source_paths = source_paths
        self.embeddings = embeddings
        self.sample_rate = int(data_config["sample_rate_hz"])
        self.source_seconds = float(data_config["source_segment_seconds"])
        self.mixture_seconds = float(data_config["mixture_seconds"])

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        enrollment = row["enrollment_archive_member"]
        mixture, target, other, present = build_lazy_mixture(
            row, self.source_paths, self.sample_rate, self.source_seconds, self.mixture_seconds
        )
        return {
            "mixture": torch.from_numpy(mixture),
            "target": torch.from_numpy(target),
            "other": torch.from_numpy(other),
            "embedding": torch.from_numpy(self.embeddings[enrollment]),
            "presence": torch.tensor(present, dtype=torch.float32),
            "condition": row["condition"],
            "recipe_id": row["recipe_id"],
        }


class WakeTrackTSE(nn.Module):
    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        self.n_fft = int(config["n_fft"])
        self.win_length = int(config["win_length"])
        self.hop_length = int(config["hop_length"])
        bins = self.n_fft // 2 + 1
        feature_dim = int(config["feature_dimension"])
        hidden = int(config["hidden_dimension"])
        embedding_dim = int(config["speaker_embedding_dimension"])
        self.register_buffer("window", torch.hann_window(self.win_length), persistent=False)
        self.feature_norm = nn.LayerNorm(bins)
        self.feature_projection = nn.Linear(bins, feature_dim)
        self.enrollment_film = nn.Sequential(nn.Linear(embedding_dim, feature_dim * 2), nn.Tanh())
        self.recurrent = nn.GRU(
            feature_dim,
            hidden,
            num_layers=int(config["recurrent_layers"]),
            batch_first=True,
            bidirectional=bool(config["bidirectional"]),
            dropout=float(config["dropout"]),
        )
        recurrent_dim = hidden * (2 if config["bidirectional"] else 1)
        self.mask_head = nn.Linear(recurrent_dim, bins)
        self.activity_head = nn.Linear(recurrent_dim, 1)
        self.presence_head = nn.Sequential(nn.Linear(recurrent_dim * 2, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def stft(self, waveform: torch.Tensor) -> torch.Tensor:
        return torch.stft(
            waveform,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            return_complex=True,
        )

    def forward(self, mixture: torch.Tensor, embedding: torch.Tensor) -> dict[str, torch.Tensor]:
        spectrum = self.stft(mixture)
        magnitude = spectrum.abs().transpose(1, 2)
        features = self.feature_projection(self.feature_norm(torch.log1p(magnitude)))
        film = self.enrollment_film(embedding)
        gamma, beta_value = film.chunk(2, dim=-1)
        features = features * (1.0 + gamma.unsqueeze(1)) + beta_value.unsqueeze(1)
        hidden, _ = self.recurrent(features)
        mask = torch.sigmoid(self.mask_head(hidden)).transpose(1, 2)
        activity_logits = self.activity_head(hidden).squeeze(-1)
        pooled = torch.cat([hidden.mean(dim=1), hidden.amax(dim=1)], dim=-1)
        presence_logits = self.presence_head(pooled).squeeze(-1)
        enhanced_spectrum = spectrum * mask
        enhanced = torch.istft(
            enhanced_spectrum,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            length=mixture.shape[-1],
        )
        return {
            "enhanced": enhanced,
            "mask": mask,
            "activity_logits": activity_logits,
            "presence_logits": presence_logits,
            "mixture_spectrum": spectrum,
            "enhanced_spectrum": enhanced_spectrum,
        }


def si_sdr(estimate: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    estimate = estimate - estimate.mean(dim=-1, keepdim=True)
    reference = reference - reference.mean(dim=-1, keepdim=True)
    scale = (estimate * reference).sum(dim=-1, keepdim=True) / (reference.square().sum(dim=-1, keepdim=True) + 1e-8)
    target = scale * reference
    noise = estimate - target
    return 10.0 * torch.log10((target.square().sum(dim=-1) + 1e-8) / (noise.square().sum(dim=-1) + 1e-8))


def loss_terms(
    model: WakeTrackTSE,
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    weights: dict[str, float],
) -> dict[str, torch.Tensor]:
    target = batch["target"]
    target_spectrum = model.stft(target)
    target_magnitude = target_spectrum.abs()
    magnitude_l1 = (outputs["enhanced_spectrum"].abs() - target_magnitude).abs().mean()
    waveform_l1 = (outputs["enhanced"] - target).abs().mean()
    presence = batch["presence"]
    positive = presence > 0.5
    if positive.any():
        sdr_loss = -si_sdr(outputs["enhanced"][positive], target[positive]).mean()
    else:
        sdr_loss = outputs["enhanced"].square().mean()
    frame_energy = target_magnitude.mean(dim=1)
    relative = frame_energy / (frame_energy.amax(dim=1, keepdim=True) + 1e-8)
    activity_target = (relative > 0.05).float()
    activity_bce = F.binary_cross_entropy_with_logits(outputs["activity_logits"], activity_target)
    presence_bce = F.binary_cross_entropy_with_logits(outputs["presence_logits"], presence)
    total = (
        float(weights["magnitude_l1"]) * magnitude_l1
        + float(weights["waveform_l1"]) * waveform_l1
        + float(weights["si_sdr"]) * sdr_loss
        + float(weights["activity_bce"]) * activity_bce
        + float(weights["presence_bce"]) * presence_bce
    )
    return {
        "total": total,
        "magnitude_l1": magnitude_l1,
        "waveform_l1": waveform_l1,
        "si_sdr_loss": sdr_loss,
        "activity_bce": activity_bce,
        "presence_bce": presence_bce,
    }


def clopper_pearson_upper(errors: int, total: int, alpha: float = 0.05) -> float:
    if total <= 0:
        return 1.0
    if errors >= total:
        return 1.0
    return float(beta.ppf(1.0 - alpha, errors + 1, total - errors))


def select_presence_threshold(scores: np.ndarray, labels: np.ndarray, cp_limit: float) -> tuple[float, dict[str, float]]:
    negatives = scores[labels == 0]
    candidates = [float(np.nextafter(negatives.max(), math.inf))]
    candidates.extend(float(value) for value in np.unique(scores))
    best: tuple[float, float, int, float] | None = None
    for threshold in candidates:
        false_accepts = int(np.sum(negatives >= threshold))
        upper = clopper_pearson_upper(false_accepts, len(negatives))
        if upper > cp_limit:
            continue
        recall = float(np.mean(scores[labels == 1] >= threshold))
        candidate = (recall, -threshold, false_accepts, upper)
        if best is None or candidate[:2] > best[:2]:
            best = candidate
    if best is None:
        threshold = float(np.nextafter(scores.max(), math.inf))
        return threshold, {"recall": 0.0, "false_accepts": 0, "fpr": 0.0, "cp_upper_95": clopper_pearson_upper(0, len(negatives))}
    recall, neg_threshold, false_accepts, upper = best
    threshold = -neg_threshold
    return threshold, {
        "recall": recall,
        "false_accepts": int(false_accepts),
        "fpr": float(false_accepts / len(negatives)),
        "cp_upper_95": float(upper),
    }


def load_context(protocol: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Path], dict[str, np.ndarray]]:
    paths = {
        "capacity_ledger_amendment": (REPO_ROOT / protocol["parents"]["capacity_ledger_amendment"]).resolve(),
        "recipe_receipt": (REPO_ROOT / protocol["parents"]["recipe_receipt"]).resolve(),
        "recipes": (REPO_ROOT / protocol["parents"]["recipes"]).resolve(),
        "source_manifest": Path(protocol["parents"]["source_manifest"]).resolve(),
        "embedding_receipt": Path(protocol["parents"]["embedding_receipt"]).resolve(),
        "embedding_npz": Path(protocol["parents"]["embedding_npz"]).resolve(),
    }
    for name, path in paths.items():
        expected = protocol["parents"][f"{name}_sha256"]
        actual = sha256_file(path)
        if actual != expected:
            raise RuntimeError(f"parent hash mismatch: {name}: {actual} != {expected}")
    recipes = read_jsonl(paths["recipes"])
    source_rows = read_jsonl(paths["source_manifest"])
    source_paths = {row["archive_member"]: Path(row["local_path"]) for row in source_rows}
    with np.load(paths["embedding_npz"], allow_pickle=False) as payload:
        members = payload["archive_members"].tolist()
        matrix = payload["embeddings"].astype(np.float32)
    if len(members) != len(set(str(value) for value in members)):
        raise RuntimeError("duplicate archive member in enrollment NPZ")
    if matrix.ndim != 2 or matrix.shape != (len(members), int(protocol["model"]["speaker_embedding_dimension"])):
        raise RuntimeError(f"embedding matrix shape mismatch: {matrix.shape}")
    if not np.isfinite(matrix).all():
        raise RuntimeError("embedding matrix contains NaN/Inf")
    norms = np.linalg.norm(matrix, axis=1)
    if float(np.max(np.abs(norms - 1.0))) > 1e-4:
        raise RuntimeError("embedding matrix is not L2 normalized")
    embeddings = {str(member): vector for member, vector in zip(members, matrix, strict=True)}
    return recipes, source_paths, embeddings


def quick_dev_rows(rows: list[dict[str, Any]], per_condition: int, seed: int) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["condition"]].append(row)
    result: list[dict[str, Any]] = []
    for condition, values in sorted(grouped.items()):
        ranked = sorted(values, key=lambda row: hashlib.sha256(f"{seed}:{row['recipe_id']}".encode()).hexdigest())
        result.extend(ranked[:per_condition])
    return result


@torch.no_grad()
def evaluate_loss(
    model: WakeTrackTSE, loader: DataLoader, device: torch.device, weights: dict[str, float], max_batches: int | None = None
) -> float:
    model.eval()
    totals: list[float] = []
    for index, batch in enumerate(loader):
        if max_batches is not None and index >= max_batches:
            break
        numeric = {key: value.to(device) for key, value in batch.items() if torch.is_tensor(value)}
        outputs = model(numeric["mixture"], numeric["embedding"])
        totals.append(float(loss_terms(model, outputs, numeric, weights)["total"].item()))
    return float(np.mean(totals))


@torch.no_grad()
def full_dev_metrics(
    model: WakeTrackTSE, loader: DataLoader, device: torch.device, cp_limit: float
) -> dict[str, Any]:
    model.eval()
    scores: list[float] = []
    labels: list[int] = []
    conditions: list[str] = []
    improvements: list[float] = []
    attribution: list[bool] = []
    for batch in loader:
        numeric = {key: value.to(device) for key, value in batch.items() if torch.is_tensor(value)}
        outputs = model(numeric["mixture"], numeric["embedding"])
        probability = torch.sigmoid(outputs["presence_logits"]).cpu().numpy()
        presence = numeric["presence"].cpu().numpy().astype(int)
        scores.extend(probability.tolist())
        labels.extend(presence.tolist())
        conditions.extend(list(batch["condition"]))
        positive = numeric["presence"] > 0.5
        if positive.any():
            predicted = outputs["enhanced"][positive]
            target = numeric["target"][positive]
            mixture = numeric["mixture"][positive]
            other = numeric["other"][positive]
            improvement = si_sdr(predicted, target) - si_sdr(mixture, target)
            improvements.extend(improvement.cpu().numpy().tolist())
            target_sdr = si_sdr(predicted, target)
            other_sdr = si_sdr(predicted, other)
            positive_conditions = [value for value, keep in zip(batch["condition"], positive.cpu().tolist(), strict=True) if keep]
            for cond, target_value, other_value in zip(positive_conditions, target_sdr.cpu().tolist(), other_sdr.cpu().tolist(), strict=True):
                if cond != "clean_target_present":
                    attribution.append(target_value > other_value)
    score_array = np.asarray(scores, dtype=np.float64)
    label_array = np.asarray(labels, dtype=np.int64)
    threshold, operating = select_presence_threshold(score_array, label_array, cp_limit)
    condition_metrics: dict[str, Any] = {}
    for condition in sorted(set(conditions)):
        mask = np.asarray([value == condition for value in conditions])
        condition_labels = label_array[mask]
        condition_scores = score_array[mask]
        condition_metrics[condition] = {
            "count": int(mask.sum()),
            "accept_rate": float(np.mean(condition_scores >= threshold)),
            "positive_count": int(condition_labels.sum()),
        }
    return {
        "presence_threshold": threshold,
        "presence": operating,
        "negative_count": int(np.sum(label_array == 0)),
        "positive_count": int(np.sum(label_array == 1)),
        "mean_overlap_si_sdr_improvement_db": float(np.mean(improvements)) if improvements else None,
        "median_overlap_si_sdr_improvement_db": float(np.median(improvements)) if improvements else None,
        "overlap_target_attribution_accuracy": float(np.mean(attribution)) if attribution else None,
        "condition_metrics": condition_metrics,
    }


def _run_unlocked(protocol_path: Path, smoke: bool) -> dict[str, Any]:
    protocol_path = protocol_path.resolve()
    protocol = read_json(protocol_path)
    seed = int(protocol["training"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    recipes, source_paths, embeddings = load_context(protocol)
    train_rows = [row for row in recipes if row["split"] == "train"]
    dev_rows = [row for row in recipes if row["split"] == "dev"]
    if len(train_rows) != int(protocol["data"]["train_rows"]) or len(dev_rows) != int(protocol["data"]["dev_rows"]):
        raise RuntimeError("train/dev row count mismatch")
    for row in train_rows + dev_rows:
        if row["enrollment_archive_member"] not in embeddings:
            raise RuntimeError(f"missing enrollment embedding: {row['recipe_id']}")
    root = Path(protocol["output"]["root"]).resolve()
    run_root = root / (protocol["output"]["smoke_subdir"] if smoke else protocol["output"]["full_subdir"])
    terminal_path = run_root / ("SMOKE_RECEIPT.json" if smoke else "V30_P0B_TRACK_HEAD_DEV_RECEIPT.json")
    if terminal_path.exists():
        return read_json(terminal_path)
    run_root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = WakeTrackTSE(protocol["model"]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(protocol["training"]["learning_rate"]), weight_decay=float(protocol["training"]["weight_decay"])
    )
    scaler = torch.cuda.amp.GradScaler(enabled=bool(protocol["training"]["amp"] and device.type == "cuda"))
    train_dataset = WakeTrackDataset(train_rows, source_paths, embeddings, protocol["data"])
    quick_rows = quick_dev_rows(dev_rows, int(protocol["data"]["quick_dev_per_condition"]), seed)
    quick_dataset = WakeTrackDataset(quick_rows, source_paths, embeddings, protocol["data"])
    quick_loader = DataLoader(quick_dataset, batch_size=int(protocol["training"]["batch_size"]), shuffle=False, num_workers=0)
    epochs = 1 if smoke else int(protocol["training"]["epochs"])
    smoke_steps = 4
    best_loss = math.inf
    best_epoch = 0
    history: list[dict[str, Any]] = []
    start_epoch = 1
    state_path = run_root / protocol["output"]["state"]
    if state_path.exists() and not smoke:
        state = read_json(state_path)
        latest_path = Path(state["latest_checkpoint"]["path"])
        if sha256_file(latest_path) != state["latest_checkpoint"]["sha256"]:
            raise RuntimeError("resume checkpoint SHA256 mismatch")
        checkpoint = torch.load(latest_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        if checkpoint.get("scaler_state"):
            scaler.load_state_dict(checkpoint["scaler_state"])
        start_epoch = int(state["epoch"]) + 1
        best_loss = float(state["best_loss"])
        best_epoch = int(state["best_epoch"])
        history = list(state["history"])
    started = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(start_epoch, epochs + 1):
        generator = torch.Generator().manual_seed(seed + epoch)
        train_loader = DataLoader(
            train_dataset,
            batch_size=int(protocol["training"]["batch_size"]),
            shuffle=True,
            num_workers=int(protocol["training"]["num_workers"]),
            generator=generator,
            pin_memory=device.type == "cuda",
        )
        model.train()
        aggregate: defaultdict[str, list[float]] = defaultdict(list)
        for step, batch in enumerate(train_loader, start=1):
            numeric = {key: value.to(device, non_blocking=True) for key, value in batch.items() if torch.is_tensor(value)}
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
                outputs = model(numeric["mixture"], numeric["embedding"])
                terms = loss_terms(model, outputs, numeric, protocol["training"]["loss_weights"])
            scaler.scale(terms["total"]).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(protocol["training"]["gradient_clip_norm"]))
            scaler.step(optimizer)
            scaler.update()
            for name, value in terms.items():
                aggregate[name].append(float(value.detach().item()))
            if smoke and step >= smoke_steps:
                break
            if step % 100 == 0:
                print(f"epoch={epoch} step={step}/{len(train_loader)} loss={np.mean(aggregate['total'][-50:]):.4f}", flush=True)
        quick_loss = evaluate_loss(model, quick_loader, device, protocol["training"]["loss_weights"], max_batches=4 if smoke else None)
        epoch_row = {
            "epoch": epoch,
            "train": {name: float(np.mean(values)) for name, values in aggregate.items()},
            "quick_dev_total_loss": quick_loss,
        }
        history.append(epoch_row)
        print(json.dumps(epoch_row, ensure_ascii=False), flush=True)
        checkpoint = {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "epoch": epoch,
            "protocol_id": protocol["protocol_id"],
            "model_config": protocol["model"],
            "scaler_state": scaler.state_dict(),
        }
        epoch_path = run_root / f"epoch_{epoch:02d}.pt"
        atomic_torch_save(epoch_path, checkpoint)
        if quick_loss < best_loss:
            best_loss = quick_loss
            best_epoch = epoch
            atomic_torch_save(run_root / "best.pt", checkpoint)
        atomic_write_json(
            state_path,
            {
                "status": "TRAINING_ACTIVE",
                "protocol_id": protocol["protocol_id"],
                "protocol_sha256": sha256_file(protocol_path),
                "epoch": epoch,
                "best_loss": best_loss,
                "best_epoch": best_epoch,
                "history": history,
                "latest_checkpoint": {"path": str(epoch_path), "sha256": sha256_file(epoch_path)},
                "updated_at": utc_now(),
            },
        )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    if smoke:
        receipt = {
            "schema_version": 1,
            "artifact_type": "V30_P0B_TRACK_HEAD_SMOKE_RECEIPT",
            "protocol_id": protocol["protocol_id"],
            "created_at": utc_now(),
            "status": "ENGINEERING_SMOKE_PASS",
            "scientific_claim": False,
            "steps": smoke_steps,
            "history": history,
            "runtime_seconds": elapsed,
            "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else None,
            "dataset_a_audio_passes": 0,
            "evaluation_audio_reads": 0,
        }
        atomic_write_json(terminal_path, receipt)
        append_experiment_matrix(
            root / protocol["output"]["experiment_matrix"],
            {
                "created_at": receipt["created_at"],
                "protocol_id": protocol["protocol_id"],
                "run_type": "smoke",
                "git_commit": git_provenance()["commit"],
                "seed": seed,
                "checkpoint_sha256": "not_applicable",
                "dev_recall": "not_applicable",
                "dev_fpr_cp_upper_95": "not_applicable",
                "dev_attribution": "not_applicable",
                "dev_si_sdr_improvement": "not_applicable",
                "runtime_seconds": elapsed,
                "peak_vram_allocated_mb": receipt["peak_vram_allocated_mb"],
                "decision": receipt["status"],
            },
        )
        return receipt
    best_checkpoint = torch.load(run_root / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_checkpoint["model_state"])
    dev_dataset = WakeTrackDataset(dev_rows, source_paths, embeddings, protocol["data"])
    dev_loader = DataLoader(dev_dataset, batch_size=int(protocol["training"]["batch_size"]), shuffle=False, num_workers=0)
    metrics = full_dev_metrics(
        model,
        dev_loader,
        device,
        float(protocol["dev_gate"]["target_absent_and_wrong_enrollment_cp_upper_95_le"]),
    )
    gate = protocol["dev_gate"]
    checks = {
        "fpr_cp_upper": metrics["presence"]["cp_upper_95"] <= float(gate["target_absent_and_wrong_enrollment_cp_upper_95_le"]),
        "present_recall": metrics["presence"]["recall"] >= float(gate["present_recall_ge"]),
        "target_attribution": metrics["overlap_target_attribution_accuracy"] >= float(gate["overlap_target_attribution_accuracy_ge"]),
        "si_sdr_improvement": metrics["mean_overlap_si_sdr_improvement_db"] >= float(gate["mean_overlap_si_sdr_improvement_db_ge"]),
    }
    passed = all(checks.values())
    receipt = {
        "schema_version": 1,
        "artifact_type": "V30_P0B_TRACK_HEAD_DEV_RECEIPT",
        "protocol_id": protocol["protocol_id"],
        "created_at": utc_now(),
        "status": "V30_P0B_TRACK_HEAD_DEV_PASS" if passed else "V30_P0B_TRACK_HEAD_DEV_NO_GO",
        "decision": "GO_TO_SINGLE_EXTERNAL_EVALUATION" if passed else "NO_GO_STOP_BEFORE_EVALUATION",
        "best_epoch": best_epoch,
        "best_quick_dev_loss": best_loss,
        "history": history,
        "dev_metrics": metrics,
        "gate_checks": checks,
        "runtime_seconds": elapsed,
        "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else None,
        "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / (1024 * 1024) if torch.cuda.is_available() else None,
        "selected_checkpoint": {"path": str(run_root / "best.pt"), "sha256": sha256_file(run_root / "best.pt")},
        "protocol_sha256": sha256_file(protocol_path),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "dataset_a_audio_passes": 0,
        "dataset_a_label_joins": 0,
        "evaluation_audio_reads": 0,
        "git": git_provenance(),
    }
    atomic_write_json(terminal_path, receipt)
    atomic_write_json(
        state_path,
        {
            "status": "TRAINING_COMPLETE",
            "protocol_id": protocol["protocol_id"],
            "epoch": epochs,
            "best_epoch": best_epoch,
            "receipt_sha256": sha256_file(terminal_path),
            "updated_at": utc_now(),
        },
    )
    append_experiment_matrix(
        root / protocol["output"]["experiment_matrix"],
        {
            "created_at": receipt["created_at"],
            "protocol_id": protocol["protocol_id"],
            "run_type": "full_dev",
            "git_commit": receipt["git"]["commit"],
            "seed": seed,
            "checkpoint_sha256": receipt["selected_checkpoint"]["sha256"],
            "dev_recall": metrics["presence"]["recall"],
            "dev_fpr_cp_upper_95": metrics["presence"]["cp_upper_95"],
            "dev_attribution": metrics["overlap_target_attribution_accuracy"],
            "dev_si_sdr_improvement": metrics["mean_overlap_si_sdr_improvement_db"],
            "runtime_seconds": elapsed,
            "peak_vram_allocated_mb": receipt["peak_vram_allocated_mb"],
            "decision": receipt["status"],
        },
    )
    return receipt


def run(protocol_path: Path, smoke: bool) -> dict[str, Any]:
    protocol_path = protocol_path.resolve()
    protocol = read_json(protocol_path)
    root = Path(protocol["output"]["root"]).resolve()
    run_root = root / (protocol["output"]["smoke_subdir"] if smoke else protocol["output"]["full_subdir"])
    terminal_path = run_root / ("SMOKE_RECEIPT.json" if smoke else "V30_P0B_TRACK_HEAD_DEV_RECEIPT.json")
    if terminal_path.exists():
        return read_json(terminal_path)
    lock_path = run_root / protocol["output"]["writer_lock"]
    with single_writer_lock(lock_path):
        return _run_unlocked(protocol_path, smoke)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.protocol, args.smoke), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
