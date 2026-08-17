"""Clean-room band-split recurrent target-speaker extraction capacity probe.

This implementation is written for XH-202615 and does not copy WeSep code.  It
uses only the already-frozen external V30 train/dev recipes.  Dataset A and the
sealed external evaluation split are outside this runner's input boundary.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.v30_waketrack_p0b_train import (
    atomic_torch_save,
    atomic_write_json,
    build_lazy_mixture,
    read_json,
    read_jsonl,
    sha256_file,
    si_sdr,
    single_writer_lock,
    utc_now,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = REPO_ROOT / "configs" / "v32_bsrnn_tse_external_protocol.json"


def git_provenance() -> dict[str, Any]:
    def invoke(*args: str) -> str:
        result = subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True,
            encoding="utf-8", errors="replace", check=False,
        )
        return result.stdout.strip()

    status = invoke("status", "--short")
    return {
        "commit": invoke("rev-parse", "HEAD"),
        "dirty": bool(status),
        "status_entry_count": len(status.splitlines()) if status else 0,
        "status_sha256": hashlib.sha256(status.encode("utf-8")).hexdigest().upper(),
        "tracked_diff_stat": invoke("diff", "--stat"),
        "v32_status": invoke("status", "--short", "--", "configs/v32*", "src/v32*", "tests/test_v32*"),
    }


class BandTimeRNNBlock(nn.Module):
    """Alternating recurrent context over time and over frequency bands."""

    def __init__(self, dimension: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.time_norm = nn.LayerNorm(dimension)
        self.time_rnn = nn.GRU(
            dimension, hidden, batch_first=True, bidirectional=True, dropout=0.0
        )
        self.time_projection = nn.Linear(hidden * 2, dimension)
        self.band_norm = nn.LayerNorm(dimension)
        self.band_rnn = nn.GRU(
            dimension, hidden, batch_first=True, bidirectional=True, dropout=0.0
        )
        self.band_projection = nn.Linear(hidden * 2, dimension)
        self.dropout = nn.Dropout(dropout)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        # value: [batch, bands, frames, dimension]
        batch, bands, frames, dimension = value.shape
        time_input = self.time_norm(value).reshape(batch * bands, frames, dimension)
        time_output, _ = self.time_rnn(time_input)
        value = value + self.dropout(self.time_projection(time_output).reshape(batch, bands, frames, dimension))
        band_input = self.band_norm(value).permute(0, 2, 1, 3).reshape(batch * frames, bands, dimension)
        band_output, _ = self.band_rnn(band_input)
        band_output = self.band_projection(band_output).reshape(batch, frames, bands, dimension).permute(0, 2, 1, 3)
        return value + self.dropout(band_output)


class CleanRoomBandSplitTSE(nn.Module):
    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        self.n_fft = int(config["n_fft"])
        self.win_length = int(config["win_length"])
        self.hop_length = int(config["hop_length"])
        self.band_edges = [int(value) for value in config["band_edges"]]
        expected_bins = self.n_fft // 2 + 1
        if self.band_edges[0] != 0 or self.band_edges[-1] != expected_bins:
            raise ValueError("band_edges must cover every STFT bin exactly")
        if any(right <= left for left, right in zip(self.band_edges, self.band_edges[1:])):
            raise ValueError("band_edges must be strictly increasing")
        dimension = int(config["feature_dimension"])
        hidden = int(config["rnn_hidden_dimension"])
        enrollment_dimension = int(config["speaker_embedding_dimension"])
        self.mask_limit = float(config["complex_mask_limit"])
        self.register_buffer("window", torch.hann_window(self.win_length), persistent=False)
        widths = [right - left for left, right in zip(self.band_edges, self.band_edges[1:])]
        self.band_encoders = nn.ModuleList(
            [nn.Sequential(nn.LayerNorm(width * 3), nn.Linear(width * 3, dimension), nn.PReLU()) for width in widths]
        )
        self.enrollment_film = nn.Sequential(
            nn.LayerNorm(enrollment_dimension), nn.Linear(enrollment_dimension, dimension * 2), nn.Tanh()
        )
        self.blocks = nn.ModuleList(
            [BandTimeRNNBlock(dimension, hidden, float(config["dropout"])) for _ in range(int(config["bsrnn_blocks"]))]
        )
        self.final_norm = nn.LayerNorm(dimension)
        self.mask_decoders = nn.ModuleList([nn.Linear(dimension, width * 2) for width in widths])
        for head, width in zip(self.mask_decoders, widths, strict=True):
            with torch.no_grad():
                head.bias[:width].fill_(0.8)
                head.bias[width:].zero_()
        self.presence_head = nn.Sequential(
            nn.Linear(dimension * 2, dimension), nn.PReLU(), nn.Linear(dimension, 1)
        )
        self.output_speaker_projection = nn.Sequential(
            nn.LayerNorm(expected_bins), nn.Linear(expected_bins, enrollment_dimension)
        )

    def stft(self, waveform: torch.Tensor) -> torch.Tensor:
        return torch.stft(
            waveform, n_fft=self.n_fft, hop_length=self.hop_length,
            win_length=self.win_length, window=self.window, return_complex=True,
        )

    def forward(self, mixture: torch.Tensor, enrollment_embedding: torch.Tensor) -> dict[str, torch.Tensor]:
        spectrum = self.stft(mixture)
        magnitude = spectrum.abs().clamp_min(1e-5)
        encoded: list[torch.Tensor] = []
        for encoder, left, right in zip(self.band_encoders, self.band_edges[:-1], self.band_edges[1:], strict=True):
            band = spectrum[:, left:right]
            band_magnitude = magnitude[:, left:right]
            features = torch.cat(
                [torch.log1p(band_magnitude), band.real / band_magnitude, band.imag / band_magnitude], dim=1
            ).transpose(1, 2)
            encoded.append(encoder(features))
        tokens = torch.stack(encoded, dim=1)
        film = self.enrollment_film(F.normalize(enrollment_embedding, dim=-1))
        gamma, beta = film.chunk(2, dim=-1)
        tokens = tokens * (1.0 + gamma[:, None, None]) + beta[:, None, None]
        for block in self.blocks:
            tokens = block(tokens)
        tokens = self.final_norm(tokens)
        decoded: list[torch.Tensor] = []
        for index, (head, left, right) in enumerate(zip(self.mask_decoders, self.band_edges[:-1], self.band_edges[1:], strict=True)):
            width = right - left
            pair = torch.tanh(head(tokens[:, index])) * self.mask_limit
            real = pair[..., :width].transpose(1, 2)
            imaginary = pair[..., width:].transpose(1, 2)
            # torch.complex does not accept bfloat16 components.  Keep the
            # recurrent trunk under autocast, but construct the complex mask
            # in fp32 so CUDA BF16 training remains valid and deterministic.
            decoded.append(torch.complex(real.float(), imaginary.float()))
        complex_mask = torch.cat(decoded, dim=1)
        enhanced_spectrum = spectrum * complex_mask
        enhanced = torch.istft(
            enhanced_spectrum, n_fft=self.n_fft, hop_length=self.hop_length,
            win_length=self.win_length, window=self.window, length=mixture.shape[-1],
        )
        pooled = torch.cat([tokens.mean(dim=(1, 2)), tokens.amax(dim=(1, 2))], dim=-1)
        presence_logits = self.presence_head(pooled).squeeze(-1)
        output_log_spectrum = torch.log1p(enhanced_spectrum.abs()).mean(dim=-1)
        output_speaker_embedding = F.normalize(self.output_speaker_projection(output_log_spectrum), dim=-1)
        return {
            "enhanced": enhanced,
            "mixture_spectrum": spectrum,
            "enhanced_spectrum": enhanced_spectrum,
            "complex_mask": complex_mask,
            "presence_logits": presence_logits,
            "output_speaker_embedding": output_speaker_embedding,
        }


class CachedProbeDataset(Dataset):
    def __init__(
        self, rows: list[dict[str, Any]], source_paths: dict[str, Path],
        embeddings: dict[str, np.ndarray], data_config: dict[str, Any],
    ) -> None:
        self.items: list[dict[str, Any]] = []
        for row in rows:
            mixture, target, other, present = build_lazy_mixture(
                row, source_paths, int(data_config["sample_rate_hz"]),
                float(data_config["source_segment_seconds"]), float(data_config["mixture_seconds"]),
            )
            self.items.append({
                "mixture": torch.from_numpy(mixture),
                "target": torch.from_numpy(target),
                "other": torch.from_numpy(other),
                "embedding": torch.from_numpy(embeddings[row["enrollment_archive_member"]]),
                "presence": torch.tensor(float(present), dtype=torch.float32),
                "condition": row["condition"],
                "recipe_id": row["recipe_id"],
            })

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.items[index]


def deterministic_subset(
    rows: list[dict[str, Any]], split: str, conditions: list[str], per_condition: int, protocol_id: str
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["split"] == split and row["condition"] in conditions:
            grouped[row["condition"]].append(row)
    selected: list[dict[str, Any]] = []
    for condition in conditions:
        ranked = sorted(
            grouped[condition],
            key=lambda row: hashlib.sha256(
                f"{protocol_id}:{split}:{row['recipe_id']}".encode("utf-8")
            ).hexdigest(),
        )
        if len(ranked) < per_condition:
            raise RuntimeError(f"not enough rows for {split}/{condition}")
        selected.extend(ranked[:per_condition])
    return selected


def load_context(protocol: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Path], dict[str, np.ndarray]]:
    paths: dict[str, Path] = {}
    for name in ("capacity_ledger_amendment", "recipe_receipt", "recipes", "source_manifest", "embedding_receipt", "embedding_npz"):
        raw = protocol["parents"][name]
        path = Path(raw) if Path(raw).is_absolute() else REPO_ROOT / raw
        path = path.resolve()
        actual = sha256_file(path)
        expected = protocol["parents"][f"{name}_sha256"]
        if actual != expected:
            raise RuntimeError(f"parent hash mismatch: {name}: {actual} != {expected}")
        paths[name] = path
    for relative, expected in protocol["protected_files"].items():
        actual = sha256_file((REPO_ROOT / relative).resolve())
        if actual != expected:
            raise RuntimeError(f"protected file changed: {relative}: {actual} != {expected}")
    recipes = read_jsonl(paths["recipes"])
    if any(row["split"] == "evaluation" for row in recipes) is False:
        raise RuntimeError("frozen recipe file unexpectedly lacks the sealed evaluation split")
    source_rows = read_jsonl(paths["source_manifest"])
    source_paths = {row["archive_member"]: Path(row["local_path"]) for row in source_rows}
    with np.load(paths["embedding_npz"], allow_pickle=False) as payload:
        members = [str(value) for value in payload["archive_members"].tolist()]
        matrix = payload["embeddings"].astype(np.float32)
    expected_dimension = int(protocol["model"]["speaker_embedding_dimension"])
    if matrix.shape != (len(members), expected_dimension) or not np.isfinite(matrix).all():
        raise RuntimeError(f"invalid enrollment embedding matrix: {matrix.shape}")
    if len(members) != len(set(members)):
        raise RuntimeError("duplicate enrollment embedding key")
    return recipes, source_paths, dict(zip(members, matrix, strict=True))


def loss_terms(
    model: CleanRoomBandSplitTSE, output: dict[str, torch.Tensor], batch: dict[str, torch.Tensor],
    weights: dict[str, float],
) -> dict[str, torch.Tensor]:
    target = batch["target"]
    presence = batch["presence"]
    positive = presence > 0.5
    negative = ~positive
    zero = output["enhanced"].sum() * 0.0
    target_spectrum = model.stft(target)
    if positive.any():
        delta = output["enhanced_spectrum"][positive] - target_spectrum[positive]
        complex_l1 = delta.real.abs().mean() + delta.imag.abs().mean()
        waveform_l1 = (output["enhanced"][positive] - target[positive]).abs().mean()
        sdr_loss = -si_sdr(output["enhanced"][positive], target[positive]).mean()
        enrollment = F.normalize(batch["embedding"][positive], dim=-1)
        speaker_cosine = (1.0 - F.cosine_similarity(output["output_speaker_embedding"][positive], enrollment)).mean()
    else:
        complex_l1 = waveform_l1 = sdr_loss = speaker_cosine = zero
    negative_energy = output["enhanced"][negative].square().mean() if negative.any() else zero
    presence_bce = F.binary_cross_entropy_with_logits(output["presence_logits"], presence)
    total = (
        float(weights["complex_stft_l1"]) * complex_l1
        + float(weights["waveform_l1"]) * waveform_l1
        + float(weights["negative_output_energy"]) * negative_energy
        + float(weights["si_sdr"]) * sdr_loss
        + float(weights["presence_bce"]) * presence_bce
        + float(weights["speaker_cosine"]) * speaker_cosine
    )
    return {
        "total": total, "complex_stft_l1": complex_l1, "waveform_l1": waveform_l1,
        "negative_output_energy": negative_energy, "si_sdr_loss": sdr_loss,
        "presence_bce": presence_bce, "speaker_cosine": speaker_cosine,
    }


@torch.inference_mode()
def evaluate(
    model: CleanRoomBandSplitTSE, loader: DataLoader, device: torch.device,
    weights: dict[str, float], amp_enabled: bool,
) -> dict[str, Any]:
    model.eval()
    losses: list[float] = []
    improvements: list[float] = []
    overlap_improvements: list[float] = []
    attributions: list[bool] = []
    negative_attenuations: list[float] = []
    probabilities: list[float] = []
    labels: list[int] = []
    condition_rows: defaultdict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for batch in loader:
        numeric = {key: value.to(device, non_blocking=True) for key, value in batch.items() if torch.is_tensor(value)}
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            output = model(numeric["mixture"], numeric["embedding"])
            terms = loss_terms(model, output, numeric, weights)
        losses.append(float(terms["total"].item()))
        probability = torch.sigmoid(output["presence_logits"]).float().cpu().numpy()
        probabilities.extend(probability.tolist())
        labels.extend(numeric["presence"].int().cpu().tolist())
        for index, condition in enumerate(batch["condition"]):
            present = bool(numeric["presence"][index].item() > 0.5)
            condition_rows[condition]["presence_probability"].append(float(probability[index]))
            if present:
                estimate = output["enhanced"][index:index + 1].float()
                target = numeric["target"][index:index + 1]
                mixture = numeric["mixture"][index:index + 1]
                improvement = float((si_sdr(estimate, target) - si_sdr(mixture, target)).item())
                improvements.append(improvement)
                condition_rows[condition]["si_sdr_improvement_db"].append(improvement)
                if condition in {"partial_overlap", "strong_overlap"}:
                    other = numeric["other"][index:index + 1]
                    attributed = bool((si_sdr(estimate, target) > si_sdr(estimate, other)).item())
                    overlap_improvements.append(improvement)
                    attributions.append(attributed)
                    condition_rows[condition]["target_attribution"].append(float(attributed))
            else:
                mixture_energy = numeric["mixture"][index].square().mean().clamp_min(1e-10)
                output_energy = output["enhanced"][index].float().square().mean().clamp_min(1e-10)
                attenuation = float((10.0 * torch.log10(mixture_energy / output_energy)).item())
                negative_attenuations.append(attenuation)
                condition_rows[condition]["negative_attenuation_db"].append(attenuation)
    probability_array = np.asarray(probabilities)
    label_array = np.asarray(labels)
    condition_metrics: dict[str, Any] = {}
    for condition, values in condition_rows.items():
        condition_metrics[condition] = {
            name: {"count": len(metric), "mean": float(np.mean(metric)), "median": float(np.median(metric))}
            for name, metric in values.items() if metric
        }
    return {
        "composite_loss": float(np.mean(losses)),
        "positive_si_sdr_improvement_db_mean": float(np.mean(improvements)),
        "overlap_si_sdr_improvement_db_mean": float(np.mean(overlap_improvements)),
        "overlap_si_sdr_improvement_db_median": float(np.median(overlap_improvements)),
        "overlap_target_attribution_accuracy": float(np.mean(attributions)),
        "negative_attenuation_db_mean": float(np.mean(negative_attenuations)),
        "presence_recall_at_0_5": float(np.mean(probability_array[label_array == 1] >= 0.5)),
        "presence_fpr_at_0_5": float(np.mean(probability_array[label_array == 0] >= 0.5)),
        "condition_metrics": condition_metrics,
    }


def append_matrix(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def run(protocol_path: Path) -> dict[str, Any]:
    protocol_path = protocol_path.resolve()
    protocol = read_json(protocol_path)
    output_root = Path(protocol["output"]["root"]).resolve()
    receipt_path = output_root / protocol["output"]["receipt"]
    if receipt_path.exists():
        return read_json(receipt_path)
    with single_writer_lock(output_root / protocol["output"]["writer_lock"]):
        if receipt_path.exists():
            return read_json(receipt_path)
        seed = int(protocol["capacity_probe"]["seed"])
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        recipes, source_paths, embeddings = load_context(protocol)
        conditions = list(protocol["data"]["conditions"])
        train_rows = deterministic_subset(
            recipes, "train", conditions, int(protocol["data"]["capacity_probe_train_per_condition"]),
            protocol["protocol_id"],
        )
        dev_rows = deterministic_subset(
            recipes, "dev", conditions, int(protocol["data"]["capacity_probe_dev_per_condition"]),
            protocol["protocol_id"],
        )
        if any(row["split"] == "evaluation" for row in train_rows + dev_rows):
            raise RuntimeError("evaluation row escaped the sealed split")
        started = time.perf_counter()
        train_dataset = CachedProbeDataset(train_rows, source_paths, embeddings, protocol["data"])
        dev_dataset = CachedProbeDataset(dev_rows, source_paths, embeddings, protocol["data"])
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        amp_enabled = device.type == "cuda" and protocol["capacity_probe"]["amp_dtype"] == "bfloat16"
        model = CleanRoomBandSplitTSE(protocol["model"]).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=float(protocol["capacity_probe"]["learning_rate"]),
            weight_decay=float(protocol["capacity_probe"]["weight_decay"]),
        )
        batch_size = int(protocol["capacity_probe"]["batch_size"])
        dev_loader = DataLoader(dev_dataset, batch_size=batch_size, shuffle=False, pin_memory=device.type == "cuda")
        state_path = output_root / protocol["output"]["state"]
        start_epoch = 1
        history: list[dict[str, Any]] = []
        best_loss = math.inf
        best_epoch = 0
        if state_path.exists():
            state = read_json(state_path)
            checkpoint_path = Path(state["latest_checkpoint"]["path"])
            if sha256_file(checkpoint_path) != state["latest_checkpoint"]["sha256"]:
                raise RuntimeError("resume checkpoint hash mismatch")
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
            model.load_state_dict(checkpoint["model_state"])
            optimizer.load_state_dict(checkpoint["optimizer_state"])
            start_epoch = int(state["epoch"]) + 1
            history = list(state["history"])
            best_loss = float(state["best_loss"])
            best_epoch = int(state["best_epoch"])
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        for epoch in range(start_epoch, int(protocol["capacity_probe"]["epochs"]) + 1):
            generator = torch.Generator().manual_seed(seed + epoch)
            train_loader = DataLoader(
                train_dataset, batch_size=batch_size, shuffle=True, generator=generator,
                pin_memory=device.type == "cuda", drop_last=False,
            )
            model.train()
            aggregates: defaultdict[str, list[float]] = defaultdict(list)
            for batch in train_loader:
                numeric = {key: value.to(device, non_blocking=True) for key, value in batch.items() if torch.is_tensor(value)}
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                    output = model(numeric["mixture"], numeric["embedding"])
                    terms = loss_terms(model, output, numeric, protocol["capacity_probe"]["loss_weights"])
                terms["total"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(protocol["capacity_probe"]["gradient_clip_norm"]))
                optimizer.step()
                for name, value in terms.items():
                    aggregates[name].append(float(value.detach().item()))
            dev_metrics = evaluate(
                model, dev_loader, device, protocol["capacity_probe"]["loss_weights"], amp_enabled
            )
            epoch_row = {
                "epoch": epoch,
                "train_loss": float(np.mean(aggregates["total"])),
                "dev_loss": dev_metrics["composite_loss"],
                "dev_overlap_si_sdri": dev_metrics["overlap_si_sdr_improvement_db_mean"],
                "dev_attribution": dev_metrics["overlap_target_attribution_accuracy"],
                "dev_negative_attenuation_db": dev_metrics["negative_attenuation_db_mean"],
            }
            history.append(epoch_row)
            print(json.dumps(epoch_row, ensure_ascii=False), flush=True)
            checkpoint = {
                "protocol_id": protocol["protocol_id"], "epoch": epoch,
                "model_config": protocol["model"], "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
            }
            epoch_path = output_root / f"epoch_{epoch:02d}.pt"
            atomic_torch_save(epoch_path, checkpoint)
            if dev_metrics["composite_loss"] < best_loss:
                best_loss = float(dev_metrics["composite_loss"])
                best_epoch = epoch
                atomic_torch_save(output_root / "best.pt", checkpoint)
            atomic_write_json(state_path, {
                "status": "TRAINING_ACTIVE", "protocol_id": protocol["protocol_id"],
                "protocol_sha256": sha256_file(protocol_path), "epoch": epoch,
                "best_loss": best_loss, "best_epoch": best_epoch, "history": history,
                "latest_checkpoint": {"path": str(epoch_path), "sha256": sha256_file(epoch_path)},
                "updated_at": utc_now(),
            })
        best_checkpoint = torch.load(output_root / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(best_checkpoint["model_state"])
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False, pin_memory=device.type == "cuda")
        train_metrics = evaluate(model, train_loader, device, protocol["capacity_probe"]["loss_weights"], amp_enabled)
        dev_metrics = evaluate(model, dev_loader, device, protocol["capacity_probe"]["loss_weights"], amp_enabled)
        gate = protocol["capacity_probe"]["capacity_gate"]
        checks = {
            "train_overlap_si_sdri": train_metrics["overlap_si_sdr_improvement_db_mean"] >= float(gate["probe_train_overlap_si_sdr_improvement_db_ge"]),
            "train_attribution": train_metrics["overlap_target_attribution_accuracy"] >= float(gate["probe_train_overlap_target_attribution_accuracy_ge"]),
            "dev_overlap_si_sdri": dev_metrics["overlap_si_sdr_improvement_db_mean"] >= float(gate["probe_dev_overlap_si_sdr_improvement_db_ge"]),
            "dev_attribution": dev_metrics["overlap_target_attribution_accuracy"] >= float(gate["probe_dev_overlap_target_attribution_accuracy_ge"]),
            "dev_negative_attenuation": dev_metrics["negative_attenuation_db_mean"] >= float(gate["probe_dev_negative_attenuation_db_ge"]),
        }
        passed = all(checks.values())
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        runtime = time.perf_counter() - started
        receipt = {
            "schema_version": 1,
            "artifact_type": "V32_BSRNN_TSE_CAPACITY_PROBE_RECEIPT",
            "protocol_id": protocol["protocol_id"],
            "created_at": utc_now(),
            "status": "V32_BSRNN_TSE_CAPACITY_PASS" if passed else "V32_BSRNN_TSE_CAPACITY_NO_GO",
            "decision": "GO_TO_EXTERNAL_FULL_TRAIN_DEV" if passed else "NO_GO_REDESIGN_BEFORE_FULL_TRAINING",
            "scientific_claim": "external_capacity_only",
            "best_epoch": best_epoch,
            "history": history,
            "probe_rows": {"train": len(train_rows), "dev": len(dev_rows), "evaluation": 0},
            "train_metrics": train_metrics,
            "dev_metrics": dev_metrics,
            "gate_checks": checks,
            "runtime_seconds": runtime,
            "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else None,
            "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / (1024 * 1024) if torch.cuda.is_available() else None,
            "batch_size": batch_size,
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "selected_checkpoint": {"path": str(output_root / "best.pt"), "sha256": sha256_file(output_root / "best.pt")},
            "protocol_sha256": sha256_file(protocol_path),
            "runner_sha256": sha256_file(Path(__file__).resolve()),
            "v30_mixture_helper_sha256": sha256_file(REPO_ROOT / "src" / "v30_waketrack_p0b_train.py"),
            "dataset_a_audio_passes": 0,
            "dataset_a_label_joins": 0,
            "evaluation_audio_reads": 0,
            "firered_calls": 0,
            "git": git_provenance(),
        }
        atomic_write_json(receipt_path, receipt)
        atomic_write_json(state_path, {
            "status": "TRAINING_COMPLETE", "protocol_id": protocol["protocol_id"],
            "epoch": int(protocol["capacity_probe"]["epochs"]), "best_epoch": best_epoch,
            "receipt_sha256": sha256_file(receipt_path), "updated_at": utc_now(),
        })
        append_matrix(output_root / protocol["output"]["experiment_matrix"], {
            "created_at": receipt["created_at"], "protocol_id": protocol["protocol_id"],
            "git_commit": receipt["git"]["commit"], "seed": seed, "batch_size": batch_size,
            "checkpoint_sha256": receipt["selected_checkpoint"]["sha256"],
            "train_overlap_si_sdri": train_metrics["overlap_si_sdr_improvement_db_mean"],
            "train_attribution": train_metrics["overlap_target_attribution_accuracy"],
            "dev_overlap_si_sdri": dev_metrics["overlap_si_sdr_improvement_db_mean"],
            "dev_attribution": dev_metrics["overlap_target_attribution_accuracy"],
            "dev_negative_attenuation_db": dev_metrics["negative_attenuation_db_mean"],
            "runtime_seconds": runtime, "peak_vram_allocated_mb": receipt["peak_vram_allocated_mb"],
            "decision": receipt["status"],
        })
        return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    args = parser.parse_args()
    print(json.dumps(run(args.protocol), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
