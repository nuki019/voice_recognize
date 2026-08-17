"""V32b large, normalized-loss recovery probe for the clean-room BSRNN TSE."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import src.v32_bsrnn_tse_external as base


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = REPO_ROOT / "configs" / "v32b_bsrnn_tse_capacity_recovery_protocol.json"


class GatedBandSplitTSE(base.CleanRoomBandSplitTSE):
    def forward(self, mixture: torch.Tensor, enrollment_embedding: torch.Tensor) -> dict[str, torch.Tensor]:
        output = super().forward(mixture, enrollment_embedding)
        probability = torch.sigmoid(output["presence_logits"]).float()
        output["ungated_enhanced"] = output["enhanced"]
        output["ungated_enhanced_spectrum"] = output["enhanced_spectrum"]
        output["enhanced"] = output["enhanced"].float() * probability[:, None]
        output["enhanced_spectrum"] = output["enhanced_spectrum"] * probability[:, None, None]
        output["presence_probability"] = probability
        return output


def normalized_loss_terms(
    model: GatedBandSplitTSE, output: dict[str, torch.Tensor], batch: dict[str, torch.Tensor],
    weights: dict[str, float],
) -> dict[str, torch.Tensor]:
    target = batch["target"]
    mixture = batch["mixture"]
    positive = batch["presence"] > 0.5
    negative = ~positive
    zero = output["enhanced"].sum() * 0.0
    target_spectrum = model.stft(target)
    if positive.any():
        spectral_error = (output["enhanced_spectrum"][positive] - target_spectrum[positive]).abs().square().sum(dim=(1, 2))
        spectral_reference = target_spectrum[positive].abs().square().sum(dim=(1, 2)).clamp_min(1e-6)
        normalized_complex_mse = (spectral_error / spectral_reference).mean()
        waveform_error = (output["enhanced"][positive] - target[positive]).square().sum(dim=-1)
        waveform_reference = target[positive].square().sum(dim=-1).clamp_min(1e-6)
        normalized_waveform_mse = (waveform_error / waveform_reference).mean()
        absolute_sdr = si_sdr = base.si_sdr(output["enhanced"][positive], target[positive])
        bounded_si_sdr = -torch.clamp(absolute_sdr, min=-20.0, max=30.0).mean() / 30.0
        enrollment = F.normalize(batch["embedding"][positive], dim=-1)
        speaker_cosine = (1.0 - F.cosine_similarity(output["output_speaker_embedding"][positive], enrollment)).mean()
    else:
        normalized_complex_mse = normalized_waveform_mse = bounded_si_sdr = speaker_cosine = zero
    if negative.any():
        output_energy = output["enhanced"][negative].square().mean(dim=-1)
        mixture_energy = mixture[negative].square().mean(dim=-1).clamp_min(1e-8)
        negative_energy_ratio = (output_energy / mixture_energy).mean()
    else:
        negative_energy_ratio = zero
    presence_bce = F.binary_cross_entropy_with_logits(output["presence_logits"], batch["presence"])
    total = (
        float(weights["normalized_complex_mse"]) * normalized_complex_mse
        + float(weights["normalized_waveform_mse"]) * normalized_waveform_mse
        + float(weights["negative_output_energy_ratio"]) * negative_energy_ratio
        + float(weights["bounded_si_sdr"]) * bounded_si_sdr
        + float(weights["presence_bce"]) * presence_bce
        + float(weights["speaker_cosine"]) * speaker_cosine
    )
    return {
        "total": total,
        "normalized_complex_mse": normalized_complex_mse,
        "normalized_waveform_mse": normalized_waveform_mse,
        "negative_output_energy_ratio": negative_energy_ratio,
        "bounded_si_sdr": bounded_si_sdr,
        "presence_bce": presence_bce,
        "speaker_cosine": speaker_cosine,
    }


@torch.inference_mode()
def evaluate(
    model: GatedBandSplitTSE, loader: DataLoader, device: torch.device,
    weights: dict[str, float], amp_enabled: bool,
) -> dict[str, Any]:
    model.eval()
    losses: list[float] = []
    positive_improvements: list[float] = []
    overlap_improvements: list[float] = []
    attributions: list[bool] = []
    attenuations: list[float] = []
    probabilities: list[float] = []
    labels: list[int] = []
    for batch in loader:
        numeric = {key: value.to(device, non_blocking=True) for key, value in batch.items() if torch.is_tensor(value)}
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            output = model(numeric["mixture"], numeric["embedding"])
            terms = normalized_loss_terms(model, output, numeric, weights)
        losses.append(float(terms["total"].item()))
        probabilities.extend(output["presence_probability"].cpu().tolist())
        labels.extend(numeric["presence"].int().cpu().tolist())
        for index, condition in enumerate(batch["condition"]):
            estimate = output["enhanced"][index:index + 1]
            if numeric["presence"][index] > 0.5:
                target = numeric["target"][index:index + 1]
                improvement = float((base.si_sdr(estimate, target) - base.si_sdr(numeric["mixture"][index:index + 1], target)).item())
                positive_improvements.append(improvement)
                if condition in {"partial_overlap", "strong_overlap"}:
                    overlap_improvements.append(improvement)
                    attributions.append(bool((base.si_sdr(estimate, target) > base.si_sdr(estimate, numeric["other"][index:index + 1])).item()))
            else:
                mixture_energy = numeric["mixture"][index].square().mean().clamp_min(1e-10)
                output_energy = estimate[0].square().mean().clamp_min(1e-10)
                attenuations.append(float((10.0 * torch.log10(mixture_energy / output_energy)).item()))
    probability_array = np.asarray(probabilities)
    label_array = np.asarray(labels)
    return {
        "composite_loss": float(np.mean(losses)),
        "positive_si_sdr_improvement_db_mean": float(np.mean(positive_improvements)),
        "overlap_si_sdr_improvement_db_mean": float(np.mean(overlap_improvements)),
        "overlap_si_sdr_improvement_db_median": float(np.median(overlap_improvements)),
        "overlap_target_attribution_accuracy": float(np.mean(attributions)),
        "negative_attenuation_db_mean": float(np.mean(attenuations)),
        "presence_recall_at_0_5": float(np.mean(probability_array[label_array == 1] >= 0.5)),
        "presence_fpr_at_0_5": float(np.mean(probability_array[label_array == 0] >= 0.5)),
    }


def run(protocol_path: Path) -> dict[str, Any]:
    protocol_path = protocol_path.resolve()
    protocol = base.read_json(protocol_path)
    root = Path(protocol["output"]["root"]).resolve()
    receipt_path = root / protocol["output"]["receipt"]
    if receipt_path.exists():
        return base.read_json(receipt_path)
    with base.single_writer_lock(root / protocol["output"]["writer_lock"]):
        seed = int(protocol["capacity_probe"]["seed"])
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
        no_go = Path(protocol["supersedes"]["no_go_receipt"]).resolve()
        if base.sha256_file(no_go) != protocol["supersedes"]["no_go_receipt_sha256"]:
            raise RuntimeError("V32-v1 No-Go receipt hash mismatch")
        recipes, source_paths, embeddings = base.load_context(protocol)
        conditions = list(protocol["data"]["conditions"])
        train_rows = base.deterministic_subset(recipes, "train", conditions, int(protocol["data"]["capacity_probe_train_per_condition"]), protocol["protocol_id"])
        dev_rows = base.deterministic_subset(recipes, "dev", conditions, int(protocol["data"]["capacity_probe_dev_per_condition"]), protocol["protocol_id"])
        started = time.perf_counter()
        train_dataset = base.CachedProbeDataset(train_rows, source_paths, embeddings, protocol["data"])
        dev_dataset = base.CachedProbeDataset(dev_rows, source_paths, embeddings, protocol["data"])
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        amp_enabled = device.type == "cuda" and protocol["capacity_probe"]["amp_dtype"] == "bfloat16"
        model = GatedBandSplitTSE(protocol["model"]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(protocol["capacity_probe"]["learning_rate"]), weight_decay=float(protocol["capacity_probe"]["weight_decay"]))
        batch_size = int(protocol["capacity_probe"]["batch_size"])
        dev_loader = DataLoader(dev_dataset, batch_size=batch_size, shuffle=False, pin_memory=device.type == "cuda")
        state_path = root / protocol["output"]["state"]
        start_epoch, best_loss, best_epoch, history = 1, math.inf, 0, []
        if state_path.exists():
            state = base.read_json(state_path)
            checkpoint_path = Path(state["latest_checkpoint"]["path"])
            if base.sha256_file(checkpoint_path) != state["latest_checkpoint"]["sha256"]: raise RuntimeError("resume checkpoint hash mismatch")
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
            model.load_state_dict(checkpoint["model_state"]); optimizer.load_state_dict(checkpoint["optimizer_state"])
            start_epoch, best_loss, best_epoch, history = int(state["epoch"]) + 1, float(state["best_loss"]), int(state["best_epoch"]), list(state["history"])
        if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()
        for epoch in range(start_epoch, int(protocol["capacity_probe"]["epochs"]) + 1):
            loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed + epoch), pin_memory=device.type == "cuda")
            model.train(); values: list[float] = []
            for batch in loader:
                numeric = {key: value.to(device, non_blocking=True) for key, value in batch.items() if torch.is_tensor(value)}
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                    output = model(numeric["mixture"], numeric["embedding"])
                    terms = normalized_loss_terms(model, output, numeric, protocol["capacity_probe"]["loss_weights"])
                terms["total"].backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), float(protocol["capacity_probe"]["gradient_clip_norm"])); optimizer.step()
                values.append(float(terms["total"].detach().item()))
            metrics = evaluate(model, dev_loader, device, protocol["capacity_probe"]["loss_weights"], amp_enabled)
            row = {"epoch": epoch, "train_loss": float(np.mean(values)), "dev_loss": metrics["composite_loss"], "dev_overlap_si_sdri": metrics["overlap_si_sdr_improvement_db_mean"], "dev_attribution": metrics["overlap_target_attribution_accuracy"], "dev_negative_attenuation_db": metrics["negative_attenuation_db_mean"]}
            history.append(row); print(json.dumps(row), flush=True)
            checkpoint = {"protocol_id": protocol["protocol_id"], "epoch": epoch, "model_config": protocol["model"], "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict()}
            epoch_path = root / f"epoch_{epoch:02d}.pt"; base.atomic_torch_save(epoch_path, checkpoint)
            if metrics["composite_loss"] < best_loss: best_loss, best_epoch = metrics["composite_loss"], epoch; base.atomic_torch_save(root / "best.pt", checkpoint)
            base.atomic_write_json(state_path, {"status": "TRAINING_ACTIVE", "epoch": epoch, "best_loss": best_loss, "best_epoch": best_epoch, "history": history, "latest_checkpoint": {"path": str(epoch_path), "sha256": base.sha256_file(epoch_path)}, "updated_at": base.utc_now()})
        checkpoint = torch.load(root / "best.pt", map_location=device, weights_only=False); model.load_state_dict(checkpoint["model_state"])
        train_metrics = evaluate(model, DataLoader(train_dataset, batch_size=batch_size, shuffle=False, pin_memory=device.type == "cuda"), device, protocol["capacity_probe"]["loss_weights"], amp_enabled)
        dev_metrics = evaluate(model, dev_loader, device, protocol["capacity_probe"]["loss_weights"], amp_enabled)
        gate = protocol["capacity_probe"]["capacity_gate"]
        checks = {
            "train_overlap_si_sdri": train_metrics["overlap_si_sdr_improvement_db_mean"] >= gate["probe_train_overlap_si_sdr_improvement_db_ge"],
            "train_attribution": train_metrics["overlap_target_attribution_accuracy"] >= gate["probe_train_overlap_target_attribution_accuracy_ge"],
            "dev_overlap_si_sdri": dev_metrics["overlap_si_sdr_improvement_db_mean"] >= gate["probe_dev_overlap_si_sdr_improvement_db_ge"],
            "dev_attribution": dev_metrics["overlap_target_attribution_accuracy"] >= gate["probe_dev_overlap_target_attribution_accuracy_ge"],
            "dev_negative_attenuation": dev_metrics["negative_attenuation_db_mean"] >= gate["probe_dev_negative_attenuation_db_ge"],
        }
        passed = all(checks.values())
        if torch.cuda.is_available(): torch.cuda.synchronize()
        receipt = {
            "schema_version": 1, "artifact_type": "V32B_BSRNN_TSE_CAPACITY_RECOVERY_RECEIPT", "protocol_id": protocol["protocol_id"], "created_at": base.utc_now(),
            "status": "V32B_BSRNN_TSE_CAPACITY_PASS" if passed else "V32B_BSRNN_TSE_CAPACITY_NO_GO", "decision": "GO_TO_EXTERNAL_FULL_TRAIN_DEV" if passed else "NO_GO_REDESIGN_BEFORE_FULL_TRAINING",
            "best_epoch": best_epoch, "history": history, "probe_rows": {"train": len(train_rows), "dev": len(dev_rows), "evaluation": 0}, "train_metrics": train_metrics, "dev_metrics": dev_metrics, "gate_checks": checks,
            "runtime_seconds": time.perf_counter() - started, "batch_size": batch_size, "parameter_count": sum(p.numel() for p in model.parameters()),
            "peak_vram_allocated_mb": torch.cuda.max_memory_allocated()/1048576 if torch.cuda.is_available() else None, "peak_vram_reserved_mb": torch.cuda.max_memory_reserved()/1048576 if torch.cuda.is_available() else None,
            "selected_checkpoint": {"path": str(root / "best.pt"), "sha256": base.sha256_file(root / "best.pt")}, "protocol_sha256": base.sha256_file(protocol_path), "runner_sha256": base.sha256_file(Path(__file__).resolve()),
            "v32_base_runner_sha256": base.sha256_file(REPO_ROOT / "src" / "v32_bsrnn_tse_external.py"), "dataset_a_audio_passes": 0, "dataset_a_label_joins": 0, "evaluation_audio_reads": 0, "firered_calls": 0, "git": base.git_provenance(),
        }
        base.atomic_write_json(receipt_path, receipt)
        base.atomic_write_json(state_path, {"status": "TRAINING_COMPLETE", "epoch": int(protocol["capacity_probe"]["epochs"]), "best_epoch": best_epoch, "receipt_sha256": base.sha256_file(receipt_path), "updated_at": base.utc_now()})
        return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL); args = parser.parse_args()
    print(json.dumps(run(args.protocol), ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
