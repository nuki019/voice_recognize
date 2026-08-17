"""Train the V30 P0e hard-negative enrollment-relative temporal head."""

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
import psutil
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.v30_waketrack_p0c_campp_temporal import (
    CAMPPTemporalHead,
    FeatureDataset,
    append_matrix,
    atomic_json,
    atomic_torch,
    dev_loss,
    dev_metrics,
    git_provenance,
    load_feature_split,
    ranking_loss,
    read_json,
    sha256_file,
    split_dev_by_speaker,
    utc_now,
    writer_lock,
)
from src.v30_waketrack_p0d_dev_score_analysis import collect, frozen_zero_fa_threshold, summarize


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = REPO_ROOT / "configs" / "v30_waketrack_p0e_hard_negative_protocol.json"


def verify(protocol_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    protocol = read_json(protocol_path)
    if protocol.get("protocol_id") != "XH-202615-V30-WakeTrack-P0e-hard-negative-v1":
        raise RuntimeError("unexpected P0e protocol")
    parents = protocol["parents"]
    checks = {
        (REPO_ROOT / parents["feature_protocol"]).resolve(): parents["feature_protocol_sha256"],
        Path(parents["feature_receipt"]): parents["feature_receipt_sha256"],
        Path(parents["p0c_no_go_receipt"]): parents["p0c_no_go_receipt_sha256"],
        (REPO_ROOT / parents["posthoc_analysis"]).resolve(): parents["posthoc_analysis_sha256"],
    }
    for path, expected in checks.items():
        if sha256_file(path) != expected:
            raise RuntimeError(f"parent hash mismatch: {path}")
    feature_protocol = read_json((REPO_ROOT / parents["feature_protocol"]).resolve())
    return protocol, feature_protocol


def condition_weight(conditions: list[str], values: dict[str, float], device: torch.device) -> torch.Tensor:
    return torch.tensor([float(values[value]) for value in conditions], dtype=torch.float32, device=device)


def hard_negative_indices(enrollment: torch.Tensor, speaker_ids: list[str]) -> torch.Tensor:
    similarity = enrollment @ enrollment.T
    same = torch.tensor(
        [[left == right for right in speaker_ids] for left in speaker_ids],
        device=enrollment.device,
        dtype=torch.bool,
    )
    similarity = similarity.masked_fill(same, -torch.inf)
    if not torch.isfinite(similarity.max(dim=1).values).all():
        raise RuntimeError("batch lacks a different-speaker hard negative")
    return similarity.argmax(dim=1)


def training_terms(
    model: CAMPPTemporalHead,
    batch: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, torch.Tensor]:
    output = model(batch["window"], batch["enrollment"], batch["energy"])
    row_weight = condition_weight(list(batch["condition"]), config["condition_weights"], batch["window"].device)
    activity_per_row = F.binary_cross_entropy_with_logits(
        output["activity_logits"], batch["activity"], reduction="none"
    ).mean(dim=1)
    presence_per_row = F.binary_cross_entropy_with_logits(
        output["presence_logits"], batch["presence"], reduction="none"
    )
    activity = (activity_per_row * row_weight).sum() / row_weight.sum()
    presence = (presence_per_row * row_weight).sum() / row_weight.sum()
    within = ranking_loss(output["activity_logits"], batch["dominance"], float(config["ranking_margin"]))

    indices = hard_negative_indices(batch["enrollment"], list(batch["speaker_id"]))
    hard_output = model(batch["window"], batch["enrollment"][indices], batch["energy"])
    hard_bce = (
        F.binary_cross_entropy_with_logits(hard_output["presence_logits"], torch.zeros_like(hard_output["presence_logits"]))
        + F.binary_cross_entropy_with_logits(hard_output["activity_logits"], torch.zeros_like(hard_output["activity_logits"]))
    )
    positive = batch["presence"] > 0.5
    presence_margin = F.relu(
        float(config["presence_margin"])
        - output["presence_logits"][positive]
        + hard_output["presence_logits"][positive]
    ).mean()
    true_activity = output["activity_logits"].max(dim=1).values
    hard_activity = hard_output["activity_logits"].max(dim=1).values
    activity_margin = F.relu(
        float(config["activity_margin"]) - true_activity[positive] + hard_activity[positive]
    ).mean()
    weights = config["loss_weights"]
    total = (
        float(weights["activity"]) * activity
        + float(weights["presence"]) * presence
        + float(weights["within_recipe_ranking"]) * within
        + float(weights["hard_negative_bce"]) * hard_bce
        + float(weights["hard_negative_presence_margin"]) * presence_margin
        + float(weights["hard_negative_activity_margin"]) * activity_margin
    )
    return {
        "total": total,
        "activity": activity,
        "presence": presence,
        "within_ranking": within,
        "hard_bce": hard_bce,
        "presence_margin": presence_margin,
        "activity_margin": activity_margin,
    }


@torch.no_grad()
def calibration_selection(
    model: CAMPPTemporalHead,
    arrays: dict[str, np.ndarray],
    device: torch.device,
) -> tuple[tuple[float, float, float], float, dict[str, Any]]:
    values = collect(model, arrays, device)
    conditions = arrays["conditions"].astype(str)
    threshold = frozen_zero_fa_threshold(values["presence_logit"], conditions)
    metrics = summarize(values["presence_logit"], conditions, threshold)
    key = (
        min(metrics["clean_target_recall"], metrics["complex_target_recall"]),
        metrics["overall_present_recall"],
        metrics["complex_target_recall"],
    )
    return key, threshold, metrics


def run(protocol_path: Path) -> dict[str, Any]:
    protocol_path = protocol_path.resolve()
    protocol, feature_protocol = verify(protocol_path)
    root = Path(protocol["output"]["root"])
    receipt_path = root / protocol["output"]["receipt"]
    if receipt_path.exists():
        return read_json(receipt_path)
    root.mkdir(parents=True, exist_ok=True)
    lock = root / protocol["output"]["writer_lock"]
    train_arrays = load_feature_split(feature_protocol, "train")
    dev_arrays = load_feature_split(feature_protocol, "dev")
    calibration, holdout, partition = split_dev_by_speaker(
        dev_arrays,
        int(protocol["dev_partition"]["seed"]),
        int(protocol["dev_partition"]["calibration_speakers"]),
    )
    seed = int(protocol["training"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = protocol["model"]
    model = CAMPPTemporalHead(
        int(cfg["embedding_dimension"]), int(cfg["frame_dimension"]), int(cfg["hidden_dimension"]),
        int(cfg["recurrent_layers"]), float(cfg["dropout"]),
    ).to(device)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        FeatureDataset(train_arrays), batch_size=int(protocol["training"]["batch_size"]),
        shuffle=True, generator=generator, drop_last=True,
    )
    calibration_loader = DataLoader(FeatureDataset(calibration), batch_size=512, shuffle=False)
    holdout_loader = DataLoader(FeatureDataset(holdout), batch_size=512, shuffle=False)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(protocol["training"]["learning_rate"]),
        weight_decay=float(protocol["training"]["weight_decay"]),
    )
    best_key = (-math.inf, -math.inf, -math.inf, -math.inf)
    best_epoch = 0
    best_threshold = math.inf
    history = []
    started = time.perf_counter()
    process = psutil.Process()
    with writer_lock(lock):
        for epoch in range(1, int(protocol["training"]["epochs"]) + 1):
            model.train()
            sums = defaultdict(float)
            batches = 0
            for batch in train_loader:
                for key, value in list(batch.items()):
                    if torch.is_tensor(value):
                        batch[key] = value.to(device)
                optimizer.zero_grad(set_to_none=True)
                terms = training_terms(model, batch, protocol["training"])
                terms["total"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(protocol["training"]["gradient_clip_norm"]))
                optimizer.step()
                for key, value in terms.items():
                    sums[key] += float(value.detach().item())
                batches += 1
            model.eval()
            selection_key, threshold, calibration_metrics = calibration_selection(model, calibration, device)
            calibration_loss = dev_loss(
                model, calibration_loader, device,
                {
                    "activity_loss_weight": 1.0, "presence_loss_weight": 1.5,
                    "ranking_loss_weight": 0.25, "ranking_margin": float(protocol["training"]["ranking_margin"]),
                },
            )
            full_key = (*selection_key, -calibration_loss)
            row = {
                "epoch": epoch, "calibration_threshold_logit": threshold,
                "calibration_loss": calibration_loss, "selection_key": list(full_key),
                "calibration_metrics": calibration_metrics,
                **{f"train_{key}": value / batches for key, value in sums.items()},
            }
            history.append(row)
            atomic_torch(root / f"epoch_{epoch:02d}.pt", {"model": model.state_dict(), "epoch": epoch, "threshold_logit": threshold})
            if full_key > best_key:
                best_key = full_key
                best_epoch = epoch
                best_threshold = threshold
                atomic_torch(root / "best.pt", {"model": model.state_dict(), "epoch": epoch, "threshold_logit": threshold})
            print(
                f"P0e epoch {epoch}/{protocol['training']['epochs']} "
                f"clean={calibration_metrics['clean_target_recall']:.4f} "
                f"complex={calibration_metrics['complex_target_recall']:.4f}",
                flush=True,
            )
        selected = torch.load(root / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(selected["model"])
        probability_threshold = float(1.0 / (1.0 + math.exp(-best_threshold)))
        calibration_final = dev_metrics(model, calibration_loader, device, protocol["dev_gate"], fixed_threshold=probability_threshold)
        holdout_final = dev_metrics(model, holdout_loader, device, protocol["dev_gate"], fixed_threshold=probability_threshold)
        gate = protocol["dev_gate"]
        checks = {
            "target_absent_cp_upper": holdout_final["negative_by_condition"]["target_absent"]["cp_upper_95"] <= float(gate["target_absent_cp_upper_95_le"]),
            "wrong_enrollment_cp_upper": holdout_final["negative_by_condition"]["wrong_enrollment"]["cp_upper_95"] <= float(gate["wrong_enrollment_cp_upper_95_le"]),
            "overall_present_recall": holdout_final["presence"]["recall"] >= float(gate["overall_present_recall_ge"]),
            "clean_target_recall": holdout_final["clean_target_recall"] >= float(gate["clean_target_recall_ge"]),
            "complex_target_recall": holdout_final["complex_target_recall"] >= float(gate["complex_target_recall_ge"]),
            "separable_window_attribution": holdout_final["separable_window_attribution_accuracy"] >= float(gate["separable_window_attribution_ge"]),
        }
        passed = all(checks.values())
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        receipt = {
            "schema_version": 1,
            "artifact_type": "V30_P0E_HARD_NEGATIVE_DEV_RECEIPT",
            "protocol_id": protocol["protocol_id"], "created_at": utc_now(),
            "status": "V30_P0E_HARD_NEGATIVE_DEV_PASS" if passed else "V30_P0E_HARD_NEGATIVE_DEV_NO_GO",
            "decision": "GO_TO_ONE_TIME_EVALUATION" if passed else "NO_GO_STOP_BEFORE_EVALUATION",
            "best_epoch": best_epoch, "threshold_logit": best_threshold,
            "threshold_probability": probability_threshold,
            "history": history,
            "dev_metrics": {"calibration": calibration_final, "holdout": holdout_final},
            "gate_checks": checks, "dev_partition": partition,
            "selected_checkpoint": {"path": str(root / "best.pt"), "sha256": sha256_file(root / "best.pt")},
            "runtime_seconds": time.perf_counter() - started,
            "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / 1048576 if torch.cuda.is_available() else None,
            "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / 1048576 if torch.cuda.is_available() else None,
            "rss_mb": process.memory_info().rss / 1048576,
            "protocol_sha256": sha256_file(protocol_path), "runner_sha256": sha256_file(Path(__file__).resolve()),
            "git": git_provenance(),
            "dataset_a_audio_passes": 0, "dataset_a_label_joins": 0,
            "evaluation_audio_reads": 0, "evaluation_embeddings": 0,
        }
        atomic_json(receipt_path, receipt, refuse_existing=True)
        append_matrix(root / protocol["output"]["experiment_matrix"], {
            "created_at": receipt["created_at"], "protocol_id": protocol["protocol_id"],
            "git_commit": receipt["git"]["commit"], "seed": seed,
            "checkpoint_sha256": receipt["selected_checkpoint"]["sha256"],
            "dev_recall": holdout_final["presence"]["recall"],
            "dev_complex_recall": holdout_final["complex_target_recall"],
            "dev_attribution": holdout_final["separable_window_attribution_accuracy"],
            "decision": receipt["decision"],
        })
        return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    args = parser.parse_args()
    print(json.dumps(run(args.protocol), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
