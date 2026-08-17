"""Post-No-Go dev-only score-family analysis for the V30 P0c checkpoint."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.v30_waketrack_p0c_campp_temporal import (
    CAMPPTemporalHead,
    FeatureDataset,
    atomic_json,
    cp_upper,
    load_feature_split,
    read_json,
    sha256_file,
    split_dev_by_speaker,
    utc_now,
)


def sigmoid(value: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(value, -30.0, 30.0)))


def frozen_zero_fa_threshold(scores: np.ndarray, conditions: np.ndarray) -> float:
    negative = np.isin(conditions, ["target_absent", "wrong_enrollment"])
    return float(np.nextafter(scores[negative].max(), np.inf))


def summarize(scores: np.ndarray, conditions: np.ndarray, threshold: float) -> dict[str, Any]:
    positive = np.isin(conditions, ["clean_target_present", "sequential_two_speaker", "partial_overlap", "strong_overlap"])
    complex_mask = np.isin(conditions, ["sequential_two_speaker", "partial_overlap", "strong_overlap"])
    result: dict[str, Any] = {
        "overall_present_recall": float(np.mean(scores[positive] >= threshold)),
        "clean_target_recall": float(np.mean(scores[conditions == "clean_target_present"] >= threshold)),
        "complex_target_recall": float(np.mean(scores[complex_mask] >= threshold)),
        "by_condition": {},
    }
    for condition in sorted(set(conditions.tolist())):
        mask = conditions == condition
        accepted = int(np.sum(scores[mask] >= threshold))
        total = int(mask.sum())
        row: dict[str, Any] = {"accepted": accepted, "count": total, "rate": accepted / total}
        if condition in {"target_absent", "wrong_enrollment"}:
            row["cp_upper_95"] = cp_upper(accepted, total)
        result["by_condition"][condition] = row
    return result


@torch.no_grad()
def collect(model: CAMPPTemporalHead, arrays: dict[str, np.ndarray], device: torch.device) -> dict[str, np.ndarray]:
    loader = DataLoader(FeatureDataset(arrays), batch_size=512, shuffle=False)
    values: dict[str, list[np.ndarray]] = {
        "presence_logit": [], "activity_max_logit": [], "activity_top2_logit": [],
        "cosine_max": [], "cosine_top2": [],
    }
    for batch in loader:
        output = model(batch["window"].to(device), batch["enrollment"].to(device), batch["energy"].to(device))
        activity = output["activity_logits"]
        cosine = output["cosine"]
        values["presence_logit"].append(output["presence_logits"].cpu().numpy())
        values["activity_max_logit"].append(activity.max(dim=1).values.cpu().numpy())
        values["activity_top2_logit"].append(torch.topk(activity, 2, dim=1).values.mean(dim=1).cpu().numpy())
        values["cosine_max"].append(cosine.max(dim=1).values.cpu().numpy())
        values["cosine_top2"].append(torch.topk(cosine, 2, dim=1).values.mean(dim=1).cpu().numpy())
    return {key: np.concatenate(parts) for key, parts in values.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = read_json(args.protocol)
    dev = load_feature_split(protocol, "dev")
    calibration, holdout, partition = split_dev_by_speaker(
        dev, int(protocol["training"]["seed"]), int(protocol["dev_partition"]["calibration_speakers"])
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = protocol["model"]
    model = CAMPPTemporalHead(
        int(protocol["speaker_model"]["embedding_dimension"]), int(cfg["frame_dimension"]),
        int(cfg["hidden_dimension"]), int(cfg["recurrent_layers"]), float(cfg["dropout"]),
    ).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    cal = collect(model, calibration, device)
    test = collect(model, holdout, device)
    cal_conditions = calibration["conditions"].astype(str)
    test_conditions = holdout["conditions"].astype(str)
    candidates: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "presence_logit": (cal["presence_logit"], test["presence_logit"]),
        "activity_max_logit": (cal["activity_max_logit"], test["activity_max_logit"]),
        "activity_top2_logit": (cal["activity_top2_logit"], test["activity_top2_logit"]),
        "cosine_max": (cal["cosine_max"], test["cosine_max"]),
        "cosine_top2": (cal["cosine_top2"], test["cosine_top2"]),
    }
    for weight in (0.25, 0.5, 1.0, 2.0, 4.0):
        candidates[f"presence_plus_{weight:g}_activity_max"] = (
            cal["presence_logit"] + weight * cal["activity_max_logit"],
            test["presence_logit"] + weight * test["activity_max_logit"],
        )
        candidates[f"presence_plus_{weight:g}_activity_top2"] = (
            cal["presence_logit"] + weight * cal["activity_top2_logit"],
            test["presence_logit"] + weight * test["activity_top2_logit"],
        )
    rows = []
    for name, (cal_scores, test_scores) in candidates.items():
        threshold = frozen_zero_fa_threshold(cal_scores, cal_conditions)
        rows.append({
            "score": name,
            "threshold": threshold,
            "calibration": summarize(cal_scores, cal_conditions, threshold),
            "holdout": summarize(test_scores, test_conditions, threshold),
        })
    rows.sort(key=lambda row: (
        row["holdout"]["by_condition"]["target_absent"]["accepted"] == 0,
        row["holdout"]["by_condition"]["wrong_enrollment"]["accepted"] == 0,
        row["holdout"]["complex_target_recall"],
        row["holdout"]["clean_target_recall"],
    ), reverse=True)
    payload = {
        "schema_version": 1,
        "artifact_type": "V30_P0D_DEV_SCORE_FAMILY_POSTHOC_ANALYSIS",
        "created_at": utc_now(),
        "status": "DEV_ONLY_POSTHOC_NOT_A_CANDIDATE",
        "protocol_sha256": sha256_file(args.protocol),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "partition": partition,
        "candidates": rows,
        "dataset_a_audio_passes": 0,
        "dataset_a_label_joins": 0,
        "evaluation_audio_reads": 0,
        "warning": "This analysis follows a P0c No-Go and may only design a new preregistered successor; it cannot rewrite the P0c receipt.",
    }
    atomic_json(args.output, payload, refuse_existing=True)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
