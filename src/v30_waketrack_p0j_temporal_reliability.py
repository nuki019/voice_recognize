"""V30 P0j: fused temporal presence plus selective chunk reliability."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.v30_waketrack_p0c_campp_temporal import (
    append_matrix, atomic_json, atomic_torch, git_provenance, load_feature_split,
    read_json, sha256_file, split_dev_by_speaker, utc_now, writer_lock,
)
from src.v30_waketrack_p0d_dev_score_analysis import collect
from src.v30_waketrack_p0f_mossformer_gray_cascade import (
    GrayPresenceHead, cascade_metrics, head_scores, load_gray_split,
    load_p0e_model, sigmoid,
)
from src.v30_waketrack_p0i_dual_speaker_consensus import load_consensus_split


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = REPO_ROOT / "configs" / "v30_waketrack_p0j_temporal_reliability.json"
NEGATIVE_CONDITIONS = {"target_absent", "wrong_enrollment"}


def verify(path: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    protocol = read_json(path)
    if protocol.get("protocol_id") != "XH-202615-V30-WakeTrack-P0j-temporal-reliability-v1":
        raise RuntimeError("unexpected P0j protocol")
    for key in ("dataset_a_audio_access", "dataset_a_label_access", "evaluation_audio_decode", "evaluation_embedding"):
        if int(protocol["boundary"][key]) != 0:
            raise RuntimeError(f"forbidden access: {key}")
    p = protocol["parents"]
    checks = {
        Path(p["p0h_feature_receipt"]): p["p0h_feature_receipt_sha256"],
        Path(p["p0h_dev_receipt"]): p["p0h_dev_receipt_sha256"],
        Path(p["p0g_feature_receipt"]): p["p0g_feature_receipt_sha256"],
        Path(p["p0g_dev_receipt"]): p["p0g_dev_receipt_sha256"],
        Path(p["p0i_feature_receipt"]): p["p0i_feature_receipt_sha256"],
        Path(p["p0i_dev_no_go_receipt"]): p["p0i_dev_no_go_receipt_sha256"],
    }
    for candidate, expected in checks.items():
        if not candidate.is_file() or sha256_file(candidate) != expected:
            raise RuntimeError(f"P0j parent mismatch: {candidate}")
    return (
        protocol,
        read_json((REPO_ROOT / p["p0h_protocol"]).resolve()),
        read_json((REPO_ROOT / p["p0g_protocol"]).resolve()),
        read_json((REPO_ROOT / p["p0i_protocol"]).resolve()),
    )


def load_joined(
    p0h: dict[str, Any], p0g: dict[str, Any], p0i: dict[str, Any], split: str,
) -> dict[str, np.ndarray]:
    h = load_gray_split(p0h, split)
    g = load_gray_split(p0g, split)
    i = load_consensus_split(p0i, split)
    ids = h["recipe_ids"].astype(str)
    if not np.array_equal(ids, g["recipe_ids"].astype(str)) or not np.array_equal(ids, i["recipe_ids"].astype(str)):
        raise RuntimeError(f"P0j parent row mismatch: {split}")
    return {
        "recipe_ids": h["recipe_ids"], "conditions": h["conditions"],
        "enrolled_speaker_ids": h["enrolled_speaker_ids"], "presence": h["presence"].astype(np.float32),
        "p0e_probability": h["p0e_probability"].astype(np.float32),
        "p0h_features": h["features"].astype(np.float32), "p0g_features": g["features"].astype(np.float32),
        "eres_scores": i["eres_scores"].astype(np.float32), "campp_scores": i["campp_scores"].astype(np.float32),
        "oracle_track": i["oracle_track"].astype(np.int8),
    }


def base_row_features(data: dict[str, np.ndarray]) -> np.ndarray:
    eres = data["eres_scores"]; campp = data["campp_scores"]
    e_high = eres.max(2); c_high = campp.max(2)
    e_margin = np.diff(np.sort(eres, axis=2), axis=2)[:, :, 0]
    c_margin = np.diff(np.sort(campp, axis=2), axis=2)[:, :, 0]
    agreement = (eres.argmax(2) == campp.argmax(2)).astype(np.float32)
    return np.concatenate([
        data["p0h_features"], data["p0g_features"], eres.reshape(len(eres), -1), campp.reshape(len(campp), -1),
        e_high, c_high, e_margin, c_margin, agreement,
    ], axis=1).astype(np.float32)


def chunk_features(data: dict[str, np.ndarray]) -> np.ndarray:
    row = base_row_features(data)
    chunks = data["eres_scores"].shape[1]
    one_hot = np.eye(chunks, dtype=np.float32)
    result = []
    for chunk in range(chunks):
        result.append(np.concatenate([row, np.repeat(one_hot[chunk][None], len(row), axis=0)], axis=1))
    return np.stack(result, axis=1).astype(np.float32)


class ReliabilityHead(nn.Module):
    def __init__(self, dimension: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(dimension, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.network(values).squeeze(-1)


@torch.no_grad()
def batched_logits(model: nn.Module, values: np.ndarray, device: torch.device) -> np.ndarray:
    flat = values.reshape(-1, values.shape[-1]).astype(np.float32)
    output = []
    model.eval()
    for start in range(0, len(flat), 1024):
        output.append(model(torch.from_numpy(flat[start:start + 1024]).to(device)).cpu().numpy())
    return np.concatenate(output).reshape(values.shape[:-1])


def confidence_threshold(
    probability: np.ndarray, correct: np.ndarray, valid: np.ndarray, target: float,
) -> tuple[float, float, float, int]:
    scores = probability[valid]
    labels = correct[valid]
    best = (0.0, math.inf, 0.0, 0)
    for threshold in np.unique(scores):
        selected = scores >= threshold
        count = int(selected.sum())
        if count == 0:
            continue
        precision = float(np.mean(labels[selected]))
        coverage = count / len(scores)
        if precision >= target and coverage > best[0]:
            best = (coverage, float(threshold), precision, count)
    if not math.isfinite(best[1]):
        return float(np.nextafter(scores.max(), np.inf)), 0.0, 0.0, 0
    return best[1], best[0], best[2], best[3]


def presence_features(data: dict[str, np.ndarray], probability: np.ndarray, threshold: float) -> np.ndarray:
    row = base_row_features(data)
    selected = probability >= threshold
    summary = np.stack([
        probability.min(1), probability.mean(1), probability.max(1), selected.mean(1),
    ], axis=1).astype(np.float32)
    return np.concatenate([row, probability.astype(np.float32), summary], axis=1).astype(np.float32)


def metrics(
    full: dict[str, np.ndarray], gray: dict[str, np.ndarray], presence_scores: np.ndarray,
    reliability_probability: np.ndarray, reliability_threshold: float,
    full_mask: np.ndarray, gray_mask: np.ndarray, high: float, min_chunks: int,
    threshold: float | None,
) -> tuple[dict[str, Any], float]:
    confident = reliability_probability >= reliability_threshold
    eligible = confident.sum(1) >= min_chunks
    adjusted = np.where(eligible, presence_scores, -1e9)
    placeholder = dict(gray); placeholder["selected_correct"] = np.ones(len(gray["presence"]), dtype=np.int8)
    result, selected_threshold = cascade_metrics(full, placeholder, adjusted, full_mask, gray_mask, high, threshold)
    result.pop("gray_selected_track_attribution", None)
    accepted = gray_mask & eligible & (gray["presence"] > 0.5) & (adjusted >= selected_threshold)
    oracle = gray["oracle_track"]
    predicted = gray["eres_scores"].argmax(2)
    valid = oracle >= 0
    chosen = accepted[:, None] & confident & valid
    correct = int(np.sum((predicted == oracle) & chosen)); count = int(chosen.sum())
    all_valid = gray_mask[:, None] & (gray["presence"][:, None] > 0.5) & valid
    confident_valid = int(np.sum(all_valid & confident)); all_count = int(all_valid.sum())
    result.update({
        "confident_chunk_attribution": correct / count if count else 0.0,
        "confident_chunk_correct": correct, "confident_chunk_valid": count,
        "confident_valid_chunk_coverage": confident_valid / all_count if all_count else 0.0,
        "confident_valid_chunks": confident_valid, "all_valid_chunks": all_count,
        "eligible_gray_rows": int(np.sum(gray_mask & eligible)),
    })
    return result, selected_threshold


def train(protocol_path: Path) -> dict[str, Any]:
    protocol_path = protocol_path.resolve()
    protocol, p0h, p0g, p0i = verify(protocol_path)
    root = Path(protocol["output"]["root"]); root.mkdir(parents=True, exist_ok=True)
    receipt_path = root / protocol["output"]["training_receipt"]
    if receipt_path.exists():
        return read_json(receipt_path)
    train_data = load_joined(p0h, p0g, p0i, "train")
    dev_data = load_joined(p0h, p0g, p0i, "dev")
    seed = int(protocol["reliability_head"]["seed"])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda"); torch.cuda.reset_peak_memory_stats(); started = time.perf_counter()
    feature_protocol = read_json((REPO_ROOT / p0h["parents"]["feature_protocol"]).resolve())
    full_dev = load_feature_split(feature_protocol, "dev")
    p0e = load_p0e_model(p0h, feature_protocol, device)
    original = collect(p0e, full_dev, device); del p0e; torch.cuda.empty_cache()
    full_dev = dict(full_dev); full_dev["p0e_probability"] = sigmoid(original["presence_logit"])
    _cal, _hold, partition = split_dev_by_speaker(
        full_dev, int(protocol["dev_partition"]["seed"]), int(protocol["dev_partition"]["calibration_speakers"]),
    )
    cal_speakers = set(partition["calibration_speakers"]); hold_speakers = set(partition["holdout_speakers"])
    full_ids = full_dev["enrolled_speaker_ids"].astype(str); gray_ids = dev_data["enrolled_speaker_ids"].astype(str)
    full_cal = np.isin(full_ids, list(cal_speakers)); full_hold = np.isin(full_ids, list(hold_speakers))
    gray_cal = np.isin(gray_ids, list(cal_speakers)); gray_hold = np.isin(gray_ids, list(hold_speakers))
    cfg = protocol["reliability_head"]
    train_chunk = chunk_features(train_data); dev_chunk = chunk_features(dev_data)
    mean = train_chunk.reshape(-1, train_chunk.shape[-1]).mean(0).astype(np.float32)
    std = np.maximum(train_chunk.reshape(-1, train_chunk.shape[-1]).std(0), 1e-4).astype(np.float32)
    train_x = (train_chunk - mean) / std; dev_x = (dev_chunk - mean) / std
    train_oracle = train_data["oracle_track"]; train_valid = train_oracle >= 0
    train_correct = train_data["eres_scores"].argmax(2) == train_oracle
    dev_oracle = dev_data["oracle_track"]; dev_valid = dev_oracle >= 0
    dev_correct = dev_data["eres_scores"].argmax(2) == dev_oracle
    x = train_x[train_valid]; y = train_correct[train_valid].astype(np.float32)
    weights = np.where(y > 0.5, 1.0, float(cfg["wrong_chunk_weight"])).astype(np.float32)
    loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(weights)), batch_size=int(cfg["batch_size"]), shuffle=True, generator=torch.Generator().manual_seed(seed))
    reliability = ReliabilityHead(x.shape[1], int(cfg["hidden_dimension"]), float(cfg["dropout"])).to(device)
    optimizer = torch.optim.AdamW(reliability.parameters(), lr=float(cfg["learning_rate"]), weight_decay=float(cfg["weight_decay"]))
    checkpoint = root / protocol["output"]["reliability_checkpoint"]
    best = (-math.inf, -math.inf, -math.inf); reliability_history = []
    with writer_lock(root / protocol["output"]["writer_lock"]):
        for epoch in range(1, int(cfg["epochs"]) + 1):
            reliability.train(); losses = []
            for features, labels, row_weights in loader:
                features, labels, row_weights = features.to(device), labels.to(device), row_weights.to(device)
                optimizer.zero_grad(set_to_none=True)
                raw = F.binary_cross_entropy_with_logits(reliability(features), labels, reduction="none")
                loss = torch.sum(raw * row_weights) / torch.sum(row_weights)
                loss.backward(); torch.nn.utils.clip_grad_norm_(reliability.parameters(), 5.0); optimizer.step(); losses.append(float(loss.item()))
            probability = torch.sigmoid(torch.from_numpy(batched_logits(reliability, dev_x, device))).numpy()
            cal_valid = dev_valid & gray_cal[:, None]
            threshold, coverage, precision, count = confidence_threshold(probability, dev_correct, cal_valid, float(cfg["calibration_precision_target"]))
            key = (coverage, precision, -float(np.mean(losses)))
            reliability_history.append({"epoch": epoch, "loss": float(np.mean(losses)), "threshold": threshold, "calibration_coverage": coverage, "calibration_precision": precision, "selected_chunks": count})
            if key > best:
                best = key
                atomic_torch(checkpoint, {"model": reliability.state_dict(), "epoch": epoch, "mean": mean, "std": std, "threshold": threshold})
        rel_state = torch.load(checkpoint, map_location=device, weights_only=False)
        reliability.load_state_dict(rel_state["model"])
        train_probability = torch.sigmoid(torch.from_numpy(batched_logits(reliability, train_x, device))).numpy()
        dev_probability = torch.sigmoid(torch.from_numpy(batched_logits(reliability, dev_x, device))).numpy()
        rel_threshold = float(rel_state["threshold"])
        train_features = presence_features(train_data, train_probability, rel_threshold)
        dev_features = presence_features(dev_data, dev_probability, rel_threshold)
        pmean = train_features.mean(0).astype(np.float32); pstd = np.maximum(train_features.std(0), 1e-4).astype(np.float32)
        px_train = (train_features - pmean) / pstd; px_dev = (dev_features - pmean) / pstd
        pcfg = protocol["presence_head"]
        conditions = train_data["conditions"].astype(str)
        row_weights = np.where(np.isin(conditions, list(NEGATIVE_CONDITIONS)), float(pcfg["hard_negative_weight"]), 1.0).astype(np.float32)
        presence_loader = DataLoader(TensorDataset(torch.from_numpy(px_train), torch.from_numpy(train_data["presence"]), torch.from_numpy(row_weights)), batch_size=int(pcfg["batch_size"]), shuffle=True, generator=torch.Generator().manual_seed(int(pcfg["seed"])))
        presence = GrayPresenceHead(px_train.shape[1], int(pcfg["hidden_dimension"]), float(pcfg["dropout"])).to(device)
        optimizer = torch.optim.AdamW(presence.parameters(), lr=float(pcfg["learning_rate"]), weight_decay=float(pcfg["weight_decay"]))
        best_path = root / protocol["output"]["best_checkpoint"]
        best_presence = (-math.inf, -math.inf, -math.inf, -math.inf); best_epoch = 0; presence_history = []
        min_chunks = int(cfg["minimum_confident_chunks_per_row"])
        for epoch in range(1, int(pcfg["epochs"]) + 1):
            presence.train(); losses = []
            for features, labels, weights_batch in presence_loader:
                features, labels, weights_batch = features.to(device), labels.to(device), weights_batch.to(device)
                optimizer.zero_grad(set_to_none=True)
                raw = F.binary_cross_entropy_with_logits(presence(features), labels, pos_weight=torch.tensor(float(pcfg["positive_weight"]), device=device), reduction="none")
                loss = torch.sum(raw * weights_batch) / torch.sum(weights_batch)
                loss.backward(); torch.nn.utils.clip_grad_norm_(presence.parameters(), 5.0); optimizer.step(); losses.append(float(loss.item()))
            scores = head_scores(presence, px_dev, device)
            result, threshold = metrics(full_dev, dev_data, scores, dev_probability, rel_threshold, full_cal, gray_cal, float(protocol["cascade"]["high_probability"]), min_chunks, None)
            key = (min(result["clean_target_recall"], result["complex_target_recall"]), result["overall_present_recall"], result["confident_chunk_attribution"], -float(np.mean(losses)))
            presence_history.append({"epoch": epoch, "loss": float(np.mean(losses)), "selection_key": list(key), "calibration": result})
            if key > best_presence:
                best_presence = key; best_epoch = epoch
                atomic_torch(best_path, {"presence_model": presence.state_dict(), "epoch": epoch, "threshold_logit": threshold, "mean": pmean, "std": pstd, "reliability_threshold": rel_threshold})
            if epoch % 10 == 0:
                print(f"P0j epoch {epoch} complex={result['complex_target_recall']:.4f} attr={result['confident_chunk_attribution']:.4f} coverage={result['confident_valid_chunk_coverage']:.4f}", flush=True)
        selected = torch.load(best_path, map_location=device, weights_only=False); presence.load_state_dict(selected["presence_model"])
        scores = head_scores(presence, px_dev, device)
        cal_metrics, _ = metrics(full_dev, dev_data, scores, dev_probability, rel_threshold, full_cal, gray_cal, float(protocol["cascade"]["high_probability"]), min_chunks, float(selected["threshold_logit"]))
        hold_metrics, _ = metrics(full_dev, dev_data, scores, dev_probability, rel_threshold, full_hold, gray_hold, float(protocol["cascade"]["high_probability"]), min_chunks, float(selected["threshold_logit"]))
        p0f_protocol = read_json((REPO_ROOT / p0h["parents"]["p0f_protocol"]).resolve())
        p0f_receipt = read_json(Path(p0f_protocol["output"]["root"]) / p0f_protocol["output"]["feature_receipt"])
        gate = protocol["dev_gate"]
        checks = {
            "target_absent_cp_upper": hold_metrics["by_condition"]["target_absent"]["cp_upper_95"] <= float(gate["target_absent_cp_upper_95_le"]),
            "wrong_enrollment_cp_upper": hold_metrics["by_condition"]["wrong_enrollment"]["cp_upper_95"] <= float(gate["wrong_enrollment_cp_upper_95_le"]),
            "clean_target_recall": hold_metrics["clean_target_recall"] >= float(gate["clean_target_recall_ge"]),
            "complex_target_recall": hold_metrics["complex_target_recall"] >= float(gate["complex_target_recall_ge"]),
            "overall_present_recall": hold_metrics["overall_present_recall"] >= float(gate["overall_present_recall_ge"]),
            "confident_chunk_attribution": hold_metrics["confident_chunk_attribution"] >= float(gate["confident_chunk_attribution_ge"]),
            "confident_valid_chunk_coverage": hold_metrics["confident_valid_chunk_coverage"] >= float(gate["confident_valid_chunk_coverage_ge"]),
            "trigger_rate": p0f_receipt["trigger"]["dev"]["rate"] <= float(gate["trigger_rate_le"]),
        }
        passed = all(checks.values())
        receipt = {
            "schema_version": 1, "artifact_type": "V30_P0J_TEMPORAL_RELIABILITY_DEV_RECEIPT", "created_at": utc_now(),
            "status": "V30_P0J_DEV_PASS" if passed else "V30_P0J_DEV_NO_GO",
            "decision": "GO_FREEZE_UNTOUCHED_EXTERNAL_EVALUATION" if passed else "NO_GO_STOP_BEFORE_EVALUATION",
            "protocol_id": protocol["protocol_id"], "protocol_sha256": sha256_file(protocol_path), "runner_sha256": sha256_file(Path(__file__).resolve()),
            "reliability_checkpoint": {"path": str(checkpoint), "sha256": sha256_file(checkpoint), "epoch": int(rel_state["epoch"]), "threshold": rel_threshold},
            "selected_checkpoint": {"path": str(best_path), "sha256": sha256_file(best_path), "epoch": best_epoch, "threshold_logit": float(selected["threshold_logit"])},
            "dev_partition": partition, "dev_metrics": {"calibration": cal_metrics, "holdout": hold_metrics}, "gate_checks": checks,
            "reliability_history": reliability_history, "presence_history": presence_history,
            "runtime_seconds": time.perf_counter() - started, "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / 1048576,
            "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / 1048576, "rss_mb": psutil.Process().memory_info().rss / 1048576,
            "git": git_provenance(), "dataset_a_audio_passes": 0, "dataset_a_label_joins": 0, "evaluation_audio_reads": 0, "evaluation_embeddings": 0,
        }
        atomic_json(receipt_path, receipt, refuse_existing=True)
        append_matrix(root / protocol["output"]["experiment_matrix"], {
            "created_at": receipt["created_at"], "commit": receipt["git"]["commit"], "seed": seed,
            "protocol": protocol["protocol_id"], "complex_recall": hold_metrics["complex_target_recall"],
            "clean_recall": hold_metrics["clean_target_recall"], "target_absent_fa": hold_metrics["by_condition"]["target_absent"]["accepted"],
            "wrong_enrollment_fa": hold_metrics["by_condition"]["wrong_enrollment"]["accepted"],
            "chunk_attribution": hold_metrics["confident_chunk_attribution"], "decision": receipt["decision"],
        })
        return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    args = parser.parse_args()
    print(json.dumps(train(args.protocol), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
