"""Train and evaluate the frozen V25b Personal VAD on external data only.

Commands are deliberately separated:

* ``prepare-embeddings`` freezes CAM++ embeddings for recipe enrollments.
* ``smoke`` runs a real recipe, forward pass and backward pass and writes an
  explicitly ``SMOKE_ONLY`` receipt.
* ``train`` runs the two frozen seeds using train/dev only.
* ``evaluate`` calibrates one of the frozen operating points on external dev
  and evaluates external test exactly once per seed.

This module has no Dataset A imports or paths and never imports ``src.infer``.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import time
from typing import Any, Iterable

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, roc_auc_score
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .batched_speaker import build_batch_speaker_scorer
from .v25b_phase1_data import AudioStore
from .v25b_phase1_data import CONDITIONS
from .v25b_phase1_data import TARGET_CLASS
from .v25b_phase1_data import collate_examples
from .v25b_phase1_data import example_from_recipe
from .v25b_phase1_data import normalize_features
from .v25b_phase1_data import read_json
from .v25b_phase1_data import read_recipes
from .v25b_phase1_data import sha256_file
from .v25b_phase1_data import write_json
from .v25b_pvad_scaffold import PVADArchitecture
from .v25b_pvad_scaffold import build_torch_module
from .v25b_pvad_scaffold import expected_parameter_count


DEFAULT_EXTERNAL_ROOT = r"D:\XH-202615_V25b_external_data\phase1"
DEFAULT_PHASE1_CONFIG = "configs/v25b_phase1_experiment.json"
DEFAULT_PHASE0_CONFIG = "configs/v25b_phase0_experiment.json"
DEFAULT_SPLIT_MANIFEST = "configs/v25b_phase0_speaker_split_manifest.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def set_seed(seed: int) -> dict[str, Any]:
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return {
        "seed": seed,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
    }


def device_from(value: str) -> torch.device:
    normalized = value.lower()
    if normalized.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    return torch.device(value)


def json_sha256(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest().upper()


def safe_external_path(path: str | Path) -> Path:
    resolved = Path(path).resolve()
    forbidden_parts = {"dataseta", "dataset a", "dataset_a"}
    if any(part.lower() in forbidden_parts for part in resolved.parts):
        raise RuntimeError(f"Dataset A path is forbidden in Phase 1: {resolved}")
    return resolved


class RecipeDataset(Dataset):
    def __init__(
        self,
        recipes: list[dict[str, Any]],
        store: AudioStore,
        embeddings: dict[str, np.ndarray],
    ) -> None:
        self.recipes = recipes
        self.store = store
        self.embeddings = embeddings
        self.example_cache: dict[int, dict[str, Any]] = {}

    def __len__(self) -> int:
        return len(self.recipes)

    def __getitem__(self, index: int) -> dict[str, Any]:
        recipe = self.recipes[index]
        if index not in self.example_cache:
            self.example_cache[index] = example_from_recipe(recipe, self.store)
        example = dict(self.example_cache[index])
        key = embedding_key(recipe)
        if key not in self.embeddings:
            raise KeyError(f"CAM++ embedding missing for enrollment {key}")
        example["embedding"] = torch.from_numpy(self.embeddings[key]).float()
        return example

    def cache_stats(self) -> dict[str, int]:
        feature_bytes = 0
        label_bytes = 0
        for example in self.example_cache.values():
            feature_bytes += int(example["features"].numel() * example["features"].element_size())
            label_bytes += int(example["labels"].numel() * example["labels"].element_size())
        return {
            "cached_examples": len(self.example_cache),
            "cached_feature_bytes": feature_bytes,
            "cached_label_bytes": label_bytes,
        }


def collate_with_embeddings(examples: list[dict[str, Any]]) -> dict[str, Any]:
    batch = collate_examples(examples)
    batch["embeddings"] = torch.stack([example["embedding"] for example in examples], dim=0)
    return batch


def embedding_key(recipe: dict[str, Any]) -> str:
    enrollment = recipe["enrollment"]
    return f"{enrollment['dataset_id']}::{enrollment['path']}"


def load_embedding_store(path: str | Path) -> dict[str, np.ndarray]:
    payload = read_json(path)
    arrays = np.load(Path(path).with_suffix(".npz"), allow_pickle=False)
    output: dict[str, np.ndarray] = {}
    for key, index in payload["key_to_index"].items():
        vector = np.asarray(arrays[f"embedding_{index}"], dtype=np.float32)
        norm = float(np.linalg.norm(vector))
        if vector.ndim != 1 or vector.size != 192 or not np.isfinite(vector).all() or norm < 1e-6:
            raise ValueError(f"invalid CAM++ embedding for {key}")
        output[key] = vector / norm
    return output


def prepare_embeddings(
    external_root: Path,
    split_manifest_path: Path,
    device: str,
    limit: int | None = None,
) -> dict[str, Any]:
    split_manifest = read_json(split_manifest_path)
    recipe_root = external_root / "recipes"
    recipe_paths = [recipe_root / f"{split}.jsonl" for split in ("train", "dev", "test")]
    recipes: list[dict[str, Any]] = []
    for path in recipe_paths:
        if not path.is_file():
            raise FileNotFoundError(f"recipe file missing: {path}")
        recipes.extend(read_recipes(path))
    keys = sorted({embedding_key(recipe) for recipe in recipes})
    if limit is not None:
        keys = keys[:limit]
    paths = []
    for key in keys:
        dataset_id, member_path = key.split("::", 1)
        path = safe_external_path(external_root / "source_audio" / dataset_id / member_path)
        if not path.is_file():
            raise FileNotFoundError(path)
        paths.append(path)
    scorer = build_batch_speaker_scorer("funasr_campp", device=device)
    embeddings_by_path = scorer.embed_many(paths)
    vectors: list[np.ndarray] = []
    key_to_index: dict[str, int] = {}
    for key, path in zip(keys, paths, strict=True):
        vector = embeddings_by_path[str(path.resolve())].detach().float().cpu().numpy().reshape(-1)
        if vector.size != 192:
            raise ValueError(f"CAM++ embedding dimension mismatch: {vector.size}")
        vector = vector / max(float(np.linalg.norm(vector)), 1e-8)
        key_to_index[key] = len(vectors)
        vectors.append(vector.astype(np.float32))
    base = external_root / "campp_enrollment_embeddings"
    base.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(base.with_suffix(".npz"), **{f"embedding_{i}": vector for i, vector in enumerate(vectors)})
    payload = {
        "schema_version": 1,
        "created_at": utc_now(),
        "backend": "funasr_campp",
        "device": device,
        "model_id": "damo/speech_campplus_sv_zh-cn_16k-common",
        "model_revision": "v1.0.0",
        "embedding_dim": 192,
        "key_to_index": key_to_index,
        "batch_details": getattr(scorer, "last_batch_details", {}),
        "recipe_files": [str(path) for path in recipe_paths],
        "recipe_file_sha256": {str(path): sha256_file(path) for path in recipe_paths},
    }
    write_json(base.with_suffix(".json"), payload)
    return {
        "embedding_manifest": str(base.with_suffix(".json")),
        "embedding_npz": str(base.with_suffix(".npz")),
        "embedding_count": len(vectors),
        "batch_details": payload["batch_details"],
    }


def pairwise_frame_loss(logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    terms: list[torch.Tensor] = []
    weights = ((0, 1, 1.0), (0, 2, 1.0), (1, 2, 0.1))
    for first, second, weight in weights:
        active = mask & ((labels == first) | (labels == second))
        if not bool(active.any()):
            continue
        pair_logits = logits[..., [first, second]][active]
        pair_labels = (labels[active] == second).long()
        terms.append(float(weight) * F.cross_entropy(pair_logits, pair_labels))
    if not terms:
        return logits.sum() * 0.0
    return torch.stack(terms).sum() / sum(weight for _, _, weight in weights)


def model_loss(
    output: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    phase0_config: dict[str, Any],
) -> dict[str, torch.Tensor]:
    logits = output["frame_logits"]
    labels = batch["labels"]
    mask = batch["mask"]
    target_present = batch["target_present"]
    frame_loss = pairwise_frame_loss(logits, labels, mask)
    utterance_loss = F.binary_cross_entropy_with_logits(output["target_present_logit"], target_present)
    probabilities = torch.softmax(logits, dim=-1)[..., TARGET_CLASS]
    valid = mask[:, 1:] & mask[:, :-1]
    temporal_loss = F.mse_loss(probabilities[:, 1:][valid], probabilities[:, :-1][valid]) if bool(valid.any()) else logits.sum() * 0.0
    lengths = mask.sum(dim=1).clamp_min(1).to(probabilities.dtype)
    frame_target_mean = (probabilities * mask).sum(dim=1) / lengths
    consistency_loss = F.mse_loss(torch.sigmoid(output["target_present_logit"]), frame_target_mean)
    weights = phase0_config["loss"]
    total = (
        frame_loss
        + float(weights["target_present_weight"]) * utterance_loss
        + float(weights["temporal_smoothness_weight"]) * temporal_loss
        + float(weights["enrollment_consistency_weight"]) * consistency_loss
    )
    return {
        "total": total,
        "frame": frame_loss,
        "utterance": utterance_loss,
        "temporal": temporal_loss,
        "consistency": consistency_loss,
    }


def move_batch(batch: dict[str, Any], device: torch.device, normalizer: dict[str, Any]) -> dict[str, Any]:
    output = dict(batch)
    output["features"] = normalize_features(batch["features"].to(device), normalizer)
    output["labels"] = batch["labels"].to(device)
    output["mask"] = batch["mask"].to(device)
    output["target_present"] = batch["target_present"].to(device)
    output["embeddings"] = batch["embeddings"].to(device)
    return output


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    normalizer: dict[str, Any],
    phase0_config: dict[str, Any],
    optimizer: torch.optim.Optimizer | None,
    feature_dropout: float,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    totals = {"total": 0.0, "frame": 0.0, "utterance": 0.0, "temporal": 0.0, "consistency": 0.0}
    batches = 0
    for batch in loader:
        moved = move_batch(batch, device, normalizer)
        features = moved["features"]
        if training and feature_dropout > 0:
            features = F.dropout(features, p=feature_dropout, training=True)
        with torch.set_grad_enabled(training):
            output = model(features, moved["embeddings"])
            losses = model_loss(output, moved, phase0_config)
            if training:
                optimizer.zero_grad(set_to_none=True)
                losses["total"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
        for key in totals:
            totals[key] += float(losses[key].detach().cpu().item())
        batches += 1
    if batches == 0:
        raise RuntimeError("empty data loader")
    return {key: value / batches for key, value in totals.items()}


def make_loader(
    recipes: list[dict[str, Any]],
    store: AudioStore,
    embeddings: dict[str, np.ndarray],
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    dataset = RecipeDataset(recipes, store, embeddings)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        collate_fn=collate_with_embeddings,
        generator=torch.Generator().manual_seed(20260808),
    )


def train_one_seed(
    seed: int,
    external_root: Path,
    phase1_config: dict[str, Any],
    phase0_config: dict[str, Any],
    normalizer: dict[str, Any],
    embeddings: dict[str, np.ndarray],
    device: torch.device,
    output_root: Path,
) -> dict[str, Any]:
    seed_report = set_seed(seed)
    store = AudioStore(external_root)
    train_recipes = read_recipes(external_root / "recipes" / "train.jsonl")
    dev_recipes = read_recipes(external_root / "recipes" / "dev.jsonl")
    settings = phase1_config["training"]
    model = build_torch_module(PVADArchitecture()).to(device)
    if sum(parameter.numel() for parameter in model.parameters()) != expected_parameter_count():
        raise AssertionError("frozen PVAD parameter count changed")
    train_loader = make_loader(train_recipes, store, embeddings, int(settings["batch_size"]), True)
    dev_loader = make_loader(dev_recipes, store, embeddings, int(settings["batch_size"]), False)
    curves: list[dict[str, Any]] = []
    best_state: dict[str, Any] | None = None
    best_dev = float("inf")
    adaptive_used = False
    attempt = 0
    while True:
        attempt += 1
        if attempt > 2:
            raise RuntimeError(f"seed {seed}: adaptive regularization failed twice")
        set_seed(seed)
        model = build_torch_module(PVADArchitecture()).to(device)
        weight_decay = float(settings["adaptive_weight_decay"] if adaptive_used else settings["weight_decay"])
        feature_dropout = float(settings["adaptive_feature_dropout"] if adaptive_used else settings["feature_dropout"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(settings["learning_rate"]), weight_decay=weight_decay)
        curves = []
        best_state = None
        best_dev = float("inf")
        gap_violation = False
        for epoch in range(1, int(settings["epochs"]) + 1):
            train_loss = run_epoch(model, train_loader, device, normalizer, phase0_config, optimizer, feature_dropout)
            dev_loss = run_epoch(model, dev_loader, device, normalizer, phase0_config, None, 0.0)
            gap = dev_loss["total"] - train_loss["total"]
            row = {
                "seed": seed,
                "attempt": attempt,
                "epoch": epoch,
                "adaptive_regularization": adaptive_used,
                "weight_decay": weight_decay,
                "feature_dropout": feature_dropout,
                "train_loss": train_loss["total"],
                "dev_loss": dev_loss["total"],
                "loss_gap": gap,
                **{f"train_{key}": value for key, value in train_loss.items() if key != "total"},
                **{f"dev_{key}": value for key, value in dev_loss.items() if key != "total"},
            }
            curves.append(row)
            print(
                f"seed={seed} attempt={attempt} epoch={epoch} "
                f"train_loss={train_loss['total']:.6f} dev_loss={dev_loss['total']:.6f} gap={gap:.6f}",
                flush=True,
            )
            if dev_loss["total"] < best_dev:
                best_dev = dev_loss["total"]
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            if gap > float(settings["loss_gap_max"]):
                gap_violation = True
                break
        if not gap_violation:
            break
        if adaptive_used:
            break
        adaptive_used = True
    if best_state is None:
        raise RuntimeError(f"seed {seed}: no checkpoint candidate")
    model.load_state_dict(best_state)
    seed_root = output_root / f"seed_{seed}"
    seed_root.mkdir(parents=True, exist_ok=True)
    curve_path = seed_root / "training_curve.csv"
    with curve_path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = list(curves[0])
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(curves)
    checkpoint_path = seed_root / "pvad_film_depthwise_tcn_v0_1.pt"
    checkpoint = {
        "schema_version": 1,
        "created_at": utc_now(),
        "seed": seed,
        "architecture_id": "pvad_film_depthwise_tcn_v0_1",
        "parameter_count": expected_parameter_count(),
        "model_state_dict": best_state,
        "normalizer": normalizer,
        "normalizer_sha256": sha256_file(external_root / "normalizer_train_only.json"),
        "train_recipe_sha256": sha256_file(external_root / "recipes" / "train.jsonl"),
        "dev_recipe_sha256": sha256_file(external_root / "recipes" / "dev.jsonl"),
        "campp_embedding_manifest_sha256": sha256_file(external_root / "campp_enrollment_embeddings.json"),
        "curves_sha256": sha256_file(curve_path),
        "adaptive_regularization_used": adaptive_used,
        "loss_gap_max_observed": max(float(row["loss_gap"]) for row in curves),
        "seed_configuration": seed_report,
    }
    torch.save(checkpoint, checkpoint_path)
    summary = {
        "seed": seed,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "curve": str(curve_path),
        "curve_sha256": sha256_file(curve_path),
        "epochs_recorded": len(curves),
        "adaptive_regularization_used": adaptive_used,
        "loss_gap_max_observed": checkpoint["loss_gap_max_observed"],
        "loss_gap_pass": checkpoint["loss_gap_max_observed"] <= float(settings["loss_gap_max"]),
        "train_recipe_count": len(train_recipes),
        "dev_recipe_count": len(dev_recipes),
        "train_example_cache": train_loader.dataset.cache_stats(),
        "dev_example_cache": dev_loader.dataset.cache_stats(),
        "source_audio_cache": {
            "train": store.cache_stats(),
        },
    }
    write_json(seed_root / "training_summary.json", summary)
    return summary


def load_checkpoint_model(checkpoint_path: Path, device: torch.device) -> nn.Module:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("parameter_count") != expected_parameter_count():
        raise ValueError("checkpoint parameter count does not match frozen architecture")
    model = build_torch_module(PVADArchitecture())
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device)


def sample_prediction(
    model: nn.Module,
    recipe: dict[str, Any],
    store: AudioStore,
    embedding: np.ndarray,
    normalizer: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    example = example_from_recipe(recipe, store)
    features = normalize_features(example["features"].unsqueeze(0).to(device), normalizer)
    embedding_tensor = torch.from_numpy(embedding).float().unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(features, embedding_tensor)
        frame_prob = torch.softmax(output["frame_logits"], dim=-1)[0].detach().cpu().numpy()
        target_present_prob = float(torch.sigmoid(output["target_present_logit"])[0].detach().cpu().item())
    target_prob = frame_prob[:, TARGET_CLASS]
    target_active = target_prob >= 0.5
    active_ratio = float(np.mean(target_active)) if target_active.size else 0.0
    longest = 0
    current = 0
    for active in target_active.tolist():
        current = current + 1 if active else 0
        longest = max(longest, current)
    margin = float(np.mean(target_prob - np.max(frame_prob[:, 1:], axis=1))) if frame_prob.size else 0.0
    return {
        "recipe": recipe,
        "target_present": int(float(example["target_present"].item()) > 0.5),
        "target_present_prob": target_present_prob,
        "target_active_ratio": active_ratio,
        "longest_target_run_ms": float(longest * 10.0),
        "posterior_margin": margin,
        "frame_prob": frame_prob,
        "latency_ms": None,
    }


def operating_points(phase0_config: dict[str, Any]) -> dict[str, dict[str, float]]:
    return {str(point["name"]): point for point in phase0_config["operating_points"]}


def accepts_prediction(prediction: dict[str, Any], point: dict[str, float]) -> bool:
    return bool(
        prediction["target_present_prob"] >= float(point["target_present_threshold"])
        and prediction["target_active_ratio"] >= float(point["target_active_ratio_threshold"])
        and prediction["longest_target_run_ms"] >= float(point["longest_target_run_ms_threshold"])
        and prediction["posterior_margin"] >= float(point["posterior_margin_threshold"])
    )


def summarize_predictions(predictions: list[dict[str, Any]], point: dict[str, float]) -> dict[str, Any]:
    y_true = np.asarray([item["target_present"] for item in predictions], dtype=np.int64)
    scores = np.asarray([item["target_present_prob"] for item in predictions], dtype=np.float64)
    accepted = np.asarray([accepts_prediction(item, point) for item in predictions], dtype=bool)
    positives = y_true == 1
    negatives = y_true == 0
    try:
        auc = float(roc_auc_score(y_true, scores))
    except ValueError:
        auc = float("nan")
    negative_scores = scores[negatives]
    threshold_1pct = float(np.quantile(negative_scores, 0.99)) if negative_scores.size else 1.0
    recall_1pct = float(np.mean(scores[positives] >= threshold_1pct)) if positives.any() else 0.0
    sir_mask = np.asarray(
        [item["recipe"].get("sir_db") is not None and float(item["recipe"]["sir_db"]) <= 0 for item in predictions]
    ) & positives
    sir_recall = float(np.mean(scores[sir_mask] >= threshold_1pct)) if sir_mask.any() else 0.0
    target_only = np.asarray([item["recipe"]["condition"] == "target_only" for item in predictions]) & positives
    target_only_recall = float(np.mean(accepted[target_only])) if target_only.any() else 0.0
    cm = confusion_matrix(y_true, accepted.astype(np.int64), labels=[0, 1]).tolist()
    return {
        "count": int(len(predictions)),
        "positive_count": int(positives.sum()),
        "negative_count": int(negatives.sum()),
        "auroc": auc,
        "fixed_point": point,
        "decision_accept_count": int(accepted.sum()),
        "decision_reject_count": int((~accepted).sum()),
        "fpr_at_score_threshold_1pct": float(np.mean(scores[negatives] >= threshold_1pct)) if negatives.any() else 0.0,
        "score_threshold_at_1pct_fpr": threshold_1pct,
        "recall_at_1pct_fpr": recall_1pct,
        "sir_le_0db_recall_at_1pct_fpr": sir_recall,
        "target_only_decision_recall": target_only_recall,
        "decision_confusion_matrix_labels_0_reject_1_accept": cm,
    }


def calibrate_dev(predictions: list[dict[str, Any]], points: dict[str, dict[str, float]]) -> dict[str, Any]:
    candidates: list[dict[str, Any]] = []
    for name, point in points.items():
        summary = summarize_predictions(predictions, point)
        precision = 0.0
        accepted = [item for item in predictions if accepts_prediction(item, point)]
        if accepted:
            precision = float(sum(item["target_present"] for item in accepted) / len(accepted))
        candidates.append({"name": name, "precision": precision, **summary})
    eligible = [item for item in candidates if item["precision"] >= 0.90]
    selected = max(eligible or candidates, key=lambda item: (item["recall_at_1pct_fpr"], item["precision"]))
    return {"selected": selected["name"], "candidates": candidates}


def bootstrap_cluster(
    predictions: list[dict[str, Any]],
    point: dict[str, float],
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for item in predictions:
        recipe = item["recipe"]
        enrollment = recipe["enrollment"]
        group = f"{enrollment['dataset_id']}::{enrollment['speaker_id']}"
        groups.setdefault(group, []).append(item)
    keys = sorted(groups)
    rng = np.random.default_rng(seed)
    metrics = {"auroc": [], "recall_at_1pct_fpr": [], "sir_le_0db_recall_at_1pct_fpr": []}
    for _ in range(replicates):
        sampled = [item for key in rng.choice(keys, size=len(keys), replace=True) for item in groups[str(key)]]
        summary = summarize_predictions(sampled, point)
        for name in metrics:
            metrics[name].append(float(summary[name]))
    ci: dict[str, dict[str, float]] = {}
    for name, values in metrics.items():
        ci[name] = {
            "lower_2_5": float(np.quantile(values, 0.025)),
            "median": float(np.quantile(values, 0.5)),
            "upper_97_5": float(np.quantile(values, 0.975)),
        }
    return {"cluster_count": len(keys), "replicates": replicates, "seed": seed, "ci95": ci}


def run_predictions(
    model: nn.Module,
    recipes: list[dict[str, Any]],
    store: AudioStore,
    embeddings: dict[str, np.ndarray],
    normalizer: dict[str, Any],
    device: torch.device,
    measure_latency: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    model.eval()
    predictions: list[dict[str, Any]] = []
    latencies: list[float] = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for recipe in recipes:
        key = embedding_key(recipe)
        start = time.perf_counter()
        prediction = sample_prediction(model, recipe, store, embeddings[key], normalizer, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = (time.perf_counter() - start) * 1000.0
        prediction["latency_ms"] = elapsed
        predictions.append(prediction)
        if measure_latency:
            latencies.append(elapsed)
    runtime = {
        "sample_count": len(predictions),
        "mean_batch1_latency_ms": float(statistics.mean(latencies)) if latencies else None,
        "p95_batch1_latency_ms": float(np.quantile(latencies, 0.95)) if latencies else None,
        "cuda_peak_allocated_mb": torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        if device.type == "cuda"
        else None,
        "cuda_peak_reserved_mb": torch.cuda.max_memory_reserved(device) / (1024 * 1024)
        if device.type == "cuda"
        else None,
    }
    try:
        import psutil

        runtime["rss_mb_after"] = psutil.Process().memory_info().rss / (1024 * 1024)
    except Exception:
        runtime["rss_mb_after"] = None
    return predictions, runtime


def write_failure_csv(path: Path, predictions: list[dict[str, Any]], point: dict[str, float]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for item in predictions:
        accepted = accepts_prediction(item, point)
        target_present = bool(item["target_present"])
        if accepted == target_present:
            continue
        recipe = item["recipe"]
        rows.append(
            {
                "recipe_id": recipe["recipe_id"],
                "condition": recipe["condition"],
                "target_present": int(target_present),
                "accepted": int(accepted),
                "target_present_prob": item["target_present_prob"],
                "target_active_ratio": item["target_active_ratio"],
                "longest_target_run_ms": item["longest_target_run_ms"],
                "posterior_margin": item["posterior_margin"],
                "target_speaker": (recipe.get("target") or recipe["enrollment"])["speaker_id"],
                "non_target_speaker": (recipe.get("non_target") or {}).get("speaker_id"),
            }
        )
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["recipe_id", "condition"])
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def write_condition_matrix(path: Path, predictions: list[dict[str, Any]], point: dict[str, float], seed: int, split: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for condition in CONDITIONS:
        subset = [item for item in predictions if item["recipe"]["condition"] == condition]
        if not subset:
            continue
        summary = summarize_predictions(subset, point)
        rows.append(
            {
                "seed": seed,
                "split": split,
                "condition": condition,
                "count": summary["count"],
                "positive_count": summary["positive_count"],
                "negative_count": summary["negative_count"],
                "auroc": summary["auroc"],
                "target_only_decision_recall": summary["target_only_decision_recall"],
                "recall_at_1pct_fpr": summary["recall_at_1pct_fpr"],
                "sir_le_0db_recall_at_1pct_fpr": summary["sir_le_0db_recall_at_1pct_fpr"],
                "confusion_matrix": json.dumps(summary["decision_confusion_matrix_labels_0_reject_1_accept"]),
            }
        )
    return rows


def train_command(args: argparse.Namespace) -> dict[str, Any]:
    external_root = safe_external_path(args.external_root)
    phase1_config = read_json(args.phase1_config)
    phase0_config = read_json(args.phase0_config)
    normalizer = read_json(external_root / "normalizer_train_only.json")
    embeddings = load_embedding_store(external_root / "campp_enrollment_embeddings.json")
    device = device_from(args.device)
    output_root = external_root / "training"
    summaries = []
    for seed in phase1_config["seeds"]:
        summaries.append(
            train_one_seed(
                int(seed),
                external_root,
                phase1_config,
                phase0_config,
                normalizer,
                embeddings,
                device,
                output_root,
            )
        )
    result = {
        "schema_version": 1,
        "created_at": utc_now(),
        "status": "FULL_EXTERNAL_TRAINING_COMPLETE",
        "device": str(device),
        "architecture_id": "pvad_film_depthwise_tcn_v0_1",
        "parameter_count": expected_parameter_count(),
        "seeds": summaries,
        "phase1_config_sha256": sha256_file(args.phase1_config),
        "phase0_config_sha256": sha256_file(args.phase0_config),
        "normalizer_sha256": sha256_file(external_root / "normalizer_train_only.json"),
        "embedding_manifest_sha256": sha256_file(external_root / "campp_enrollment_embeddings.json"),
        "dataset_a_accessed": False,
        "src_infer_imported": False,
    }
    write_json(output_root / "training_summary.json", result)
    return result


def smoke_command(args: argparse.Namespace) -> dict[str, Any]:
    external_root = safe_external_path(args.external_root)
    phase0_config = read_json(args.phase0_config)
    normalizer = read_json(external_root / "normalizer_train_only.json")
    embeddings = load_embedding_store(external_root / "campp_enrollment_embeddings.json")
    all_train_recipes = read_recipes(external_root / "recipes" / "train.jsonl")
    by_condition = {condition: [] for condition in CONDITIONS}
    for recipe in all_train_recipes:
        by_condition.setdefault(str(recipe["condition"]), []).append(recipe)
    train_recipes: list[dict[str, Any]] = []
    while len(train_recipes) < int(args.limit):
        added = False
        for condition in CONDITIONS:
            candidates = by_condition.get(condition, [])
            if candidates and len(train_recipes) < int(args.limit):
                train_recipes.append(candidates.pop(0))
                added = True
        if not added:
            break
    store = AudioStore(external_root)
    dataset = RecipeDataset(train_recipes, store, embeddings)
    examples = [dataset[index] for index in range(min(len(dataset), int(args.limit)))]
    batch = collate_with_embeddings(examples)
    device = device_from(args.device)
    set_seed(20260808)
    model = build_torch_module(PVADArchitecture()).to(device)
    moved = move_batch(batch, device, normalizer)
    output = model(moved["features"], moved["embeddings"])
    losses = model_loss(output, moved, phase0_config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    optimizer.zero_grad(set_to_none=True)
    losses["total"].backward()
    gradient_finite = all(parameter.grad is None or bool(torch.isfinite(parameter.grad).all()) for parameter in model.parameters())
    optimizer.step()
    result = {
        "status": "SMOKE_ONLY",
        "created_at": utc_now(),
        "recipe_count": len(examples),
        "recipe_ids": [str(example["recipe"]["recipe_id"]) for example in examples],
        "conditions": [str(example["recipe"]["condition"]) for example in examples],
        "feature_shape": list(moved["features"].shape),
        "embedding_shape": list(moved["embeddings"].shape),
        "frame_logits_shape": list(output["frame_logits"].shape),
        "target_present_logit_shape": list(output["target_present_logit"].shape),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "expected_parameter_count": expected_parameter_count(),
        "loss": float(losses["total"].detach().cpu().item()),
        "gradient_finite": gradient_finite,
        "forward_backward_passed": bool(gradient_finite and torch.isfinite(losses["total"])),
        "dataset_a_accessed": False,
        "mixture_waveforms_written": False,
    }
    write_json(external_root / "smoke_only_receipt.json", result)
    if not result["forward_backward_passed"] or result["parameter_count"] != expected_parameter_count():
        raise SystemExit(2)
    return result


def evaluate_command(args: argparse.Namespace) -> dict[str, Any]:
    external_root = safe_external_path(args.external_root)
    phase1_config = read_json(args.phase1_config)
    phase0_config = read_json(args.phase0_config)
    normalizer = read_json(external_root / "normalizer_train_only.json")
    embeddings = load_embedding_store(external_root / "campp_enrollment_embeddings.json")
    store = AudioStore(external_root)
    points = operating_points(phase0_config)
    device = device_from(args.device)
    results_root = external_root / "evaluation"
    results_root.mkdir(parents=True, exist_ok=True)
    matrix_rows: list[dict[str, Any]] = []
    seed_reports: list[dict[str, Any]] = []
    for seed in phase1_config["seeds"]:
        checkpoint_path = external_root / "training" / f"seed_{int(seed)}" / "pvad_film_depthwise_tcn_v0_1.pt"
        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)
        model = load_checkpoint_model(checkpoint_path, device)
        dev_recipes = read_recipes(external_root / "recipes" / "dev.jsonl")
        dev_predictions, dev_runtime = run_predictions(model, dev_recipes, store, embeddings, normalizer, device)
        calibration = calibrate_dev(dev_predictions, points)
        selected_name = calibration["selected"]
        selected_point = points[selected_name]
        test_recipes = read_recipes(external_root / "recipes" / "test.jsonl")
        test_predictions, test_runtime = run_predictions(
            model, test_recipes, store, embeddings, normalizer, device, measure_latency=True
        )
        summary = summarize_predictions(test_predictions, selected_point)
        bootstrap = bootstrap_cluster(
            test_predictions,
            selected_point,
            int(phase1_config["evaluation"]["speaker_cluster_bootstrap_replicates"]),
            int(phase1_config["evaluation"]["bootstrap_seed"]) + int(seed),
        )
        seed_root = results_root / f"seed_{int(seed)}"
        seed_root.mkdir(parents=True, exist_ok=True)
        failures = write_failure_csv(seed_root / "failure_samples.csv", test_predictions, selected_point)
        condition_rows = write_condition_matrix(
            seed_root / "condition_metrics.csv", test_predictions, selected_point, int(seed), "test"
        )
        with (seed_root / "condition_metrics.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            fieldnames = list(condition_rows[0]) if condition_rows else ["seed", "split", "condition"]
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(condition_rows)
        seed_report = {
            "seed": int(seed),
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "dev_calibration": calibration,
            "selected_operating_point": selected_name,
            "test_summary": summary,
            "test_bootstrap_cluster": bootstrap,
            "dev_runtime": dev_runtime,
            "test_runtime": test_runtime,
            "failure_sample_count": failures,
            "failure_csv": str(seed_root / "failure_samples.csv"),
            "condition_metrics_csv": str(seed_root / "condition_metrics.csv"),
            "test_evaluation_passes": 1,
        }
        write_json(seed_root / "evaluation_summary.json", seed_report)
        seed_reports.append(seed_report)
        for row in condition_rows:
            matrix_rows.append(row)
        matrix_rows.append(
            {
                "seed": int(seed),
                "split": "test",
                "condition": "ALL",
                "count": summary["count"],
                "positive_count": summary["positive_count"],
                "negative_count": summary["negative_count"],
                "auroc": summary["auroc"],
                "target_only_decision_recall": summary["target_only_decision_recall"],
                "recall_at_1pct_fpr": summary["recall_at_1pct_fpr"],
                "sir_le_0db_recall_at_1pct_fpr": summary["sir_le_0db_recall_at_1pct_fpr"],
                "confusion_matrix": json.dumps(summary["decision_confusion_matrix_labels_0_reject_1_accept"]),
            }
        )
    matrix_path = results_root / "experiment_matrix.csv"
    if matrix_rows:
        with matrix_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(matrix_rows[0]))
            writer.writeheader()
            writer.writerows(matrix_rows)
    gate = evaluate_gates(seed_reports)
    result = {
        "schema_version": 1,
        "created_at": utc_now(),
        "status": "GO_TO_V25B_SHADOW" if gate["all_hard_gates_pass"] else "NO_GO_EXTERNAL_HOLDOUT",
        "gate": gate,
        "seed_reports": seed_reports,
        "experiment_matrix": str(matrix_path),
        "test_evaluation_passes_per_seed": 1,
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "run_final_modified": False,
    }
    write_json(results_root / "phase1_evaluation_summary.json", result)
    return result


def evaluate_gates(seed_reports: list[dict[str, Any]]) -> dict[str, Any]:
    per_seed: list[dict[str, Any]] = []
    for report in seed_reports:
        summary = report["test_summary"]
        training = read_json(Path(report["checkpoint"]).parent / "training_summary.json")
        checks = {
            "auroc": float(summary["auroc"]) >= 0.95,
            "fpr_at_or_below_1pct": float(summary["fpr_at_score_threshold_1pct"]) <= 0.01,
            "recall_at_1pct_fpr": float(summary["recall_at_1pct_fpr"]) >= 0.70,
            "sir_le_0db_recall": float(summary["sir_le_0db_recall_at_1pct_fpr"]) >= 0.50,
            "target_only_no_over_suppression": float(summary["target_only_decision_recall"]) >= 0.95,
            "loss_gap": bool(training["loss_gap_pass"]),
        }
        per_seed.append({"seed": report["seed"], "checks": checks})
    all_pass = bool(per_seed) and all(all(checks.values()) for item in per_seed for checks in [item["checks"]])
    direction_consistent = False
    if len(per_seed) == 2:
        first_checks = per_seed[0]["checks"]
        second_checks = per_seed[1]["checks"]
        direction_consistent = all(first_checks[name] == second_checks[name] for name in first_checks)
    return {
        "per_seed": per_seed,
        "seed_direction_consistent": direction_consistent,
        "all_hard_gates_pass": bool(all_pass and direction_consistent),
        "failure_policy": "NO_GO_EXTERNAL_HOLDOUT; do not callback test, Dataset A shadow, src.infer, or run_final",
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="V25b Phase 1 external-only pVAD training and evaluation.")
    parser.add_argument("command", choices=["prepare-embeddings", "smoke", "train", "evaluate"])
    parser.add_argument("--external-root", default=DEFAULT_EXTERNAL_ROOT)
    parser.add_argument("--phase1-config", default=DEFAULT_PHASE1_CONFIG)
    parser.add_argument("--phase0-config", default=DEFAULT_PHASE0_CONFIG)
    parser.add_argument("--split-manifest", default=DEFAULT_SPLIT_MANIFEST)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=8, help="Recipe count for SMOKE_ONLY.")
    parser.add_argument(
        "--embedding-limit",
        type=int,
        default=0,
        help="Optional CAM++ enrollment limit; 0 means all recipe enrollments.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    external_root = safe_external_path(args.external_root)
    if args.command == "prepare-embeddings":
        result = prepare_embeddings(
            external_root,
            Path(args.split_manifest),
            args.device,
            args.embedding_limit if args.embedding_limit > 0 else None,
        )
    elif args.command == "smoke":
        result = smoke_command(args)
    elif args.command == "train":
        result = train_command(args)
    else:
        result = evaluate_command(args)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
