"""Read-only V25b Phase 1R failure attribution audit.

The audit is deliberately limited to the frozen external train/dev recipes,
the two Phase 1 checkpoints, their training records, and the frozen CAM++
enrollment store.  It does not calibrate new submission thresholds, train a
model, or write mixture waveforms.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .v25b_phase1_data import AudioStore
from .v25b_phase1_data import CONDITIONS
from .v25b_phase1_data import FRAME_LENGTH
from .v25b_phase1_data import HOP_LENGTH
from .v25b_phase1_data import N_FFT
from .v25b_phase1_data import NON_SPEECH_CLASS
from .v25b_phase1_data import NON_TARGET_CLASS
from .v25b_phase1_data import TARGET_CLASS
from .v25b_phase1_data import frame_labels
from .v25b_phase1_data import log_mel_features
from .v25b_phase1_data import read_json
from .v25b_phase1_data import read_recipes
from .v25b_phase1_data import render_recipe
from .v25b_phase1_data import write_json
from .v25b_phase1_train import accepts_prediction
from .v25b_phase1_train import collate_with_embeddings
from .v25b_phase1_train import embedding_key
from .v25b_phase1_train import load_checkpoint_model
from .v25b_phase1_train import load_embedding_store
from .v25b_phase1_train import model_loss
from .v25b_phase1_train import move_batch
from .v25b_phase1_train import operating_points
from .v25b_phase1_train import safe_external_path
from .v25b_pvad_scaffold import build_torch_module


DEFAULT_EXTERNAL_ROOT = r"D:\XH-202615_V25b_external_data\phase1"
DEFAULT_OUTPUT_ROOT = r"D:\XH-202615_V25b_external_data\phase1r"
DEFAULT_PHASE0_CONFIG = "configs/v25b_phase0_experiment.json"
DEFAULT_PHASE1_CONFIG = "configs/v25b_phase1_experiment.json"
FREEZE_RECEIPT = "phase1_freeze_receipt.json"
COMPLETION_RECEIPT = "phase1_completion_receipt.json"
ALLOWED_SPLITS = ("train", "dev")
CAUSAL_MODES = ("correct", "wrong", "random_exchange", "zero")
FPR_POINTS = (0.001, 0.005, 0.01)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def json_sha256(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest().upper()


def frame_count(sample_count: int, window_length: int) -> int:
    if sample_count < window_length:
        return 1
    return 1 + (sample_count - window_length) // HOP_LENGTH


def finite_float(value: float) -> float | None:
    return float(value) if math.isfinite(float(value)) else None


def quantiles(values: Iterable[float]) -> dict[str, float | None]:
    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0:
        return {"p01": None, "p05": None, "p50": None, "p95": None, "p99": None, "max": None}
    return {
        "p01": finite_float(np.quantile(array, 0.01)),
        "p05": finite_float(np.quantile(array, 0.05)),
        "p50": finite_float(np.quantile(array, 0.50)),
        "p95": finite_float(np.quantile(array, 0.95)),
        "p99": finite_float(np.quantile(array, 0.99)),
        "max": finite_float(np.max(array)),
    }


def speaker_key(payload: dict[str, Any] | None) -> str | None:
    if payload is None:
        return None
    return f"{payload.get('dataset_id')}::{payload.get('speaker_id')}"


def sir_bucket(recipe: dict[str, Any]) -> str:
    value = recipe.get("sir_db")
    if value is None:
        return "not_applicable"
    value = float(value)
    if value <= -5.0:
        return "(-inf,-5]"
    if value <= 0.0:
        return "(-5,0]"
    if value <= 5.0:
        return "(0,5]"
    if value <= 10.0:
        return "(5,10]"
    return "(10,inf)"


def overlap_bucket(recipe: dict[str, Any]) -> str:
    if recipe.get("non_target") is None:
        return "not_applicable"
    value = int(recipe.get("overlap_percent", 0))
    if value <= 0:
        return "0"
    if value <= 25:
        return "(0,25]"
    if value <= 50:
        return "(25,50]"
    if value <= 75:
        return "(50,75]"
    return "(75,100]"


def build_example(recipe: dict[str, Any], store: AudioStore) -> tuple[dict[str, Any], dict[str, Any]]:
    rendered = render_recipe(recipe, store)
    mixture = rendered["mixture"]
    features = log_mel_features(mixture)
    labels_array = frame_labels(rendered["target_placed"], rendered["non_target_placed"], features.shape[0])
    target_active = frame_labels(
        rendered["target_placed"], np.zeros_like(rendered["target_placed"]), features.shape[0]
    ) == TARGET_CLASS
    non_target_active = frame_labels(
        np.zeros_like(rendered["non_target_placed"]), rendered["non_target_placed"], features.shape[0]
    ) == NON_TARGET_CLASS
    labels = torch.from_numpy(labels_array)
    example = {
        "features": torch.from_numpy(features),
        "labels": labels,
        "target_present": torch.tensor(float(np.any(labels_array == TARGET_CLASS)), dtype=torch.float32),
        "enrollment": rendered["enrollment"],
        "recipe": recipe,
    }
    expected_feature_frames = frame_count(int(mixture.size), N_FFT)
    raw_label_frames = frame_count(int(mixture.size), FRAME_LENGTH)
    recomputed = np.full(features.shape[0], NON_SPEECH_CLASS, dtype=np.int64)
    for index in range(features.shape[0]):
        if bool(target_active[index]):
            recomputed[index] = TARGET_CLASS
        elif bool(non_target_active[index]):
            recomputed[index] = NON_TARGET_CLASS
    overlap_frames = int(np.sum(target_active & non_target_active))
    metadata = {
        "recipe_id": str(recipe["recipe_id"]),
        "split": str(recipe["split"]),
        "condition": str(recipe["condition"]),
        "mixture_samples": int(mixture.size),
        "feature_frames": int(features.shape[0]),
        "expected_frames": int(expected_feature_frames),
        "raw_label_frames": int(raw_label_frames),
        "label_tail_drop_frames": int(max(0, raw_label_frames - features.shape[0])),
        "labels_frames": int(labels_array.size),
        "feature_label_aligned": bool(features.shape[0] == labels_array.size),
        "stft_frame_aligned": bool(features.shape[0] == expected_feature_frames),
        "label_recompute_equal": bool(np.array_equal(labels_array, recomputed)),
        "target_field_present": bool(recipe.get("target") is not None),
        "label_target_present": bool(np.any(labels_array == TARGET_CLASS)),
        "target_presence_mismatch": bool(
            bool(recipe.get("target") is not None) != bool(np.any(labels_array == TARGET_CLASS))
        ),
        "target_frame_count": int(np.sum(labels_array == TARGET_CLASS)),
        "non_target_frame_count": int(np.sum(labels_array == NON_TARGET_CLASS)),
        "non_speech_frame_count": int(np.sum(labels_array == NON_SPEECH_CLASS)),
        "overlap_frame_count": overlap_frames,
        "overlap_precedence_target_count": int(np.sum((labels_array == TARGET_CLASS) & target_active & non_target_active)),
        "clean_speech_frame_count": int(np.sum(target_active | non_target_active)),
        "mixture_active_unlabeled_frames": int(
            np.sum((frame_labels(mixture, np.zeros_like(mixture), features.shape[0]) == TARGET_CLASS) & (labels_array == NON_SPEECH_CLASS))
        ),
        "target_active_ratio": float(np.mean(target_active)) if target_active.size else 0.0,
        "non_target_active_ratio": float(np.mean(non_target_active)) if non_target_active.size else 0.0,
        "sir_bucket": sir_bucket(recipe),
        "overlap_bucket": overlap_bucket(recipe),
    }
    return example, metadata


def build_split_examples(
    split: str,
    recipes: list[dict[str, Any]],
    store: AudioStore,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    examples: list[dict[str, Any]] = []
    metadata: list[dict[str, Any]] = []
    for index, recipe in enumerate(recipes, 1):
        example, row = build_example(recipe, store)
        examples.append(example)
        metadata.append(row)
        if index % 256 == 0 or index == len(recipes):
            print(f"{split} render progress {index}/{len(recipes)}", flush=True)
    return examples, metadata


def summarize_composition(metadata: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in metadata:
        groups[(str(row["split"]), str(row["condition"]))].append(row)
    output: list[dict[str, Any]] = []
    for (split, condition), rows in sorted(groups.items()):
        frame_total = sum(int(row["feature_frames"]) for row in rows)
        output.append(
            {
                "split": split,
                "condition": condition,
                "recipe_count": len(rows),
                "target_field_positive_count": sum(bool(row["target_field_present"]) for row in rows),
                "label_target_positive_count": sum(bool(row["label_target_present"]) for row in rows),
                "target_frames": sum(int(row["target_frame_count"]) for row in rows),
                "non_target_frames": sum(int(row["non_target_frame_count"]) for row in rows),
                "non_speech_frames": sum(int(row["non_speech_frame_count"]) for row in rows),
                "frame_total": frame_total,
                "target_frame_ratio": (
                    sum(int(row["target_frame_count"]) for row in rows) / frame_total if frame_total else 0.0
                ),
                "non_target_frame_ratio": (
                    sum(int(row["non_target_frame_count"]) for row in rows) / frame_total if frame_total else 0.0
                ),
                "non_speech_frame_ratio": (
                    sum(int(row["non_speech_frame_count"]) for row in rows) / frame_total if frame_total else 0.0
                ),
            }
        )
    return output


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_frozen_context(external_root: Path) -> dict[str, Any]:
    freeze_path = external_root / FREEZE_RECEIPT
    completion_path = external_root / COMPLETION_RECEIPT
    freeze = read_json(freeze_path)
    completion = read_json(completion_path)
    if freeze.get("git", {}).get("commit") != completion.get("git_commit"):
        raise RuntimeError("Phase 1 freeze and completion receipts reference different commits")
    if completion.get("decision") != "NO_GO_EXTERNAL_HOLDOUT":
        raise RuntimeError("Phase 1R requires the frozen Phase 1 NO_GO decision")
    seeds = [int(item["seed"]) for item in completion.get("training_seeds", [])]
    if len(seeds) != 2:
        raise RuntimeError(f"expected two frozen Phase 1 seeds, got {seeds}")
    return {
        "freeze": freeze,
        "completion": completion,
        "freeze_sha256": sha256_file(freeze_path),
        "completion_sha256": sha256_file(completion_path),
        "seeds": seeds,
    }


def load_train_dev(external_root: Path) -> dict[str, list[dict[str, Any]]]:
    output: dict[str, list[dict[str, Any]]] = {}
    for split in ALLOWED_SPLITS:
        path = external_root / "recipes" / f"{split}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(path)
        recipes = read_recipes(path)
        if any(str(recipe.get("split")) != split for recipe in recipes):
            raise RuntimeError(f"recipe split field mismatch in {path}")
        output[split] = recipes
    return output


def cache_key_for_recipes(external_root: Path) -> dict[str, str]:
    return {
        split: sha256_file(external_root / "recipes" / f"{split}.jsonl") for split in ALLOWED_SPLITS
    }


def save_example_cache(
    path: Path,
    recipe_hashes: dict[str, str],
    examples_by_split: dict[str, list[dict[str, Any]]],
    metadata_by_split: dict[str, list[dict[str, Any]]],
) -> None:
    payload = {
        "schema_version": 2,
        "recipe_sha256": recipe_hashes,
        "examples": examples_by_split,
        "metadata": metadata_by_split,
        "mixture_waveforms_written": False,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_example_cache(
    path: Path,
    recipe_hashes: dict[str, str],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]] | None:
    if not path.is_file():
        return None
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("schema_version") not in (1, 2) or payload.get("recipe_sha256") != recipe_hashes:
        return None
    if payload.get("mixture_waveforms_written") is not False:
        raise RuntimeError("Phase 1R example cache has an invalid waveform-writing marker")
    examples = payload.get("examples")
    metadata = payload.get("metadata")
    if not isinstance(examples, dict) or not isinstance(metadata, dict):
        return None
    if payload.get("schema_version") == 1:
        for split_rows in metadata.values():
            for row in split_rows:
                raw_label_frames = frame_count(int(row["mixture_samples"]), FRAME_LENGTH)
                feature_frames = int(row["feature_frames"])
                row["expected_frames"] = frame_count(int(row["mixture_samples"]), N_FFT)
                row["raw_label_frames"] = raw_label_frames
                row["label_tail_drop_frames"] = max(0, raw_label_frames - feature_frames)
                row["stft_frame_aligned"] = feature_frames == row["expected_frames"]
    return examples, metadata


def mode_embeddings(
    recipes: list[dict[str, Any]],
    embeddings: dict[str, np.ndarray],
) -> tuple[dict[str, list[np.ndarray]], dict[str, Any]]:
    keys = sorted({embedding_key(recipe) for recipe in recipes})
    if not keys:
        raise RuntimeError("no dev enrollment embeddings")
    key_to_speaker: dict[str, str | None] = {}
    for recipe in recipes:
        key_to_speaker.setdefault(embedding_key(recipe), speaker_key(recipe.get("enrollment")))
    missing = [key for key in keys if key not in embeddings]
    if missing:
        raise RuntimeError(f"missing dev CAM++ embeddings: {missing[:3]}")
    permutation = np.random.default_rng(20260809).permutation(len(keys))
    modes: dict[str, list[np.ndarray]] = {mode: [] for mode in CAUSAL_MODES}
    assignment_rows: list[dict[str, Any]] = []
    for index, recipe in enumerate(recipes):
        correct_key = embedding_key(recipe)
        correct_speaker = key_to_speaker[correct_key]
        candidates = [key for key in keys if key_to_speaker[key] != correct_speaker]
        if not candidates:
            raise RuntimeError("cannot construct wrong enrollment with a different speaker")
        wrong_key = candidates[index % len(candidates)]
        random_key = keys[int(permutation[index % len(keys)])]
        modes["correct"].append(np.asarray(embeddings[correct_key], dtype=np.float32))
        modes["wrong"].append(np.asarray(embeddings[wrong_key], dtype=np.float32))
        modes["random_exchange"].append(np.asarray(embeddings[random_key], dtype=np.float32))
        modes["zero"].append(np.zeros(192, dtype=np.float32))
        target_speaker = speaker_key(recipe.get("target"))
        assignment_rows.append(
            {
                "recipe_id": str(recipe["recipe_id"]),
                "correct_key": correct_key,
                "wrong_key": wrong_key,
                "random_key": random_key,
                "correct_matches_target": bool(correct_speaker == target_speaker),
                "wrong_matches_target": bool(key_to_speaker[wrong_key] == target_speaker),
                "random_matches_target": bool(key_to_speaker[random_key] == target_speaker),
                "random_same_as_correct": bool(key_to_speaker[random_key] == correct_speaker),
            }
        )
    assignment_summary = {
        "dev_enrollment_key_count": len(keys),
        "dev_enrollment_speakers": len(set(key_to_speaker.values())),
        "wrong_different_from_correct_count": sum(row["correct_key"] != row["wrong_key"] for row in assignment_rows),
        "wrong_matches_target_count": sum(row["wrong_matches_target"] for row in assignment_rows),
        "random_same_as_correct_count": sum(row["random_same_as_correct"] for row in assignment_rows),
        "random_matches_target_count": sum(row["random_matches_target"] for row in assignment_rows),
        "assignment_method": "deterministic different-speaker cycle and fixed-seed random permutation",
    }
    return modes, {"summary": assignment_summary, "rows": assignment_rows}


def make_batch(examples: list[dict[str, Any]], embeddings: list[np.ndarray]) -> dict[str, Any]:
    enriched: list[dict[str, Any]] = []
    for example, embedding in zip(examples, embeddings, strict=True):
        item = dict(example)
        item["embedding"] = torch.from_numpy(np.asarray(embedding, dtype=np.float32))
        enriched.append(item)
    return collate_with_embeddings(enriched)


def prediction_from_frame_probabilities(
    frame_prob: np.ndarray,
    length: int,
) -> dict[str, float]:
    values = np.asarray(frame_prob[:length], dtype=np.float64)
    target_prob = values[:, TARGET_CLASS]
    target_active = target_prob >= 0.5
    longest = 0
    current = 0
    for active in target_active.tolist():
        current = current + 1 if active else 0
        longest = max(longest, current)
    margin = float(np.mean(target_prob - np.max(values[:, 1:], axis=1))) if values.size else 0.0
    return {
        "target_present_prob": float(np.mean(target_prob)) if values.size else 0.0,
        "target_active_ratio": float(np.mean(target_active)) if target_active.size else 0.0,
        "longest_target_run_ms": float(longest * 10.0),
        "posterior_margin": margin,
    }


def run_mode_predictions(
    model: torch.nn.Module,
    examples: list[dict[str, Any]],
    metadata: list[dict[str, Any]],
    embeddings: list[np.ndarray],
    normalizer: dict[str, Any],
    device: torch.device,
    batch_size: int,
    collect_pooling: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    model.eval()
    predictions: list[dict[str, Any]] = []
    pooling_rows: list[dict[str, Any]] = []
    captured: dict[str, torch.Tensor] = {}
    hook = None
    if collect_pooling:
        def capture(_module: torch.nn.Module, _inputs: tuple[Any, ...], output: torch.Tensor) -> None:
            captured["hidden"] = output.detach()

        hook = model.blocks[-1].register_forward_hook(capture)
    try:
        with torch.no_grad():
            for start in range(0, len(examples), batch_size):
                end = min(len(examples), start + batch_size)
                batch = make_batch(examples[start:end], embeddings[start:end])
                moved = move_batch(batch, device, normalizer)
                output = model(moved["features"], moved["embeddings"])
                frame_probabilities = torch.softmax(output["frame_logits"], dim=-1).cpu().numpy()
                hidden = captured.get("hidden")
                hidden_np = hidden.cpu().numpy() if hidden is not None else None
                for local_index in range(end - start):
                    global_index = start + local_index
                    length = int(batch["mask"][local_index].sum().item())
                    metrics = prediction_from_frame_probabilities(frame_probabilities[local_index], length)
                    row = {
                        **metrics,
                        "target_present": int(examples[global_index]["target_present"].item() > 0.5),
                        "recipe_id": str(metadata[global_index]["recipe_id"]),
                        "condition": str(metadata[global_index]["condition"]),
                        "split": str(metadata[global_index]["split"]),
                        "sir_bucket": str(metadata[global_index]["sir_bucket"]),
                        "overlap_bucket": str(metadata[global_index]["overlap_bucket"]),
                    }
                    predictions.append(row)
                    if hidden_np is not None:
                        hidden_frames = hidden_np[local_index, :, :length].T
                        labels = examples[global_index]["labels"].numpy()[:length]
                        head_weight = model.utterance_head.weight.detach().cpu().numpy().reshape(-1)
                        frame_contribution = np.abs(hidden_frames @ head_weight) / max(length, 1)
                        target_mask = labels == TARGET_CLASS
                        non_target_mask = labels == NON_TARGET_CLASS
                        non_speech_mask = labels == NON_SPEECH_CLASS
                        def mean_or_none(values: np.ndarray) -> float | None:
                            return finite_float(float(np.mean(values))) if values.size else None

                        pooling_rows.append(
                            {
                                "recipe_id": str(metadata[global_index]["recipe_id"]),
                                "condition": str(metadata[global_index]["condition"]),
                                "target_present": int(row["target_present"]),
                                "frame_count": length,
                                "target_frame_fraction": float(np.mean(target_mask)) if length else 0.0,
                                "non_target_frame_fraction": float(np.mean(non_target_mask)) if length else 0.0,
                                "non_speech_frame_fraction": float(np.mean(non_speech_mask)) if length else 0.0,
                                "target_hidden_norm": mean_or_none(np.linalg.norm(hidden_frames[target_mask], axis=1)),
                                "non_target_hidden_norm": mean_or_none(np.linalg.norm(hidden_frames[non_target_mask], axis=1)),
                                "non_speech_hidden_norm": mean_or_none(np.linalg.norm(hidden_frames[non_speech_mask], axis=1)),
                                "target_abs_head_contribution": mean_or_none(frame_contribution[target_mask]),
                                "non_target_abs_head_contribution": mean_or_none(frame_contribution[non_target_mask]),
                                "non_speech_abs_head_contribution": mean_or_none(frame_contribution[non_speech_mask]),
                            }
                        )
    finally:
        if hook is not None:
            hook.remove()
    return predictions, pooling_rows


def fpr_recall_summary(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    y_true = np.asarray([int(row["target_present"]) for row in predictions], dtype=np.int64)
    scores = np.asarray([float(row["target_present_prob"]) for row in predictions], dtype=np.float64)
    positives = y_true == 1
    negatives = y_true == 0
    result: dict[str, Any] = {
        "count": int(len(predictions)),
        "positive_count": int(np.sum(positives)),
        "negative_count": int(np.sum(negatives)),
        "positive_score_tail": quantiles(scores[positives]),
        "negative_score_tail": quantiles(scores[negatives]),
    }
    try:
        result["auroc"] = float(roc_auc_score(y_true, scores))
    except ValueError:
        result["auroc"] = None
    for target_fpr in FPR_POINTS:
        name = f"fpr_{target_fpr:g}"
        if not negatives.any():
            threshold = 1.0
            actual_fpr = 0.0
        else:
            threshold = float(np.quantile(scores[negatives], 1.0 - target_fpr))
            actual_fpr = float(np.mean(scores[negatives] >= threshold))
        recall = float(np.mean(scores[positives] >= threshold)) if positives.any() else 0.0
        result[name] = {
            "requested_fpr": target_fpr,
            "threshold": threshold,
            "actual_fpr": actual_fpr,
            "recall": recall,
        }
    for condition in sorted({str(row["condition"]) for row in predictions}):
        subset = [row for row in predictions if str(row["condition"]) == condition]
        condition_y = np.asarray([int(row["target_present"]) for row in subset], dtype=np.int64)
        condition_scores = np.asarray([float(row["target_present_prob"]) for row in subset], dtype=np.float64)
        condition_result: dict[str, Any] = {
            "count": len(subset),
            "positive_count": int(np.sum(condition_y == 1)),
            "negative_count": int(np.sum(condition_y == 0)),
            "score_tail": quantiles(condition_scores),
        }
        for target_fpr in FPR_POINTS:
            threshold = result[f"fpr_{target_fpr:g}"]["threshold"]
            condition_result[f"at_{target_fpr:g}"] = {
                "accept_count": int(np.sum(condition_scores >= threshold)),
                "accept_rate": float(np.mean(condition_scores >= threshold)) if condition_scores.size else 0.0,
            }
        result.setdefault("condition_metrics", {})[condition] = condition_result
    for bucket_name, key in (("sir", "sir_bucket"), ("overlap", "overlap_bucket")):
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in predictions:
            grouped[str(row[key])].append(row)
        result[f"{bucket_name}_buckets"] = {}
        for bucket, subset in sorted(grouped.items()):
            bucket_result: dict[str, Any] = {"count": len(subset)}
            for target_fpr in FPR_POINTS:
                threshold = result[f"fpr_{target_fpr:g}"]["threshold"]
                scores_bucket = np.asarray([float(row["target_present_prob"]) for row in subset])
                y_bucket = np.asarray([int(row["target_present"]) for row in subset])
                positive_bucket = y_bucket == 1
                bucket_result[f"at_{target_fpr:g}"] = {
                    "positive_count": int(np.sum(positive_bucket)),
                    "recall": float(np.mean(scores_bucket[positive_bucket] >= threshold))
                    if positive_bucket.any()
                    else None,
                    "accept_rate": float(np.mean(scores_bucket >= threshold)) if scores_bucket.size else 0.0,
                }
            result[f"{bucket_name}_buckets"][bucket] = bucket_result
    return result


def fixed_point_summary(
    predictions: list[dict[str, Any]],
    points: dict[str, dict[str, float]],
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for name, point in points.items():
        accepted = np.asarray(
            [
                accepts_prediction(
                    {
                        "target_present_prob": row["target_present_prob"],
                        "target_active_ratio": row["target_active_ratio"],
                        "longest_target_run_ms": row["longest_target_run_ms"],
                        "posterior_margin": row["posterior_margin"],
                    },
                    point,
                )
                for row in predictions
            ],
            dtype=bool,
        )
        y_true = np.asarray([int(row["target_present"]) for row in predictions], dtype=np.int64)
        positives = y_true == 1
        negatives = y_true == 0
        target_only = np.asarray([row["condition"] == "target_only" for row in predictions], dtype=bool)
        output[name] = {
            "accept_count": int(np.sum(accepted)),
            "fpr": float(np.mean(accepted[negatives])) if negatives.any() else 0.0,
            "recall": float(np.mean(accepted[positives])) if positives.any() else 0.0,
            "target_only_recall": float(np.mean(accepted[target_only])) if target_only.any() else None,
        }
    return output


def gradient_vector(
    model: torch.nn.Module,
    losses: dict[str, torch.Tensor],
    parameters: list[tuple[str, torch.nn.Parameter]],
    name: str,
    retain_graph: bool,
) -> tuple[torch.Tensor, dict[str, float]]:
    gradients = torch.autograd.grad(
        losses[name],
        [parameter for _, parameter in parameters],
        retain_graph=retain_graph,
        allow_unused=True,
    )
    pieces: list[torch.Tensor] = []
    group_values: dict[str, float] = defaultdict(float)
    for (parameter_name, parameter), gradient in zip(parameters, gradients, strict=True):
        value = gradient if gradient is not None else torch.zeros_like(parameter)
        pieces.append(value.detach().reshape(-1))
        norm = float(torch.linalg.vector_norm(value.detach()).cpu().item())
        if parameter_name.startswith("utterance_head"):
            group_values["utterance_head"] += norm * norm
        elif parameter_name.startswith("wake_projection"):
            group_values["wake_projection"] += norm * norm
        elif parameter_name.startswith("frame_head"):
            group_values["frame_head"] += norm * norm
        elif parameter_name.startswith("blocks"):
            group_values["blocks"] += norm * norm
        else:
            group_values["input_projection"] += norm * norm
    vector = torch.cat(pieces)
    result = {key: math.sqrt(value) for key, value in group_values.items()}
    result["global"] = float(torch.linalg.vector_norm(vector).cpu().item())
    return vector, result


def gradient_probe(
    model: torch.nn.Module,
    examples: list[dict[str, Any]],
    embeddings: list[np.ndarray],
    normalizer: dict[str, Any],
    phase0_config: dict[str, Any],
    device: torch.device,
    batch_size: int,
    probe_batch_count: int,
) -> list[dict[str, Any]]:
    model.eval()
    parameters = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    if not parameters:
        raise RuntimeError("checkpoint has no trainable parameters")
    starts = np.linspace(0, max(0, len(examples) - batch_size), probe_batch_count, dtype=np.int64)
    starts = sorted(set(int(value) for value in starts))
    rows: list[dict[str, Any]] = []
    loss_names = ("frame", "utterance", "temporal", "consistency", "total")
    for batch_index, start in enumerate(starts):
        end = min(len(examples), start + batch_size)
        batch = make_batch(examples[start:end], embeddings[start:end])
        moved = move_batch(batch, device, normalizer)
        model.zero_grad(set_to_none=True)
        output = model(moved["features"], moved["embeddings"])
        losses = model_loss(output, moved, phase0_config)
        vectors: dict[str, torch.Tensor] = {}
        stats: dict[str, dict[str, float]] = {}
        for index, loss_name in enumerate(loss_names):
            vector, group_stats = gradient_vector(
                model,
                losses,
                parameters,
                loss_name,
                retain_graph=index < len(loss_names) - 1,
            )
            vectors[loss_name] = vector
            stats[loss_name] = group_stats
        total_vector = vectors["total"]
        total_norm = float(torch.linalg.vector_norm(total_vector).cpu().item())
        for loss_name in loss_names:
            vector = vectors[loss_name]
            norm = float(torch.linalg.vector_norm(vector).cpu().item())
            cosine = float(torch.dot(vector, total_vector).cpu().item() / max(norm * total_norm, 1e-12))
            loss_value = float(losses[loss_name].detach().cpu().item())
            row = {
                "batch_index": batch_index,
                "start": start,
                "end": end,
                "loss_name": loss_name,
                "loss_value": loss_value,
                "global_gradient_norm": norm,
                "cosine_with_total_gradient": cosine,
                **{f"gradient_{key}": value for key, value in stats[loss_name].items()},
            }
            rows.append(row)
    return rows


def pooling_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    target_rows = [row for row in rows if int(row["target_present"]) == 1]
    all_rows = rows
    def summarize(key: str, source: list[dict[str, Any]]) -> dict[str, float | None]:
        return quantiles(float(row[key]) for row in source if row.get(key) is not None)

    return {
        "probe_count": len(all_rows),
        "target_present_probe_count": len(target_rows),
        "target_frame_fraction": summarize("target_frame_fraction", target_rows),
        "non_target_frame_fraction": summarize("non_target_frame_fraction", target_rows),
        "non_speech_frame_fraction": summarize("non_speech_frame_fraction", target_rows),
        "target_abs_head_contribution": summarize("target_abs_head_contribution", target_rows),
        "non_target_abs_head_contribution": summarize("non_target_abs_head_contribution", target_rows),
        "non_speech_abs_head_contribution": summarize("non_speech_abs_head_contribution", target_rows),
        "pooling_rule": "uniform mean over all valid hidden frames before utterance_head",
        "target_head_nominal_weight_mass": "target_frame_count / total_frame_count",
    }


def seed_divergence(
    first: list[dict[str, Any]],
    second: list[dict[str, Any]],
    points: dict[str, dict[str, float]],
) -> dict[str, Any]:
    if [row["recipe_id"] for row in first] != [row["recipe_id"] for row in second]:
        raise RuntimeError("seed divergence requires identical dev recipe order")
    first_scores = np.asarray([float(row["target_present_prob"]) for row in first])
    second_scores = np.asarray([float(row["target_present_prob"]) for row in second])
    difference = np.abs(first_scores - second_scores)
    centered_first = first_scores - np.mean(first_scores)
    centered_second = second_scores - np.mean(second_scores)
    correlation = float(
        np.dot(centered_first, centered_second)
        / max(float(np.linalg.norm(centered_first) * np.linalg.norm(centered_second)), 1e-12)
    )
    result: dict[str, Any] = {
        "count": len(first),
        "mean_abs_score_difference": float(np.mean(difference)),
        "p95_abs_score_difference": float(np.quantile(difference, 0.95)),
        "max_abs_score_difference": float(np.max(difference)),
        "score_cosine_correlation": correlation,
    }
    for name, point in points.items():
        first_accept = np.asarray([accepts_prediction(row, point) for row in first], dtype=bool)
        second_accept = np.asarray([accepts_prediction(row, point) for row in second], dtype=bool)
        result[f"{name}_decision_disagreement_count"] = int(np.sum(first_accept != second_accept))
        result[f"{name}_decision_disagreement_rate"] = float(np.mean(first_accept != second_accept))
    return result


def failure_cases(
    metadata: list[dict[str, Any]],
    predictions_by_seed_mode: dict[int, dict[str, list[dict[str, Any]]]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, meta in enumerate(metadata):
        row: dict[str, Any] = {
            "recipe_id": meta["recipe_id"],
            "condition": meta["condition"],
            "target_present": int(meta["label_target_present"]),
            "sir_bucket": meta["sir_bucket"],
            "overlap_bucket": meta["overlap_bucket"],
            "target_frame_ratio": meta["target_active_ratio"],
        }
        any_disagreement = False
        for seed, modes in sorted(predictions_by_seed_mode.items()):
            for mode, predictions in sorted(modes.items()):
                prediction = predictions[index]
                row[f"seed_{seed}_{mode}_score"] = prediction["target_present_prob"]
                row[f"seed_{seed}_{mode}_active_ratio"] = prediction["target_active_ratio"]
                row[f"seed_{seed}_{mode}_margin"] = prediction["posterior_margin"]
                if mode != "correct":
                    any_disagreement = any_disagreement or abs(
                        float(prediction["target_present_prob"])
                        - float(modes["correct"][index]["target_present_prob"])
                    ) > 0.05
        if any_disagreement or int(meta["target_presence_mismatch"]) or not bool(meta["label_recompute_equal"]):
            rows.append(row)
    return rows


def determine_failure_mode(
    alignment_rows: list[dict[str, Any]],
    predictions_by_seed_mode: dict[int, dict[str, list[dict[str, Any]]]],
    pooling_reports: dict[int, dict[str, Any]],
    divergence_reports: dict[str, Any],
) -> dict[str, Any]:
    alignment_failures = sum(
        not bool(row["feature_label_aligned"]) or not bool(row["label_recompute_equal"])
        for row in alignment_rows
    )
    presence_mismatches = sum(bool(row["target_presence_mismatch"]) for row in alignment_rows)
    total_rows = max(len(alignment_rows), 1)
    label_failure_rate = alignment_failures / total_rows
    mismatch_rate = presence_mismatches / total_rows
    correct_reports = [modes["correct"] for _, modes in sorted(predictions_by_seed_mode.items())]
    wrong_reports = [modes["wrong"] for _, modes in sorted(predictions_by_seed_mode.items())]
    zero_reports = [modes["zero"] for _, modes in sorted(predictions_by_seed_mode.items())]
    conditioning_effects: list[float] = []
    zero_effects: list[float] = []
    low_fpr_recalls: dict[str, list[float]] = {f"fpr_{point:g}": [] for point in FPR_POINTS}
    for correct, wrong, zero in zip(correct_reports, wrong_reports, zero_reports, strict=True):
        positive_correct = np.asarray(
            [float(row["target_present_prob"]) for row in correct if int(row["target_present"]) == 1]
        )
        positive_wrong = np.asarray(
            [float(row["target_present_prob"]) for row in wrong if int(row["target_present"]) == 1]
        )
        positive_zero = np.asarray(
            [float(row["target_present_prob"]) for row in zero if int(row["target_present"]) == 1]
        )
        conditioning_effects.append(float(np.median(positive_correct - positive_wrong)))
        zero_effects.append(float(np.median(positive_correct - positive_zero)))
        summary = fpr_recall_summary(correct)
        for key in low_fpr_recalls:
            low_fpr_recalls[key].append(float(summary[key]["recall"]))
    target_fraction_values: list[float] = []
    for report in pooling_reports.values():
        median_value = report["summary"]["target_frame_fraction"].get("p50")
        if median_value is not None:
            target_fraction_values.append(float(median_value))
    median_target_fraction = float(np.median(target_fraction_values)) if target_fraction_values else 0.0
    mean_conditioning_effect = float(np.mean(conditioning_effects)) if conditioning_effects else 0.0
    mean_zero_effect = float(np.mean(zero_effects)) if zero_effects else 0.0
    mean_low_fpr = {key: float(np.mean(values)) for key, values in low_fpr_recalls.items()}
    if label_failure_rate > 0.01 or mismatch_rate > 0.01:
        primary = "标签/数据管线"
        rationale = "frame 与 mixture 对齐或 target-present 语义标签存在超过 1% 的系统性不一致。"
    elif abs(mean_conditioning_effect) < 0.02 and abs(mean_zero_effect) < 0.02:
        primary = "speaker conditioning 无效"
        rationale = "正确 enrollment 相比错误/零 embedding 对正样本 utterance score 的中位提升很小。"
    elif median_target_fraction < 0.20:
        primary = "utterance pooling 稀释"
        rationale = "target 帧在均值池化中的名义权重质量低于 20%，target head 被大量非目标/静音帧稀释。"
    elif mean_low_fpr.get("fpr_0.001", 0.0) < 0.20 or mean_low_fpr.get("fpr_0.005", 0.0) < 0.35:
        primary = "低 FPR 目标缺失"
        rationale = "整体排序尚可但负样本尾部在 0.1%/0.5% FPR operating point 仍吞噬正样本召回。"
    elif float(divergence_reports.get("correct", {}).get("mean_abs_score_difference", 0.0)) > 0.10:
        primary = "优化不稳定"
        rationale = "两个 seed 在相同 dev recipe 上的 score 分歧过大。"
    else:
        primary = "低 FPR 目标缺失"
        rationale = "未发现标签对齐或 speaker conditioning 的首要故障，剩余瓶颈位于低误报区间。"
    return {
        "primary_failure_mode": primary,
        "rationale": rationale,
        "alignment_failure_rate": label_failure_rate,
        "target_presence_mismatch_rate": mismatch_rate,
        "label_tail_drop_rate": (
            float(np.mean([int(row["label_tail_drop_frames"]) > 0 for row in alignment_rows]))
            if alignment_rows
            else 0.0
        ),
        "median_target_frame_fraction": median_target_fraction,
        "median_correct_minus_wrong_positive_score": mean_conditioning_effect,
        "median_correct_minus_zero_positive_score": mean_zero_effect,
        "mean_low_fpr_recall": mean_low_fpr,
        "secondary_signals": {
            "conditioning_effect_by_seed": conditioning_effects,
            "zero_effect_by_seed": zero_effects,
            "seed_divergence": divergence_reports.get("correct", {}),
        },
    }


def select_v02_protocol(failure: dict[str, Any]) -> dict[str, Any]:
    primary = str(failure["primary_failure_mode"])
    if primary == "speaker conditioning 无效":
        selected = ["enrollment-swap contrastive margin", "log-sum-exp/top-k pooling"]
    elif primary == "utterance pooling 稀释":
        selected = ["log-sum-exp/top-k pooling", "low-FPR/pAUC loss"]
    elif primary == "标签/数据管线":
        selected = ["label-pipeline correction only", "no model change until alignment is repaired"]
    else:
        selected = ["low-FPR/pAUC loss", "enrollment-swap contrastive margin"]
    return {
        "protocol_id": "XH-202615-V25b-pVAD-v0.2-predeclared",
        "max_declared_changes": 2,
        "selected_changes": selected,
        "primary_failure_basis": primary,
        "no_combination_search": True,
        "not_selected_in_this_protocol": [
            "hard-negative balanced sampler",
            "the remaining candidates beyond the two selected changes",
        ],
        "training_status": "NOT_STARTED",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="V25b Phase 1R external train/dev read-only audit")
    parser.add_argument("--external-root", default=DEFAULT_EXTERNAL_ROOT)
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--phase0-config", default=DEFAULT_PHASE0_CONFIG)
    parser.add_argument("--phase1-config", default=DEFAULT_PHASE1_CONFIG)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--gradient-probe-batches", type=int, default=8)
    args = parser.parse_args()

    external_root = safe_external_path(args.external_root)
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    phase0_config = read_json(args.phase0_config)
    phase1_config = read_json(args.phase1_config)
    frozen = load_frozen_context(external_root)
    recipes_by_split = load_train_dev(external_root)
    store = AudioStore(external_root)
    embeddings = load_embedding_store(external_root / "campp_enrollment_embeddings.json")
    recipe_hashes = cache_key_for_recipes(external_root)
    cache_path = output_root / "train_dev_examples.pt"
    cached = load_example_cache(cache_path, recipe_hashes)
    if cached is None:
        print("Building train/dev examples; no evaluation split beyond these two files is read.", flush=True)
        examples_by_split: dict[str, list[dict[str, Any]]] = {}
        metadata_by_split: dict[str, list[dict[str, Any]]] = {}
        for split in ALLOWED_SPLITS:
            examples_by_split[split], metadata_by_split[split] = build_split_examples(
                split, recipes_by_split[split], store
            )
        save_example_cache(cache_path, recipe_hashes, examples_by_split, metadata_by_split)
    else:
        examples_by_split, metadata_by_split = cached
        print("Loaded frozen train/dev feature cache; no source recipe outside train/dev is read.", flush=True)
    all_metadata = metadata_by_split["train"] + metadata_by_split["dev"]
    composition_rows = summarize_composition(all_metadata)
    alignment_failures = [
        row
        for row in all_metadata
        if not row["feature_label_aligned"] or not row["label_recompute_equal"]
    ]
    write_csv(output_root / "label_alignment.csv", all_metadata)
    write_csv(output_root / "sample_composition.csv", composition_rows)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested for Phase 1R but torch.cuda.is_available() is false")
    normalizer = read_json(external_root / "normalizer_train_only.json")
    dev_examples = examples_by_split["dev"]
    dev_metadata = metadata_by_split["dev"]
    causal_embeddings, assignment = mode_embeddings(recipes_by_split["dev"], embeddings)
    write_csv(output_root / "enrollment_assignment.csv", assignment["rows"])
    points = operating_points(phase0_config)
    predictions_by_seed_mode: dict[int, dict[str, list[dict[str, Any]]]] = {}
    pooling_by_seed: dict[int, dict[str, Any]] = {}
    gradients_by_seed: dict[int, list[dict[str, Any]]] = {}
    seed_reports: dict[int, dict[str, Any]] = {}
    for seed in frozen["seeds"]:
        checkpoint_path = external_root / "training" / f"seed_{seed}" / "pvad_film_depthwise_tcn_v0_1.pt"
        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)
        print(f"Loading frozen checkpoint seed={seed}", flush=True)
        model = load_checkpoint_model(checkpoint_path, device)
        predictions_by_seed_mode[seed] = {}
        for mode in CAUSAL_MODES:
            print(f"seed={seed} causal mode={mode}", flush=True)
            predictions, pooling_rows = run_mode_predictions(
                model,
                dev_examples,
                dev_metadata,
                causal_embeddings[mode],
                normalizer,
                device,
                int(args.batch_size),
                collect_pooling=(mode == "correct"),
            )
            summary = fpr_recall_summary(predictions)
            fixed = fixed_point_summary(predictions, points)
            for row in predictions:
                row["seed"] = int(seed)
                row["mode"] = mode
            predictions_by_seed_mode[seed][mode] = predictions
            if mode == "correct":
                pooling_by_seed[seed] = {
                    "summary": pooling_summary(pooling_rows),
                    "rows": pooling_rows,
                }
            seed_reports.setdefault(seed, {})
            seed_reports[seed].setdefault("modes", {})
            seed_reports[seed]["modes"][mode] = {
                "summary": summary,
                "fixed_points": fixed,
            }
        print(f"seed={seed} gradient probe", flush=True)
        gradients_by_seed[seed] = gradient_probe(
            model,
            dev_examples,
            causal_embeddings["correct"],
            normalizer,
            phase0_config,
            device,
            int(args.batch_size),
            int(args.gradient_probe_batches),
        )
        seed_reports[seed]["checkpoint"] = str(checkpoint_path)
        seed_reports[seed]["checkpoint_sha256"] = sha256_file(checkpoint_path)
        seed_reports[seed]["pooling"] = pooling_by_seed[seed]["summary"]
        seed_reports[seed]["gradient_probe_batch_count"] = len(
            {int(row["batch_index"]) for row in gradients_by_seed[seed]}
        )
        write_csv(output_root / f"gradient_contributions_seed_{seed}.csv", gradients_by_seed[seed])
        write_csv(output_root / f"pooling_probe_seed_{seed}.csv", pooling_by_seed[seed]["rows"])

    divergence: dict[str, Any] = {}
    first_seed, second_seed = frozen["seeds"]
    for mode in CAUSAL_MODES:
        divergence[mode] = seed_divergence(
            predictions_by_seed_mode[first_seed][mode],
            predictions_by_seed_mode[second_seed][mode],
            points,
        )
    write_csv(
        output_root / "seed_divergence.csv",
        [{"mode": mode, **values} for mode, values in sorted(divergence.items())],
    )
    failure = determine_failure_mode(all_metadata, predictions_by_seed_mode, pooling_by_seed, divergence)
    v02_protocol = select_v02_protocol(failure)
    failures = failure_cases(dev_metadata, predictions_by_seed_mode)
    write_csv(output_root / "dev_failure_cases.csv", failures)
    write_csv(
        output_root / "causal_condition_metrics.csv",
        [
            {
                "seed": seed,
                "mode": mode,
                "condition": condition,
                **metrics,
            }
            for seed, report in sorted(seed_reports.items())
            for mode, mode_report in sorted(report["modes"].items())
            for condition, metrics in sorted(mode_report["summary"].get("condition_metrics", {}).items())
        ],
    )
    summary = {
        "schema_version": 1,
        "protocol_id": "XH-202615-V25b-Phase1R",
        "created_at": utc_now(),
        "status": "READ_ONLY_AUDIT_COMPLETE",
        "decision": "PENDING_SUCCESSOR_HOLDOUT_FREEZE",
        "phase1_freeze": {
            "receipt": str(external_root / FREEZE_RECEIPT),
            "receipt_sha256": frozen["freeze_sha256"],
            "completion_receipt": str(external_root / COMPLETION_RECEIPT),
            "completion_receipt_sha256": frozen["completion_sha256"],
            "git_commit": frozen["freeze"]["git"]["commit"],
            "git_branch": frozen["freeze"]["git"]["branch"],
            "old_external_test": "historical_regression_only; not read or re-evaluated by this audit",
        },
        "data_boundary": {
            "recipes_read": [str(external_root / "recipes" / f"{split}.jsonl") for split in ALLOWED_SPLITS],
            "recipe_sha256": recipe_hashes,
            "external_test_read": False,
            "dataset_a_read": False,
            "src_infer_imported": False,
            "new_model_training": False,
            "mixture_waveforms_written": False,
            "submission_threshold_search": False,
        },
        "recipe_counts": {split: len(recipes_by_split[split]) for split in ALLOWED_SPLITS},
        "sample_composition": composition_rows,
        "alignment": {
            "total_rows": len(all_metadata),
            "failure_count": len(alignment_failures),
            "label_tail_drop_count": sum(int(row["label_tail_drop_frames"]) > 0 for row in all_metadata),
            "label_tail_drop_frames_total": sum(int(row["label_tail_drop_frames"]) for row in all_metadata),
            "target_presence_mismatch_count": sum(bool(row["target_presence_mismatch"]) for row in all_metadata),
            "alignment_pass": not alignment_failures,
            "alignment_warning": "400-sample activity framing produces one trailing frame beyond the 512-point STFT frame grid; the extra label frame is truncated before loss computation.",
        },
        "enrollment_assignment": assignment["summary"],
        "seeds": seed_reports,
        "seed_divergence": divergence,
        "failure_attribution": failure,
        "v02_protocol": v02_protocol,
        "failure_case_count": len(failures),
        "artifacts": {
            "label_alignment": str(output_root / "label_alignment.csv"),
            "sample_composition": str(output_root / "sample_composition.csv"),
            "enrollment_assignment": str(output_root / "enrollment_assignment.csv"),
            "causal_condition_metrics": str(output_root / "causal_condition_metrics.csv"),
            "seed_divergence": str(output_root / "seed_divergence.csv"),
            "dev_failure_cases": str(output_root / "dev_failure_cases.csv"),
        },
    }
    write_json(output_root / "phase1r_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
