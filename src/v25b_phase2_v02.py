"""Train and validate the frozen V25b pVAD v0.1c/v0.2 protocol.

The module is deliberately independent from ``src.infer`` and from the
competition submission path.  Training reads only external train/dev recipes.
Successor audio is read only by the evaluation commands and only after the
recipe-freeze receipt has been created by :mod:`src.v25b_phase2_prepare`.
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
from sklearn.metrics import roc_auc_score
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


DEFAULT_CONFIG = Path("configs/v25b_phase2_v02_experiment.json")
DEFAULT_PHASE0_CONFIG = Path("configs/v25b_phase0_experiment.json")
DEFAULT_EXTERNAL_ROOT = Path(r"D:\XH-202615_V25b_external_data\phase1")
DEFAULT_PHASE2_ROOT = Path(r"D:\XH-202615_V25b_external_data\phase2_v02")
DEFAULT_SUCCESSOR_ROOT = Path(r"D:\XH-202615_V25b_successor_holdout")
FPR_POINTS = (0.001, 0.005, 0.01)
VARIANTS = ("v0.1c", "v0.2")
SEEDS = (20260808, 20260809)
ALLOWED_EXTERNAL_SPLITS = ("train", "dev")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def stable_int(*parts: object) -> int:
    payload = ":".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big", signed=False)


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
    if value.lower().startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    return torch.device(value)


def safe_external_path(path: str | Path) -> Path:
    resolved = Path(path).resolve()
    forbidden = {"dataseta", "dataset a", "dataset_a"}
    if any(part.lower() in forbidden for part in resolved.parts):
        raise RuntimeError(f"Dataset A path is forbidden: {resolved}")
    return resolved


def embedding_key(recipe: dict[str, Any]) -> str:
    enrollment = recipe["enrollment"]
    return f"{enrollment['dataset_id']}::{enrollment['path']}"


def speaker_id(payload: dict[str, Any] | None) -> str | None:
    if payload is None:
        return None
    return str(payload.get("speaker_id"))


def target_present_semantic(recipe: dict[str, Any]) -> bool:
    if "semantic_target_present" in recipe:
        return bool(recipe["semantic_target_present"])
    return recipe.get("target") is not None


def load_embedding_store(path: str | Path) -> dict[str, np.ndarray]:
    payload = read_json(path)
    arrays = np.load(Path(path).with_suffix(".npz"), allow_pickle=False)
    output: dict[str, np.ndarray] = {}
    for key, index in payload["key_to_index"].items():
        vector = np.asarray(arrays[f"embedding_{index}"], dtype=np.float32).reshape(-1)
        if vector.size != 192 or not np.isfinite(vector).all():
            raise ValueError(f"invalid CAM++ embedding for {key}")
        norm = float(np.linalg.norm(vector))
        if norm < 1e-6:
            raise ValueError(f"zero CAM++ embedding for {key}")
        output[str(key)] = vector / norm
    return output


def load_config(config_path: Path) -> dict[str, Any]:
    config = read_json(config_path)
    if config.get("protocol_id") != "XH-202615-V25b-Phase2-v0.2":
        raise RuntimeError("unexpected Phase 2 config protocol")
    if tuple(int(seed) for seed in config.get("seeds", [])) != SEEDS:
        raise RuntimeError("Phase 2 seeds are not the two frozen seeds")
    if tuple(config.get("operating_points", [])) != ("strict", "balanced", "recall"):
        raise RuntimeError("Phase 2 operating points drifted")
    variants = config.get("variants", {})
    if set(variants) != set(VARIANTS):
        raise RuntimeError("Phase 2 variant set drifted")
    v02 = variants["v0.2"]
    if v02["pooling"]["top_k_ratio"] != 0.25 or v02["pooling"]["temperature"] != 0.5:
        raise RuntimeError("v0.2 pooling parameters drifted")
    if v02["enrollment_swap"]["margin"] != 0.2 or v02["enrollment_swap"]["loss_weight"] != 0.25:
        raise RuntimeError("v0.2 enrollment-swap parameters drifted")
    if int(config["label_patch"]["expected_count"]) != 57:
        raise RuntimeError("Phase 2 label patch count drifted")
    return config


def load_patch_manifest(path: Path, config: dict[str, Any]) -> tuple[dict[str, Any], set[str]]:
    payload = read_json(path)
    if payload.get("status") != "FROZEN_57_ROW_PATCH":
        raise RuntimeError("label patch manifest is not frozen")
    rows = payload.get("rows", [])
    expected = int(config["label_patch"]["expected_count"])
    if int(payload.get("patch_count", -1)) != expected or len(rows) != expected:
        raise RuntimeError(f"expected {expected} label patches")
    ids = {str(row["recipe_id"]) for row in rows}
    if len(ids) != expected:
        raise RuntimeError("label patch recipe IDs are not unique")
    for row in rows:
        if not row.get("patched_target_present") or row.get("frame_labels_unchanged") is not True:
            raise RuntimeError(f"invalid label patch row: {row.get('recipe_id')}")
    source_csv = Path(payload["source"]["audit_csv"])
    if not source_csv.is_file() or sha256_file(source_csv) != config["label_patch"]["source_alignment_sha256"]:
        raise RuntimeError("label patch source alignment hash mismatch")
    if payload["source"]["audit_csv_sha256"] != config["label_patch"]["source_alignment_sha256"]:
        raise RuntimeError("label patch manifest source hash mismatch")
    return payload, ids


def load_external_context(
    config_path: Path,
    phase0_config_path: Path,
    external_root: Path,
) -> dict[str, Any]:
    config = load_config(config_path)
    phase0_config = read_json(phase0_config_path)
    external_root = safe_external_path(external_root)
    frozen = config["frozen_inputs"]
    train_path = external_root / "recipes" / "train.jsonl"
    dev_path = external_root / "recipes" / "dev.jsonl"
    for path, split in ((train_path, "train"), (dev_path, "dev")):
        if not path.is_file():
            raise FileNotFoundError(path)
        if any(json.loads(line).get("split") != split for line in path.read_text(encoding="utf-8").splitlines() if line.strip()):
            raise RuntimeError(f"recipe split mismatch: {path}")
    if sha256_file(train_path) != frozen["train_recipe_sha256"]:
        raise RuntimeError("train recipe hash drifted")
    if sha256_file(dev_path) != frozen["dev_recipe_sha256"]:
        raise RuntimeError("dev recipe hash drifted")
    normalizer_path = external_root / "normalizer_train_only.json"
    embedding_path = external_root / "campp_enrollment_embeddings.json"
    if sha256_file(normalizer_path) != frozen["normalizer_sha256"]:
        raise RuntimeError("train-only normalizer hash drifted")
    if sha256_file(embedding_path) != frozen["campp_embedding_manifest_sha256"]:
        raise RuntimeError("CAM++ embedding manifest hash drifted")
    patch_path = Path(config["label_patch"]["manifest"])
    patch_payload, patch_ids = load_patch_manifest(patch_path, config)
    completion_path = external_root.parent / "phase1r" / "phase1r_completion_receipt.json"
    if sha256_file(completion_path) != frozen["phase1r_completion_receipt_sha256"]:
        raise RuntimeError("Phase 1R completion receipt hash drifted")
    completion = read_json(completion_path)
    if completion.get("decision") != "GO_TO_V25B_V02_TRAINING":
        raise RuntimeError("Phase 1R did not authorize v0.2 training")
    cache_path = Path(frozen["phase1r_cache"])
    if not cache_path.is_file():
        raise FileNotFoundError(cache_path)
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    expected_hashes = {"train": frozen["train_recipe_sha256"], "dev": frozen["dev_recipe_sha256"]}
    if cache.get("recipe_sha256") != expected_hashes or cache.get("mixture_waveforms_written") is not False:
        raise RuntimeError("Phase 1R train/dev cache is not the frozen cache")
    recipes = {
        "train": read_recipes(train_path),
        "dev": read_recipes(dev_path),
    }
    examples = cache.get("examples", {})
    if set(examples) < set(ALLOWED_EXTERNAL_SPLITS):
        raise RuntimeError("Phase 1R cache does not contain train/dev examples")
    for split in ALLOWED_EXTERNAL_SPLITS:
        if len(recipes[split]) != len(examples[split]):
            raise RuntimeError(f"cache/recipe count mismatch for {split}")
        for recipe, example in zip(recipes[split], examples[split], strict=True):
            if str(recipe["recipe_id"]) != str(example["recipe"]["recipe_id"]):
                raise RuntimeError(f"cache recipe order mismatch: {recipe['recipe_id']}")
            expected = target_present_semantic(recipe)
            cached = bool(float(example["target_present"].item()) > 0.5)
            if cached != expected and str(recipe["recipe_id"]) not in patch_ids:
                raise RuntimeError(f"unpatched semantic mismatch: {recipe['recipe_id']}")
            if str(recipe["recipe_id"]) in patch_ids and (not expected or cached):
                raise RuntimeError(f"patch row does not match original cache: {recipe['recipe_id']}")
    return {
        "config": config,
        "phase0_config": phase0_config,
        "config_path": config_path,
        "phase0_config_path": phase0_config_path,
        "external_root": external_root,
        "phase2_root": external_root.parent / "phase2_v02",
        "normalizer": read_json(normalizer_path),
        "embedding_path": embedding_path,
        "embeddings": load_embedding_store(embedding_path),
        "recipes": recipes,
        "examples": {split: examples[split] for split in ALLOWED_EXTERNAL_SPLITS},
        "patch_payload": patch_payload,
        "patch_ids": patch_ids,
        "cache_path": cache_path,
        "completion_path": completion_path,
    }


def _speaker_for_embedding_key(key: str, recipes: Iterable[dict[str, Any]]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for recipe in recipes:
        mapping[embedding_key(recipe)] = str(recipe["enrollment"]["speaker_id"])
    return mapping


def build_swap_assignments(
    recipes: list[dict[str, Any]],
    embeddings: dict[str, np.ndarray],
    seed_label: str,
) -> tuple[list[dict[str, Any]], dict[str, tuple[np.ndarray, bool]]]:
    key_to_speaker = _speaker_for_embedding_key(recipes, recipes)
    keys = sorted(key for key in key_to_speaker if key in embeddings)
    if not keys:
        raise RuntimeError("no train/dev enrollment embeddings for swap assignment")
    rows: list[dict[str, Any]] = []
    lookup: dict[str, tuple[np.ndarray, bool]] = {}
    for recipe in recipes:
        recipe_id = str(recipe["recipe_id"])
        correct_key = embedding_key(recipe)
        if correct_key not in embeddings:
            raise RuntimeError(f"missing embedding for {recipe_id}")
        target_speaker = speaker_id(recipe.get("target"))
        candidates = [key for key in keys if key_to_speaker[key] != target_speaker]
        valid = target_present_semantic(recipe) and bool(candidates)
        if valid:
            wrong_key = candidates[stable_int(seed_label, recipe_id) % len(candidates)]
            vector = embeddings[wrong_key]
        else:
            wrong_key = correct_key
            vector = np.zeros(192, dtype=np.float32)
        lookup[recipe_id] = (np.asarray(vector, dtype=np.float32), bool(valid))
        rows.append(
            {
                "recipe_id": recipe_id,
                "correct_key": correct_key,
                "wrong_key": wrong_key,
                "correct_speaker": key_to_speaker[correct_key],
                "target_speaker": target_speaker,
                "wrong_differs_from_target": bool(valid and key_to_speaker[wrong_key] != target_speaker),
                "swap_loss_enabled": bool(valid),
            }
        )
    if any(row["swap_loss_enabled"] and not row["wrong_differs_from_target"] for row in rows):
        raise RuntimeError("invalid same-speaker swap assignment")
    return rows, lookup


def write_immutable_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    lines = [json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n" for row in rows]
    digest = hashlib.sha256("".join(lines).encode("utf-8")).hexdigest().upper()
    if path.is_file():
        existing_digest = sha256_file(path)
        if existing_digest != digest:
            raise RuntimeError(f"frozen assignment drifted: {path}")
        return digest
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines), encoding="utf-8", newline="\n")
    return digest


def prepare_training_freeze(context: dict[str, Any]) -> dict[str, Any]:
    phase2_root = context["phase2_root"]
    phase2_root.mkdir(parents=True, exist_ok=True)
    all_recipes = context["recipes"]["train"] + context["recipes"]["dev"]
    rows, lookup = build_swap_assignments(
        all_recipes,
        context["embeddings"],
        context["config"]["variants"]["v0.2"]["enrollment_swap"]["swap_assignment_seed"],
    )
    assignment_path = phase2_root / "train_dev_swap_assignment.jsonl"
    assignment_sha256 = write_immutable_jsonl(assignment_path, rows)
    valid_count = sum(bool(row["swap_loss_enabled"]) for row in rows)
    receipt = {
        "schema_version": 1,
        "protocol_id": "XH-202615-V25b-Phase2-v0.2",
        "artifact_type": "phase2_training_freeze",
        "status": "FROZEN_BEFORE_TRAINING",
        "created_at": utc_now(),
        "model_loaded": False,
        "dataset_a_accessed": False,
        "old_external_test_read": False,
        "src_infer_imported": False,
        "run_final_modified": False,
        "variants": list(VARIANTS),
        "seeds": list(SEEDS),
        "external_recipe_counts": {split: len(context["recipes"][split]) for split in ALLOWED_EXTERNAL_SPLITS},
        "label_patch_count": len(context["patch_ids"]),
        "swap_assignment": {
            "path": str(assignment_path),
            "sha256": assignment_sha256,
            "row_count": len(rows),
            "enabled_count": valid_count,
            "seed": context["config"]["variants"]["v0.2"]["enrollment_swap"]["swap_assignment_seed"],
        },
        "config_sha256": sha256_file(context["config_path"]),
        "phase0_config_sha256": sha256_file(context["phase0_config_path"]),
        "patch_manifest_sha256": sha256_file(Path(context["config"]["label_patch"]["manifest"])),
        "train_recipe_sha256": context["config"]["frozen_inputs"]["train_recipe_sha256"],
        "dev_recipe_sha256": context["config"]["frozen_inputs"]["dev_recipe_sha256"],
        "normalizer_sha256": context["config"]["frozen_inputs"]["normalizer_sha256"],
        "campp_embedding_manifest_sha256": context["config"]["frozen_inputs"]["campp_embedding_manifest_sha256"],
    }
    receipt_path = phase2_root / "phase2_training_freeze_receipt.json"
    if receipt_path.is_file():
        old = read_json(receipt_path)
        if old.get("swap_assignment", {}).get("sha256") != assignment_sha256:
            raise RuntimeError("phase2 training freeze receipt differs")
    write_json(receipt_path, receipt)
    return {"receipt": receipt, "lookup": lookup, "assignment_rows": rows}


class Phase2Dataset(Dataset):
    def __init__(
        self,
        examples: list[dict[str, Any]],
        recipes: list[dict[str, Any]],
        embeddings: dict[str, np.ndarray],
        swap_lookup: dict[str, tuple[np.ndarray, bool]],
    ) -> None:
        if len(examples) != len(recipes):
            raise ValueError("Phase2 examples and recipes have different lengths")
        self.examples = examples
        self.recipes = recipes
        self.embeddings = embeddings
        self.swap_lookup = swap_lookup

    def __len__(self) -> int:
        return len(self.recipes)

    def __getitem__(self, index: int) -> dict[str, Any]:
        recipe = self.recipes[index]
        cached = self.examples[index]
        recipe_id = str(recipe["recipe_id"])
        if str(cached["recipe"]["recipe_id"]) != recipe_id:
            raise RuntimeError(f"cached recipe mismatch: {recipe_id}")
        key = embedding_key(recipe)
        vector = self.embeddings.get(key)
        if vector is None:
            raise KeyError(f"missing embedding: {key}")
        swap_vector, swap_valid = self.swap_lookup[recipe_id]
        item = {
            "features": cached["features"],
            "labels": cached["labels"],
            "target_present": torch.tensor(float(target_present_semantic(recipe)), dtype=torch.float32),
            "recipe": recipe,
            "enrollment": cached.get("enrollment"),
            "embedding": torch.from_numpy(np.asarray(vector, dtype=np.float32)),
            "swap_embedding": torch.from_numpy(np.asarray(swap_vector, dtype=np.float32)),
            "swap_valid": bool(swap_valid),
        }
        return item


def collate_phase2(examples: list[dict[str, Any]]) -> dict[str, Any]:
    batch = collate_examples(examples)
    batch["embeddings"] = torch.stack([example["embedding"] for example in examples], dim=0)
    batch["swap_embeddings"] = torch.stack([example["swap_embedding"] for example in examples], dim=0)
    batch["swap_valid"] = torch.tensor([example["swap_valid"] for example in examples], dtype=torch.bool)
    return batch


def make_loader(
    examples: list[dict[str, Any]],
    recipes: list[dict[str, Any]],
    embeddings: dict[str, np.ndarray],
    swap_lookup: dict[str, tuple[np.ndarray, bool]],
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    dataset = Phase2Dataset(examples, recipes, embeddings, swap_lookup)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        collate_fn=collate_phase2,
        generator=torch.Generator().manual_seed(seed),
    )


def move_batch(batch: dict[str, Any], device: torch.device, normalizer: dict[str, Any]) -> dict[str, Any]:
    output = dict(batch)
    output["features"] = normalize_features(batch["features"].to(device), normalizer)
    output["labels"] = batch["labels"].to(device)
    output["mask"] = batch["mask"].to(device)
    output["target_present"] = batch["target_present"].to(device)
    output["embeddings"] = batch["embeddings"].to(device)
    output["swap_embeddings"] = batch["swap_embeddings"].to(device)
    output["swap_valid"] = batch["swap_valid"].to(device)
    return output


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


def base_losses(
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
    temporal_loss = (
        F.mse_loss(probabilities[:, 1:][valid], probabilities[:, :-1][valid])
        if bool(valid.any())
        else logits.sum() * 0.0
    )
    lengths = mask.sum(dim=1).clamp_min(1).to(probabilities.dtype)
    frame_target_mean = (probabilities * mask).sum(dim=1) / lengths
    consistency_loss = F.mse_loss(torch.sigmoid(output["target_present_logit"]), frame_target_mean)
    weights = phase0_config["loss"]
    base_total = (
        frame_loss
        + float(weights["target_present_weight"]) * utterance_loss
        + float(weights["temporal_smoothness_weight"]) * temporal_loss
        + float(weights["enrollment_consistency_weight"]) * consistency_loss
    )
    return {
        "base_total": base_total,
        "frame": frame_loss,
        "utterance": utterance_loss,
        "temporal": temporal_loss,
        "consistency": consistency_loss,
    }


def enrollment_swap_loss(
    correct_output: dict[str, torch.Tensor],
    swapped_output: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    margin: float,
) -> torch.Tensor:
    valid = batch["swap_valid"] & (batch["target_present"] > 0.5)
    if not bool(valid.any()):
        return correct_output["target_present_logit"].sum() * 0.0
    difference = correct_output["target_present_logit"] - swapped_output["target_present_logit"]
    return F.relu(float(margin) - difference[valid]).mean()


def variant_forward(
    model: nn.Module,
    variant: str,
    features: torch.Tensor,
    embeddings: torch.Tensor,
    mask: torch.Tensor,
) -> dict[str, torch.Tensor]:
    if variant == "v0.2":
        return model(features, embeddings, mask)
    if variant == "v0.1c":
        return model(features, embeddings)
    raise ValueError(f"unknown Phase2 variant: {variant}")


def total_losses(
    model: nn.Module,
    variant: str,
    batch: dict[str, torch.Tensor],
    phase0_config: dict[str, Any],
    v02_config: dict[str, Any],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    correct = variant_forward(model, variant, batch["features"], batch["embeddings"], batch["mask"])
    losses = base_losses(correct, batch, phase0_config)
    swap = correct["target_present_logit"].sum() * 0.0
    if variant == "v0.2":
        swapped = variant_forward(model, variant, batch["features"], batch["swap_embeddings"], batch["mask"])
        swap = enrollment_swap_loss(
            correct,
            swapped,
            batch,
            float(v02_config["enrollment_swap"]["margin"]),
        )
    losses["swap"] = swap
    losses["total"] = losses["base_total"] + float(v02_config["enrollment_swap"]["loss_weight"]) * swap
    return losses, correct


def run_epoch(
    model: nn.Module,
    variant: str,
    loader: DataLoader,
    device: torch.device,
    normalizer: dict[str, Any],
    phase0_config: dict[str, Any],
    variant_config: dict[str, Any],
    optimizer: torch.optim.Optimizer | None,
    feature_dropout: float,
    gradient_clip_norm: float,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    totals = {"total": 0.0, "base_total": 0.0, "frame": 0.0, "utterance": 0.0, "temporal": 0.0, "consistency": 0.0, "swap": 0.0}
    batches = 0
    for raw_batch in loader:
        batch = move_batch(raw_batch, device, normalizer)
        if training and feature_dropout > 0.0:
            batch["features"] = F.dropout(batch["features"], p=feature_dropout, training=True)
        with torch.set_grad_enabled(training):
            losses, _ = total_losses(model, variant, batch, phase0_config, variant_config)
            if not bool(torch.isfinite(losses["total"])):
                raise FloatingPointError(f"non-finite loss in {variant}")
            if training:
                optimizer.zero_grad(set_to_none=True)
                losses["total"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
                if not all(
                    parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
                    for parameter in model.parameters()
                ):
                    raise FloatingPointError(f"non-finite gradient in {variant}")
                optimizer.step()
        for key in totals:
            totals[key] += float(losses[key].detach().cpu().item())
        batches += 1
    if batches == 0:
        raise RuntimeError("empty Phase2 data loader")
    return {key: value / batches for key, value in totals.items()}


def model_for_variant(variant: str, config: dict[str, Any]) -> nn.Module:
    if variant == "v0.1c":
        pooling = "mean_unmasked"
        top_k_ratio = 0.25
        temperature = 0.5
    else:
        pooling = "masked_topk_normalized_logsumexp"
        pooling_config = config["variants"][variant]["pooling"]
        top_k_ratio = float(pooling_config["top_k_ratio"])
        temperature = float(pooling_config["temperature"])
    model = build_torch_module(
        PVADArchitecture(),
        pooling=pooling,
        top_k_ratio=top_k_ratio,
        temperature=temperature,
    )
    if sum(parameter.numel() for parameter in model.parameters()) != expected_parameter_count():
        raise AssertionError("Phase2 parameter count drifted")
    return model


def sha256_json(path: Path) -> str:
    return sha256_file(path)


def train_one_variant_seed(
    context: dict[str, Any],
    variant: str,
    seed: int,
    device: torch.device,
    output_root: Path,
) -> dict[str, Any]:
    variant_root = output_root / "training" / variant / f"seed_{seed}"
    checkpoint_path = variant_root / f"pvad_{variant.replace('.', '_')}.pt"
    if checkpoint_path.exists() or (variant_root / "training_summary.json").exists():
        raise RuntimeError(f"refusing to overwrite existing Phase2 training output: {variant_root}")
    settings = context["config"]["training"]
    phase0_config = context["phase0_config"]
    variant_config = context["config"]["variants"][variant]
    train_examples = context["examples"]["train"]
    dev_examples = context["examples"]["dev"]
    train_recipes = context["recipes"]["train"]
    dev_recipes = context["recipes"]["dev"]
    all_recipes = train_recipes + dev_recipes
    _, lookup = build_swap_assignments(
        all_recipes,
        context["embeddings"],
        context["config"]["variants"]["v0.2"]["enrollment_swap"]["swap_assignment_seed"],
    )
    train_lookup = {str(recipe["recipe_id"]): lookup[str(recipe["recipe_id"])] for recipe in train_recipes}
    dev_lookup = {str(recipe["recipe_id"]): lookup[str(recipe["recipe_id"])] for recipe in dev_recipes}
    best_state: dict[str, torch.Tensor] | None = None
    best_dev = float("inf")
    curves: list[dict[str, Any]] = []
    adaptive_used = False
    gap_violation = True
    attempt = 0
    max_attempts = int(settings.get("max_regularization_attempts", 2))
    while gap_violation and attempt < max_attempts:
        attempt += 1
        set_seed(seed)
        model = model_for_variant(variant, context["config"]).to(device)
        weight_decay = float(settings["adaptive_weight_decay"] if adaptive_used else settings["weight_decay"])
        feature_dropout = float(settings["adaptive_feature_dropout"] if adaptive_used else settings["feature_dropout"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(settings["learning_rate"]), weight_decay=weight_decay)
        train_loader = make_loader(
            train_examples,
            train_recipes,
            context["embeddings"],
            train_lookup,
            int(settings["batch_size"]),
            True,
            seed,
        )
        dev_loader = make_loader(
            dev_examples,
            dev_recipes,
            context["embeddings"],
            dev_lookup,
            int(settings["batch_size"]),
            False,
            seed,
        )
        curves = []
        best_state = None
        best_dev = float("inf")
        gap_violation = False
        for epoch in range(1, int(settings["epochs"]) + 1):
            train_loss = run_epoch(
                model,
                variant,
                train_loader,
                device,
                context["normalizer"],
                phase0_config,
                variant_config,
                optimizer,
                feature_dropout,
                float(settings["gradient_clip_norm"]),
            )
            dev_loss = run_epoch(
                model,
                variant,
                dev_loader,
                device,
                context["normalizer"],
                phase0_config,
                variant_config,
                None,
                0.0,
                float(settings["gradient_clip_norm"]),
            )
            gap = dev_loss["total"] - train_loss["total"]
            row = {
                "variant": variant,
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
                f"variant={variant} seed={seed} attempt={attempt} epoch={epoch} "
                f"train={train_loss['total']:.6f} dev={dev_loss['total']:.6f} gap={gap:.6f}",
                flush=True,
            )
            if dev_loss["total"] < best_dev:
                best_dev = dev_loss["total"]
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            if gap > float(settings["loss_gap_max"]):
                gap_violation = True
                break
        if gap_violation and not adaptive_used:
            adaptive_used = True
    if gap_violation or best_state is None:
        raise RuntimeError(f"{variant} seed={seed} exceeded loss-gap gate")
    variant_root.mkdir(parents=True, exist_ok=True)
    curve_path = variant_root / "training_curve.csv"
    with curve_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(curves[0]))
        writer.writeheader()
        writer.writerows(curves)
    checkpoint = {
        "schema_version": 1,
        "created_at": utc_now(),
        "protocol_id": "XH-202615-V25b-Phase2-v0.2",
        "variant": variant,
        "seed": seed,
        "architecture_id": "pvad_film_depthwise_tcn_v0_1",
        "parameter_count": expected_parameter_count(),
        "model_state_dict": best_state,
        "normalizer": context["normalizer"],
        "config_sha256": sha256_file(context["config_path"]),
        "phase0_config_sha256": sha256_file(context["phase0_config_path"]),
        "patch_manifest_sha256": sha256_file(Path(context["config"]["label_patch"]["manifest"])),
        "train_recipe_sha256": context["config"]["frozen_inputs"]["train_recipe_sha256"],
        "dev_recipe_sha256": context["config"]["frozen_inputs"]["dev_recipe_sha256"],
        "normalizer_sha256": context["config"]["frozen_inputs"]["normalizer_sha256"],
        "campp_embedding_manifest_sha256": context["config"]["frozen_inputs"]["campp_embedding_manifest_sha256"],
        "curve_sha256": sha256_file(curve_path),
        "adaptive_regularization_used": adaptive_used,
        "loss_gap_max_observed": max(float(row["loss_gap"]) for row in curves),
        "seed_configuration": set_seed(seed),
        "dataset_a_accessed": False,
        "old_external_test_read": False,
    }
    torch.save(checkpoint, checkpoint_path)
    summary = {
        "schema_version": 1,
        "protocol_id": checkpoint["protocol_id"],
        "variant": variant,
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
        "config_sha256": checkpoint["config_sha256"],
        "patch_manifest_sha256": checkpoint["patch_manifest_sha256"],
        "dataset_a_accessed": False,
        "old_external_test_read": False,
    }
    write_json(variant_root / "training_summary.json", summary)
    return summary


def load_cached_context_for_command(
    config_path: Path,
    phase0_config_path: Path,
    external_root: Path,
) -> dict[str, Any]:
    context = load_external_context(config_path, phase0_config_path, external_root)
    freeze = prepare_training_freeze(context)
    context["training_freeze"] = freeze
    return context


def load_checkpoint_model(checkpoint_path: Path, variant: str, config: dict[str, Any], device: torch.device) -> nn.Module:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("variant") != variant or checkpoint.get("parameter_count") != expected_parameter_count():
        raise RuntimeError(f"checkpoint metadata mismatch: {checkpoint_path}")
    model = model_for_variant(variant, config)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device)


class MultiRootAudioStore:
    def __init__(self, roots: list[Path], cache_bytes: int = 512 * 1024 * 1024) -> None:
        self.stores = [AudioStore(root, cache_bytes=cache_bytes) for root in roots]

    def read(self, dataset_id: str, member_path: str) -> np.ndarray:
        for store in self.stores:
            candidate = store.path(dataset_id, member_path)
            if candidate.is_file():
                return store.read(dataset_id, member_path)
        raise FileNotFoundError(f"audio not found in configured roots: {dataset_id}::{member_path}")


def resolve_successor_audio_path(successor_phase2_root: Path, payload: dict[str, Any]) -> Path:
    root = successor_phase2_root / "source_audio" / str(payload["dataset_id"])
    relative = Path(str(payload["path"]).replace("/", "\\"))
    path = (root / relative).resolve()
    expected_root = root.resolve()
    if expected_root != path and expected_root not in path.parents:
        raise RuntimeError(f"successor audio path escapes root: {path}")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def prepare_successor_embeddings(
    config_path: Path,
    successor_root: Path,
    device: str,
) -> dict[str, Any]:
    config = load_config(config_path)
    phase2_root = successor_root / "phase2"
    receipt_path = phase2_root / "successor_recipe_freeze_receipt.json"
    if not receipt_path.is_file():
        raise RuntimeError("successor recipes must be frozen before embedding preparation")
    receipt = read_json(receipt_path)
    if receipt.get("status") != "FROZEN_SUCCESSOR_MIXTURE_RECIPES" or receipt.get("model_access_before_freeze", {}).get("pvad_checkpoint_loaded"):
        raise RuntimeError("successor recipe freeze receipt is invalid")
    recipe_path = Path(receipt["recipes"]["path"])
    recipes = read_recipes(recipe_path)
    recipe_sha256 = sha256_file(recipe_path)
    output_base = phase2_root / "successor_camp_embeddings"
    manifest_path = output_base.with_suffix(".json")
    npz_path = output_base.with_suffix(".npz")
    if manifest_path.is_file() and npz_path.is_file():
        existing = read_json(manifest_path)
        if existing.get("recipe_sha256") != recipe_sha256:
            raise RuntimeError("successor embedding manifest belongs to different recipes")
        return existing
    paths = []
    keys = []
    seen: set[str] = set()
    for recipe in recipes:
        key = embedding_key(recipe)
        if key in seen:
            continue
        seen.add(key)
        keys.append(key)
        paths.append(resolve_successor_audio_path(phase2_root, recipe["enrollment"]))
    scorer = build_batch_speaker_scorer("funasr_campp", device=device)
    output = scorer.embed_many(paths)
    vectors: list[np.ndarray] = []
    key_to_index: dict[str, int] = {}
    for key, path in zip(keys, paths, strict=True):
        vector = output[str(path.resolve())].detach().float().cpu().numpy().reshape(-1)
        if vector.size != 192 or not np.isfinite(vector).all():
            raise RuntimeError(f"invalid successor CAM++ embedding: {key}")
        vector = vector / max(float(np.linalg.norm(vector)), 1e-8)
        key_to_index[key] = len(vectors)
        vectors.append(vector.astype(np.float32))
    np.savez_compressed(npz_path, **{f"embedding_{i}": vector for i, vector in enumerate(vectors)})
    manifest = {
        "schema_version": 1,
        "protocol_id": "XH-202615-V25b-Phase2-v0.2",
        "artifact_type": "successor_camp_embedding_manifest",
        "created_at": utc_now(),
        "recipe_path": str(recipe_path),
        "recipe_sha256": recipe_sha256,
        "backend": "funasr_campp",
        "device": device,
        "model_id": "damo/speech_campplus_sv_zh-cn_16k-common",
        "embedding_dim": 192,
        "key_to_index": key_to_index,
        "embedding_npz": str(npz_path),
        "embedding_npz_sha256": sha256_file(npz_path),
        "batch_details": getattr(scorer, "last_batch_details", {}),
        "pvad_checkpoint_loaded_before_recipe_freeze": False,
        "dataset_a_accessed": False,
    }
    write_json(manifest_path, manifest)
    return manifest


def load_successor_embedding_store(path: Path) -> dict[str, np.ndarray]:
    return load_embedding_store(path)


def build_mode_embeddings(
    recipes: list[dict[str, Any]],
    embeddings: dict[str, np.ndarray],
    seed_label: str,
) -> tuple[dict[str, list[np.ndarray]], list[dict[str, Any]]]:
    keys = sorted({embedding_key(recipe) for recipe in recipes})
    key_to_speaker = {embedding_key(recipe): str(recipe["enrollment"]["speaker_id"]) for recipe in recipes}
    missing = [key for key in keys if key not in embeddings]
    if missing:
        raise RuntimeError(f"missing mode embedding: {missing[:3]}")
    permutation = np.random.default_rng(stable_int(seed_label, "random-permutation") % (2**32 - 1)).permutation(len(keys))
    modes: dict[str, list[np.ndarray]] = {"correct": [], "wrong": [], "random_exchange": [], "zero": []}
    assignments: list[dict[str, Any]] = []
    for index, recipe in enumerate(recipes):
        correct_key = embedding_key(recipe)
        correct_speaker = key_to_speaker[correct_key]
        candidates = [key for key in keys if key_to_speaker[key] != correct_speaker]
        if not candidates:
            raise RuntimeError("cannot build different-speaker enrollment")
        wrong_key = candidates[index % len(candidates)]
        random_key = keys[int(permutation[index % len(keys)])]
        modes["correct"].append(np.asarray(embeddings[correct_key], dtype=np.float32))
        modes["wrong"].append(np.asarray(embeddings[wrong_key], dtype=np.float32))
        modes["random_exchange"].append(np.asarray(embeddings[random_key], dtype=np.float32))
        modes["zero"].append(np.zeros(192, dtype=np.float32))
        target_speaker = speaker_id(recipe.get("target"))
        assignments.append(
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
    return modes, assignments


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


def make_eval_batch(
    examples: list[dict[str, Any]],
    recipes: list[dict[str, Any]],
    embeddings: list[np.ndarray],
) -> dict[str, Any]:
    enriched: list[dict[str, Any]] = []
    for example, recipe, embedding in zip(examples, recipes, embeddings, strict=True):
        item = {
            "features": example["features"],
            "labels": example["labels"],
            "target_present": torch.tensor(float(target_present_semantic(recipe)), dtype=torch.float32),
            "recipe": recipe,
            "enrollment": example.get("enrollment"),
            "embedding": torch.from_numpy(np.asarray(embedding, dtype=np.float32)),
            "swap_embedding": torch.zeros(192, dtype=torch.float32),
            "swap_valid": False,
        }
        enriched.append(item)
    return collate_phase2(enriched)


def prediction_rows(
    model: nn.Module,
    variant: str,
    examples: list[dict[str, Any]],
    recipes: list[dict[str, Any]],
    embeddings: list[np.ndarray],
    normalizer: dict[str, Any],
    device: torch.device,
    batch_size: int,
    measure_latency: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    model.eval()
    rows: list[dict[str, Any]] = []
    latencies: list[float] = []
    if device.type == "cuda" and measure_latency:
        torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for start in range(0, len(examples), batch_size):
            end = min(len(examples), start + batch_size)
            batch = move_batch(make_eval_batch(examples[start:end], recipes[start:end], embeddings[start:end]), device, normalizer)
            t0 = time.perf_counter()
            output = variant_forward(model, variant, batch["features"], batch["embeddings"], batch["mask"])
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            if measure_latency:
                latencies.extend([(time.perf_counter() - t0) * 1000.0 / max(1, end - start)] * (end - start))
            frame_prob = torch.softmax(output["frame_logits"], dim=-1).detach().cpu().numpy()
            target_present_prob = torch.sigmoid(output["target_present_logit"]).detach().cpu().numpy()
            masks = batch["mask"].detach().cpu().numpy()
            for local, recipe in enumerate(recipes[start:end]):
                length = int(np.sum(masks[local]))
                values = frame_prob[local, :length]
                target_prob = values[:, TARGET_CLASS] if values.size else np.zeros(0, dtype=np.float32)
                active = target_prob >= 0.5
                longest = 0
                current = 0
                for flag in active.tolist():
                    current = current + 1 if flag else 0
                    longest = max(longest, current)
                margin = float(np.mean(target_prob - np.max(values[:, 1:], axis=1))) if values.size else 0.0
                rows.append(
                    {
                        "recipe_id": str(recipe["recipe_id"]),
                        "condition": str(recipe["condition"]),
                        "target_present": int(target_present_semantic(recipe)),
                        "target_present_prob": float(target_present_prob[local]),
                        "target_active_ratio": float(np.mean(active)) if active.size else 0.0,
                        "longest_target_run_ms": float(longest * 10.0),
                        "posterior_margin": margin,
                        "sir_bucket": sir_bucket(recipe),
                        "overlap_bucket": overlap_bucket(recipe),
                        "target_speaker": speaker_id(recipe.get("target")) or speaker_id(recipe.get("enrollment")),
                        "enrollment_speaker": speaker_id(recipe.get("enrollment")),
                    }
                )
    runtime = {
        "sample_count": len(rows),
        "batch_size": batch_size,
        "mean_batch_latency_ms": float(statistics.mean(latencies)) if latencies else None,
        "p95_batch_latency_ms": float(np.quantile(latencies, 0.95)) if latencies else None,
        "cuda_peak_allocated_mb": (
            torch.cuda.max_memory_allocated(device) / (1024 * 1024)
            if device.type == "cuda" and measure_latency
            else None
        ),
        "cuda_peak_reserved_mb": (
            torch.cuda.max_memory_reserved(device) / (1024 * 1024)
            if device.type == "cuda" and measure_latency
            else None
        ),
    }
    try:
        import psutil

        runtime["rss_mb_after"] = psutil.Process().memory_info().rss / (1024 * 1024)
    except Exception:
        runtime["rss_mb_after"] = None
    return rows, runtime


def accepts(row: dict[str, Any], point: dict[str, Any]) -> bool:
    return bool(
        float(row["target_present_prob"]) >= float(point["target_present_threshold"])
        and float(row["target_active_ratio"]) >= float(point["target_active_ratio_threshold"])
        and float(row["longest_target_run_ms"]) >= float(point["longest_target_run_ms_threshold"])
        and float(row["posterior_margin"]) >= float(point["posterior_margin_threshold"])
    )


def fixed_point_summary(rows: list[dict[str, Any]], points: dict[str, dict[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    y = np.asarray([int(row["target_present"]) for row in rows], dtype=np.int64)
    for name, point in points.items():
        accepted = np.asarray([accepts(row, point) for row in rows], dtype=bool)
        positives = y == 1
        negatives = y == 0
        target_only = np.asarray([row["condition"] == "target_only" for row in rows], dtype=bool) & positives
        accepted_rows = int(np.sum(accepted))
        output[name] = {
            "point": point,
            "accepted": accepted_rows,
            "rejected": int(len(rows) - accepted_rows),
            "precision": float(np.mean(y[accepted] == 1)) if accepted.any() else 0.0,
            "false_positive_rate": float(np.mean(accepted[negatives])) if negatives.any() else 0.0,
            "target_only_decision_recall": float(np.mean(accepted[target_only])) if target_only.any() else 0.0,
            "positive_decision_recall": float(np.mean(accepted[positives])) if positives.any() else 0.0,
            "negative_accept_count": int(np.sum(accepted & negatives)),
        }
    return output


def fpr_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    y = np.asarray([int(row["target_present"]) for row in rows], dtype=np.int64)
    scores = np.asarray([float(row["target_present_prob"]) for row in rows], dtype=np.float64)
    positives = y == 1
    negatives = y == 0
    result: dict[str, Any] = {
        "count": len(rows),
        "positive_count": int(np.sum(positives)),
        "negative_count": int(np.sum(negatives)),
        "positive_score_median": float(np.median(scores[positives])) if positives.any() else None,
        "negative_score_median": float(np.median(scores[negatives])) if negatives.any() else None,
    }
    try:
        result["auroc"] = float(roc_auc_score(y, scores))
    except ValueError:
        result["auroc"] = None
    thresholds: dict[float, float] = {}
    for target_fpr in FPR_POINTS:
        threshold = float(np.quantile(scores[negatives], 1.0 - target_fpr)) if negatives.any() else 1.0
        thresholds[target_fpr] = threshold
        accepted = scores >= threshold
        result[f"fpr_{target_fpr:g}"] = {
            "requested_fpr": target_fpr,
            "threshold": threshold,
            "actual_fpr": float(np.mean(accepted[negatives])) if negatives.any() else 0.0,
            "recall": float(np.mean(accepted[positives])) if positives.any() else 0.0,
        }
    sir_mask = np.asarray(
        [row["sir_bucket"] != "not_applicable" and row["sir_bucket"] in {"(-inf,-5]", "(-5,0]"} for row in rows],
        dtype=bool,
    ) & positives
    threshold = thresholds[0.01]
    result["sir_le_0db_recall_at_1pct_fpr"] = (
        float(np.mean((scores >= threshold)[sir_mask])) if sir_mask.any() else 0.0
    )
    condition_metrics: dict[str, Any] = {}
    for condition in sorted({str(row["condition"]) for row in rows}):
        subset = [row for row in rows if row["condition"] == condition]
        subset_y = np.asarray([int(row["target_present"]) for row in subset], dtype=np.int64)
        subset_scores = np.asarray([float(row["target_present_prob"]) for row in subset], dtype=np.float64)
        condition_metrics[condition] = {
            "count": len(subset),
            "positive_count": int(np.sum(subset_y == 1)),
            "negative_count": int(np.sum(subset_y == 0)),
            "at_0.001_accept_rate": float(np.mean(subset_scores >= thresholds[0.001])),
            "at_0.005_accept_rate": float(np.mean(subset_scores >= thresholds[0.005])),
            "at_0.01_accept_rate": float(np.mean(subset_scores >= thresholds[0.01])),
        }
    result["condition_metrics"] = condition_metrics
    for group_name, key in (("sir", "sir_bucket"), ("overlap", "overlap_bucket")):
        grouped: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            grouped.setdefault(str(row[key]), []).append(row)
        buckets: dict[str, Any] = {}
        for bucket, subset in sorted(grouped.items()):
            subset_y = np.asarray([int(row["target_present"]) for row in subset], dtype=np.int64)
            subset_scores = np.asarray([float(row["target_present_prob"]) for row in subset], dtype=np.float64)
            bucket_result: dict[str, Any] = {"count": len(subset)}
            for target_fpr in FPR_POINTS:
                positive_bucket = subset_y == 1
                bucket_result[f"at_{target_fpr:g}"] = {
                    "positive_count": int(np.sum(positive_bucket)),
                    "recall": (
                        float(np.mean(subset_scores[positive_bucket] >= thresholds[target_fpr]))
                        if positive_bucket.any()
                        else None
                    ),
                    "accept_rate": float(np.mean(subset_scores >= thresholds[target_fpr])),
                }
            buckets[bucket] = bucket_result
        result[f"{group_name}_buckets"] = buckets
    return result


def calibrate_dev(rows: list[dict[str, Any]], points: dict[str, dict[str, Any]]) -> dict[str, Any]:
    candidates = []
    for name, point in points.items():
        accepted = np.asarray([accepts(row, point) for row in rows], dtype=bool)
        y = np.asarray([int(row["target_present"]) for row in rows], dtype=np.int64)
        precision = float(np.mean(y[accepted] == 1)) if accepted.any() else 0.0
        fixed = fixed_point_summary(rows, {name: point})[name]
        candidates.append({"name": name, "precision": precision, **fixed})
    eligible = [row for row in candidates if row["precision"] >= 0.90]
    selected = max(eligible or candidates, key=lambda row: (row["positive_decision_recall"], row["precision"]))
    return {"selected": selected["name"], "candidates": candidates, "selection_data": "external_dev_only"}


def bootstrap_ci(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "lower_2_5": float(np.quantile(array, 0.025)),
        "median": float(np.quantile(array, 0.50)),
        "upper_97_5": float(np.quantile(array, 0.975)),
    }


def score_gap(correct: list[dict[str, Any]], wrong: list[dict[str, Any]]) -> float:
    if [row["recipe_id"] for row in correct] != [row["recipe_id"] for row in wrong]:
        raise RuntimeError("score gap requires paired recipe order")
    values = [
        float(a["target_present_prob"]) - float(b["target_present_prob"])
        for a, b in zip(correct, wrong, strict=True)
        if int(a["target_present"]) == 1
    ]
    return float(np.median(values)) if values else 0.0


def bootstrap_cluster(
    correct: list[dict[str, Any]],
    wrong: list[dict[str, Any]],
    point: dict[str, Any],
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    groups: dict[str, list[int]] = {}
    for index, row in enumerate(correct):
        groups.setdefault(str(row["enrollment_speaker"]), []).append(index)
    keys = sorted(groups)
    rng = np.random.default_rng(seed)
    metrics: dict[str, list[float]] = {
        "auroc": [],
        "recall_at_1pct_fpr": [],
        "sir_le_0db_recall_at_1pct_fpr": [],
        "correct_minus_wrong_median_gap": [],
        "target_only_decision_recall": [],
    }
    points = {"selected": point}
    for _ in range(replicates):
        sampled_groups = rng.choice(keys, size=len(keys), replace=True)
        indices = [index for key in sampled_groups for index in groups[str(key)]]
        sampled_correct = [correct[index] for index in indices]
        sampled_wrong = [wrong[index] for index in indices]
        summary = fpr_summary(sampled_correct)
        fixed = fixed_point_summary(sampled_correct, points)["selected"]
        metrics["auroc"].append(float(summary["auroc"] or 0.0))
        metrics["recall_at_1pct_fpr"].append(float(summary["fpr_0.01"]["recall"]))
        metrics["sir_le_0db_recall_at_1pct_fpr"].append(float(summary["sir_le_0db_recall_at_1pct_fpr"]))
        metrics["correct_minus_wrong_median_gap"].append(score_gap(sampled_correct, sampled_wrong))
        metrics["target_only_decision_recall"].append(float(fixed["target_only_decision_recall"]))
    return {
        "cluster_count": len(keys),
        "replicates": replicates,
        "seed": seed,
        "ci95": {name: bootstrap_ci(values) for name, values in metrics.items()},
    }


def write_failure_csv(path: Path, rows: list[dict[str, Any]], point: dict[str, Any]) -> int:
    failures = []
    for row in rows:
        accepted = accepts(row, point)
        if accepted == bool(row["target_present"]):
            continue
        failures.append(
            {
                "recipe_id": row["recipe_id"],
                "condition": row["condition"],
                "target_present": row["target_present"],
                "accepted": int(accepted),
                "target_present_prob": row["target_present_prob"],
                "target_active_ratio": row["target_active_ratio"],
                "longest_target_run_ms": row["longest_target_run_ms"],
                "posterior_margin": row["posterior_margin"],
                "target_speaker": row["target_speaker"],
                "enrollment_speaker": row["enrollment_speaker"],
                "sir_bucket": row["sir_bucket"],
                "overlap_bucket": row["overlap_bucket"],
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        fieldnames = list(failures[0]) if failures else ["recipe_id", "condition"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(failures)
    return len(failures)


def make_successor_examples(
    successor_root: Path,
    recipe_path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    phase2_root = successor_root / "phase2"
    recipes = read_recipes(recipe_path)
    store = MultiRootAudioStore([phase2_root, DEFAULT_EXTERNAL_ROOT])
    examples: list[dict[str, Any]] = []
    for index, recipe in enumerate(recipes, 1):
        example = example_from_recipe(recipe, store)
        example["target_present"] = torch.tensor(float(target_present_semantic(recipe)), dtype=torch.float32)
        examples.append(example)
        if index % 128 == 0 or index == len(recipes):
            print(f"successor example progress {index}/{len(recipes)}", flush=True)
    return examples, recipes


def runtime_probe(
    model: nn.Module,
    variant: str,
    examples: list[dict[str, Any]],
    recipes: list[dict[str, Any]],
    embeddings: list[np.ndarray],
    normalizer: dict[str, Any],
    device: torch.device,
    repeats: int,
    probe_count: int = 64,
) -> dict[str, Any]:
    count = min(probe_count, len(examples))
    timings: list[float] = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for repeat in range(repeats):
        with torch.no_grad():
            for index in range(count):
                batch = move_batch(make_eval_batch(examples[index:index + 1], recipes[index:index + 1], embeddings[index:index + 1]), device, normalizer)
                start = time.perf_counter()
                variant_forward(model, variant, batch["features"], batch["embeddings"], batch["mask"])
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                timings.append((time.perf_counter() - start) * 1000.0)
    result = {
        "batch_size": 1,
        "probe_count": count,
        "repeats": repeats,
        "mean_latency_ms": float(statistics.mean(timings)) if timings else None,
        "p95_latency_ms": float(np.quantile(timings, 0.95)) if timings else None,
        "cuda_peak_allocated_mb": torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else None,
        "cuda_peak_reserved_mb": torch.cuda.max_memory_reserved(device) / (1024 * 1024) if device.type == "cuda" else None,
    }
    try:
        import psutil

        result["rss_mb_after"] = psutil.Process().memory_info().rss / (1024 * 1024)
    except Exception:
        result["rss_mb_after"] = None
    return result


def seed_divergence(first: list[dict[str, Any]], second: list[dict[str, Any]], points: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if [row["recipe_id"] for row in first] != [row["recipe_id"] for row in second]:
        raise RuntimeError("seed divergence requires identical recipe order")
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
        first_accept = np.asarray([accepts(row, point) for row in first])
        second_accept = np.asarray([accepts(row, point) for row in second])
        result[f"{name}_decision_disagreement_count"] = int(np.sum(first_accept != second_accept))
        result[f"{name}_decision_disagreement_rate"] = float(np.mean(first_accept != second_accept))
    return result


def gate_seed(
    successor_summary: dict[str, Any],
    fixed_summary: dict[str, Any],
    bootstrap: dict[str, Any],
    gap: float,
    training_summary: dict[str, Any],
    selected_point_name: str,
    config: dict[str, Any],
) -> dict[str, Any]:
    score_1pct = successor_summary["fpr_0.01"]
    checks = {
        "auroc": float(successor_summary["auroc"] or 0.0) >= float(config["gates"]["external_auroc_min"]),
        "fpr_at_or_below_1pct": float(score_1pct["actual_fpr"]) <= 0.01,
        "recall_at_1pct_fpr": float(score_1pct["recall"]) >= float(config["gates"]["external_recall_at_1pct_fpr_min"]),
        "sir_le_0db_recall": float(successor_summary["sir_le_0db_recall_at_1pct_fpr"]) >= float(config["gates"]["external_sir_le_0db_recall_min"]),
        "target_only_no_over_suppression": float(fixed_summary[selected_point_name]["target_only_decision_recall"]) >= float(config["gates"]["external_target_only_recall_min"]),
        "loss_gap": bool(training_summary["loss_gap_pass"]),
        "correct_minus_wrong_gap": float(gap) >= float(config["gates"]["correct_minus_wrong_median_gap_min"]),
        "bootstrap_auroc_ci_lower_positive": float(bootstrap["ci95"]["auroc"]["lower_2_5"]) > 0.0,
        "bootstrap_recall_ci_lower_positive": float(bootstrap["ci95"]["recall_at_1pct_fpr"]["lower_2_5"]) > 0.0,
        "bootstrap_sir_ci_lower_positive": float(bootstrap["ci95"]["sir_le_0db_recall_at_1pct_fpr"]["lower_2_5"]) > 0.0,
        "bootstrap_gap_ci_lower_positive": float(bootstrap["ci95"]["correct_minus_wrong_median_gap"]["lower_2_5"]) > 0.0,
    }
    return {"selected_point": selected_point_name, "checks": checks, "all_hard_gates_pass": all(checks.values())}


def prepare_successor_eval_context(
    config_path: Path,
    successor_root: Path,
    device: str,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], dict[str, np.ndarray]]:
    phase2_root = successor_root / "phase2"
    receipt_path = phase2_root / "successor_recipe_freeze_receipt.json"
    if not receipt_path.is_file():
        raise RuntimeError("successor mixture recipes are not frozen")
    receipt = read_json(receipt_path)
    if receipt.get("status") != "FROZEN_SUCCESSOR_MIXTURE_RECIPES":
        raise RuntimeError("invalid successor recipe freeze status")
    recipe_path = Path(receipt["recipes"]["path"])
    if sha256_file(recipe_path) != receipt["recipes"]["sha256"]:
        raise RuntimeError("successor recipe hash drifted")
    manifest = prepare_successor_embeddings(config_path, successor_root, device)
    embedding_store = load_successor_embedding_store(Path(manifest["embedding_npz"]).with_suffix(".json"))
    examples, recipes = make_successor_examples(successor_root, recipe_path)
    return receipt, examples, recipes, embedding_store


def evaluate_all(
    config_path: Path,
    phase0_config_path: Path,
    external_root: Path,
    successor_root: Path,
    device_value: str,
    batch_size: int,
) -> dict[str, Any]:
    context = load_external_context(config_path, phase0_config_path, external_root)
    phase2_root = context["phase2_root"]
    final_json = phase2_root / "phase2_final_report.json"
    if final_json.is_file():
        existing = read_json(final_json)
        if existing.get("successor_evaluation_passes_per_variant_seed"):
            raise RuntimeError("Phase2 evaluation receipt already exists; refusing a second holdout pass")
    receipt, successor_examples, successor_recipes, successor_embeddings = prepare_successor_eval_context(
        config_path, successor_root, device_value
    )
    points = {name: point for name, point in zip(
        ("strict", "balanced", "recall"),
        read_json(phase0_config_path)["operating_points"],
        strict=True,
    )}
    device = device_from(device_value)
    reports: list[dict[str, Any]] = []
    dev_by_variant_seed: dict[str, dict[int, list[dict[str, Any]]]] = {}
    successor_by_variant_seed: dict[str, dict[int, list[dict[str, Any]]]] = {}
    for variant in VARIANTS:
        dev_by_variant_seed[variant] = {}
        successor_by_variant_seed[variant] = {}
        for seed in SEEDS:
            checkpoint_path = phase2_root / "training" / variant / f"seed_{seed}" / f"pvad_{variant.replace('.', '_')}.pt"
            training_summary_path = checkpoint_path.parent / "training_summary.json"
            if not checkpoint_path.is_file() or not training_summary_path.is_file():
                raise FileNotFoundError(f"missing completed training for {variant} seed={seed}")
            training_summary = read_json(training_summary_path)
            model = load_checkpoint_model(checkpoint_path, variant, context["config"], device)
            dev_modes, dev_assignment = build_mode_embeddings(
                context["recipes"]["dev"],
                context["embeddings"],
                f"{variant}:dev:{seed}",
            )
            dev_correct, dev_runtime = prediction_rows(
                model,
                variant,
                context["examples"]["dev"],
                context["recipes"]["dev"],
                dev_modes["correct"],
                context["normalizer"],
                device,
                batch_size,
                False,
            )
            dev_by_variant_seed[variant][seed] = dev_correct
            calibration = calibrate_dev(dev_correct, points)
            selected_name = str(calibration["selected"])
            selected_point = points[selected_name]
            dev_mode_reports: dict[str, Any] = {"correct": {"summary": fpr_summary(dev_correct)}}
            for mode in ("wrong", "random_exchange", "zero"):
                mode_rows, _ = prediction_rows(
                    model,
                    variant,
                    context["examples"]["dev"],
                    context["recipes"]["dev"],
                    dev_modes[mode],
                    context["normalizer"],
                    device,
                    batch_size,
                    False,
                )
                dev_mode_reports[mode] = {"summary": fpr_summary(mode_rows)}
            succ_modes, succ_assignment = build_mode_embeddings(
                successor_recipes,
                successor_embeddings,
                f"{variant}:successor:{seed}",
            )
            successor_mode_rows: dict[str, list[dict[str, Any]]] = {}
            successor_mode_reports: dict[str, Any] = {}
            for mode in ("correct", "wrong", "random_exchange", "zero"):
                mode_rows, _ = prediction_rows(
                    model,
                    variant,
                    successor_examples,
                    successor_recipes,
                    succ_modes[mode],
                    context["normalizer"],
                    device,
                    batch_size,
                    False,
                )
                successor_mode_rows[mode] = mode_rows
                successor_mode_reports[mode] = {
                    "summary": fpr_summary(mode_rows),
                    "fixed_points": fixed_point_summary(mode_rows, points),
                }
            successor_by_variant_seed[variant][seed] = successor_mode_rows["correct"]
            gap = score_gap(successor_mode_rows["correct"], successor_mode_rows["wrong"])
            bootstrap = bootstrap_cluster(
                successor_mode_rows["correct"],
                successor_mode_rows["wrong"],
                selected_point,
                int(context["config"]["evaluation"]["speaker_cluster_bootstrap_replicates"]),
                int(context["config"]["evaluation"]["bootstrap_seed"]) + seed + stable_int(variant) % 1000,
            )
            runtime = runtime_probe(
                model,
                variant,
                successor_examples,
                successor_recipes,
                succ_modes["correct"],
                context["normalizer"],
                device,
                int(context["config"]["evaluation"]["batch1_latency_repeats"]),
            )
            seed_report_root = phase2_root / "evaluation" / variant / f"seed_{seed}"
            seed_report_root.mkdir(parents=True, exist_ok=True)
            failure_count = write_failure_csv(seed_report_root / "successor_correct_failures.csv", successor_mode_rows["correct"], selected_point)
            with (seed_report_root / "successor_mode_assignments.json").open("w", encoding="utf-8") as handle:
                json.dump(succ_assignment, handle, ensure_ascii=False, indent=2)
            gate = gate_seed(
                successor_mode_reports["correct"]["summary"],
                successor_mode_reports["correct"]["fixed_points"],
                bootstrap,
                gap,
                training_summary,
                selected_name,
                context["config"],
            )
            report = {
                "variant": variant,
                "seed": seed,
                "checkpoint": str(checkpoint_path),
                "checkpoint_sha256": sha256_file(checkpoint_path),
                "training_summary": training_summary,
                "dev_calibration": calibration,
                "selected_operating_point": selected_name,
                "dev_mode_reports": dev_mode_reports,
                "successor_recipe_freeze_receipt": str(
                    successor_root / "phase2" / "successor_recipe_freeze_receipt.json"
                ),
                "successor_recipe_sha256": receipt["recipes"]["sha256"],
                "successor_mode_reports": successor_mode_reports,
                "correct_minus_wrong_median_gap": gap,
                "bootstrap": bootstrap,
                "batch1_runtime": runtime,
                "dev_runtime": dev_runtime,
                "failure_sample_count": failure_count,
                "failure_csv": str(seed_report_root / "successor_correct_failures.csv"),
                "successor_evaluation_passes": 1,
                "gate": gate,
                "dataset_a_accessed": False,
                "old_external_test_read": False,
                "src_infer_imported": False,
                "run_final_modified": False,
            }
            write_json(seed_report_root / "evaluation_summary.json", report)
            reports.append(report)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    divergence: dict[str, Any] = {}
    for variant in VARIANTS:
        first = dev_by_variant_seed[variant][SEEDS[0]]
        second = dev_by_variant_seed[variant][SEEDS[1]]
        divergence[f"{variant}_dev_correct"] = seed_divergence(first, second, points)
        first_s = successor_by_variant_seed[variant][SEEDS[0]]
        second_s = successor_by_variant_seed[variant][SEEDS[1]]
        divergence[f"{variant}_successor_correct"] = seed_divergence(first_s, second_s, points)
    v02_reports = [report for report in reports if report["variant"] == "v0.2"]
    v02_seed_pass = {int(report["seed"]): bool(report["gate"]["all_hard_gates_pass"]) for report in v02_reports}
    v02_direction_consistent = len(set(v02_seed_pass.values())) == 1 and bool(v02_seed_pass)
    all_v02_pass = bool(v02_reports) and all(v02_seed_pass.values()) and v02_direction_consistent
    final = {
        "schema_version": 1,
        "protocol_id": "XH-202615-V25b-Phase2-v0.2",
        "created_at": utc_now(),
        "decision": "GO_TO_V25B_A_SHADOW" if all_v02_pass else "STOP_PVAD_AND_PIVOT_V25A",
        "successor_evaluation_passes_per_variant_seed": 1,
        "v02_seed_gate": v02_seed_pass,
        "v02_seed_direction_consistent": v02_direction_consistent,
        "v02_all_seeds_pass": all_v02_pass,
        "reports": reports,
        "seed_divergence": divergence,
        "data_boundary": {
            "dataset_a_accessed": False,
            "old_external_test_read": False,
            "phase1_test_recipe_read": False,
            "src_infer_imported": False,
            "run_final_modified": False,
            "submission_chain_changed": False,
        },
        "frozen_inputs": {
            "config_sha256": sha256_file(config_path),
            "phase0_config_sha256": sha256_file(phase0_config_path),
            "patch_manifest_sha256": sha256_file(Path(context["config"]["label_patch"]["manifest"])),
            "phase1r_completion_receipt_sha256": context["config"]["frozen_inputs"]["phase1r_completion_receipt_sha256"],
            "successor_recipe_sha256": receipt["recipes"]["sha256"],
        },
    }
    write_json(final_json, final)
    artifacts = [final_json]
    for report in reports:
        artifacts.extend(
            [
                Path(report["checkpoint"]),
                Path(report["failure_csv"]),
                Path(report["checkpoint"]).parent / "evaluation_summary.json",
            ]
        )
    final["artifacts"] = [
        {"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}
        for path in artifacts
        if path.is_file()
    ]
    write_json(final_json, final)
    write_phase2_report_md(phase2_root, final)
    return final


def write_phase2_report_md(phase2_root: Path, final: dict[str, Any]) -> None:
    lines = [
        "# XH-202615 V25b Phase 2 v0.2 训练与 successor holdout 报告",
        "",
        f"> 生成时间：`{final['created_at']}`  ",
        f"> 最终决策：`{final['decision']}`  ",
        "> 说明：本报告不代表接入 `src/infer.py` 或修改 `run_final.ps1`。",
        "",
        "## 数据边界",
        "",
        "- 训练只读取 external train/dev；未读取 Phase 1 test recipe 或旧 external test。",
        "- Dataset A 未访问，`src/infer.py` 和 `run_final.ps1` 未修改。",
        "- successor mixture recipes 在模型访问前冻结，四个 variant/seed 各只执行一次验证。",
        "",
        "## 逐 seed 结果",
        "",
        "| variant | seed | selected point | correct-wrong gap | AUROC | recall@1% FPR | SIR<=0dB recall | target-only decision recall | gate |",
        "|---|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for report in final["reports"]:
        summary = report["successor_mode_reports"]["correct"]["summary"]
        fixed = report["successor_mode_reports"]["correct"]["fixed_points"][report["selected_operating_point"]]
        lines.append(
            "| {variant} | {seed} | {point} | {gap:.6f} | {auc:.6f} | {recall:.6f} | {sir:.6f} | {target:.6f} | {gate} |".format(
                variant=report["variant"],
                seed=report["seed"],
                point=report["selected_operating_point"],
                gap=report["correct_minus_wrong_median_gap"],
                auc=float(summary["auroc"] or 0.0),
                recall=float(summary["fpr_0.01"]["recall"]),
                sir=float(summary["sir_le_0db_recall_at_1pct_fpr"]),
                target=float(fixed["target_only_decision_recall"]),
                gate="PASS" if report["gate"]["all_hard_gates_pass"] else "FAIL",
            )
        )
    lines.extend(
        [
            "",
            "## 运行时与失败清单",
            "",
            "每个 variant/seed 的 `batch1_runtime`、显存、RSS、四种 enrollment 对照、SNR/SIR/overlap 分桶和逐条失败清单均保存在对应 `evaluation/<variant>/seed_<seed>/` 目录。",
            "",
            "## 最终边界",
            "",
            "若 `decision=STOP_PVAD_AND_PIVOT_V25A`，本轮不训练第三版 pVAD，也不修改比赛默认提交链路。",
        ]
    )
    (phase2_root / "v25b_phase2_v02_training_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def smoke_command(context: dict[str, Any], device_value: str, limit: int) -> dict[str, Any]:
    device = device_from(device_value)
    results: dict[str, Any] = {}
    all_recipes = context["recipes"]["train"] + context["recipes"]["dev"]
    _, lookup = build_swap_assignments(
        all_recipes,
        context["embeddings"],
        context["config"]["variants"]["v0.2"]["enrollment_swap"]["swap_assignment_seed"],
    )
    for variant in VARIANTS:
        recipes = context["recipes"]["train"][:limit]
        examples = context["examples"]["train"][:limit]
        local_lookup = {str(recipe["recipe_id"]): lookup[str(recipe["recipe_id"])] for recipe in recipes}
        loader = make_loader(
            examples,
            recipes,
            context["embeddings"],
            local_lookup,
            min(8, limit),
            False,
            20260808,
        )
        model = model_for_variant(variant, context["config"]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        batch = move_batch(next(iter(loader)), device, context["normalizer"])
        losses, output = total_losses(
            model,
            variant,
            batch,
            context["phase0_config"],
            context["config"]["variants"][variant],
        )
        optimizer.zero_grad(set_to_none=True)
        losses["total"].backward()
        gradient_finite = all(parameter.grad is None or bool(torch.isfinite(parameter.grad).all()) for parameter in model.parameters())
        optimizer.step()
        results[variant] = {
            "feature_shape": list(batch["features"].shape),
            "embedding_shape": list(batch["embeddings"].shape),
            "frame_logits_shape": list(output["frame_logits"].shape),
            "target_present_logit_shape": list(output["target_present_logit"].shape),
            "loss": float(losses["total"].detach().cpu().item()),
            "swap_loss": float(losses["swap"].detach().cpu().item()),
            "gradient_finite": gradient_finite,
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "patch_count": len(context["patch_ids"]),
        }
        del model
    passed = all(
        row["gradient_finite"] and row["parameter_count"] == expected_parameter_count() and math.isfinite(row["loss"])
        for row in results.values()
    ) and len(context["patch_ids"]) == 57
    receipt = {
        "status": "SMOKE_ONLY" if passed else "SMOKE_FAILED",
        "created_at": utc_now(),
        "variants": results,
        "patch_count": len(context["patch_ids"]),
        "dataset_a_accessed": False,
        "old_external_test_read": False,
        "successor_accessed": False,
        "full_training_started": False,
    }
    write_json(context["phase2_root"] / "smoke_only_receipt.json", receipt)
    if not passed:
        raise RuntimeError("Phase2 SMOKE_ONLY failed")
    return receipt


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "smoke", "train", "prepare-successor-embeddings", "evaluate"])
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--phase0-config", default=str(DEFAULT_PHASE0_CONFIG))
    parser.add_argument("--external-root", default=str(DEFAULT_EXTERNAL_ROOT))
    parser.add_argument("--successor-root", default=str(DEFAULT_SUCCESSOR_ROOT))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config_path = Path(args.config).resolve()
    phase0_config_path = Path(args.phase0_config).resolve()
    external_root = Path(args.external_root).resolve()
    if args.command == "prepare-successor-embeddings":
        result = prepare_successor_embeddings(config_path, Path(args.successor_root).resolve(), args.device)
    else:
        context = load_external_context(config_path, phase0_config_path, external_root)
        if args.command == "prepare":
            result = prepare_training_freeze(context)["receipt"]
        elif args.command == "smoke":
            prepare_training_freeze(context)
            result = smoke_command(context, args.device, args.limit)
        elif args.command == "train":
            freeze = prepare_training_freeze(context)
            smoke_path = context["phase2_root"] / "smoke_only_receipt.json"
            if not smoke_path.is_file() or read_json(smoke_path).get("status") != "SMOKE_ONLY":
                raise RuntimeError("SMOKE_ONLY must pass before full Phase2 training")
            device = device_from(args.device)
            summaries = []
            for variant in VARIANTS:
                for seed in SEEDS:
                    summaries.append(train_one_variant_seed(context, variant, seed, device, context["phase2_root"]))
            result = {
                "status": "FULL_PHASE2_TRAINING_COMPLETE",
                "created_at": utc_now(),
                "variants": list(VARIANTS),
                "seeds": list(SEEDS),
                "summaries": summaries,
                "training_freeze_receipt": freeze["receipt"],
                "dataset_a_accessed": False,
                "old_external_test_read": False,
                "successor_accessed": False,
            }
            write_json(context["phase2_root"] / "phase2_training_summary.json", result)
        else:
            result = evaluate_all(
                config_path,
                phase0_config_path,
                external_root,
                Path(args.successor_root).resolve(),
                args.device,
                args.batch_size,
            )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
