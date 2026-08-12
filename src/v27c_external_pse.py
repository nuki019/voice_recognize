"""External-only V27c enrollment-conditioned spectral-mask PSE experiment.

This module is deliberately outside the competition inference path.  It uses
only the frozen external speaker split and the materialized AISHELL-3,
MUSAN, and RIR assets.  The test recipes are sealed before model inference;
their references are read only by the separate ``evaluate`` command after the
raw PSE output has been sealed.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Iterable

import numpy as np

from .v25b_phase1_data import AudioStore
from .v25b_phase1_data import SourceCatalog
from .v25b_phase1_data import log_mel_features
from .v25b_phase1_data import render_recipe
from .v25b_phase1_data import read_json
from .v25b_phase1_data import read_recipes
from .v25b_phase1_data import sha256_file
from .v25b_phase1_data import write_json


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "v27c_external_pse_protocol.json"
DEFAULT_PHASE0_MANIFEST = ROOT / "configs" / "v25b_phase0_speaker_split_manifest.json"
DEFAULT_PHASE0_CONFIG = ROOT / "configs" / "v25b_phase0_experiment.json"
DEFAULT_SOURCE_ROOT = Path(r"D:\XH-202615_V25b_external_data\phase1")
DEFAULT_EXTERNAL_ROOT = Path(r"D:\XH-202615_V27c_external_pse")
CAMPP_MODEL = "damo/speech_campplus_sv_zh-cn_16k-common"
CAMPP_REVISION = "v1.0.0"
SAMPLE_RATE = 16000
N_FFT = 512
WIN_LENGTH = 400
HOP_LENGTH = 160
FREQ_BINS = N_FFT // 2 + 1
WINDOW = None


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def stable_int(*parts: object) -> int:
    payload = ":".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big", signed=False)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest().upper()


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def canonical_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    path.parent.mkdir(parents=True, exist_ok=True)
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            line = canonical_json(row) + "\n"
            handle.write(line)
            digest.update(line.encode("utf-8"))
    os.replace(temporary, path)
    return digest.hexdigest().upper()


def atomic_json(path: Path, value: Any, refuse_existing: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if refuse_existing and path.exists():
        raise FileExistsError(f"refusing to overwrite sealed artifact: {path}")
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def load_config(path: Path) -> dict[str, Any]:
    value = read_json(path)
    if value.get("protocol_id") != "XH-202615-V27c-self-trained-enrollment-conditioned-pse-v1":
        raise RuntimeError("unexpected V27c protocol ID")
    return value


def forbid_dataset_a(path: Path) -> Path:
    resolved = path.resolve()
    blocked = {"dataseta", "dataset_a", "dataset a"}
    if any(part.lower() in blocked for part in resolved.parts):
        raise RuntimeError(f"Dataset A path is forbidden: {resolved}")
    return resolved


def ensure_external_roots(source_root: Path, output_root: Path) -> None:
    source_root = forbid_dataset_a(source_root)
    output_root = forbid_dataset_a(output_root)
    if not (source_root / "source_audio" / "aishell3_slr93").is_dir():
        raise FileNotFoundError(source_root / "source_audio" / "aishell3_slr93")


def set_seed(seed: int) -> dict[str, Any]:
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch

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


def split_speakers(split_manifest: dict[str, Any]) -> dict[str, set[str]]:
    result: dict[str, set[str]] = {"train": set(), "dev": set(), "test": set()}
    for source in split_manifest.get("source_manifests", []):
        if str(source.get("dataset_id")) != "aishell3_slr93":
            continue
        for split in result:
            result[split].update(str(item["speaker_id"]) for item in source.get("utterances", {}).get(split, []))
    for left, right in (("train", "dev"), ("train", "test"), ("dev", "test")):
        overlap = result[left] & result[right]
        if overlap:
            raise RuntimeError(f"speaker split overlap {left}/{right}: {sorted(overlap)[:5]}")
    if any(len(result[key]) < 2 for key in result):
        raise RuntimeError(f"external speaker split is too small: {result}")
    return result


def source_catalog(split_manifest: dict[str, Any]) -> SourceCatalog:
    catalog = SourceCatalog(split_manifest)
    for split in ("train", "dev", "test"):
        if not any(key[0] == "aishell3_slr93" for key in catalog.speech_groups[split]):
            raise RuntimeError(f"AISHELL-3 has no materialized records in split={split}")
        if not catalog.noise[split] or not catalog.rir[split]:
            raise RuntimeError(f"external noise/RIR list is empty in split={split}")
    return catalog


def _aishell_groups(catalog: SourceCatalog, split: str) -> list[tuple[str, str]]:
    groups = [key for key in catalog.eligible_groups(split) if key[0] == "aishell3_slr93"]
    if not groups:
        raise RuntimeError(f"no eligible AISHELL-3 speaker groups in split={split}")
    return groups


def _pick_record(catalog: SourceCatalog, split: str, group: tuple[str, str], ordinal: int):
    records = catalog.records(split, group)
    if len(records) < 2:
        raise RuntimeError(f"speaker group has fewer than two utterances: {group}")
    return records[ordinal % len(records)]


def _different_group(groups: list[tuple[str, str]], current: tuple[str, str], rng: np.random.Generator):
    candidates = [group for group in groups if group != current]
    if not candidates:
        raise RuntimeError("cannot find a different external speaker group")
    return candidates[int(rng.integers(0, len(candidates)))]


def generate_recipes(
    catalog: SourceCatalog,
    split: str,
    count_per_condition: int,
    seed_base: int,
    protocol: dict[str, Any],
) -> list[dict[str, Any]]:
    conditions = tuple(str(item) for item in protocol["conditions"])
    groups = _aishell_groups(catalog, split)
    durations = tuple(float(item) for item in protocol["target_duration_s"])
    enrollment_durations = tuple(float(item) for item in protocol["enrollment_duration_s"])
    overlap_values = tuple(int(item) for item in protocol["overlap_percent"])
    snr_values = tuple(float(item) for item in protocol["snr_db"])
    sir_values = tuple(float(item) for item in protocol["sir_db"])
    rir_probabilities = tuple(float(item) for item in protocol["rir_probability"])
    rows: list[dict[str, Any]] = []
    for condition in conditions:
        for ordinal in range(count_per_condition):
            recipe_seed = stable_int(seed_base, split, condition, ordinal)
            rng = np.random.default_rng(recipe_seed)
            enrollment_group = groups[int(rng.integers(0, len(groups)))]
            enrollment_records = catalog.records(split, enrollment_group)
            enrollment = enrollment_records[0]
            target = None
            if condition in {"target_only", "target_plus_non_target", "target_plus_noise", "target_plus_non_target_plus_noise"}:
                target = _pick_record(catalog, split, enrollment_group, 1 + int(rng.integers(0, len(enrollment_records) - 1)))
            non_target = None
            if "non_target" in condition:
                non_group = _different_group(groups, enrollment_group, rng)
                non_records = catalog.records(split, non_group)
                non_target = non_records[int(rng.integers(0, len(non_records)))]
            wrong_group = _different_group(groups, enrollment_group, rng)
            wrong_enrollment = catalog.records(split, wrong_group)[0]
            duration_s = float(durations[int(rng.integers(0, len(durations)))])
            enrollment_duration_s = float(enrollment_durations[int(rng.integers(0, len(enrollment_durations)))])
            overlap = int(overlap_values[int(rng.integers(0, len(overlap_values)))]) if non_target else 0
            use_rir = bool(rng.random() < float(rir_probabilities[int(rng.integers(0, len(rir_probabilities)))]))
            noise = None
            if "noise" in condition:
                noise = {
                    "dataset_id": "musan_slr17",
                    "path": catalog.noise[split][int(rng.integers(0, len(catalog.noise[split])))],
                }
            rir = None
            if use_rir:
                rir = {
                    "dataset_id": "rirs_noises_slr28",
                    "path": catalog.rir[split][int(rng.integers(0, len(catalog.rir[split])))],
                }
            def payload(record: Any | None) -> dict[str, str] | None:
                if record is None:
                    return None
                return {
                    "dataset_id": str(record.dataset_id),
                    "speaker_id": str(record.speaker_id),
                    "utterance_id": str(record.utterance_id),
                    "path": str(record.path),
                }
            rows.append(
                {
                    "schema_version": 1,
                    "recipe_id": f"{split}_{len(rows):07d}_{condition}",
                    "split": split,
                    "condition": condition,
                    "recipe_seed": int(recipe_seed),
                    "base_seed": int(seed_base),
                    "enrollment": payload(enrollment),
                    "wrong_enrollment": payload(wrong_enrollment),
                    "target": payload(target),
                    "non_target": payload(non_target),
                    "noise": noise,
                    "rir": rir,
                    "enrollment_noise": None,
                    "target_present": bool(target is not None),
                    "target_duration_s": duration_s,
                    "enrollment_duration_s": enrollment_duration_s,
                    "target_start_s": 0.0,
                    "non_target_start_s": round(duration_s * (1.0 - overlap / 100.0), 6) if non_target else None,
                    "overlap_percent": overlap,
                    "snr_db": float(snr_values[int(rng.integers(0, len(snr_values)))]) if noise and target else None,
                    "sir_db": float(sir_values[int(rng.integers(0, len(sir_values)))]) if non_target and target else None,
                    "rir_probability": 1.0 if rir else 0.0,
                    "label_method": "source_waveform_target_reference_external_only_v1",
                }
            )
    return rows


def freeze(args: argparse.Namespace) -> None:
    config_path = Path(args.config).resolve()
    config = load_config(config_path)
    source_root = Path(args.source_root or config["source_root"]).resolve()
    output_root = Path(args.external_root or config["external_root"]).resolve()
    ensure_external_roots(source_root, output_root)
    split_manifest_path = (ROOT / config["dataset_boundary"]["speaker_split_manifest"]).resolve()
    phase0_config_path = DEFAULT_PHASE0_CONFIG
    split_manifest = read_json(split_manifest_path)
    phase0_config = read_json(phase0_config_path)
    speakers = split_speakers(split_manifest)
    catalog = source_catalog(split_manifest)
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"V27c external output root is non-empty; refusing a second freeze: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    recipes_root = output_root / "recipes"
    recipe_cfg = config["recipe_protocol"]
    recipe_hashes: dict[str, str] = {}
    recipe_counts: dict[str, int] = {}
    for split, count_key in (("train", "train_per_condition"), ("dev", "dev_per_condition"), ("test", "test_per_condition")):
        rows = generate_recipes(catalog, split, int(recipe_cfg[count_key]), int(recipe_cfg["seed_base"]), recipe_cfg)
        path = recipes_root / f"{split}.jsonl"
        recipe_hashes[split] = canonical_jsonl(path, rows)
        recipe_counts[split] = len(rows)
    source_receipt = source_root / "phase1_completion_receipt.json"
    if not source_receipt.is_file():
        raise FileNotFoundError(source_receipt)
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v27c_external_pse_protocol_freeze",
        "status": "FROZEN_EXTERNAL_RECIPES",
        "created_at": utc_now(),
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "formal_submission_modified": False,
        "config": {"path": str(config_path), "sha256": sha256_file(config_path)},
        "source": {
            "root": str(source_root),
            "dataset": config["source_dataset"],
            "split_manifest": str(split_manifest_path),
            "split_manifest_sha256": sha256_file(split_manifest_path),
            "phase0_config": str(phase0_config_path),
            "phase0_config_sha256": sha256_file(phase0_config_path),
            "phase1_completion_receipt": str(source_receipt),
            "phase1_completion_receipt_sha256": sha256_file(source_receipt),
        },
        "speaker_split": {key: sorted(value) for key, value in speakers.items()},
        "speaker_counts": {key: len(value) for key, value in speakers.items()},
        "recipes": {
            "root": str(recipes_root),
            "counts": recipe_counts,
            "sha256": recipe_hashes,
            "test_is_sealed_before_model_inference": True,
        },
    }
    atomic_json(output_root / "protocol_freeze_receipt.json", receipt, refuse_existing=True)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


def recipe_paths(recipe_files: list[Path]) -> list[tuple[str, str]]:
    paths: set[tuple[str, str]] = set()
    for path in recipe_files:
        for row in read_recipes(path):
            for field in ("enrollment", "wrong_enrollment"):
                payload = row.get(field)
                if payload:
                    paths.add((str(payload["dataset_id"]), str(payload["path"])))
    return sorted(paths)


def embeddings(args: argparse.Namespace) -> None:
    config_path = Path(args.config).resolve()
    config = load_config(config_path)
    source_root = Path(args.source_root or config["source_root"]).resolve()
    output_root = Path(args.external_root or config["external_root"]).resolve()
    ensure_external_roots(source_root, output_root)
    protocol_receipt_path = output_root / "protocol_freeze_receipt.json"
    if not protocol_receipt_path.is_file():
        raise FileNotFoundError("freeze must complete before embeddings")
    output_path = output_root / "embeddings.npz"
    manifest_path = output_root / "embeddings_manifest.json"
    if output_path.exists() or manifest_path.exists():
        raise FileExistsError("refusing to overwrite frozen V27c embedding artifacts")
    recipe_root = output_root / "recipes"
    files = [recipe_root / f"{split}.jsonl" for split in ("train", "dev", "test")]
    paths = recipe_paths(files)
    store = AudioStore(source_root, cache_bytes=0)
    from .batched_speaker import FunASRBatchSpeakerScorer

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["MODELSCOPE_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    start = time.perf_counter()
    scorer = FunASRBatchSpeakerScorer(model="cam++", device=str(args.device), batch_input=True)
    arrays: list[np.ndarray] = []
    key_to_index: dict[str, int] = {}
    batch_details: list[dict[str, Any]] = []
    for offset in range(0, len(paths), int(config["embedding_protocol"]["batch_size"])):
        chunk = paths[offset : offset + int(config["embedding_protocol"]["batch_size"])]
        audio_paths = [store.path(dataset_id, member) for dataset_id, member in chunk]
        embedded = scorer.embed_many(audio_paths)
        batch_details.append(dict(scorer.last_batch_details))
        for (dataset_id, member), audio_path in zip(chunk, audio_paths, strict=True):
            key = f"{dataset_id}::{member}"
            value = embedded[str(audio_path.resolve())].detach().cpu().numpy().astype(np.float32)
            value = value / max(float(np.linalg.norm(value)), 1e-8)
            key_to_index[key] = len(arrays)
            arrays.append(value)
        print(f"embedding progress {min(offset + len(chunk), len(paths))}/{len(paths)}", flush=True)
    matrix = np.stack(arrays, axis=0)
    partial = output_path.with_name(f".{output_path.name}.{os.getpid()}.partial.npz")
    np.savez_compressed(partial, embeddings=matrix)
    os.replace(partial, output_path)
    manifest = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "frozen_external_campp_enrollment_embeddings",
        "created_at": utc_now(),
        "dataset_a_accessed": False,
        "model": {
            "id": CAMPP_MODEL,
            "revision": CAMPP_REVISION,
            "dimension": int(matrix.shape[1]),
            "l2_normalized": True,
        },
        "source": {
            "protocol_freeze_receipt": str(protocol_receipt_path),
            "protocol_freeze_receipt_sha256": sha256_file(protocol_receipt_path),
            "recipe_files": [str(path) for path in files],
            "recipe_sha256": {split: sha256_file(recipe_root / f"{split}.jsonl") for split in ("train", "dev", "test")},
        },
        "embedding_count": int(matrix.shape[0]),
        "key_to_index": key_to_index,
        "batch_details": batch_details,
        "elapsed_s": round(time.perf_counter() - start, 6),
        "array_sha256": sha256_file(output_path),
    }
    atomic_json(manifest_path, manifest, refuse_existing=True)
    print(json.dumps({"status": "EMBEDDINGS_COMPLETE", "count": len(paths), "manifest": str(manifest_path)}, ensure_ascii=False, indent=2))


def load_embeddings(root: Path) -> dict[str, np.ndarray]:
    manifest = read_json(root / "embeddings_manifest.json")
    archive = np.load(root / "embeddings.npz")
    matrix = np.asarray(archive["embeddings"], dtype=np.float32)
    result: dict[str, np.ndarray] = {}
    for key, index in manifest["key_to_index"].items():
        result[str(key)] = matrix[int(index)]
    if len(result) != matrix.shape[0]:
        raise RuntimeError("embedding manifest and array count mismatch")
    return result


def torch_stft(audio: np.ndarray):
    import torch

    global WINDOW
    if WINDOW is None or WINDOW.device != torch.device("cpu"):
        WINDOW = torch.hann_window(WIN_LENGTH)
    value = np.asarray(audio, dtype=np.float32)
    if value.size < WIN_LENGTH:
        value = np.pad(value, (0, WIN_LENGTH - value.size))
    return torch.stft(
        torch.from_numpy(value),
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        window=WINDOW,
        center=False,
        return_complex=True,
    )


def normalized_magnitude(spec):
    import torch

    magnitude = spec.abs().clamp_min(1e-7)
    features = torch.log1p(magnitude).transpose(0, 1)
    mean = features.mean(dim=0, keepdim=True)
    std = features.std(dim=0, keepdim=True).clamp_min(1e-3)
    return (features - mean) / std, magnitude.transpose(0, 1)


def model_spec(config: dict[str, Any]) -> dict[str, int]:
    spec = config["model"]
    return {
        "frequency_bins": int(spec["frequency_bins"]),
        "channels": int(spec["channels"]),
        "film_dim": int(spec["film_dim"]),
        "blocks": int(spec["blocks"]),
        "kernel_size": int(spec["kernel_size"]),
        "embedding_dim": int(config["embedding_protocol"]["dimension"]),
    }


def build_mask_model(config: dict[str, Any]):
    import torch
    from torch import nn
    from torch.nn import functional as F

    spec = model_spec(config)

    class FiLMBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.depthwise = nn.Conv1d(spec["channels"], spec["channels"], spec["kernel_size"], padding=spec["kernel_size"] - 1, groups=spec["channels"])
            self.pointwise = nn.Conv1d(spec["channels"], spec["channels"], 1)
            self.norm = nn.GroupNorm(1, spec["channels"])
            self.film = nn.Linear(spec["film_dim"], 2 * spec["channels"])

        def forward(self, x, condition):
            length = x.shape[-1]
            residual = x
            x = self.depthwise(x)[..., :length]
            x = self.pointwise(x)
            x = self.norm(x)
            gamma, beta = self.film(condition).chunk(2, dim=-1)
            x = x * (1.0 + gamma.unsqueeze(-1)) + beta.unsqueeze(-1)
            return residual + F.silu(x)

    class MaskModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.input_projection = nn.Conv1d(spec["frequency_bins"], spec["channels"], spec["kernel_size"], padding=spec["kernel_size"] - 1)
            self.condition_projection = nn.Linear(spec["embedding_dim"], spec["film_dim"])
            self.blocks = nn.ModuleList(FiLMBlock() for _ in range(spec["blocks"]))
            self.mask_head = nn.Conv1d(spec["channels"], spec["frequency_bins"], 1)

        def forward(self, features, embedding):
            length = features.shape[1]
            x = features.transpose(1, 2)
            x = self.input_projection(x)[..., :length]
            condition = self.condition_projection(embedding)
            for block in self.blocks:
                x = block(x, condition)
            return torch.sigmoid(self.mask_head(x).transpose(1, 2))

    model = MaskModel()
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if parameter_count > int(config["model"]["parameter_limit"]):
        raise RuntimeError(f"PSE parameter count exceeds protocol limit: {parameter_count}")
    model.parameter_count = parameter_count
    return model


class PSEDataset:
    def __init__(self, recipes: list[dict[str, Any]], store: AudioStore, embeddings: dict[str, np.ndarray]):
        self.recipes = recipes
        self.store = store
        self.embeddings = embeddings

    def __len__(self) -> int:
        return len(self.recipes)

    def __getitem__(self, index: int) -> dict[str, Any]:
        import torch

        recipe = self.recipes[index]
        rendered = render_recipe(recipe, self.store)
        spec = torch_stft(rendered["mixture"])
        features, mixture_magnitude = normalized_magnitude(spec)
        target_spec = torch_stft(rendered["target_placed"])
        target_magnitude = target_spec.abs().transpose(0, 1)
        ideal_mask = (target_magnitude / (mixture_magnitude + 1e-5)).clamp(0.0, 1.0)
        enrollment = recipe["enrollment"]
        key = f"{enrollment['dataset_id']}::{enrollment['path']}"
        if key not in self.embeddings:
            raise KeyError(f"missing frozen enrollment embedding: {key}")
        return {
            "features": features.float(),
            "ideal_mask": ideal_mask.float(),
            "embedding": torch.from_numpy(self.embeddings[key]).float(),
            "recipe_id": str(recipe["recipe_id"]),
        }


def collate_pse(batch: list[dict[str, Any]]) -> dict[str, Any]:
    import torch

    max_frames = max(int(row["features"].shape[0]) for row in batch)
    batch_size = len(batch)
    features = torch.zeros(batch_size, max_frames, FREQ_BINS, dtype=torch.float32)
    masks = torch.zeros(batch_size, max_frames, FREQ_BINS, dtype=torch.float32)
    valid = torch.zeros(batch_size, max_frames, dtype=torch.bool)
    embeddings = torch.zeros(batch_size, 192, dtype=torch.float32)
    recipe_ids: list[str] = []
    for index, row in enumerate(batch):
        frames = int(row["features"].shape[0])
        features[index, :frames] = row["features"]
        masks[index, :frames] = row["ideal_mask"]
        valid[index, :frames] = True
        embeddings[index] = row["embedding"]
        recipe_ids.append(row["recipe_id"])
    return {"features": features, "ideal_mask": masks, "valid": valid, "embedding": embeddings, "recipe_ids": recipe_ids}


def masked_loss(pred, target, valid):
    import torch
    values = torch.nn.functional.smooth_l1_loss(pred, target, reduction="none")
    weights = valid.unsqueeze(-1).expand_as(values)
    return values[weights].mean()


def memory_snapshot(process: Any, torch: Any) -> dict[str, Any]:
    result: dict[str, Any] = {"rss_mb": round(process.memory_info().rss / (1024 * 1024), 3)}
    if torch.cuda.is_available():
        result.update(
            {
                "cuda_allocated_mb": round(torch.cuda.memory_allocated() / (1024 * 1024), 3),
                "cuda_reserved_mb": round(torch.cuda.memory_reserved() / (1024 * 1024), 3),
                "cuda_peak_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 3),
                "cuda_peak_reserved_mb": round(torch.cuda.max_memory_reserved() / (1024 * 1024), 3),
            }
        )
    return result


def train_one_seed(
    config: dict[str, Any],
    source_root: Path,
    output_root: Path,
    seed: int,
) -> dict[str, Any]:
    import psutil
    import torch
    from torch.utils.data import DataLoader

    seed_info = set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("V27c PSE training requires CUDA for the bounded protocol")
    embeddings = load_embeddings(output_root)
    store = AudioStore(source_root, cache_bytes=128 * 1024 * 1024)
    train_recipes = read_recipes(output_root / "recipes" / "train.jsonl")
    dev_recipes = read_recipes(output_root / "recipes" / "dev.jsonl")
    train_data = PSEDataset(train_recipes, store, embeddings)
    dev_data = PSEDataset(dev_recipes, store, embeddings)
    loader_generator = torch.Generator()
    loader_generator.manual_seed(seed)
    loader = DataLoader(
        train_data,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=True,
        num_workers=int(config["training"]["num_workers"]),
        collate_fn=collate_pse,
        generator=loader_generator,
    )
    dev_loader = DataLoader(
        dev_data,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=False,
        num_workers=0,
        collate_fn=collate_pse,
    )
    model = build_mask_model(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    process = psutil.Process(os.getpid())
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    curve: list[dict[str, Any]] = []
    for epoch in range(1, int(config["training"]["epochs"]) + 1):
        model.train()
        train_values: list[float] = []
        for batch in loader:
            features = batch["features"].to(device)
            target = batch["ideal_mask"].to(device)
            valid = batch["valid"].to(device)
            embedding = batch["embedding"].to(device)
            optimizer.zero_grad(set_to_none=True)
            predicted = model(features, embedding)
            loss = masked_loss(predicted, target, valid)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite PSE training loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["training"]["gradient_clip_norm"]))
            optimizer.step()
            train_values.append(float(loss.detach().cpu().item()))
        model.eval()
        dev_values: list[float] = []
        with torch.no_grad():
            for batch in dev_loader:
                predicted = model(batch["features"].to(device), batch["embedding"].to(device))
                dev_values.append(float(masked_loss(predicted, batch["ideal_mask"].to(device), batch["valid"].to(device)).cpu().item()))
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_values)),
            "dev_loss": float(np.mean(dev_values)),
        }
        curve.append(row)
        print(json.dumps({"seed": seed, **row}, ensure_ascii=False), flush=True)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    seed_root = output_root / "training" / f"seed_{seed}"
    seed_root.mkdir(parents=True, exist_ok=True)
    checkpoint_path = seed_root / "pse_conditioned_irm_film_v0_1.pt"
    if checkpoint_path.exists():
        raise FileExistsError(f"refusing to overwrite checkpoint: {checkpoint_path}")
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    torch.save(
        {
            "protocol_id": config["protocol_id"],
            "config_sha256": sha256_file(DEFAULT_CONFIG),
            "seed": seed,
            "parameter_count": int(model.parameter_count),
            "state_dict": state,
        },
        checkpoint_path,
    )
    curve_path = seed_root / "training_curve.json"
    atomic_json(curve_path, curve, refuse_existing=True)
    summary = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "status": "TRAINING_COMPLETE",
        "seed": seed,
        "seed_info": seed_info,
        "device": str(device),
        "recipe_counts": {"train": len(train_recipes), "dev": len(dev_recipes)},
        "parameter_count": int(model.parameter_count),
        "curve": curve,
        "elapsed_s": round(elapsed, 6),
        "runtime": memory_snapshot(process, torch),
        "checkpoint": {"path": str(checkpoint_path), "sha256": sha256_file(checkpoint_path)},
        "curve_sha256": sha256_file(curve_path),
        "dataset_a_accessed": False,
        "src_infer_imported": False,
    }
    atomic_json(seed_root / "training_summary.json", summary, refuse_existing=True)
    return summary


def train(args: argparse.Namespace) -> None:
    config = load_config(Path(args.config).resolve())
    source_root = Path(args.source_root or config["source_root"]).resolve()
    output_root = Path(args.external_root or config["external_root"]).resolve()
    ensure_external_roots(source_root, output_root)
    if not (output_root / "embeddings_manifest.json").is_file():
        raise FileNotFoundError("embeddings must complete before training")
    seeds = [int(args.seed)] if args.seed is not None else [int(value) for value in config["training"]["seeds"]]
    results = []
    for seed in seeds:
        summary_path = output_root / "training" / f"seed_{seed}" / "training_summary.json"
        if summary_path.is_file():
            existing = read_json(summary_path)
            results.append(existing)
            print(json.dumps({"status": "REUSED_FROZEN_TRAINING", "seed": seed, "summary": str(summary_path)}, ensure_ascii=False), flush=True)
            continue
        results.append(train_one_seed(config, source_root, output_root, seed))
    aggregate = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "status": "ALL_TRAINING_COMPLETE",
        "seeds": results,
        "dataset_a_accessed": False,
    }
    aggregate_path = output_root / "training" / "training_summary.json"
    if aggregate_path.exists():
        existing = read_json(aggregate_path)
        if canonical_json(existing) != canonical_json(aggregate):
            raise RuntimeError("existing aggregate training summary differs")
    else:
        atomic_json(aggregate_path, aggregate)
    print(json.dumps({"status": aggregate["status"], "seed_count": len(results), "path": str(aggregate_path)}, ensure_ascii=False, indent=2))


def load_model_checkpoint(config: dict[str, Any], checkpoint_path: Path, device: Any):
    import torch

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if payload.get("protocol_id") != config["protocol_id"]:
        raise RuntimeError(f"checkpoint protocol mismatch: {checkpoint_path}")
    model = build_mask_model(config)
    model.load_state_dict(payload["state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model, payload


def enhance_waveform(model: Any, audio: np.ndarray, embedding: np.ndarray, device: Any) -> tuple[np.ndarray, dict[str, float]]:
    import torch
    spec = torch_stft(audio)
    features, magnitude = normalized_magnitude(spec)
    feature_batch = features.unsqueeze(0).to(device)
    embedding_batch = torch.from_numpy(np.asarray(embedding, dtype=np.float32)).view(1, -1).to(device)
    with torch.no_grad():
        mask = model(feature_batch, embedding_batch)[0].detach().cpu().clamp(0.0, 1.0)
    enhanced_spec = spec * mask.transpose(0, 1).to(spec.dtype)
    # scipy's overlap-add implementation permits the finite center=False
    # boundary where torch.istft raises a strict NOLA exception. The synthesis
    # window is fixed and independent of any external/test statistics.
    import scipy.signal

    _, reconstructed = scipy.signal.istft(
        enhanced_spec.numpy(),
        fs=SAMPLE_RATE,
        window=np.ones(WIN_LENGTH, dtype=np.float32),
        nperseg=WIN_LENGTH,
        noverlap=WIN_LENGTH - HOP_LENGTH,
        nfft=N_FFT,
        input_onesided=True,
        boundary=None,
    )
    waveform = np.asarray(reconstructed, dtype=np.float32).reshape(-1)
    wanted_length = max(1, int(np.asarray(audio).size))
    if waveform.size < wanted_length:
        waveform = np.pad(waveform, (0, wanted_length - waveform.size))
    waveform = waveform[:wanted_length]
    waveform = np.nan_to_num(waveform, nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(waveform))) if waveform.size else 0.0
    if peak > 0.98:
        waveform = waveform * (0.98 / peak)
    stats = {
        "mask_mean": float(mask.mean().item()),
        "mask_p95": float(torch.quantile(mask, 0.95).item()),
        "mask_active_ratio": float((mask >= 0.5).float().mean().item()),
        "input_rms": float(np.sqrt(np.mean(np.square(audio), dtype=np.float64) + 1e-12)),
        "output_rms": float(np.sqrt(np.mean(np.square(waveform), dtype=np.float64) + 1e-12)),
    }
    return waveform, stats


def write_wav(path: Path, audio: np.ndarray) -> None:
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(audio, dtype=np.float32), SAMPLE_RATE, subtype="PCM_16")


def test_source_payloads(recipes: list[dict[str, Any]]) -> list[tuple[str, str]]:
    values: set[tuple[str, str]] = set()
    for recipe in recipes:
        for field in ("enrollment", "wrong_enrollment", "target", "non_target", "noise", "rir"):
            payload = recipe.get(field)
            if payload:
                values.add((str(payload["dataset_id"]), str(payload["path"])))
    return sorted(values)


def seal_source_manifest(source_root: Path, output_root: Path, recipes: list[dict[str, Any]]) -> Path:
    path = output_root / "test_source_manifest.jsonl"
    if path.exists():
        raise FileExistsError(f"refusing to overwrite test source manifest: {path}")
    store = AudioStore(source_root, cache_bytes=0)
    rows: list[dict[str, Any]] = []
    for dataset_id, member in test_source_payloads(recipes):
        audio_path = store.path(dataset_id, member)
        if not audio_path.is_file():
            raise FileNotFoundError(audio_path)
        rows.append(
            {
                "dataset_id": dataset_id,
                "member": member,
                "path": str(audio_path),
                "bytes": int(audio_path.stat().st_size),
                "sha256": sha256_file(audio_path),
            }
        )
    canonical_jsonl(path, rows)
    return path


def raw(args: argparse.Namespace) -> None:
    import psutil
    import soundfile as sf
    import torch

    config = load_config(Path(args.config).resolve())
    source_root = Path(args.source_root or config["source_root"]).resolve()
    output_root = Path(args.external_root or config["external_root"]).resolve()
    ensure_external_roots(source_root, output_root)
    freeze_receipt_path = output_root / "protocol_freeze_receipt.json"
    embedding_manifest_path = output_root / "embeddings_manifest.json"
    training_summary_path = output_root / "training" / "training_summary.json"
    for required in (freeze_receipt_path, embedding_manifest_path, training_summary_path):
        if not required.is_file():
            raise FileNotFoundError(required)
    raw_root = output_root / "raw_test"
    raw_path = raw_root / "pse_raw.jsonl"
    receipt_path = raw_root / "pse_raw_receipt.json"
    if raw_path.exists() or receipt_path.exists():
        raise FileExistsError(f"refusing a second V27c raw test pass: {raw_root}")
    raw_root.mkdir(parents=True, exist_ok=True)
    # A prior process may have stopped before sealing. Remove only this
    # command's own incomplete JSONL fragments; sealed artifacts are guarded above.
    for stale_partial in raw_root.glob(".pse_raw.jsonl.*.partial"):
        stale_partial.unlink()
    recipes = read_recipes(output_root / "recipes" / "test.jsonl")
    if not recipes:
        raise RuntimeError("test recipes are empty")
    source_manifest_path = output_root / "test_source_manifest.jsonl"
    if source_manifest_path.exists():
        source_check = verify_test_source_manifest(source_manifest_path)
        if not source_check["all_match"]:
            raise RuntimeError("existing V27c test source manifest no longer matches external files")
    else:
        source_manifest_path = seal_source_manifest(source_root, output_root, recipes)
    embeddings = load_embeddings(output_root)
    device = torch.device(str(args.device))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested for V27c raw PSE but CUDA is unavailable")
    if device.type != "cuda":
        raise RuntimeError("V27c raw PSE protocol requires CUDA")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["MODELSCOPE_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    store = AudioStore(source_root, cache_bytes=256 * 1024 * 1024)
    process = psutil.Process(os.getpid())
    seed_values = [int(value) for value in config["training"]["seeds"]]
    raw_rows: list[dict[str, Any]] = []
    runtime_by_seed: dict[str, Any] = {}
    deterministic_dev: dict[str, Any] = {}
    raw_started = time.perf_counter()
    partial = raw_path.with_name(f".{raw_path.name}.{os.getpid()}.partial")
    with partial.open("w", encoding="utf-8", newline="\n") as handle:
        for seed in seed_values:
            checkpoint_path = output_root / "training" / f"seed_{seed}" / "pse_conditioned_irm_film_v0_1.pt"
            if not checkpoint_path.is_file():
                raise FileNotFoundError(checkpoint_path)
            model_load_start = time.perf_counter()
            model, checkpoint = load_model_checkpoint(config, checkpoint_path, device)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            model_load_seconds = time.perf_counter() - model_load_start
            # Determinism is checked on a dev recipe, keeping the held-out test pass one-shot.
            dev_recipe = read_recipes(output_root / "recipes" / "dev.jsonl")[0]
            dev_rendered = render_recipe(dev_recipe, store)
            dev_key = f"{dev_recipe['enrollment']['dataset_id']}::{dev_recipe['enrollment']['path']}"
            first_dev, _ = enhance_waveform(model, dev_rendered["mixture"], embeddings[dev_key], device)
            second_dev, _ = enhance_waveform(model, dev_rendered["mixture"], embeddings[dev_key], device)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            deterministic_dev[str(seed)] = {
                "recipe_id": str(dev_recipe["recipe_id"]),
                "exact": bool(np.array_equal(first_dev, second_dev)),
                "max_abs_diff": float(np.max(np.abs(first_dev - second_dev))),
            }
            inference_started = time.perf_counter()
            latencies: list[float] = []
            audio_seconds = 0.0
            for recipe in recipes:
                rendered = render_recipe(recipe, store)
                mixture = rendered["mixture"]
                recipe_id = str(recipe["recipe_id"])
                mixture_path = raw_root / "mixtures" / f"{recipe_id}.wav"
                if not mixture_path.exists():
                    write_wav(mixture_path, mixture)
                audio_seconds += float(mixture.size / SAMPLE_RATE)
                for enrollment_kind, field in (("correct", "enrollment"), ("wrong", "wrong_enrollment")):
                    payload = recipe[field]
                    key = f"{payload['dataset_id']}::{payload['path']}"
                    start = time.perf_counter()
                    enhanced, stats = enhance_waveform(model, mixture, embeddings[key], device)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    elapsed = time.perf_counter() - start
                    latencies.append(elapsed)
                    output_path = raw_root / "outputs" / f"seed_{seed}" / f"{recipe_id}__{enrollment_kind}.wav"
                    write_wav(output_path, enhanced)
                    row = {
                        "schema_version": 1,
                        "row_id": f"seed_{seed}/{recipe_id}/{enrollment_kind}",
                        "model_seed": seed,
                        "recipe_id": recipe_id,
                        "enrollment_kind": enrollment_kind,
                        "mixture_path": str(mixture_path),
                        "output_path": str(output_path),
                        "elapsed_s": round(elapsed, 6),
                        "mask_mean": round(stats["mask_mean"], 8),
                        "mask_p95": round(stats["mask_p95"], 8),
                        "mask_active_ratio": round(stats["mask_active_ratio"], 8),
                        "input_rms": round(stats["input_rms"], 8),
                        "output_rms": round(stats["output_rms"], 8),
                    }
                    handle.write(canonical_json(row) + "\n")
                    handle.flush()
                    raw_rows.append(row)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            runtime_by_seed[str(seed)] = {
                "checkpoint": str(checkpoint_path),
                "checkpoint_sha256": sha256_file(checkpoint_path),
                "model_load_seconds": round(model_load_seconds, 6),
                "inference_seconds": round(time.perf_counter() - inference_started, 6),
                "latency_mean_ms": round(float(np.mean(latencies) * 1000), 6),
                "latency_p95_ms": round(float(np.quantile(latencies, 0.95) * 1000), 6),
                "audio_seconds": round(audio_seconds, 6),
                "rtf": round(float(sum(latencies) / max(audio_seconds, 1e-8)), 6),
                "memory": memory_snapshot(process, torch),
                "parameter_count": int(checkpoint["parameter_count"]),
                "row_count": len([row for row in raw_rows if row["model_seed"] == seed]),
            }
    os.replace(partial, raw_path)
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v27c_external_pse_raw_test",
        "status": "RAW_TEST_SEALED",
        "created_at": utc_now(),
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "formal_submission_modified": False,
        "test_recipe": {
            "path": str(output_root / "recipes" / "test.jsonl"),
            "sha256": sha256_file(output_root / "recipes" / "test.jsonl"),
            "row_count": len(recipes),
        },
        "test_source_manifest": {
            "path": str(source_manifest_path),
            "sha256": sha256_file(source_manifest_path),
        },
        "embedding_manifest": {
            "path": str(output_root / "embeddings_manifest.json"),
            "sha256": sha256_file(output_root / "embeddings_manifest.json"),
        },
        "raw_jsonl": {"path": str(raw_path), "sha256": sha256_file(raw_path), "row_count": len(raw_rows)},
        "runtime": {
            "python": sys.executable,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "total_elapsed_s": round(time.perf_counter() - raw_started, 6),
            "by_seed": runtime_by_seed,
        },
        "deterministic_dev": deterministic_dev,
        "labels_joined": False,
        "evaluation_key_joined": False,
        "notes": [
            "Raw rows contain no transcript, CER, reference character count, target speaker label, or condition label.",
            "The test recipe and external labels are consumed only by the later independent evaluate command.",
            "This raw pass never imports src.infer and never touches Dataset A.",
        ],
    }
    atomic_json(receipt_path, receipt, refuse_existing=True)
    print(json.dumps({"status": receipt["status"], "raw_rows": len(raw_rows), "raw_sha256": receipt["raw_jsonl"]["sha256"], "receipt": str(receipt_path)}, ensure_ascii=False, indent=2))


def normalize_external_text(value: Any) -> str:
    if value is None:
        return ""
    text = re.sub(r"<\|[^|]*\|>", "", str(value))
    return "".join(text.strip().split()).lower()


def edit_distance(reference: str, hypothesis: str) -> int:
    if not reference:
        return len(hypothesis)
    if not hypothesis:
        return len(reference)
    previous = list(range(len(hypothesis) + 1))
    for i, ref_char in enumerate(reference, 1):
        current = [i]
        for j, hyp_char in enumerate(hypothesis, 1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + int(ref_char != hyp_char),
                )
            )
        previous = current
    return int(previous[-1])


def cer_counts(reference: Any, hypothesis: Any) -> tuple[int, int]:
    reference_text = normalize_external_text(reference)
    hypothesis_text = normalize_external_text(hypothesis)
    return edit_distance(reference_text, hypothesis_text), len(reference_text)


def parse_aishell_references(content_path: Path) -> dict[str, str]:
    references: dict[str, str] = {}
    with content_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            fields = line.strip().split()
            if len(fields) < 3:
                continue
            # AISHELL-3 content lines alternate Chinese characters and pinyin.
            references[fields[0]] = "".join(fields[1::2])
    return references


def read_audio(path: Path) -> np.ndarray:
    import soundfile as sf

    value, sample_rate = sf.read(str(path), dtype="float32", always_2d=False)
    value = np.asarray(value, dtype=np.float32)
    if value.ndim == 2:
        value = value.mean(axis=1)
    if int(sample_rate) != SAMPLE_RATE:
        raise RuntimeError(f"external test audio is not 16 kHz: {path} ({sample_rate})")
    return value.reshape(-1)


def rms(value: np.ndarray) -> float:
    value = np.asarray(value, dtype=np.float64)
    return float(np.sqrt(np.mean(np.square(value)) + 1e-12)) if value.size else 0.0


def normalized_corr(left: np.ndarray, right: np.ndarray) -> float:
    n = min(left.size, right.size)
    if n <= 0:
        return 0.0
    left = np.asarray(left[:n], dtype=np.float64)
    right = np.asarray(right[:n], dtype=np.float64)
    left -= float(left.mean())
    right -= float(right.mean())
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    return float(np.dot(left, right) / denominator) if denominator > 1e-12 else 0.0


def verify_test_source_manifest(path: Path) -> dict[str, Any]:
    rows = []
    mismatches = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        rows.append(row)
        source = Path(str(row["path"]))
        if not source.is_file():
            mismatches.append({"path": str(source), "reason": "missing"})
            continue
        observed = {"bytes": int(source.stat().st_size), "sha256": sha256_file(source)}
        if observed["bytes"] != int(row["bytes"]) or observed["sha256"] != str(row["sha256"]).upper():
            mismatches.append({"path": str(source), "expected": row, "observed": observed})
    return {"row_count": len(rows), "mismatches": mismatches, "all_match": not mismatches}


def bootstrap_cluster_p(
    deltas: list[dict[str, Any]],
    seed: int = 20260810,
    replicates: int = 2000,
) -> dict[str, Any]:
    clusters: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in deltas:
        cluster = row.get("cluster", row.get("speaker_id"))
        if cluster is None:
            raise KeyError("paired bootstrap rows require cluster or speaker_id")
        clusters[str(cluster)].append(row)
    names = sorted(clusters)
    if not names:
        return {"cluster_count": 0, "replicates": replicates, "p_value": None}
    rng = np.random.default_rng(seed)
    bootstrap_values: list[float] = []
    for _ in range(replicates):
        sampled = rng.choice(names, size=len(names), replace=True)
        errors = 0
        refs = 0
        for name in sampled:
            errors += sum(int(item["delta_errors"]) for item in clusters[str(name)])
            refs += sum(int(item["ref_chars"]) for item in clusters[str(name)])
        bootstrap_values.append(errors / max(refs, 1))
    observed_errors = sum(int(row["delta_errors"]) for row in deltas)
    observed_refs = sum(int(row["ref_chars"]) for row in deltas)
    observed = observed_errors / max(observed_refs, 1)
    values = np.asarray(bootstrap_values, dtype=np.float64)
    return {
        "cluster_count": len(names),
        "replicates": replicates,
        "seed": seed,
        "observed_delta_cer": observed,
        "ci95": {
            "lower": float(np.quantile(values, 0.025)),
            "median": float(np.quantile(values, 0.5)),
            "upper": float(np.quantile(values, 0.975)),
        },
        "p_value_delta_ge_zero": float(np.mean(values >= 0.0)),
    }


def evaluate(args: argparse.Namespace) -> None:
    import psutil
    import torch

    config = load_config(Path(args.config).resolve())
    source_root = Path(args.source_root or config["source_root"]).resolve()
    output_root = Path(args.external_root or config["external_root"]).resolve()
    ensure_external_roots(source_root, output_root)
    raw_root = output_root / "raw_test"
    raw_path = raw_root / "pse_raw.jsonl"
    raw_receipt_path = raw_root / "pse_raw_receipt.json"
    gate_path = Path(args.gate_output).resolve() if args.gate_output else ROOT / "outputs" / "v27_campaign" / "v27c_external_pse_gate_receipt.json"
    if gate_path.exists():
        raise FileExistsError(f"refusing to overwrite V27c gate receipt: {gate_path}")
    if not raw_path.is_file() or not raw_receipt_path.is_file():
        raise FileNotFoundError("raw PSE test receipt is required before evaluation")
    raw_receipt = read_json(raw_receipt_path)
    if sha256_file(raw_path) != str(raw_receipt["raw_jsonl"]["sha256"]).upper():
        raise RuntimeError("sealed V27c raw SHA256 mismatch")
    source_manifest_entry = raw_receipt.get("test_source_manifest") or raw_receipt.get("source_manifest")
    if not isinstance(source_manifest_entry, dict) or "path" not in source_manifest_entry:
        raise RuntimeError("sealed raw receipt has no test source manifest")
    source_manifest_path = Path(str(source_manifest_entry["path"]))
    source_check = verify_test_source_manifest(source_manifest_path)
    if not source_check["all_match"]:
        raise RuntimeError(f"external test source hash mismatch: {len(source_check['mismatches'])}")
    raw_rows: list[dict[str, Any]] = []
    for line in raw_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            raw_rows.append(json.loads(line))
    recipes = read_recipes(output_root / "recipes" / "test.jsonl")
    recipes_by_id = {str(row["recipe_id"]): row for row in recipes}
    if len(recipes_by_id) != len(recipes):
        raise RuntimeError("test recipe IDs are not unique")
    raw_by_key = {(int(row["model_seed"]), str(row["recipe_id"]), str(row["enrollment_kind"])): row for row in raw_rows}
    expected_keys = len(recipes) * len(config["training"]["seeds"]) * 2
    if len(raw_by_key) != expected_keys:
        raise RuntimeError(f"raw row count mismatch: {len(raw_by_key)} != {expected_keys}")
    content_cache: dict[str, dict[str, str]] = {}
    store = AudioStore(source_root, cache_bytes=256 * 1024 * 1024)
    process = psutil.Process(os.getpid())
    asr_load_start = time.perf_counter()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["MODELSCOPE_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from .asr import FunASRASR

    asr = FunASRASR(
        model="iic/SenseVoiceSmall",
        device="cuda",
        vad_model="fsmn-vad",
        language="zh",
        use_itn=True,
        batch_size_s=60,
        merge_vad=True,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    asr_load_seconds = time.perf_counter() - asr_load_start
    asr_cache: dict[str, str] = {}
    asr_latencies: list[float] = []

    def asr_text(path: Path) -> str:
        key = str(path.resolve())
        if key in asr_cache:
            return asr_cache[key]
        start = time.perf_counter()
        value = asr.transcribe(path).text
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        asr_latencies.append(time.perf_counter() - start)
        asr_cache[key] = str(value or "")
        return asr_cache[key]

    def reference_for(payload: dict[str, Any]) -> str:
        member = str(payload["path"])
        origin = member.replace("\\", "/").split("/", 1)[0]
        content_path = source_root / "source_audio" / "aishell3_slr93" / origin / "content.txt"
        if str(content_path) not in content_cache:
            content_cache[str(content_path)] = parse_aishell_references(content_path)
        key = Path(member).name
        reference = content_cache[str(content_path)].get(key)
        if not reference:
            raise RuntimeError(f"AISHELL-3 reference missing for {member}")
        return reference

    def source_path(payload: dict[str, Any]) -> Path:
        return store.path(str(payload["dataset_id"]), str(payload["path"]))

    evaluated_root = Path(args.evaluation_root).resolve() if args.evaluation_root else output_root / "evaluation"
    evaluated_root.mkdir(parents=True, exist_ok=True)
    evaluated_rows: list[dict[str, Any]] = []
    failure_rows: list[dict[str, Any]] = []
    seed_metrics: dict[str, Any] = {}
    seed_values = [int(value) for value in config["training"]["seeds"]]
    for seed in seed_values:
        positive_mix_rows: list[dict[str, Any]] = []
        target_only_rows: list[dict[str, Any]] = []
        absent_rows: list[dict[str, Any]] = []
        wrong_metrics: list[dict[str, Any]] = []
        for recipe in recipes:
            recipe_id = str(recipe["recipe_id"])
            condition = str(recipe["condition"])
            target_present = bool(recipe.get("target_present"))
            correct_raw = raw_by_key[(seed, recipe_id, "correct")]
            wrong_raw = raw_by_key[(seed, recipe_id, "wrong")]
            mixture_path = Path(str(correct_raw["mixture_path"]))
            enhanced_path = Path(str(correct_raw["output_path"]))
            wrong_path = Path(str(wrong_raw["output_path"]))
            mixture_text = ""
            enhanced_text = ""
            reference = ""
            errors_mixture = None
            errors_enhanced = None
            ref_chars = 0
            target_path = None
            target_waveform = None
            if target_present:
                target_payload = recipe["target"]
                target_path = source_path(target_payload)
                reference = reference_for(target_payload)
                target_waveform = store.read(str(target_payload["dataset_id"]), str(target_payload["path"]))
                if condition == "target_only":
                    clean_text = asr_text(target_path)
                    enhanced_text = asr_text(enhanced_path)
                    errors_clean, ref_chars = cer_counts(reference, clean_text)
                    errors_enhanced, _ = cer_counts(reference, enhanced_text)
                    row = {
                        "model_seed": seed,
                        "recipe_id": recipe_id,
                        "condition": condition,
                        "speaker_id": str(target_payload["speaker_id"]),
                        "reference": reference,
                        "clean_text": clean_text,
                        "enhanced_text": enhanced_text,
                        "clean_errors": errors_clean,
                        "enhanced_errors": errors_enhanced,
                        "ref_chars": ref_chars,
                        "enhanced_minus_clean_errors": errors_enhanced - errors_clean,
                    }
                    target_only_rows.append(row)
                elif condition in {"target_plus_non_target", "target_plus_noise", "target_plus_non_target_plus_noise"}:
                    mixture_text = asr_text(mixture_path)
                    enhanced_text = asr_text(enhanced_path)
                    errors_mixture, ref_chars = cer_counts(reference, mixture_text)
                    errors_enhanced, _ = cer_counts(reference, enhanced_text)
                    row = {
                        "model_seed": seed,
                        "recipe_id": recipe_id,
                        "condition": condition,
                        "speaker_id": str(target_payload["speaker_id"]),
                        "overlap_percent": recipe.get("overlap_percent"),
                        "snr_db": recipe.get("snr_db"),
                        "sir_db": recipe.get("sir_db"),
                        "reference": reference,
                        "mixture_text": mixture_text,
                        "enhanced_text": enhanced_text,
                        "mixture_errors": errors_mixture,
                        "enhanced_errors": errors_enhanced,
                        "ref_chars": ref_chars,
                        "delta_errors": errors_enhanced - errors_mixture,
                    }
                    positive_mix_rows.append(row)
                if target_path is not None and target_waveform is not None:
                    enhanced_waveform = read_audio(enhanced_path)
                    wrong_waveform = read_audio(wrong_path)
                    wrong_metrics.append(
                        {
                            "model_seed": seed,
                            "recipe_id": recipe_id,
                            "condition": condition,
                            "correct_output_target_corr": normalized_corr(enhanced_waveform, target_waveform),
                            "wrong_output_target_corr": normalized_corr(wrong_waveform, target_waveform),
                            "correct_output_rms": rms(enhanced_waveform),
                            "wrong_output_rms": rms(wrong_waveform),
                        }
                    )
            else:
                mixture_waveform = read_audio(mixture_path)
                correct_waveform = read_audio(enhanced_path)
                absent_rows.append(
                    {
                        "model_seed": seed,
                        "recipe_id": recipe_id,
                        "condition": condition,
                        "mixture_rms": rms(mixture_waveform),
                        "correct_output_rms": rms(correct_waveform),
                        "output_to_input_rms": rms(correct_waveform) / max(rms(mixture_waveform), 1e-8),
                    }
                )
            if target_present and condition == "target_only":
                evaluated_rows.extend(target_only_rows[-1:])
            elif target_present and condition in {"target_plus_non_target", "target_plus_noise", "target_plus_non_target_plus_noise"}:
                evaluated_rows.extend(positive_mix_rows[-1:])
            elif not target_present:
                evaluated_rows.extend(absent_rows[-1:])

        def corpus(rows: list[dict[str, Any]], left: str, right: str) -> dict[str, Any]:
            errors_left = sum(int(row[left]) for row in rows)
            errors_right = sum(int(row[right]) for row in rows)
            references = sum(int(row["ref_chars"]) for row in rows)
            return {
                "rows": len(rows),
                "left_errors": errors_left,
                "right_errors": errors_right,
                "ref_chars": references,
                "left_cer": errors_left / max(references, 1),
                "right_cer": errors_right / max(references, 1),
                "delta_errors_right_minus_left": errors_right - errors_left,
            }

        target_only_summary = corpus(target_only_rows, "clean_errors", "enhanced_errors")
        mixture_summary = corpus(positive_mix_rows, "mixture_errors", "enhanced_errors")
        nonempty_threshold = 0.10
        nonempty_count = sum(int(float(row["output_to_input_rms"]) > nonempty_threshold) for row in absent_rows)
        bootstrap = bootstrap_cluster_p(positive_mix_rows)
        target_only_delta = target_only_summary["right_cer"] - target_only_summary["left_cer"]
        if mixture_summary["left_cer"] > 0:
            relative_reduction = (mixture_summary["left_cer"] - mixture_summary["right_cer"]) / mixture_summary["left_cer"]
        else:
            relative_reduction = None
        helped = sum(max(0, int(row["mixture_errors"]) - int(row["enhanced_errors"])) for row in positive_mix_rows)
        harmed = sum(max(0, int(row["enhanced_errors"]) - int(row["mixture_errors"])) for row in positive_mix_rows)
        failure_for_seed = []
        for row in positive_mix_rows:
            if int(row["delta_errors"]) > 0:
                failure_for_seed.append({"type": "harmed_positive", **row})
        for row in target_only_rows:
            if int(row["enhanced_minus_clean_errors"]) > 0:
                failure_for_seed.append({"type": "target_only_harmed", **row})
        for row in absent_rows:
            if float(row["output_to_input_rms"]) > nonempty_threshold:
                failure_for_seed.append({"type": "target_absent_nonempty", **row})
        failure_rows.extend(failure_for_seed)
        deterministic_records = raw_receipt.get("deterministic_dev") or raw_receipt.get("deterministic") or {}
        deterministic = bool(deterministic_records.get(str(seed), {}).get("exact"))
        gates = {
            "target_only_degradation_lt_0_005": bool(target_only_delta < float(config["external_gates"]["target_only_cer_degradation_max"])),
            "mixture_relative_reduction_ge_0_15": bool(relative_reduction is not None and relative_reduction >= float(config["external_gates"]["target_present_mixture_relative_cer_reduction_min"])),
            "target_absent_nonempty_rate_le_0_01": bool(nonempty_count / max(len(absent_rows), 1) <= float(config["external_gates"]["target_absent_nonempty_rate_max"])),
            "paired_cluster_bootstrap_p_lt_0_05": bool(bootstrap.get("p_value_delta_ge_zero") is not None and bootstrap["p_value_delta_ge_zero"] < float(config["external_gates"]["paired_cluster_bootstrap_p_max"])),
            "deterministic_exact": deterministic,
            "source_hashes_match": bool(source_check["all_match"]),
        }
        seed_metrics[str(seed)] = {
            "target_only": target_only_summary,
            "mixture": mixture_summary,
            "relative_cer_reduction_vs_mixture": relative_reduction,
            "helped_characters": helped,
            "harmed_characters": harmed,
            "target_absent": {
                "rows": len(absent_rows),
                "nonempty_threshold_ratio": nonempty_threshold,
                "nonempty_count": nonempty_count,
                "nonempty_rate": nonempty_count / max(len(absent_rows), 1),
            },
            "wrong_enrollment": {
                "rows": len(wrong_metrics),
                "correct_target_corr_mean": float(np.mean([row["correct_output_target_corr"] for row in wrong_metrics])) if wrong_metrics else None,
                "wrong_target_corr_mean": float(np.mean([row["wrong_output_target_corr"] for row in wrong_metrics])) if wrong_metrics else None,
            },
            "bootstrap": bootstrap,
            "failure_count": len(failure_for_seed),
            "gates": gates,
        }

    all_seed_metrics = list(seed_metrics.values())
    pass_by_seed = [all(item["gates"].values()) for item in all_seed_metrics]
    direction_consistent = all(
        item["relative_cer_reduction_vs_mixture"] is not None and item["relative_cer_reduction_vs_mixture"] >= 0
        for item in all_seed_metrics
    )
    all_gates = {
        "each_seed_external_gates_pass": bool(pass_by_seed and all(pass_by_seed)),
        "seed_direction_consistent": direction_consistent,
        "source_hashes_match": bool(source_check["all_match"]),
    }
    go = bool(all(all_gates.values()))
    evaluated_path = evaluated_root / "evaluated_rows.jsonl"
    failures_path = evaluated_root / "failure_rows.jsonl"
    canonical_jsonl(evaluated_path, evaluated_rows)
    canonical_jsonl(failures_path, failure_rows)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    receipt = {
        "schema_version": 1,
        "protocol_id": str(raw_receipt.get("protocol_id") or config["protocol_id"]),
        "artifact_type": "v27c_external_pse_gate",
        "status": "GO_TO_V27C_A_BLIND_SHADOW" if go else "NO_GO_V27C_SELF_TRAINED_PSE_KEEP_V5",
        "decision": "GO_TO_V27C_A_BLIND_SHADOW" if go else "NO_GO_V27C_SELF_TRAINED_PSE_KEEP_V5",
        "created_at": utc_now(),
        "external_only": True,
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "formal_submission_modified": False,
        "raw_receipt": {"path": str(raw_receipt_path), "sha256": sha256_file(raw_receipt_path)},
        "raw_jsonl": {"path": str(raw_path), "sha256": sha256_file(raw_path), "rows": len(raw_rows)},
        "source_manifest": {**source_check, "path": str(source_manifest_path), "sha256": sha256_file(source_manifest_path)},
        "test_recipe": {"path": str(output_root / "recipes" / "test.jsonl"), "sha256": sha256_file(output_root / "recipes" / "test.jsonl"), "rows": len(recipes)},
        "runtime": {
            "python": sys.executable,
            "asr_model": "iic/SenseVoiceSmall",
            "asr_model_load_seconds": round(asr_load_seconds, 6),
            "asr_calls": len(asr_cache),
            "asr_latency_mean_ms": round(float(np.mean(asr_latencies) * 1000), 6) if asr_latencies else None,
            "asr_latency_p95_ms": round(float(np.quantile(asr_latencies, 0.95) * 1000), 6) if asr_latencies else None,
            "memory_after_evaluation": memory_snapshot(process, torch),
        },
        "metrics_by_seed": seed_metrics,
        "gates": {**all_gates, "decision_gate": go},
        "evaluated_rows": {"path": str(evaluated_path), "sha256": sha256_file(evaluated_path), "rows": len(evaluated_rows)},
        "failure_rows": {"path": str(failures_path), "sha256": sha256_file(failures_path), "rows": len(failure_rows)},
        "notes": [
            "References and CER were joined only after the raw PSE JSONL and source hashes were sealed.",
            "The external result does not alter V5, src/infer.py, run_final.ps1, or the formal submission JSON.",
            "If this gate fails, no additional generic ASR candidate is added; V5 remains the submission baseline.",
        ],
    }
    atomic_json(gate_path, receipt, refuse_existing=True)
    print(json.dumps({"status": receipt["status"], "gates": receipt["gates"], "metrics_by_seed": seed_metrics, "receipt": str(gate_path)}, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("freeze", "embeddings", "train", "raw", "evaluate"):
        item = sub.add_parser(name)
        item.add_argument("--config", default=str(DEFAULT_CONFIG))
        item.add_argument("--source-root", default=None)
        item.add_argument("--external-root", default=None)
        item.add_argument("--device", default="cuda")
        item.add_argument("--seed", type=int, default=None)
        if name == "evaluate":
            item.add_argument("--gate-output", default=None)
            item.add_argument("--evaluation-root", default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "freeze":
        freeze(args)
    elif args.command == "embeddings":
        embeddings(args)
    elif args.command == "train":
        train(args)
    elif args.command == "raw":
        raw(args)
    elif args.command == "evaluate":
        evaluate(args)
    else:
        raise SystemExit(f"unknown command: {args.command}")


if __name__ == "__main__":
    main()
