"""V27d external-only phase-consistent synthesis control.

V27d reuses the frozen V27c mask checkpoints and frozen external test recipes.
The only changed variable is the inverse STFT: an analytic irfft overlap-add
using the same Hann analysis window and its squared overlap denominator.  No
threshold, model, enrollment, or Dataset A path is changed.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

from .v27c_external_pse import AudioStore
from .v27c_external_pse import DEFAULT_CONFIG as V27C_CONFIG
from .v27c_external_pse import enhance_waveform as legacy_enhance_waveform
from .v27c_external_pse import load_embeddings
from .v27c_external_pse import load_model_checkpoint
from .v27c_external_pse import normalized_magnitude
from .v27c_external_pse import read_json
from .v27c_external_pse import read_recipes
from .v27c_external_pse import render_recipe
from .v27c_external_pse import rms
from .v27c_external_pse import seal_source_manifest
from .v27c_external_pse import sha256_file
from .v27c_external_pse import torch_stft
from .v27c_external_pse import write_wav
from .v27c_external_pse import atomic_json
from .v27c_external_pse import canonical_json


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "v27d_phase_consistent_pse_protocol.json"
V27C_ROOT = Path(r"D:\XH-202615_V27c_external_pse")
V27D_ROOT = Path(r"D:\XH-202615_V27d_phase_consistent_pse")
SOURCE_ROOT = Path(r"D:\XH-202615_V25b_external_data\phase1")
SAMPLE_RATE = 16000
N_FFT = 512
WIN_LENGTH = 400
HOP_LENGTH = 160


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_v27d_config() -> dict[str, Any]:
    value = read_json(CONFIG)
    if value.get("protocol_id") != "XH-202615-V27d-phase-consistent-conditioned-pse-v1":
        raise RuntimeError("unexpected V27d protocol ID")
    return value


def phase_consistent_istft(spec: Any, wanted_length: int) -> np.ndarray:
    import torch

    if spec.ndim != 2 or spec.shape[0] != N_FFT // 2 + 1:
        raise RuntimeError(f"unexpected STFT shape: {tuple(spec.shape)}")
    # torch.stft pads the 400-sample analysis window to 512 samples, hence the
    # fixed 56-sample frame offset on inverse rFFT.
    padded_frames = torch.fft.irfft(spec, n=N_FFT, dim=0)
    offset = (N_FFT - WIN_LENGTH) // 2
    frames = padded_frames[offset : offset + WIN_LENGTH]
    window = torch.hann_window(WIN_LENGTH, dtype=frames.dtype, device=frames.device)
    frame_count = frames.shape[1]
    output_length = max(WIN_LENGTH, (frame_count - 1) * HOP_LENGTH + WIN_LENGTH)
    numerator = torch.zeros(output_length, dtype=frames.dtype, device=frames.device)
    denominator = torch.zeros(output_length, dtype=frames.dtype, device=frames.device)
    window_squared = window.square()
    for index in range(frame_count):
        start = index * HOP_LENGTH
        numerator[start : start + WIN_LENGTH] += frames[:, index]
        denominator[start : start + WIN_LENGTH] += window_squared
    output = torch.where(denominator > 1e-7, numerator / denominator.clamp_min(1e-7), torch.zeros_like(numerator))
    value = output.detach().cpu().numpy().astype(np.float32, copy=False)
    if value.size < wanted_length:
        value = np.pad(value, (0, wanted_length - value.size))
    return value[:wanted_length]


def phase_consistent_enhance(model: Any, audio: np.ndarray, embedding: np.ndarray, device: Any):
    import torch

    spec = torch_stft(audio)
    features, _ = normalized_magnitude(spec)
    with torch.no_grad():
        mask = model(
            features.unsqueeze(0).to(device),
            torch.from_numpy(np.asarray(embedding, dtype=np.float32)).view(1, -1).to(device),
        )[0].detach().cpu().clamp(0.0, 1.0)
    enhanced_spec = spec * mask.transpose(0, 1).to(spec.dtype)
    waveform = phase_consistent_istft(enhanced_spec, max(1, int(audio.size)))
    waveform = np.nan_to_num(waveform, nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(waveform))) if waveform.size else 0.0
    if peak > 0.98:
        waveform = waveform * (0.98 / peak)
    stats = {
        "mask_mean": float(mask.mean().item()),
        "mask_p95": float(torch.quantile(mask, 0.95).item()),
        "mask_active_ratio": float((mask >= 0.5).float().mean().item()),
        "input_rms": rms(audio),
        "output_rms": rms(waveform),
    }
    return waveform, stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    config = load_v27d_config()
    v27c_config = read_json(V27C_CONFIG)
    if (V27D_ROOT / "raw_test" / "pse_raw_receipt.json").exists():
        raise FileExistsError(f"refusing a second V27d root: {V27D_ROOT}")
    if not V27C_ROOT.is_dir() or not SOURCE_ROOT.is_dir():
        raise FileNotFoundError("V27c external root or source root is missing")
    source_recipe = V27C_ROOT / "recipes" / "test.jsonl"
    if sha256_file(source_recipe) != config["dataset_boundary"]["test_recipe_sha256"]:
        raise RuntimeError("V27c frozen test recipe SHA256 mismatch")
    V27D_ROOT.mkdir(parents=True, exist_ok=True)
    recipes_root = V27D_ROOT / "recipes"
    recipes_root.mkdir(parents=True, exist_ok=True)
    recipe_path = recipes_root / "test.jsonl"
    if recipe_path.exists():
        if sha256_file(recipe_path) != config["dataset_boundary"]["test_recipe_sha256"]:
            raise RuntimeError("existing V27d test recipe SHA256 mismatch")
    else:
        recipe_path.write_bytes(source_recipe.read_bytes())
    recipes = read_recipes(recipe_path)
    source_manifest_path = V27D_ROOT / "test_source_manifest.jsonl"
    if not source_manifest_path.exists():
        source_manifest_path = seal_source_manifest(SOURCE_ROOT, V27D_ROOT, recipes)
    embeddings = load_embeddings(V27C_ROOT)
    import torch

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("V27d requires CUDA")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["MODELSCOPE_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    store = AudioStore(SOURCE_ROOT, cache_bytes=256 * 1024 * 1024)
    raw_root = V27D_ROOT / "raw_test"
    raw_root.mkdir(parents=True, exist_ok=True)
    raw_path = raw_root / "pse_raw.jsonl"
    partial = raw_path.with_name(f".{raw_path.name}.{os.getpid()}.partial")
    stale_partials = sorted(raw_root.glob(".pse_raw.jsonl.*.partial"))
    existing_partial = stale_partials[0] if stale_partials else None
    raw_rows: list[dict[str, Any]] = []
    if existing_partial is not None:
        for line in existing_partial.read_text(encoding="utf-8").splitlines():
            if line.strip():
                raw_rows.append(json.loads(line))
        if len(raw_rows) not in {0, len(recipes) * 2}:
            raise RuntimeError(f"partial V27d raw has unexpected row count: {len(raw_rows)}")
        if raw_rows and {int(row["model_seed"]) for row in raw_rows} != {20260810}:
            raise RuntimeError("partial V27d raw contains an unexpected seed")
        if existing_partial != partial:
            existing_partial.replace(partial)
    completed_seeds = {int(row["model_seed"]) for row in raw_rows}
    runtime: dict[str, Any] = {}
    deterministic: dict[str, Any] = {}
    seeds = [20260810, 20260811]
    started = time.perf_counter()
    with partial.open("a" if raw_rows else "w", encoding="utf-8", newline="\n") as handle:
        for seed in seeds:
            checkpoint = V27C_ROOT / "training" / f"seed_{seed}" / "pse_conditioned_irm_film_v0_1.pt"
            if sha256_file(checkpoint) != config["base_candidate"]["checkpoint_sha256"][str(seed)]:
                raise RuntimeError(f"V27c checkpoint hash mismatch for seed {seed}")
            model, checkpoint_payload = load_model_checkpoint(v27c_config, checkpoint, device)
            dev_recipe = read_recipes(V27C_ROOT / "recipes" / "dev.jsonl")[0]
            dev_rendered = render_recipe(dev_recipe, store)
            dev_key = f"{dev_recipe['enrollment']['dataset_id']}::{dev_recipe['enrollment']['path']}"
            first_dev, _ = phase_consistent_enhance(model, dev_rendered["mixture"], embeddings[dev_key], device)
            second_dev, _ = phase_consistent_enhance(model, dev_rendered["mixture"], embeddings[dev_key], device)
            deterministic[str(seed)] = {
                "exact": bool(np.array_equal(first_dev, second_dev)),
                "max_abs_diff": float(np.max(np.abs(first_dev - second_dev))),
                "identity_reconstruction_note": "phase-consistent overlap-add; no test labels used",
            }
            if seed in completed_seeds:
                import soundfile as sf

                seed_rows = [row for row in raw_rows if int(row["model_seed"]) == seed]
                mixture_paths = sorted({str(row["mixture_path"]) for row in seed_rows})
                audio_seconds = sum(float(sf.info(path).frames / sf.info(path).samplerate) for path in mixture_paths)
                latencies = [float(row["elapsed_s"]) for row in seed_rows]
                runtime[str(seed)] = {
                    "checkpoint": str(checkpoint),
                    "checkpoint_sha256": sha256_file(checkpoint),
                    "parameter_count": int(checkpoint_payload["parameter_count"]),
                    "inference_seconds": round(float(sum(latencies)), 6),
                    "latency_mean_ms": round(float(np.mean(latencies) * 1000), 6),
                    "latency_p95_ms": round(float(np.quantile(latencies, 0.95) * 1000), 6),
                    "audio_seconds": round(float(audio_seconds), 6),
                    "rtf": round(float(sum(latencies) / max(audio_seconds, 1e-8)), 6),
                    "row_count": len(seed_rows),
                    "resumed_from_unsealed_partial": True,
                }
                continue
            latencies: list[float] = []
            audio_seconds = 0.0
            infer_start = time.perf_counter()
            for recipe in recipes:
                rendered = render_recipe(recipe, store)
                mixture = rendered["mixture"]
                recipe_id = str(recipe["recipe_id"])
                mixture_path = raw_root / "mixtures" / f"{recipe_id}.wav"
                if not mixture_path.exists():
                    write_wav(mixture_path, mixture)
                audio_seconds += mixture.size / SAMPLE_RATE
                for kind, field in (("correct", "enrollment"), ("wrong", "wrong_enrollment")):
                    enrollment_payload = recipe[field]
                    key = f"{enrollment_payload['dataset_id']}::{enrollment_payload['path']}"
                    start = time.perf_counter()
                    enhanced, stats = phase_consistent_enhance(model, mixture, embeddings[key], device)
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - start
                    latencies.append(elapsed)
                    output_path = raw_root / "outputs" / f"seed_{seed}" / f"{recipe_id}__{kind}.wav"
                    write_wav(output_path, enhanced)
                    row = {
                        "schema_version": 1,
                        "row_id": f"seed_{seed}/{recipe_id}/{kind}",
                        "model_seed": seed,
                        "recipe_id": recipe_id,
                        "enrollment_kind": kind,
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
            torch.cuda.synchronize()
            runtime[str(seed)] = {
                "checkpoint": str(checkpoint),
                "checkpoint_sha256": sha256_file(checkpoint),
                "parameter_count": int(checkpoint_payload["parameter_count"]),
                "inference_seconds": round(time.perf_counter() - infer_start, 6),
                "latency_mean_ms": round(float(np.mean(latencies) * 1000), 6),
                "latency_p95_ms": round(float(np.quantile(latencies, 0.95) * 1000), 6),
                "audio_seconds": round(float(audio_seconds), 6),
                "rtf": round(float(sum(latencies) / max(audio_seconds, 1e-8)), 6),
                "row_count": len([row for row in raw_rows if row["model_seed"] == seed]),
            }
    os.replace(partial, raw_path)
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v27d_phase_consistent_external_raw",
        "status": "RAW_TEST_SEALED",
        "created_at": utc_now(),
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "formal_submission_modified": False,
        "base_candidate": config["base_candidate"],
        "test_recipe": {"path": str(recipe_path), "sha256": sha256_file(recipe_path), "rows": len(recipes)},
        "source_manifest": {"path": str(source_manifest_path), "sha256": sha256_file(source_manifest_path)},
        "raw_jsonl": {"path": str(raw_path), "sha256": sha256_file(raw_path), "rows": len(raw_rows)},
        "synthesis": config["synthesis"],
        "runtime": runtime,
        "deterministic": deterministic,
        "total_elapsed_s": round(time.perf_counter() - started, 6),
        "labels_joined": False,
        "notes": [
            "Only inverse STFT synthesis differs from the frozen V27c checkpoint path.",
            "Raw rows contain no references, CER, or target labels.",
        ],
    }
    atomic_json(raw_root / "pse_raw_receipt.json", receipt, refuse_existing=True)
    print(json.dumps({"status": receipt["status"], "rows": len(raw_rows), "raw_sha256": receipt["raw_jsonl"]["sha256"], "receipt": str(raw_root / 'pse_raw_receipt.json')}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
