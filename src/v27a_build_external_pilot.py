#!/usr/bin/env python3
"""Materialize the already-frozen V27a external recipe into 16 kHz WAV files."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve, resample_poly


DEFAULT_EXTERNAL_ROOT = Path(r"D:\XH-202615_V25b_external_data\phase1")
DEFAULT_PILOT_ROOT = Path(r"D:\XH-202615_V27a_external_pilot")
SAMPLE_RATE = 16000


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path, block_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(block_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest().upper()


def stable_int(*parts: object) -> int:
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=True, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True, sort_keys=True, separators=(",", ":")))
            handle.write("\n")
    return sha256_file(path)


def load_audio(path: Path) -> np.ndarray:
    audio, sample_rate = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = np.mean(audio, axis=1, dtype=np.float32)
    audio = np.asarray(audio, dtype=np.float32)
    if audio.size == 0:
        raise RuntimeError(f"empty audio: {path}")
    if sample_rate != SAMPLE_RATE:
        gcd = math.gcd(int(sample_rate), SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // gcd, int(sample_rate) // gcd).astype(np.float32)
    audio = audio - np.mean(audio, dtype=np.float32)
    return audio


def rms(audio: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)) + 1e-12))


def append_or_tile(audio: np.ndarray, length: int, offset: int = 0) -> np.ndarray:
    if length <= 0:
        return np.zeros(0, dtype=np.float32)
    if audio.size == 0:
        raise RuntimeError("cannot tile empty audio")
    offset %= audio.size
    shifted = np.concatenate((audio[offset:], audio[:offset]))
    repeats = int(np.ceil(length / shifted.size))
    return np.tile(shifted, repeats)[:length].astype(np.float32, copy=False)


def scale_to_rms(audio: np.ndarray, desired_rms: float) -> np.ndarray:
    current = rms(audio)
    if current <= 1e-8:
        return np.zeros_like(audio)
    return (audio * (desired_rms / current)).astype(np.float32)


def apply_noise(target: np.ndarray, noise: np.ndarray, snr_db: float, seed: int) -> np.ndarray:
    noise_part = append_or_tile(noise, target.size, stable_int(seed, "noise_offset"))
    signal_rms = rms(target)
    noise_rms = rms(noise_part)
    if signal_rms <= 1e-8 or noise_rms <= 1e-8:
        raise RuntimeError("cannot create SNR mixture with silent source")
    desired_noise_rms = signal_rms / (10.0 ** (float(snr_db) / 20.0))
    return (target + scale_to_rms(noise_part, desired_noise_rms)).astype(np.float32)


def apply_rir(target: np.ndarray, rir: np.ndarray) -> np.ndarray:
    if rir.size == 0 or rms(rir) <= 1e-8:
        raise RuntimeError("RIR is empty or silent")
    # Keep the deterministic direct-plus-wet construction bounded while
    # retaining the room tail from the supplied RIRS_NOISES response.
    rir = rir / max(float(np.max(np.abs(rir))), 1e-6)
    wet = fftconvolve(target, rir, mode="full").astype(np.float32)
    wet = scale_to_rms(wet, rms(target))
    dry = np.pad(target, (0, max(0, wet.size - target.size)))
    if wet.size < dry.size:
        wet = np.pad(wet, (0, dry.size - wet.size))
    return (0.75 * dry + 0.25 * wet).astype(np.float32)


def apply_overlap(target: np.ndarray, interferer: np.ndarray, overlap_percent: int, sir_db: float) -> np.ndarray:
    if not 0 < overlap_percent <= 100:
        raise ValueError(f"invalid overlap: {overlap_percent}")
    start = int(round(target.size * (1.0 - overlap_percent / 100.0)))
    interferer_rms = rms(interferer)
    target_rms = rms(target)
    if interferer_rms <= 1e-8 or target_rms <= 1e-8:
        raise RuntimeError("cannot create overlap mixture with silent source")
    interferer = scale_to_rms(interferer, target_rms / (10.0 ** (float(sir_db) / 20.0)))
    output = np.zeros(max(target.size, start + interferer.size), dtype=np.float32)
    output[: target.size] += target
    output[start : start + interferer.size] += interferer
    return output


def limit_peak(audio: np.ndarray) -> np.ndarray:
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0.98:
        audio = audio * (0.98 / peak)
    return np.asarray(audio, dtype=np.float32)


def source_path(external_root: Path, relative: str) -> Path:
    path = (external_root / Path(relative)).resolve()
    try:
        path.relative_to(external_root.resolve())
    except ValueError as exc:
        raise RuntimeError(f"source path escaped external root: {relative}") from exc
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def materialize_recipe(recipe: dict[str, Any], external_root: Path) -> tuple[np.ndarray, dict[str, Any]]:
    target = load_audio(source_path(external_root, recipe["target"]["source_relpath"]))
    target_gain = 10.0 ** (float(recipe["target_gain_db"]) / 20.0)
    target = target * target_gain
    condition = str(recipe["condition"])
    transforms = [f"target_gain_db={recipe['target_gain_db']}"]
    if recipe.get("noise_relpath"):
        noise = load_audio(source_path(external_root, str(recipe["noise_relpath"])))
        target = apply_noise(target, noise, float(recipe["snr_db"]), int(recipe["recipe_seed"]))
        transforms.append(f"musan_snr_db={recipe['snr_db']}")
    if recipe.get("rir_relpath"):
        rir = load_audio(source_path(external_root, str(recipe["rir_relpath"])))
        target = apply_rir(target, rir)
        transforms.append("rir_direct_wet_75_25")
    if int(recipe["overlap_percent"]) > 0:
        interferer = load_audio(source_path(external_root, recipe["interferer"]["source_relpath"]))
        target = apply_overlap(target, interferer, int(recipe["overlap_percent"]), float(recipe["sir_db"]))
        transforms.append(f"non_target_sir_db={recipe['sir_db']}")
        transforms.append(f"overlap_percent={recipe['overlap_percent']}")
    return limit_peak(target), {"condition": condition, "transforms": transforms}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external-root", type=Path, default=DEFAULT_EXTERNAL_ROOT)
    parser.add_argument("--pilot-root", type=Path, default=DEFAULT_PILOT_ROOT)
    args = parser.parse_args()
    external_root = args.external_root.resolve()
    pilot_root = args.pilot_root.resolve()
    recipe_path = pilot_root / "v27a_external_recipe.jsonl"
    receipt_path = pilot_root / "v27a_external_source_recipe_receipt.json"
    source_manifest_path = pilot_root / "v27a_external_source_files.jsonl"
    if not recipe_path.is_file() or not receipt_path.is_file() or not source_manifest_path.is_file():
        raise FileNotFoundError("frozen V27a recipe/source receipt is incomplete")
    receipt = read_json(receipt_path)
    recipe_sha256 = sha256_file(recipe_path)
    source_manifest_sha256 = sha256_file(source_manifest_path)
    if recipe_sha256 != receipt["recipe"]["recipe_sha256"]:
        raise RuntimeError("frozen recipe SHA256 mismatch")
    if source_manifest_sha256 != receipt["recipe"]["source_file_manifest_sha256"]:
        raise RuntimeError("frozen source manifest SHA256 mismatch")
    recipes = read_jsonl(recipe_path)
    expected = int(receipt["recipe"]["recipe_count"])
    if len(recipes) != expected:
        raise RuntimeError(f"recipe count mismatch: {len(recipes)} != {expected}")

    waveform_root = pilot_root / "wav"
    manifest_rows: list[dict[str, Any]] = []
    for index, recipe in enumerate(recipes):
        audio, transform_info = materialize_recipe(recipe, external_root)
        wav_path = waveform_root / f"{recipe['recipe_id']}.wav"
        wav_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(wav_path), audio, SAMPLE_RATE, subtype="PCM_16")
        manifest_rows.append(
            {
                "schema_version": 1,
                "protocol_id": receipt["protocol_id"],
                "recipe_id": recipe["recipe_id"],
                "condition": recipe["condition"],
                "speaker_cluster": recipe["speaker_cluster"],
                "target_speaker_id": recipe["target"]["speaker_id"],
                "interferer_speaker_id": recipe["interferer"]["speaker_id"],
                "reference": recipe["reference"],
                "wav_path": str(wav_path),
                "sample_rate_hz": SAMPLE_RATE,
                "duration_s": round(float(audio.size / SAMPLE_RATE), 6),
                "wav_sha256": sha256_file(wav_path),
                "recipe_sha256": recipe_sha256,
                "transforms": transform_info["transforms"],
                "a_label_oracle": False,
            }
        )
        if (index + 1) % 64 == 0:
            print(f"materialized {index + 1}/{len(recipes)}", flush=True)

    manifest_path = pilot_root / "v27a_external_pilot_manifest.jsonl"
    manifest_sha256 = write_jsonl(manifest_path, manifest_rows)
    build_receipt = {
        "schema_version": 1,
        "protocol_id": receipt["protocol_id"],
        "artifact_type": "v27a_external_pilot_waveform_freeze",
        "status": "FROZEN_EXTERNAL_PILOT_MANIFEST",
        "created_at": utc_now(),
        "dataset_a_accessed": False,
        "training": False,
        "source_recipe": {
            "path": str(recipe_path),
            "sha256": recipe_sha256,
            "source_manifest_sha256": source_manifest_sha256,
        },
        "waveforms": {
            "root": str(waveform_root),
            "sample_rate_hz": SAMPLE_RATE,
            "count": len(manifest_rows),
            "manifest": str(manifest_path),
            "manifest_sha256": manifest_sha256,
            "format": "mono PCM_16 WAV",
        },
        "generation": {
            "fixed": True,
            "target_gain_only_for_low_volume": True,
            "noise_mixer": "RMS calibrated additive MUSAN",
            "rir_mixer": "75 percent dry plus 25 percent RMS matched wet",
            "overlap_mixer": "target starts at zero; interferer starts from overlap percent; SIR RMS calibrated",
        },
    }
    out_receipt = pilot_root / "v27a_external_pilot_freeze_receipt.json"
    if out_receipt.is_file():
        old = read_json(out_receipt)
        old_sha = old.get("waveforms", {}).get("manifest_sha256")
        if old_sha and old_sha != manifest_sha256:
            raise RuntimeError("existing pilot manifest differs; refusing overwrite")
    write_json(out_receipt, build_receipt)
    out_sha256 = sha256_file(out_receipt)
    (pilot_root / "v27a_external_pilot_freeze_receipt.sha256").write_text(
        f"{out_sha256} *{out_receipt.name}\n", encoding="ascii"
    )
    print(json.dumps({
        "status": build_receipt["status"],
        "count": len(manifest_rows),
        "manifest_sha256": manifest_sha256,
        "receipt_sha256": out_sha256,
        "pilot_root": str(pilot_root),
    }, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
