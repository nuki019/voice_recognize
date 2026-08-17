"""Run the non-A V27b MossFormer2 + CAM++ identity smoke.

This tool is deliberately external-data-only. It creates deterministic two-speaker
mixtures from AISHELL-3, separates them with the fixed ClearVoice checkpoint, and
uses CAM++ enrollment scoring to inspect track identity. It does not import
``src.infer`` or touch Dataset A.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import soundfile as sf


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


SAMPLE_RATE = 16_000
SEED = 20260810
DEFAULT_DATA_ROOT = Path(
    r"D:\XH-202615_V25b_external_data\phase1\source_audio\aishell3_slr93"
)
DEFAULT_WEIGHT_DIR = Path(r"D:\XH-202615_V27b_source_audit\MossFormer2_SS_16K")
DEFAULT_RUN_ROOT = Path(r"D:\XH-202615_V27b_external_identity_smoke")
WEIGHT_NAME = "last_best_checkpoint.pt"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def write_wav(path: Path, audio: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.asarray(audio, dtype=np.float32), SAMPLE_RATE, subtype="PCM_16")


def read_resampled(path: Path) -> np.ndarray:
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=False)
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sample_rate != SAMPLE_RATE:
        import librosa

        audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=SAMPLE_RATE)
    audio = np.asarray(audio, dtype=np.float32)
    audio = audio - float(audio.mean())
    return audio


def rms(audio: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(audio), dtype=np.float64) + 1e-12))


def normalize_for_mix(audio: np.ndarray, target_rms: float = 0.0562) -> np.ndarray:
    value = np.asarray(audio, dtype=np.float32)
    return value * (target_rms / max(rms(value), 1e-8))


def normalized_corr(left: np.ndarray, right: np.ndarray) -> float:
    n = min(left.size, right.size)
    if n == 0:
        return 0.0
    left = left[:n].astype(np.float64) - float(left[:n].mean())
    right = right[:n].astype(np.float64) - float(right[:n].mean())
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    if denominator <= 1e-12:
        return 0.0
    return float(np.dot(left, right) / denominator)


def si_sdr(estimate: np.ndarray, reference: np.ndarray) -> float:
    n = min(estimate.size, reference.size)
    if n == 0:
        return float("-inf")
    estimate = estimate[:n].astype(np.float64)
    reference = reference[:n].astype(np.float64)
    estimate -= float(estimate.mean())
    reference -= float(reference.mean())
    projection = np.dot(estimate, reference) / (np.dot(reference, reference) + 1e-12)
    target = projection * reference
    error = estimate - target
    return float(
        10.0
        * math.log10((np.dot(target, target) + 1e-12) / (np.dot(error, error) + 1e-12))
    )


def snapshot_memory(process: psutil.Process, torch: Any) -> dict[str, Any]:
    result: dict[str, Any] = {
        "rss_mb": round(process.memory_info().rss / (1024 * 1024), 3)
    }
    if torch.cuda.is_available():
        result.update(
            {
                "cuda_allocated_mb": round(
                    torch.cuda.memory_allocated() / (1024 * 1024), 3
                ),
                "cuda_reserved_mb": round(
                    torch.cuda.memory_reserved() / (1024 * 1024), 3
                ),
                "cuda_peak_allocated_mb": round(
                    torch.cuda.max_memory_allocated() / (1024 * 1024), 3
                ),
                "cuda_peak_reserved_mb": round(
                    torch.cuda.max_memory_reserved() / (1024 * 1024), 3
                ),
            }
        )
    return result


def make_checkpoint_runtime(weight_dir: Path, run_root: Path) -> Path:
    source = weight_dir / WEIGHT_NAME
    if not source.is_file():
        raise FileNotFoundError(source)
    checkpoint_dir = run_root / "checkpoints" / "MossFormer2_SS_16K"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    target = checkpoint_dir / WEIGHT_NAME
    if target.exists():
        if sha256_file(target) != sha256_file(source):
            raise RuntimeError(f"runtime checkpoint hash mismatch: {target}")
    else:
        try:
            os.link(source, target)
        except OSError:
            shutil.copy2(source, target)
    pointer = checkpoint_dir / "last_best_checkpoint"
    if pointer.exists() and pointer.read_text(encoding="utf-8").strip() != WEIGHT_NAME:
        raise RuntimeError(f"unexpected ClearVoice checkpoint pointer: {pointer}")
    if not pointer.exists():
        pointer.write_text(WEIGHT_NAME + "\n", encoding="utf-8")
    return checkpoint_dir


def select_external_files(data_root: Path, case_count: int) -> list[dict[str, Path]]:
    test_root = data_root / "test" / "wav"
    speakers = []
    for speaker_dir in sorted(test_root.iterdir()):
        if not speaker_dir.is_dir():
            continue
        files = sorted(speaker_dir.glob("*.wav"))
        if len(files) >= 3:
            speakers.append((speaker_dir.name, files))
    if len(speakers) < case_count * 3:
        raise RuntimeError(
            f"AISHELL-3 external speaker pool too small: {len(speakers)} < {case_count * 3}"
        )
    cases: list[dict[str, Path]] = []
    for index in range(case_count):
        target_name, target_files = speakers[index * 3]
        interferer_name, interferer_files = speakers[index * 3 + 1]
        random_name, random_files = speakers[index * 3 + 2]
        cases.append(
            {
                "case_id": Path(f"case_{index + 1:02d}"),
                "target_speaker": Path(target_name),
                "interferer_speaker": Path(interferer_name),
                "random_speaker": Path(random_name),
                "target_command": target_files[0],
                "correct_enrollment": target_files[1],
                "interferer_command": interferer_files[0],
                "wrong_enrollment": interferer_files[1],
                "random_enrollment": random_files[0],
            }
        )
    return cases


def bootstrap_lower(values: list[float], seed: int = SEED, draws: int = 2000) -> float | None:
    if not values:
        return None
    rng = np.random.default_rng(seed)
    samples = rng.choice(np.asarray(values, dtype=np.float64), size=(draws, len(values)), replace=True)
    means = samples.mean(axis=1)
    return float(np.quantile(means, 0.025))


def prepare_case(case: dict[str, Path], case_dir: Path) -> dict[str, Any]:
    target = normalize_for_mix(read_resampled(case["target_command"]))
    interferer = normalize_for_mix(read_resampled(case["interferer_command"]))
    length = min(target.size, interferer.size)
    target = target[:length]
    interferer = interferer[:length]
    mixture = np.clip(target + interferer, -0.99, 0.99).astype(np.float32)
    write_wav(case_dir / "mixture.wav", mixture)
    write_wav(case_dir / "enrollment_correct.wav", read_resampled(case["correct_enrollment"]))
    write_wav(case_dir / "enrollment_wrong.wav", read_resampled(case["wrong_enrollment"]))
    write_wav(case_dir / "enrollment_random.wav", read_resampled(case["random_enrollment"]))
    write_wav(case_dir / "enrollment_zero.wav", np.zeros(SAMPLE_RATE, dtype=np.float32))
    return {
        "case_id": case["case_id"].name,
        "target_speaker": case["target_speaker"].name,
        "interferer_speaker": case["interferer_speaker"].name,
        "random_speaker": case["random_speaker"].name,
        "source_target": str(case["target_command"]),
        "source_interferer": str(case["interferer_command"]),
        "source_correct_enrollment": str(case["correct_enrollment"]),
        "source_wrong_enrollment": str(case["wrong_enrollment"]),
        "source_random_enrollment": str(case["random_enrollment"]),
        "mixture_wav": str(case_dir / "mixture.wav"),
        "enrollment_wavs": {
            key: str(case_dir / f"enrollment_{key}.wav")
            for key in ("correct", "wrong", "random", "zero")
        },
        "target_waveform": target,
        "interferer_waveform": interferer,
    }


def normalize_tracks(value: Any) -> np.ndarray:
    tracks = np.asarray(value, dtype=np.float32)
    if tracks.ndim == 3:
        tracks = tracks[:, 0, :]
    elif tracks.ndim != 2:
        raise RuntimeError(f"unexpected MossFormer2 output shape: {tracks.shape}")
    if tracks.shape[0] != 2:
        raise RuntimeError(f"expected two separated tracks, got {tracks.shape}")
    return tracks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--weight-dir", type=Path, default=DEFAULT_WEIGHT_DIR)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--case-count", type=int, default=4)
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    output_dir = run_root / "outputs"
    receipt_path = run_root / "v27b_external_identity_smoke_receipt.json"
    if receipt_path.exists():
        raise RuntimeError(f"refusing a second smoke run: {receipt_path}")
    if not args.data_root.is_dir():
        raise FileNotFoundError(args.data_root)
    if not args.weight_dir.is_dir():
        raise FileNotFoundError(args.weight_dir)

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["MODELSCOPE_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    np.random.seed(SEED)
    checkpoint_dir = make_checkpoint_runtime(args.weight_dir, run_root)

    import torch

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    process = psutil.Process(os.getpid())
    if not torch.cuda.is_available():
        raise RuntimeError("V27b identity smoke requires CUDA")

    # ClearVoice resolves its relative checkpoint path from the current working
    # directory. The isolated run root contains only the fixed local pointer and
    # a hard link/copy of the audited checkpoint.
    previous_cwd = Path.cwd()
    os.chdir(run_root)
    try:
        from clearvoice import ClearVoice
        from src.speaker import FunASRSpeakerVerifier

        load_start = time.perf_counter()
        separator = ClearVoice("speech_separation", ["MossFormer2_SS_16K"])
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        load_seconds = time.perf_counter() - load_start
        load_memory = snapshot_memory(process, torch)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        cases = select_external_files(args.data_root, args.case_count)
        prepared: list[dict[str, Any]] = []
        for case in cases:
            prepared.append(prepare_case(case, output_dir / case["case_id"]))

        verifier = FunASRSpeakerVerifier(model="cam++", device="cuda")
        rows: list[dict[str, Any]] = []
        separation_seconds: list[float] = []
        deterministic_exact = None
        all_track_files: list[str] = []
        for index, item in enumerate(prepared):
            mixture = read_resampled(Path(item["mixture_wav"]))
            start = time.perf_counter()
            first = normalize_tracks(separator(np.expand_dims(mixture, axis=0)))
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            separation_seconds.append(elapsed)
            if not np.isfinite(first).all() or any(rms(track) <= 1e-8 for track in first):
                raise RuntimeError(f"invalid MossFormer2 output for {item['case_id']}")
            track_paths = []
            for track_index, track in enumerate(first):
                path = output_dir / item["case_id"] / f"track_{track_index + 1}.wav"
                write_wav(path, track)
                track_paths.append(path)
                all_track_files.append(str(path))

            if index == 0:
                second = normalize_tracks(separator(np.expand_dims(mixture, axis=0)))
                deterministic_exact = bool(np.array_equal(first, second))
                item["deterministic_max_abs_diff"] = float(np.max(np.abs(first - second)))

            target = item["target_waveform"]
            interferer = item["interferer_waveform"]
            target_sdr = [si_sdr(track, target) for track in first]
            interferer_sdr = [si_sdr(track, interferer) for track in first]
            target_track = int(np.argmax(np.asarray(target_sdr) - np.asarray(interferer_sdr)))
            track_quality = []
            for track_index, track in enumerate(first):
                track_quality.append(
                    {
                        "track": track_index,
                        "rms": rms(track),
                        "target_si_sdr_db": target_sdr[track_index],
                        "interferer_si_sdr_db": interferer_sdr[track_index],
                        "target_corr": normalized_corr(track, target),
                        "interferer_corr": normalized_corr(track, interferer),
                        "target_rms_ratio": rms(track) / max(rms(target), 1e-8),
                    }
                )
            scores: dict[str, list[float] | dict[str, Any]] = {}
            for enrollment_name, enrollment_path in item["enrollment_wavs"].items():
                enrollment_scores: list[float] = []
                error = None
                for track_path in track_paths:
                    try:
                        enrollment_scores.append(
                            float(verifier.score(Path(enrollment_path), track_path).score)
                        )
                    except Exception as exc:  # zero enrollment may be rejected by CAM++
                        error = f"{type(exc).__name__}: {exc}"
                        break
                if error is not None:
                    scores[enrollment_name] = {"status": "error", "error": error}
                else:
                    scores[enrollment_name] = {
                        "status": "ok",
                        "track_scores": enrollment_scores,
                        "selected_track": int(np.argmax(enrollment_scores)),
                        "score_gap": float(max(enrollment_scores) - min(enrollment_scores)),
                    }
            correct = scores["correct"]
            wrong = scores["wrong"]
            if correct.get("status") == "ok" and wrong.get("status") == "ok":
                correct_wrong_gap = float(
                    correct["track_scores"][target_track]
                    - wrong["track_scores"][target_track]
                )
                correct_margin = float(
                    correct["track_scores"][target_track]
                    - correct["track_scores"][1 - target_track]
                )
            else:
                correct_wrong_gap = None
                correct_margin = None
            rows.append(
                {
                    "case_id": item["case_id"],
                    "target_speaker": item["target_speaker"],
                    "interferer_speaker": item["interferer_speaker"],
                    "random_speaker": item["random_speaker"],
                    "target_track_by_external_reference": target_track,
                    "track_quality": track_quality,
                    "enrollment_scores": scores,
                    "correct_selected_target": bool(
                        correct.get("status") == "ok"
                        and correct.get("selected_track") == target_track
                    ),
                    "wrong_selected_interferer": bool(
                        wrong.get("status") == "ok"
                        and wrong.get("selected_track") == 1 - target_track
                    ),
                    "correct_wrong_target_track_gap": correct_wrong_gap,
                    "correct_target_track_margin": correct_margin,
                    "separation_seconds": round(elapsed, 6),
                    "track_files": [str(path) for path in track_paths],
                }
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        inference_memory = snapshot_memory(process, torch)
    finally:
        os.chdir(previous_cwd)

    gaps = [
        float(row["correct_wrong_target_track_gap"])
        for row in rows
        if row["correct_wrong_target_track_gap"] is not None
    ]
    correct_accuracy = sum(row["correct_selected_target"] for row in rows) / max(len(rows), 1)
    wrong_accuracy = sum(row["wrong_selected_interferer"] for row in rows) / max(len(rows), 1)
    zero_statuses = [row["enrollment_scores"]["zero"].get("status") for row in rows]
    all_scores = [
        row["enrollment_scores"][name].get("track_scores")
        for row in rows
        for name in ("correct", "wrong", "random")
        if row["enrollment_scores"][name].get("status") == "ok"
    ]
    score_spread = None
    if all_scores:
        score_spread = float(np.std(np.asarray(all_scores, dtype=np.float64)))
    anomaly_flags = []
    for row in rows:
        if any(not np.isfinite(item["target_si_sdr_db"]) for item in row["track_quality"]):
            anomaly_flags.append({"case_id": row["case_id"], "type": "nonfinite_sdr"})
        if abs(
            row["track_quality"][0]["target_corr"]
            - row["track_quality"][1]["target_corr"]
        ) < 1e-5:
            anomaly_flags.append({"case_id": row["case_id"], "type": "near_duplicate_target_corr"})

    source_files = [args.weight_dir / WEIGHT_NAME]
    for row in prepared:
        source_files.extend(
            [
                Path(row["source_target"]),
                Path(row["source_interferer"]),
                Path(row["source_correct_enrollment"]),
                Path(row["source_wrong_enrollment"]),
                Path(row["source_random_enrollment"]),
            ]
        )
    manifest = [
        {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}
        for path in source_files
    ]
    receipt = {
        "schema_version": 1,
        "protocol_id": "XH-202615-V27b-external-identity-smoke",
        "created_at": utc_now(),
        "status": "IDENTITY_SMOKE_COMPLETE",
        "candidate": "MossFormer2_SS_16K + CAM++ enrollment-conditioned separate-select",
        "external_only": True,
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "formal_submission_modified": False,
        "data": {
            "root": str(args.data_root),
            "dataset": "AISHELL-3 SLR93 test, non-A external data",
            "sample_rate_used": SAMPLE_RATE,
            "case_count": len(rows),
            "speaker_disjoint_cases": True,
            "source_manifest": manifest,
        },
        "runtime": {
            "python": sys.executable,
            "python_version": sys.version,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "clearvoice_checkpoint_dir": str(checkpoint_dir),
            "checkpoint_sha256": sha256_file(args.weight_dir / WEIGHT_NAME),
            "model_load_seconds": round(load_seconds, 6),
            "mean_separation_seconds": round(float(np.mean(separation_seconds)), 6),
            "p95_separation_seconds": round(float(np.quantile(separation_seconds, 0.95)), 6),
            "load_memory": load_memory,
            "inference_memory": inference_memory,
            "parameter_count": int(
                sum(parameter.numel() for parameter in separator.models[0].model.parameters())
            ),
        },
        "metrics": {
            "correct_selection_accuracy": correct_accuracy,
            "wrong_enrollment_selects_interferer_accuracy": wrong_accuracy,
            "correct_wrong_target_track_gap_mean": float(np.mean(gaps)) if gaps else None,
            "correct_wrong_target_track_gap_median": float(np.median(gaps)) if gaps else None,
            "correct_wrong_target_track_gap_bootstrap_lower_95": bootstrap_lower(gaps),
            "score_spread_all_nonzero_enrollments": score_spread,
            "zero_enrollment_statuses": zero_statuses,
            "deterministic_exact_first_case": deterministic_exact,
        },
        "gates": {
            "correct_wrong_gap_ge_0_05": bool(gaps and float(np.mean(gaps)) >= 0.05),
            "correct_selection_all_cases": bool(rows and correct_accuracy == 1.0),
            "identity_effect_not_constant": bool(score_spread is not None and score_spread > 0.01),
            "deterministic_exact": bool(deterministic_exact),
            "zero_enrollment_handled": bool(all(status in {"ok", "error"} for status in zero_statuses)),
            "no_anomalies": not anomaly_flags,
            "asr_sir_gate": "PENDING_EXTERNAL_ASR_STAGE",
            "overall_identity_smoke": bool(
                gaps
                and float(np.mean(gaps)) >= 0.05
                and correct_accuracy == 1.0
                and score_spread is not None
                and score_spread > 0.01
                and deterministic_exact
                and not anomaly_flags
            ),
        },
        "anomalies": anomaly_flags,
        "rows": rows,
        "outputs": {
            "root": str(output_dir),
            "track_files": all_track_files,
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(receipt_path, receipt)
    print(
        json.dumps(
            {
                "status": receipt["status"],
                "overall_identity_smoke": receipt["gates"]["overall_identity_smoke"],
                "correct_selection_accuracy": correct_accuracy,
                "wrong_selection_accuracy": wrong_accuracy,
                "mean_gap": receipt["metrics"]["correct_wrong_target_track_gap_mean"],
                "gap_bootstrap_lower_95": receipt["metrics"]["correct_wrong_target_track_gap_bootstrap_lower_95"],
                "deterministic_exact": deterministic_exact,
                "receipt": str(receipt_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
