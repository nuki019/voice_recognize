"""Evaluate V27b separated tracks with SenseVoice on non-A AISHELL-3 audio.

The script consumes the sealed V27b identity-smoke tracks, runs the existing
SenseVoice/FunASR backend on clean target, 0 dB mixture, selected track, and
the other track, then joins AISHELL-3 references only after the raw ASR JSONL
has been sealed. It is an external smoke, not a Dataset A evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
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
DEFAULT_IDENTITY_RECEIPT = Path(
    r"D:\XH-202615_V27b_external_identity_smoke\v27b_external_identity_smoke_receipt.json"
)
DEFAULT_RUN_ROOT = Path(r"D:\XH-202615_V27b_external_asr_sir_smoke")
DEFAULT_DATA_ROOT = Path(
    r"D:\XH-202615_V25b_external_data\phase1\source_audio\aishell3_slr93"
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.{os.getpid()}.partial")
    partial.write_text(content, encoding="utf-8", newline="\n")
    os.replace(partial, path)


def atomic_json(path: Path, value: Any) -> None:
    atomic_write(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def read_resampled(path: Path) -> np.ndarray:
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=False)
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sample_rate != SAMPLE_RATE:
        import librosa

        audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=SAMPLE_RATE)
    return np.asarray(audio, dtype=np.float32)


def write_wav(path: Path, audio: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.asarray(audio, dtype=np.float32), SAMPLE_RATE, subtype="PCM_16")


def parse_aishell_references(content_path: Path) -> dict[str, str]:
    references: dict[str, str] = {}
    with content_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            fields = line.strip().split()
            if len(fields) < 3 or not fields[0].lower().endswith(".wav"):
                continue
            # AISHELL-3 content lines are: wav_id, character, pinyin, ...
            references[fields[0]] = "".join(fields[1::2])
    return references


def normalize_text(text: str | None) -> str:
    if text is None:
        return ""
    return "".join(str(text).strip().split()).lower()


def edit_distance(ref: str, hyp: str) -> int:
    if not ref:
        return len(hyp)
    if not hyp:
        return len(ref)
    previous = list(range(len(hyp) + 1))
    for i, ref_char in enumerate(ref, 1):
        current = [i]
        for j, hyp_char in enumerate(hyp, 1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (ref_char != hyp_char),
                )
            )
        previous = current
    return previous[-1]


def cer_counts(ref: str, hyp: str) -> tuple[int, int]:
    ref = normalize_text(ref)
    hyp = normalize_text(hyp)
    return edit_distance(ref, hyp), len(ref)


def snapshot_memory(process: psutil.Process, torch: Any) -> dict[str, Any]:
    result: dict[str, Any] = {
        "rss_mb": round(process.memory_info().rss / (1024 * 1024), 3)
    }
    if torch.cuda.is_available():
        result.update(
            {
                "cuda_allocated_mb": round(torch.cuda.memory_allocated() / (1024 * 1024), 3),
                "cuda_reserved_mb": round(torch.cuda.memory_reserved() / (1024 * 1024), 3),
                "cuda_peak_allocated_mb": round(
                    torch.cuda.max_memory_allocated() / (1024 * 1024), 3
                ),
                "cuda_peak_reserved_mb": round(
                    torch.cuda.max_memory_reserved() / (1024 * 1024), 3
                ),
            }
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--identity-receipt", type=Path, default=DEFAULT_IDENTITY_RECEIPT)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    args = parser.parse_args()
    identity_receipt_path = args.identity_receipt.resolve()
    run_root = args.run_root.resolve()
    raw_path = run_root / "sensevoice_external_raw.jsonl"
    evaluated_path = run_root / "sensevoice_external_evaluated.jsonl"
    receipt_path = run_root / "v27b_external_asr_sir_smoke_receipt.json"
    if receipt_path.exists() or raw_path.exists() or evaluated_path.exists():
        raise RuntimeError(f"refusing a second external ASR smoke run in {run_root}")
    if not identity_receipt_path.is_file():
        raise FileNotFoundError(identity_receipt_path)
    if not args.data_root.is_dir():
        raise FileNotFoundError(args.data_root)

    identity = json.loads(identity_receipt_path.read_text(encoding="utf-8"))
    if not identity.get("external_only") or identity.get("dataset_a_accessed"):
        raise RuntimeError("identity receipt is not an external-only receipt")
    rows = identity.get("rows") or []
    if not rows:
        raise RuntimeError("identity receipt has no rows")
    references = parse_aishell_references(args.data_root / "test" / "content.txt")
    output_dir = run_root / "inputs"
    raw_inputs: list[dict[str, Any]] = []
    for row in rows:
        case_id = str(row["case_id"])
        # Resolve by the case speaker/source mapping from the identity rows is
        # intentionally done through the sealed source manifest only for files;
        # the case source paths are not needed by ASR except for clean target.
        # Find the matching external source from the identity smoke output tree.
        case_output = Path(row["track_files"][0]).parent
        source_candidates = [
            item["path"]
            for item in identity["data"]["source_manifest"]
            if Path(item["path"]).parent.name == row["target_speaker"]
        ]
        if not source_candidates:
            raise RuntimeError(f"target source not found for {case_id}")
        source_target = Path(source_candidates[0])
        reference = references.get(source_target.name)
        if not reference:
            raise RuntimeError(f"AISHELL reference missing for {source_target.name}")
        target_copy = output_dir / case_id / "target_only.wav"
        write_wav(target_copy, read_resampled(source_target))
        mixture_path = case_output / "mixture.wav"
        selected_track = int(row["enrollment_scores"]["correct"]["selected_track"])
        selected_path = Path(row["track_files"][selected_track])
        other_path = Path(row["track_files"][1 - selected_track])
        raw_inputs.extend(
            [
                {
                    "item_id": f"{case_id}/target_only",
                    "case_id": case_id,
                    "view": "target_only",
                    "audio_path": str(target_copy),
                    "reference": reference,
                    "source_wav": str(source_target),
                    "sir_db": None,
                },
                {
                    "item_id": f"{case_id}/mixture_0db",
                    "case_id": case_id,
                    "view": "mixture_0db",
                    "audio_path": str(mixture_path),
                    "reference": reference,
                    "source_wav": str(mixture_path),
                    "sir_db": 0.0,
                },
                {
                    "item_id": f"{case_id}/selected_track",
                    "case_id": case_id,
                    "view": "selected_track",
                    "audio_path": str(selected_path),
                    "reference": reference,
                    "source_wav": str(selected_path),
                    "sir_db": 0.0,
                },
                {
                    "item_id": f"{case_id}/other_track",
                    "case_id": case_id,
                    "view": "other_track",
                    "audio_path": str(other_path),
                    "reference": reference,
                    "source_wav": str(other_path),
                    "sir_db": 0.0,
                },
            ]
        )

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["MODELSCOPE_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch

    torch.manual_seed(20260810)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(20260810)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    if not torch.cuda.is_available():
        raise RuntimeError("external ASR/SIR smoke requires CUDA")

    from src.asr import FunASRASR

    process = psutil.Process(os.getpid())
    load_start = time.perf_counter()
    asr = FunASRASR(
        model="iic/SenseVoiceSmall",
        device="cuda",
        vad_model="fsmn-vad",
        language="zh",
        use_itn=True,
        batch_size_s=60,
        merge_vad=True,
    )
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - load_start
    load_memory = snapshot_memory(process, torch)
    torch.cuda.reset_peak_memory_stats()

    partial = raw_path.with_suffix(raw_path.suffix + ".partial")
    raw_rows: list[dict[str, Any]] = []
    latencies: list[float] = []
    deterministic_exact = None
    first_target_result: str | None = None
    with partial.open("w", encoding="utf-8", newline="\n") as handle:
        for item in raw_inputs:
            start = time.perf_counter()
            text = asr.transcribe(Path(item["audio_path"])).text
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            raw = {
                "item_id": item["item_id"],
                "case_id": item["case_id"],
                "view": item["view"],
                "text": text,
                "elapsed_s": round(elapsed, 6),
                "audio_path": item["audio_path"],
                "sir_db": item["sir_db"],
            }
            raw_rows.append(raw)
            handle.write(json.dumps(raw, ensure_ascii=False, separators=(",", ":")) + "\n")
            handle.flush()
            latencies.append(elapsed)
            if item["item_id"] == "case_01/target_only":
                first_target_result = text
                repeat = asr.transcribe(Path(item["audio_path"])).text
                torch.cuda.synchronize()
                deterministic_exact = bool(repeat == text)
    os.replace(partial, raw_path)

    raw_by_id = {row["item_id"]: row for row in raw_rows}
    evaluated_rows: list[dict[str, Any]] = []
    for item in raw_inputs:
        raw = raw_by_id[item["item_id"]]
        edits, ref_chars = cer_counts(item["reference"], raw["text"])
        evaluated_rows.append(
            {
                **raw,
                "reference": item["reference"],
                "errors": edits,
                "ref_chars": ref_chars,
                "cer": edits / ref_chars if ref_chars else None,
            }
        )
    evaluated_partial = evaluated_path.with_suffix(evaluated_path.suffix + ".partial")
    atomic_write(
        evaluated_partial,
        "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in evaluated_rows),
    )
    os.replace(evaluated_partial, evaluated_path)

    by_case: list[dict[str, Any]] = []
    for case_id in sorted({row["case_id"] for row in evaluated_rows}):
        case_rows = {row["view"]: row for row in evaluated_rows if row["case_id"] == case_id}
        clean = case_rows["target_only"]
        mixture = case_rows["mixture_0db"]
        selected = case_rows["selected_track"]
        other = case_rows["other_track"]
        relative_reduction = None
        if mixture["cer"] and mixture["cer"] > 0:
            relative_reduction = (mixture["cer"] - selected["cer"]) / mixture["cer"]
        by_case.append(
            {
                "case_id": case_id,
                "target_only_cer": clean["cer"],
                "mixture_0db_cer": mixture["cer"],
                "selected_track_cer": selected["cer"],
                "other_track_cer": other["cer"],
                "selected_minus_target_only_cer": selected["cer"] - clean["cer"],
                "relative_cer_reduction_vs_mixture": relative_reduction,
            }
        )
    target_only_mean = float(np.mean([row["target_only_cer"] for row in by_case]))
    mixture_mean = float(np.mean([row["mixture_0db_cer"] for row in by_case]))
    selected_mean = float(np.mean([row["selected_track_cer"] for row in by_case]))
    relative_values = [
        row["relative_cer_reduction_vs_mixture"]
        for row in by_case
        if row["relative_cer_reduction_vs_mixture"] is not None
    ]
    total_audio_seconds = 0.0
    for item in raw_inputs:
        info = sf.info(item["audio_path"])
        total_audio_seconds += float(info.frames / info.samplerate)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    inference_memory = snapshot_memory(process, torch)
    receipt = {
        "schema_version": 1,
        "protocol_id": "XH-202615-V27b-external-asr-sir-smoke",
        "created_at": utc_now(),
        "status": "ASR_SIR_SMOKE_COMPLETE",
        "external_only": True,
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "formal_submission_modified": False,
        "identity_receipt": str(identity_receipt_path),
        "identity_receipt_sha256": sha256_file(identity_receipt_path),
        "raw_jsonl": str(raw_path),
        "raw_jsonl_sha256": sha256_file(raw_path),
        "evaluated_jsonl": str(evaluated_path),
        "data": {
            "root": str(args.data_root),
            "dataset": "AISHELL-3 SLR93 test, non-A external data",
            "case_count": len(by_case),
            "views_per_case": ["target_only", "mixture_0db", "selected_track", "other_track"],
            "sir_definition": "target and interferer were equal-RMS before mixture; mixture view is SIR=0 dB",
        },
        "runtime": {
            "python": sys.executable,
            "python_version": sys.version,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
            "model": "iic/SenseVoiceSmall",
            "vad_model": "fsmn-vad",
            "language": "zh",
            "use_itn": True,
            "merge_vad": True,
            "batch_size_s": 60,
            "model_load_seconds": round(load_seconds, 6),
            "inference_seconds": round(sum(latencies), 6),
            "audio_seconds": round(total_audio_seconds, 6),
            "rtf": round(sum(latencies) / total_audio_seconds, 6) if total_audio_seconds else None,
            "latency_mean_seconds": round(float(np.mean(latencies)), 6),
            "latency_p95_seconds": round(float(np.quantile(latencies, 0.95)), 6),
            "load_memory": load_memory,
            "inference_memory": inference_memory,
        },
        "metrics": {
            "target_only_mean_cer": target_only_mean,
            "mixture_0db_mean_cer": mixture_mean,
            "selected_track_mean_cer": selected_mean,
            "selected_minus_target_only_mean_cer": selected_mean - target_only_mean,
            "relative_cer_reduction_mean_vs_mixture": float(np.mean(relative_values)) if relative_values else None,
            "per_case": by_case,
            "deterministic_case_01_target_only": deterministic_exact,
        },
        "gates": {
            "target_only_degradation_lt_0_005": bool(selected_mean - target_only_mean < 0.005),
            "sir_0db_relative_reduction_ge_0_15": bool(
                relative_values and float(np.mean(relative_values)) >= 0.15
            ),
            "deterministic": bool(deterministic_exact),
            "asr_smoke_pass": bool(
                selected_mean - target_only_mean < 0.005
                and relative_values
                and float(np.mean(relative_values)) >= 0.15
                and deterministic_exact
            ),
            "full_external_gate": "PENDING_LARGER_EXTERNAL_STRESS",
        },
        "notes": [
            "This is a non-A external smoke, not evidence for Dataset A CER/RR.",
            "No V5 threshold, selector, post-processing, or formal submission path was changed.",
            "References were joined only after the raw ASR JSONL was sealed.",
        ],
    }
    atomic_json(receipt_path, receipt)
    print(
        json.dumps(
            {
                "status": receipt["status"],
                "asr_smoke_pass": receipt["gates"]["asr_smoke_pass"],
                "target_only_mean_cer": target_only_mean,
                "mixture_0db_mean_cer": mixture_mean,
                "selected_track_mean_cer": selected_mean,
                "relative_reduction": receipt["metrics"]["relative_cer_reduction_mean_vs_mixture"],
                "receipt": str(receipt_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
