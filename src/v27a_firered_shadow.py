#!/usr/bin/env python3
"""Run the one-pass V27a FireRed raw shadow on the frozen neutral A manifest.

This runner intentionally accepts only the neutral raw manifest. It does not
read Dataset A labels, the evaluation key, V5 CSVs, wake audio, src.infer, or
any post-processing configuration.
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

import psutil
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CODE_ROOT = Path(r"D:\XH-202615_V27a_code\repo")
DEFAULT_MODEL_ROOT = Path(r"D:\XH-202615_V27a_source_audit")
DEFAULT_MANIFEST = Path("work/v25a_blind/raw_manifest.jsonl")
DEFAULT_OUTPUT_ROOT = Path("outputs/v27a_firered_shadow")
DEFAULT_SMOKE_WAV = DEFAULT_CODE_ROOT / "assets" / "hello_zh.wav"
EXPECTED_CODE_COMMIT = "4e7d9aaf4482a47cec1724807026b9b151926eb5"
EXPECTED_MODEL_COMMIT = "4312e58c90c1c2c917429914a43840c2888ba0be"
RAW_FIELDS = {
    "row_id",
    "text",
    "status",
    "asr_latency_ms",
    "audio_duration_s",
    "asr_call_index",
    "error_type",
}
FORBIDDEN_FIELDS = {
    "label",
    "cer",
    "ref_chars",
    "reference_text",
    "split",
    "pos",
    "neg",
    "识别文本",
}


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


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=True, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("utf-8")


def git_commit_if_available(root: Path) -> str | None:
    import subprocess

    try:
        value = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return value or None


def model_manifest(model_root: Path) -> tuple[list[dict[str, Any]], str]:
    names = ["model.pth.tar", "train_bpe1000.model", "cmvn.ark", "configuration.json", "dict.txt"]
    rows = []
    for name in names:
        path = model_root / name
        if not path.is_file():
            raise FileNotFoundError(path)
        rows.append({"relative_path": name, "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    digest = hashlib.sha256(canonical_json_bytes(rows)).hexdigest().upper()
    return rows, digest


def prepare_import(code_root: Path) -> None:
    package_root = code_root / "fireredasr2s"
    if not package_root.is_dir():
        raise FileNotFoundError(package_root)
    sys.path.insert(0, str(package_root))


def cuda_sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def memory_snapshot(process: psutil.Process) -> dict[str, float]:
    result = {"rss_mb": round(process.memory_info().rss / (1024 * 1024), 3)}
    if torch.cuda.is_available():
        result.update({
            "cuda_allocated_mb": round(torch.cuda.memory_allocated() / (1024 * 1024), 3),
            "cuda_reserved_mb": round(torch.cuda.memory_reserved() / (1024 * 1024), 3),
            "cuda_peak_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 3),
            "cuda_peak_reserved_mb": round(torch.cuda.max_memory_reserved() / (1024 * 1024), 3),
        })
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-root", type=Path, default=DEFAULT_CODE_ROOT)
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--smoke-wav", type=Path, default=DEFAULT_SMOKE_WAV)
    args = parser.parse_args()
    code_root = args.code_root.resolve()
    model_root = args.model_root.resolve()
    manifest_path = args.manifest.resolve()
    output_root = args.output_root.resolve()
    smoke_wav = args.smoke_wav.resolve()
    raw_path = output_root / "raw.jsonl"
    raw_partial = output_root / "raw.jsonl.partial"
    runtime_path = output_root / "runtime.json"
    receipt_path = output_root / "receipt.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    if any(path.exists() for path in (raw_path, raw_partial, runtime_path, receipt_path)):
        raise RuntimeError(f"V27a A shadow artifacts already exist under {output_root}; refusing a second run")
    if not torch.cuda.is_available():
        raise RuntimeError("V27a A shadow requires CUDA")

    manifest_rows = read_jsonl(manifest_path)
    if len(manifest_rows) != 1838:
        raise RuntimeError(f"expected frozen 1838-row manifest, got {len(manifest_rows)}")
    expected_fields = {"row_id", "audio_path", "audio_sha256", "duration_s"}
    audio_paths: list[Path] = []
    for index, row in enumerate(manifest_rows):
        if set(row) != expected_fields:
            raise RuntimeError(f"manifest row {index} is not neutral: {sorted(row)}")
        if any(str(key).lower() in {item.lower() for item in FORBIDDEN_FIELDS} for key in row):
            raise RuntimeError(f"forbidden semantic field in manifest row {index}")
        path = (manifest_path.parent / str(row["audio_path"])).resolve()
        if not path.is_file() or sha256_file(path) != str(row["audio_sha256"]).upper():
            raise RuntimeError(f"blind audio hash/path mismatch: {path}")
        audio_paths.append(path)
    if len({row["row_id"] for row in manifest_rows}) != len(manifest_rows):
        raise RuntimeError("neutral manifest row IDs are not unique")
    if not smoke_wav.is_file():
        raise FileNotFoundError(smoke_wav)

    model_files, model_manifest_sha256 = model_manifest(model_root)
    code_commit_observed = git_commit_if_available(code_root)
    model_commit_observed = git_commit_if_available(model_root)
    if code_commit_observed is not None and code_commit_observed != EXPECTED_CODE_COMMIT:
        raise RuntimeError(f"FireRed code commit mismatch: {code_commit_observed}")
    if model_commit_observed is not None and model_commit_observed != EXPECTED_MODEL_COMMIT:
        raise RuntimeError(f"FireRed model commit mismatch: {model_commit_observed}")

    prepare_import(code_root)
    from fireredasr2.asr import FireRedAsr2, FireRedAsr2Config

    decode = {
        "use_gpu": True,
        "use_half": True,
        "beam_size": 3,
        "nbest": 1,
        "decode_max_len": 0,
        "softmax_smoothing": 1.25,
        "aed_length_penalty": 0.6,
        "eos_penalty": 1.0,
        "return_timestamp": False,
        "elm_dir": "",
        "elm_weight": 0.0,
    }
    torch.manual_seed(20260810)
    torch.cuda.manual_seed_all(20260810)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    process = psutil.Process(os.getpid())
    load_start = time.perf_counter()
    model = FireRedAsr2.from_pretrained("aed", str(model_root), FireRedAsr2Config(**decode))
    cuda_sync()
    model_load_seconds = time.perf_counter() - load_start
    load_memory = memory_snapshot(process)
    warm_start = time.perf_counter()
    warm = model.transcribe(["non_a_warmup"], [str(smoke_wav)])
    cuda_sync()
    warm_seconds = time.perf_counter() - warm_start
    if not warm or warm[0].get("text") != "你好世界":
        raise RuntimeError(f"non-A warmup output mismatch: {warm}")
    torch.cuda.reset_peak_memory_stats()

    output_root.mkdir(parents=True, exist_ok=False)
    latencies: list[float] = []
    durations: list[float] = []
    errors: list[str] = []
    start_total = time.perf_counter()
    with raw_partial.open("w", encoding="utf-8", newline="\n") as handle:
        for index, (manifest_row, audio_path) in enumerate(zip(manifest_rows, audio_paths, strict=True)):
            started = time.perf_counter()
            status = "ok"
            error_type: str | None = None
            try:
                result = model.transcribe([manifest_row["row_id"]], [str(audio_path)])
                if len(result) != 1:
                    raise RuntimeError(f"unexpected result count: {result}")
                item = result[0]
            except Exception as exc:
                status = "error"
                error_type = type(exc).__name__
                errors.append(str(manifest_row["row_id"]))
                item = {"text": "", "confidence": None, "dur_s": manifest_row["duration_s"]}
            cuda_sync()
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            text = str(item.get("text", ""))
            raw = {
                "row_id": manifest_row["row_id"],
                "text": text,
                "status": status,
                "asr_latency_ms": round(elapsed_ms, 3),
                "audio_duration_s": manifest_row["duration_s"],
                "asr_call_index": index,
            }
            if error_type is not None:
                raw["error_type"] = error_type
            if set(raw) - RAW_FIELDS or set(raw) & FORBIDDEN_FIELDS:
                raise RuntimeError(f"raw schema violation at {manifest_row['row_id']}")
            handle.write(json.dumps(raw, ensure_ascii=True, sort_keys=True, separators=(",", ":")) + "\n")
            handle.flush()
            latencies.append(elapsed_ms / 1000.0)
            durations.append(float(item.get("dur_s") or manifest_row["duration_s"]))
            if (index + 1) % 100 == 0 or index + 1 == len(manifest_rows):
                print(f"[fireredasr2-aed] progress={index + 1}/{len(manifest_rows)} errors={len(errors)}", flush=True)
    os.replace(raw_partial, raw_path)
    cuda_sync()
    total_seconds = time.perf_counter() - start_total
    ordered = sorted(latencies)
    p50 = ordered[max(0, int(0.50 * len(ordered)) - 1)]
    p95 = ordered[max(0, int(0.95 * len(ordered)) - 1)]
    audio_seconds = sum(durations)
    runtime = {
        "schema_version": 1,
        "protocol_id": "XH-202615-V27a-FireRedASR2-AED-A-shadow",
        "status": "A_SHADOW_RAW_SEALED",
        "created_at": utc_now(),
        "batch_size": 1,
        "sample_count": len(manifest_rows),
        "error_rows": len(errors),
        "model_load_seconds": round(model_load_seconds, 6),
        "inference_seconds": round(total_seconds, 6),
        "audio_seconds": round(audio_seconds, 6),
        "rtf": round(total_seconds / audio_seconds, 6) if audio_seconds else None,
        "latency_seconds": {
            "mean": round(sum(latencies) / len(latencies), 6),
            "p50": round(p50, 6),
            "p95": round(p95, 6),
            "max": round(max(latencies), 6),
        },
        "load_memory": load_memory,
        "inference_memory": memory_snapshot(process),
        "gpu": {
            "name": torch.cuda.get_device_name(0),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "bf16_supported": bool(torch.cuda.is_bf16_supported()),
        },
        "warmup": {"wav": str(smoke_wav), "text": warm[0]["text"], "elapsed_seconds": round(warm_seconds, 6), "non_a": True},
        "decode": decode,
        "raw_output": str(raw_path),
        "raw_output_sha256": sha256_file(raw_path),
        "neutral_manifest": str(manifest_path),
        "neutral_manifest_sha256": sha256_file(manifest_path),
        "dataset_a_labels_read": False,
        "evaluation_key_read": False,
        "v5_csv_read": False,
        "src_infer_imported": False,
        "run_final_modified": False,
    }
    model_info = {
        "candidate": "FireRedASR2-AED",
        "official_code_commit_expected": EXPECTED_CODE_COMMIT,
        "official_code_commit_observed": code_commit_observed,
        "official_model_commit_expected": EXPECTED_MODEL_COMMIT,
        "official_model_commit_observed": model_commit_observed,
        "code_root": str(code_root),
        "model_root": str(model_root),
        "model_files": model_files,
        "model_manifest_sha256": model_manifest_sha256,
        "parameter_count": int(sum(parameter.numel() for parameter in model.model.parameters())),
        "license": "Apache-2.0 per frozen official source audit",
        "offline_load": True,
    }
    model_info_path = output_root / "model_info.json"
    write_json(model_info_path, model_info)
    runtime["model_info"] = str(model_info_path)
    runtime["model_info_sha256"] = sha256_file(model_info_path)
    write_json(runtime_path, runtime)
    receipt = {
        "schema_version": 1,
        "protocol_id": runtime["protocol_id"],
        "status": runtime["status"],
        "created_at": runtime["created_at"],
        "neutral_manifest": str(manifest_path),
        "neutral_manifest_sha256": runtime["neutral_manifest_sha256"],
        "rows": len(manifest_rows),
        "raw_output": str(raw_path),
        "raw_output_sha256": runtime["raw_output_sha256"],
        "runtime": str(runtime_path),
        "runtime_sha256": sha256_file(runtime_path),
        "model_info": str(model_info_path),
        "model_info_sha256": runtime["model_info_sha256"],
        "error_rows": errors,
        "raw_schema_fields": sorted(RAW_FIELDS),
        "forbidden_fields_checked": sorted(FORBIDDEN_FIELDS),
        "one_pass": True,
        "no_labels_read": True,
        "no_v5_decision_read": True,
        "no_postprocess": True,
        "no_lexicon": True,
        "dataset_a_labels_read": False,
        "evaluation_key_read": False,
        "v5_csv_read": False,
        "src_infer_imported": False,
        "run_final_modified": False,
    }
    write_json(receipt_path, receipt)
    receipt_sha256 = sha256_file(receipt_path)
    (output_root / "receipt.json.sha256").write_text(f"{receipt_sha256} *{receipt_path.name}\n", encoding="ascii")
    print(json.dumps({
        "status": receipt["status"],
        "rows": receipt["rows"],
        "error_rows": len(errors),
        "raw_sha256": receipt["raw_output_sha256"],
        "inference_seconds": runtime["inference_seconds"],
        "rtf": runtime["rtf"],
        "p50_seconds": runtime["latency_seconds"]["p50"],
        "p95_seconds": runtime["latency_seconds"]["p95"],
        "receipt_sha256": receipt_sha256,
    }, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
