#!/usr/bin/env python3
"""Run the frozen V27a external pilot with the sole FireRedASR2-AED candidate."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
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
DEFAULT_PILOT_ROOT = Path(r"D:\XH-202615_V27a_external_pilot")
DEFAULT_SMOKE_WAV = DEFAULT_CODE_ROOT / "assets" / "hello_zh.wav"
EXPECTED_CODE_COMMIT = "4e7d9aaf4482a47cec1724807026b9b151926eb5"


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


def canonical_json_bytes(payload: Any) -> bytes:
    return json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("utf-8")


def file_manifest(root: Path) -> tuple[list[dict[str, Any]], str]:
    rows: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or ".git" in path.parts:
            continue
        rows.append({
            "relative_path": path.relative_to(root).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        })
    digest = hashlib.sha256(canonical_json_bytes(rows)).hexdigest().upper()
    return rows, digest


def model_manifest(model_root: Path) -> tuple[list[dict[str, Any]], str]:
    required = [
        "model.pth.tar",
        "train_bpe1000.model",
        "cmvn.ark",
        "configuration.json",
        "dict.txt",
    ]
    rows: list[dict[str, Any]] = []
    for name in required:
        path = model_root / name
        if not path.is_file():
            raise FileNotFoundError(path)
        rows.append({"relative_path": name, "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    digest = hashlib.sha256(canonical_json_bytes(rows)).hexdigest().upper()
    return rows, digest


def git_commit_if_available(root: Path) -> str | None:
    try:
        value = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return value or None


def prepare_official_import(code_root: Path) -> None:
    package_root = code_root / "fireredasr2s"
    if not package_root.is_dir():
        raise FileNotFoundError(package_root)
    sys.path.insert(0, str(package_root))


def cuda_sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def memory_snapshot(process: psutil.Process) -> dict[str, float]:
    snapshot = {"rss_mb": round(process.memory_info().rss / (1024 * 1024), 3)}
    if torch.cuda.is_available():
        snapshot.update({
            "cuda_allocated_mb": round(torch.cuda.memory_allocated() / (1024 * 1024), 3),
            "cuda_reserved_mb": round(torch.cuda.memory_reserved() / (1024 * 1024), 3),
            "cuda_peak_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 3),
            "cuda_peak_reserved_mb": round(torch.cuda.max_memory_reserved() / (1024 * 1024), 3),
        })
    return snapshot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-root", type=Path, default=DEFAULT_CODE_ROOT)
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--pilot-root", type=Path, default=DEFAULT_PILOT_ROOT)
    parser.add_argument("--smoke-wav", type=Path, default=DEFAULT_SMOKE_WAV)
    args = parser.parse_args()
    code_root = args.code_root.resolve()
    model_root = args.model_root.resolve()
    pilot_root = args.pilot_root.resolve()
    manifest_path = pilot_root / "v27a_external_pilot_manifest.jsonl"
    pilot_freeze = pilot_root / "v27a_external_pilot_freeze_receipt.json"
    raw_path = pilot_root / "v27a_firered_raw.jsonl"
    runtime_path = pilot_root / "v27a_firered_runtime_report.json"
    model_info_path = pilot_root / "v27a_firered_model_info.json"
    if not manifest_path.is_file() or not pilot_freeze.is_file():
        raise FileNotFoundError("frozen external pilot manifest is incomplete")
    if raw_path.exists() or runtime_path.exists() or model_info_path.exists():
        raise RuntimeError("FireRed external raw/runtime outputs already exist; refusing a second run")
    if not torch.cuda.is_available():
        raise RuntimeError("V27a external pilot requires CUDA")
    if not args.smoke_wav.is_file():
        raise FileNotFoundError(args.smoke_wav)

    pilot_receipt = read_json(pilot_freeze)
    if sha256_file(manifest_path) != pilot_receipt["waveforms"]["manifest_sha256"]:
        raise RuntimeError("pilot manifest SHA256 mismatch")
    rows = read_jsonl(manifest_path)
    if not rows:
        raise RuntimeError("pilot manifest is empty")

    model_files, model_manifest_sha256 = model_manifest(model_root)
    source_tree, source_tree_sha256 = file_manifest(code_root)
    code_commit_observed = git_commit_if_available(code_root)
    model_commit_observed = git_commit_if_available(model_root)
    if code_commit_observed is not None and code_commit_observed != EXPECTED_CODE_COMMIT:
        raise RuntimeError(f"official FireRed code commit mismatch: {code_commit_observed}")
    if model_commit_observed is not None and model_commit_observed != "4312e58c90c1c2c917429914a43840c2888ba0be":
        raise RuntimeError(f"official FireRed model commit mismatch: {model_commit_observed}")

    prepare_official_import(code_root)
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
    load_seconds = time.perf_counter() - load_start
    load_memory = memory_snapshot(process)

    # Warm up only on the official non-A hello sample. Its text is not part of
    # the external manifest or any later evaluation.
    warm_start = time.perf_counter()
    warm = model.transcribe(["non_a_warmup"], [str(args.smoke_wav)])
    cuda_sync()
    warm_seconds = time.perf_counter() - warm_start
    if not warm or warm[0].get("text") != "你好世界":
        raise RuntimeError(f"non-A warmup output mismatch: {warm}")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    raw_partial = raw_path.with_suffix(raw_path.suffix + ".partial")
    if raw_partial.exists():
        raise RuntimeError(f"partial raw output already exists: {raw_partial}")
    latencies: list[float] = []
    durations: list[float] = []
    raw_count = 0
    process_start = time.perf_counter()
    with raw_partial.open("w", encoding="utf-8", newline="\n") as handle:
        for index, row in enumerate(rows, 1):
            start = time.perf_counter()
            result = model.transcribe([row["recipe_id"]], [row["wav_path"]])
            cuda_sync()
            elapsed = time.perf_counter() - start
            if len(result) != 1:
                raise RuntimeError(f"unexpected result count for {row['recipe_id']}: {result}")
            item = result[0]
            # Keep this file limited to model/runtime output. References are
            # joined only after this raw file is sealed by the evaluator.
            raw = {
                "recipe_id": row["recipe_id"],
                "text": str(item.get("text", "")),
                "confidence": item.get("confidence"),
                "dur_s": item.get("dur_s"),
                "rtf": item.get("rtf"),
                "elapsed_s": round(elapsed, 6),
            }
            handle.write(json.dumps(raw, ensure_ascii=True, sort_keys=True, separators=(",", ":")) + "\n")
            handle.flush()
            raw_count += 1
            latencies.append(elapsed)
            duration = float(item.get("dur_s") or row["duration_s"])
            durations.append(duration)
            if index % 32 == 0:
                print(f"inferred {index}/{len(rows)}", flush=True)
    os.replace(raw_partial, raw_path)
    cuda_sync()
    total_seconds = time.perf_counter() - process_start
    sorted_latencies = sorted(latencies)
    p50 = sorted_latencies[max(0, int(0.50 * len(sorted_latencies)) - 1)]
    p95 = sorted_latencies[max(0, int(0.95 * len(sorted_latencies)) - 1)]
    total_audio_seconds = sum(durations)
    runtime = {
        "schema_version": 1,
        "protocol_id": pilot_receipt["protocol_id"],
        "status": "EXTERNAL_PILOT_RAW_SEALED",
        "created_at": utc_now(),
        "batch_size": 1,
        "sample_count": raw_count,
        "warmup": {
            "wav": str(args.smoke_wav),
            "text": warm[0]["text"],
            "elapsed_s": round(warm_seconds, 6),
            "non_a": True,
        },
        "model_load_seconds": round(load_seconds, 6),
        "inference_seconds": round(total_seconds, 6),
        "audio_seconds": round(total_audio_seconds, 6),
        "rtf": round(total_seconds / total_audio_seconds, 6) if total_audio_seconds else None,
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
        "decode": decode,
        "raw_jsonl": str(raw_path),
        "raw_sha256": sha256_file(raw_path),
        "pilot_manifest": str(manifest_path),
        "pilot_manifest_sha256": sha256_file(manifest_path),
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "run_final_modified": False,
    }
    model_info = {
        "schema_version": 1,
        "candidate": "FireRedASR2-AED",
        "official_code_repository": "https://github.com/FireRedTeam/FireRedASR2S",
        "official_code_commit_expected": EXPECTED_CODE_COMMIT,
        "official_code_commit_observed": code_commit_observed,
        "official_model_repository": "https://www.modelscope.cn/models/xukaituo/FireRedASR2-AED",
        "official_model_commit_observed": model_commit_observed,
        "offline_model_root": str(model_root),
        "model_files": model_files,
        "model_manifest_sha256": model_manifest_sha256,
        "code_file_count": len(source_tree),
        "code_tree_manifest_sha256": source_tree_sha256,
        "code_root": str(code_root),
        "parameter_count": int(sum(parameter.numel() for parameter in model.model.parameters())),
        "license": "Apache-2.0 per official code/model source audit",
        "offline_load": True,
        "source_audit_receipt": str(model_root / "source_audit_receipt.json"),
    }
    write_json(model_info_path, model_info)
    runtime["model_info"] = str(model_info_path)
    runtime["model_info_sha256"] = sha256_file(model_info_path)
    write_json(runtime_path, runtime)
    print(json.dumps({
        "status": runtime["status"],
        "sample_count": raw_count,
        "raw_sha256": runtime["raw_sha256"],
        "total_seconds": runtime["inference_seconds"],
        "rtf": runtime["rtf"],
        "p50_seconds": runtime["latency_seconds"]["p50"],
        "p95_seconds": runtime["latency_seconds"]["p95"],
        "model_manifest_sha256": model_manifest_sha256,
        "code_tree_manifest_sha256": source_tree_sha256,
    }, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
