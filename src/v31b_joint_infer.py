from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .data import read_jsonl, resolve_audio_path
from .v31a_joint_a_cv import NUMERIC_FEATURES, build_features, guard_text, sanitize_firered


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POLICY = ROOT / "outputs" / "v31b_conservative_joint_a_cv" / "v31b_final_policy.json"
FIRERED_INFO = ROOT / "outputs" / "v27a_firered_shadow" / "model_info.json"
FIRERED_WARMUP = Path(r"D:\XH-202615_V27a_code\repo\assets\hello_zh.wav")


def sha256_file(path: Path, block_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest().upper()


def parse_bool(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else ["id"]
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def v5_command(args: argparse.Namespace, submission: Path, error_csv: Path, runtime: Path) -> list[str]:
    command = [
        args.python,
        "-m",
        "src.infer",
        "--data-root",
        str(Path(args.data_root).resolve()),
        "--input-jsonl",
        str(Path(args.input_jsonl).resolve()),
        "--output",
        str(submission),
        "--error-csv",
        str(error_csv),
        "--runtime-report",
        str(runtime),
        "--asr-backend",
        "funasr",
        "--asr-model",
        "iic/SenseVoiceSmall",
        "--speaker-backend",
        "funasr_campp",
        "--device",
        "cuda",
        "--vad-model",
        "fsmn-vad",
        "--merge-vad",
        "true",
        "--batch-size-s",
        "60",
        "--language",
        "zh",
        "--use-itn",
        "true",
        "--decision-policy",
        "calibrated_model",
        "--calibrated-model-config",
        str((ROOT / "configs/speaker_aware_v4_calibrated.yaml").resolve()),
        "--gray-zone-low",
        "0.22",
        "--gray-zone-high",
        "0.38",
        "--dynamic-gray-domain-threshold",
        "0.30",
        "--dynamic-high-domain-threshold",
        "0.0",
        "--dynamic-low-domain-threshold",
        "0.65",
        "--dynamic-allow-low-score-rescue",
        "true",
        "--dynamic-low-rescue-min-speaker-score",
        "0.14",
        "--dynamic-max-command-chars",
        "60",
        "--dynamic-min-unique-char-ratio",
        "0.30",
        "--segment-evidence",
        "true",
        "--audio-quality-features",
        "true",
        "--domain-grammar-correction",
        "true",
        "--domain-entity-file",
        str((ROOT / "configs/domain_entities.yaml").resolve()),
        "--post-asr-block-rule",
        "text_len>=11 AND segment_mean_score<=0.28",
        "--command-lexicon-file",
        str((ROOT / "configs/commands_from_dev.txt").resolve()),
        "--lexicon-apply-stage",
        "after_decision",
    ]
    if args.limit:
        command.extend(["--limit", str(args.limit)])
    return command


def validate_policy(policy_path: Path) -> tuple[dict[str, Any], Path]:
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    if policy.get("protocol_id") != "XH-202615-V31b-conservative-V5-FireRed-joint-A-development-CV":
        raise RuntimeError("only the frozen conservative V31b policy is accepted")
    if policy.get("feature_names") != NUMERIC_FEATURES:
        raise RuntimeError("V31b feature schema mismatch")
    model_path = policy_path.parent / "v31b_final_presence_model.joblib"
    if sha256_file(model_path) != policy["model_sha256"]:
        raise RuntimeError("V31b model hash mismatch")
    return policy, model_path


def validate_firered_assets(verify_hashes: bool) -> tuple[Path, Path, dict[str, Any]]:
    info = json.loads(FIRERED_INFO.read_text(encoding="utf-8"))
    code_root = Path(info["code_root"])
    model_root = Path(info["model_root"])
    for item in info["model_files"]:
        path = model_root / item["relative_path"]
        if not path.is_file() or path.stat().st_size != int(item["bytes"]):
            raise RuntimeError(f"FireRed asset missing or wrong size: {path}")
        if verify_hashes and sha256_file(path) != item["sha256"]:
            raise RuntimeError(f"FireRed asset hash mismatch: {path}")
    return code_root, model_root, info


def run_firered(
    command_paths: list[Path],
    row_ids: list[str],
    verify_hashes: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not command_paths:
        return [], {"status": "not_triggered", "rows": 0}
    import psutil
    import torch

    code_root, model_root, model_info = validate_firered_assets(verify_hashes)
    package_root = code_root / "fireredasr2s"
    if str(package_root) not in sys.path:
        sys.path.insert(0, str(package_root))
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
    torch.manual_seed(20260816)
    torch.cuda.manual_seed_all(20260816)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    load_started = time.perf_counter()
    model = FireRedAsr2.from_pretrained("aed", str(model_root), FireRedAsr2Config(**decode))
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - load_started
    warmup = model.transcribe(["v31b_warmup"], [str(FIRERED_WARMUP)])
    if not warmup or warmup[0].get("text") != "你好世界":
        raise RuntimeError(f"FireRed warmup mismatch: {warmup}")
    torch.cuda.reset_peak_memory_stats()
    process = psutil.Process(os.getpid())
    raw: list[dict[str, Any]] = []
    latencies: list[float] = []
    started = time.perf_counter()
    for index, (row_id, path) in enumerate(zip(row_ids, command_paths, strict=True)):
        row_started = time.perf_counter()
        try:
            result = model.transcribe([row_id], [str(path)])
            if len(result) != 1:
                raise RuntimeError(f"unexpected FireRed result count: {len(result)}")
            text = str(result[0].get("text") or "")
            status = "ok"
            error_type = ""
        except Exception as error:
            text = ""
            status = "error"
            error_type = type(error).__name__
            torch.cuda.empty_cache()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - row_started
        latencies.append(elapsed)
        raw.append({"row_id": row_id, "status": status, "text": text, "error_type": error_type, "latency_s": elapsed})
        print(f"[V31b FireRed] {index + 1}/{len(row_ids)} status={status}", flush=True)
    ordered = sorted(latencies)
    report = {
        "status": "completed",
        "rows": len(raw),
        "error_rows": sum(row["status"] != "ok" for row in raw),
        "model_load_seconds": load_seconds,
        "inference_seconds": time.perf_counter() - started,
        "latency_p50_s": float(np.quantile(ordered, 0.5)),
        "latency_p95_s": float(np.quantile(ordered, 0.95)),
        "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / (1024 * 1024),
        "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / (1024 * 1024),
        "rss_mb": process.memory_info().rss / (1024 * 1024),
        "model_manifest_sha256": model_info["model_manifest_sha256"],
        "decode": decode,
    }
    return raw, report


def online_features(v5_rows: list[dict[str, str]], firered_rows: list[dict[str, Any]]) -> np.ndarray:
    if len(v5_rows) != len(firered_rows):
        raise RuntimeError("V5/FireRed rejected row count mismatch")
    frame = pd.DataFrame(v5_rows)
    frame["v5_rejected"] = True
    frame["split"] = "online_unknown"
    frame["cluster_id"] = [f"online_{index}" for index in range(len(frame))]
    frame["row_id"] = [str(row["row_id"]) for row in firered_rows]
    frame["firered_raw_text"] = [str(row.get("text") or "") for row in firered_rows]
    values, _, _, _ = build_features(frame)
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Isolated conservative V31b V5/FireRed joint inference")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--input-jsonl", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--work-dir", default="outputs/v31b_joint_runtime")
    parser.add_argument("--policy", default=str(DEFAULT_POLICY))
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--verify-firered-hashes", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    work = Path(args.work_dir).resolve()
    output = Path(args.output).resolve()
    receipt_path = work / "V31B_ISOLATED_INFERENCE_RECEIPT.json"
    if receipt_path.exists() or output.exists():
        raise RuntimeError("refusing to overwrite an existing V31b output or receipt; choose a new work/output path")
    work.mkdir(parents=True, exist_ok=True)
    policy, model_path = validate_policy(Path(args.policy).resolve())
    protected = {str(path): sha256_file(path) for path in [ROOT / "src/infer.py", ROOT / "run_final.ps1"]}
    v5_submission = work / "v5_submission.json"
    v5_errors = work / "v5_errors.csv"
    v5_runtime = work / "v5_runtime.json"
    subprocess.run(v5_command(args, v5_submission, v5_errors, v5_runtime), cwd=ROOT, check=True)
    samples = read_jsonl(args.input_jsonl, args.data_root, args.limit or None)
    v5_rows = read_csv(v5_errors)
    submission = json.loads(v5_submission.read_text(encoding="utf-8"))
    results = submission["result"]["results"]
    if len(samples) != len(v5_rows) or len(samples) != len(results):
        raise RuntimeError("input/V5 errors/submission row count mismatch")
    rejected_indices = [index for index, row in enumerate(v5_rows) if parse_bool(row.get("rejected"))]
    rejected_v5 = [v5_rows[index] for index in rejected_indices]
    command_paths = [resolve_audio_path(args.data_root, samples[index].cmd_audio) for index in rejected_indices]
    row_ids = [str(results[index]["id"]) for index in rejected_indices]
    fallback_reason = ""
    if not rejected_indices:
        firered_rows = []
        firered_runtime = {"status": "not_triggered", "rows": 0}
        probabilities = np.zeros(0, dtype=np.float64)
    else:
        try:
            firered_rows, firered_runtime = run_firered(command_paths, row_ids, args.verify_firered_hashes)
            feature_values = online_features(rejected_v5, firered_rows)
            model = joblib.load(model_path)
            probabilities = model.predict_proba(feature_values)[:, 1]
        except Exception as error:
            fallback_reason = f"{type(error).__name__}: {error}"
            firered_rows = [{"row_id": row_id, "status": "global_fallback", "text": "", "error_type": type(error).__name__} for row_id in row_ids]
            firered_runtime = {"status": "global_fallback", "error": fallback_reason, "rows": len(row_ids)}
            probabilities = np.zeros(len(row_ids), dtype=np.float64)
    threshold = float(policy["threshold"])
    decision_rows: list[dict[str, Any]] = []
    rescued = 0
    for local_index, global_index in enumerate(rejected_indices):
        raw = firered_rows[local_index]
        text = sanitize_firered(raw.get("text"))
        guard = raw.get("status") == "ok" and guard_text(text)
        rescue = bool(guard and probabilities[local_index] >= threshold)
        if rescue:
            results[global_index]["content"] = text
            rescued += 1
        decision_rows.append(
            {
                "id": results[global_index]["id"],
                "v5_rejected": True,
                "firered_status": raw.get("status"),
                "firered_text": text,
                "guard_pass": guard,
                "presence_probability": float(probabilities[local_index]),
                "threshold": threshold,
                "rescued": rescue,
                "fallback_reason": fallback_reason,
            }
        )
    submission["result"]["duration"] = f"{time.perf_counter() - started:.6f}"
    submission["result"]["final_cer"] = ""
    atomic_json(output, submission)
    write_csv(work / "joint_decisions.csv", decision_rows)
    atomic_json(work / "firered_runtime.json", firered_runtime)
    protected_after = {path: sha256_file(Path(path)) for path in protected}
    receipt = {
        "status": "V31B_ISOLATED_INFERENCE_COMPLETE" if not fallback_reason else "V31B_GLOBAL_FALLBACK_TO_V5",
        "rows": len(results),
        "v5_accepted_rows_kept": len(results) - len(rejected_indices),
        "v5_rejected_rows": len(rejected_indices),
        "firered_rows": len(firered_rows),
        "rescued_rows": rescued,
        "threshold": threshold,
        "policy_sha256": sha256_file(Path(args.policy).resolve()),
        "model_sha256": sha256_file(model_path),
        "output": str(output),
        "output_sha256": sha256_file(output),
        "production_files_unchanged": protected == protected_after,
        "fallback_reason": fallback_reason,
        "runtime_seconds": time.perf_counter() - started,
    }
    atomic_json(receipt_path, receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
