"""Offline MiMo-V2.5-ASR smoke and blind raw runner.

The runner loads only a local checkout of the official MiMo repository and
local official model/tokenizer directories.  It never imports ``src.infer``
and it never reads an evaluation key.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
import wave
from pathlib import Path
from typing import Any


RAW_FIELDS = {
    "row_id",
    "text",
    "status",
    "asr_latency_ms",
    "audio_duration_s",
    "error_type",
    "asr_call_index",
}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def write_json(path: str | Path, value: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows),
        encoding="utf-8",
    )


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def duration_seconds(path: str | Path) -> float:
    with wave.open(str(path), "rb") as handle:
        frames = handle.getnframes()
        rate = handle.getframerate()
    return frames / rate if rate else 0.0


def process_rss_mb() -> float | None:
    try:
        import psutil

        return psutil.Process().memory_info().rss / (1024.0 * 1024.0)
    except Exception:
        return None


def torch_memory() -> dict[str, float | None]:
    try:
        import torch

        if not torch.cuda.is_available():
            return {"cuda_peak_allocated_mb": None, "cuda_peak_reserved_mb": None}
        return {
            "cuda_peak_allocated_mb": torch.cuda.max_memory_allocated() / (1024.0 * 1024.0),
            "cuda_peak_reserved_mb": torch.cuda.max_memory_reserved() / (1024.0 * 1024.0),
        }
    except Exception:
        return {"cuda_peak_allocated_mb": None, "cuda_peak_reserved_mb": None}


def reset_seed(seed: int) -> None:
    random.seed(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass


def prepare_torch_memory() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
    except Exception:
        pass


def extract_text(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        for key in ("text", "transcription", "content", "answer"):
            if key in value:
                return extract_text(value[key])
        return ""
    if isinstance(value, (list, tuple)):
        return extract_text(value[0]) if value else ""
    return str(value).strip() if value is not None else ""


def load_model(args: argparse.Namespace):
    if sys.version_info < (3, 12):
        raise RuntimeError(f"MiMo official prerequisite is Python 3.12+, got {sys.version.split()[0]}")
    official_repo = Path(args.official_repo).resolve()
    if not (official_repo / "src" / "mimo_audio").is_dir():
        raise FileNotFoundError(f"Official MiMo checkout is missing: {official_repo}")
    model_path = Path(args.model_path).resolve()
    tokenizer_path = Path(args.tokenizer_path).resolve()
    if not model_path.is_dir() or not tokenizer_path.is_dir():
        raise FileNotFoundError("Official local model/tokenizer directories are required")

    current_repo = Path(__file__).resolve().parents[1]
    sys.path[:] = [item for item in sys.path if Path(item or os.getcwd()).resolve() not in {current_repo, current_repo / "src"}]
    sys.modules.pop("src", None)
    sys.path.insert(0, str(official_repo))
    os.chdir(official_repo)
    from src.mimo_audio.mimo_audio import MimoAudio  # type: ignore

    return MimoAudio(model_path=str(model_path), tokenizer_path=str(tokenizer_path))


def transcribe(model: Any, audio_path: Path, seed: int) -> str:
    reset_seed(seed)
    result = model.asr_sft(str(audio_path), audio_tag="<chinese>")
    return extract_text(result)


def build_smoke_manifest(audio_dir: str | Path, output: str | Path, count: int = 16) -> list[dict[str, Any]]:
    root = Path(audio_dir).resolve()
    paths = sorted(root.rglob("*.wav"), key=lambda item: str(item.relative_to(root)).lower())
    if len(paths) < count:
        raise ValueError(f"Need {count} non-AISHELL wav files, found {len(paths)}")
    selected = paths[:count]
    rows = [
        {
            "row_id": f"smoke_{index:04d}",
            "audio_path": str(path),
            "audio_sha256": sha256_file(path),
            "duration_s": duration_seconds(path),
        }
        for index, path in enumerate(selected)
    ]
    write_jsonl(output, rows)
    return rows


def resolve_manifest_audio(row: dict[str, Any], manifest_root: Path) -> Path:
    path = Path(str(row["audio_path"]))
    return path if path.is_absolute() else (manifest_root / path).resolve()


def validate_neutral_manifest(rows: list[dict[str, Any]], manifest_root: Path) -> None:
    if not rows:
        raise ValueError("Manifest is empty")
    expected = {"row_id", "audio_path", "audio_sha256", "duration_s"}
    for index, row in enumerate(rows):
        if set(row) != expected:
            raise ValueError(f"Manifest row {index} has non-neutral fields: {sorted(row)}")
        if not resolve_manifest_audio(row, manifest_root).is_file():
            raise FileNotFoundError(str(resolve_manifest_audio(row, manifest_root)))


def run_smoke(args: argparse.Namespace) -> dict[str, Any]:
    output = Path(args.output)
    manifest_path = Path(args.smoke_manifest) if args.smoke_manifest else output.parent / "mimo_smoke_manifest.jsonl"
    if args.audio_dir:
        rows = build_smoke_manifest(args.audio_dir, manifest_path, args.smoke_count)
    else:
        rows = read_jsonl(manifest_path)
    validate_neutral_manifest(rows, manifest_path.parent.resolve())
    prepare_torch_memory()
    load_start = time.perf_counter()
    model = load_model(args)
    load_seconds = time.perf_counter() - load_start
    results: list[dict[str, Any]] = []
    exact_matches = 0
    chinese_rows = 0
    for row in rows:
        audio_path = resolve_manifest_audio(row, manifest_path.parent.resolve())
        first_start = time.perf_counter()
        first = transcribe(model, audio_path, args.seed)
        first_ms = (time.perf_counter() - first_start) * 1000.0
        second = transcribe(model, audio_path, args.seed)
        same = first == second
        has_chinese = bool(re.search(r"[\u3400-\u9fff]", first))
        exact_matches += int(same)
        chinese_rows += int(has_chinese)
        results.append(
            {
                "row_id": row["row_id"],
                "text": first,
                "repeat_text": second,
                "deterministic": same,
                "has_chinese": has_chinese,
                "latency_ms": round(first_ms, 3),
                "audio_duration_s": row["duration_s"],
                "audio_sha256": row["audio_sha256"],
            }
        )
    memory = torch_memory()
    result = {
        "schema_version": 1,
        "protocol_id": "XH-202615-V25a.2-mimo-smoke-20260809",
        "candidate_id": "mimo_v2_5_asr",
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": sha256_file(manifest_path),
        "rows": len(rows),
        "batch_size": 1,
        "language_tag": "<chinese>",
        "model_path": str(Path(args.model_path).resolve()),
        "tokenizer_path": str(Path(args.tokenizer_path).resolve()),
        "model_load_s": load_seconds,
        "deterministic_rows": exact_matches,
        "chinese_output_rows": chinese_rows,
        "deterministic_pass": exact_matches == len(rows),
        "chinese_output_pass": chinese_rows == len(rows),
        **memory,
        "decision": "SMOKE_PASS" if exact_matches == len(rows) and chinese_rows == len(rows) else "PIVOT_TO_CONDITIONAL_TSE_PREFLIGHT",
        "rows_output": str((output.parent / "mimo_smoke_rows.jsonl").resolve()),
    }
    write_jsonl(output.parent / "mimo_smoke_rows.jsonl", results)
    write_json(output, result)
    return result


def run_blind(args: argparse.Namespace) -> dict[str, Any]:
    manifest_path = Path(args.manifest).resolve()
    rows = read_jsonl(manifest_path)
    validate_neutral_manifest(rows, manifest_path.parent.resolve())
    output = Path(args.output)
    prepare_torch_memory()
    load_start = time.perf_counter()
    model = load_model(args)
    model_load_s = time.perf_counter() - load_start
    raw_rows: list[dict[str, Any]] = []
    error_rows: list[str] = []
    audio_total_s = sum(float(row["duration_s"]) for row in rows)
    infer_start = time.perf_counter()
    for index, row in enumerate(rows):
        audio_path = resolve_manifest_audio(row, manifest_path.parent.resolve())
        start = time.perf_counter()
        try:
            text = transcribe(model, audio_path, args.seed)
            status = "ok"
            error_type = ""
        except Exception as exc:
            text = ""
            status = "error"
            error_type = type(exc).__name__
            error_rows.append(str(row["row_id"]))
        raw_rows.append(
            {
                "row_id": row["row_id"],
                "text": text,
                "status": status,
                "asr_latency_ms": round((time.perf_counter() - start) * 1000.0, 3),
                "audio_duration_s": row["duration_s"],
                "error_type": error_type,
                "asr_call_index": index,
            }
        )
    total_s = time.perf_counter() - infer_start
    validate_raw_schema(raw_rows, [str(row["row_id"]) for row in rows])
    write_jsonl(output, raw_rows)
    memory = torch_memory()
    result = {
        "schema_version": 1,
        "protocol_id": "XH-202615-V25a.2-mimo-blind-20260809",
        "candidate_id": "mimo_v2_5_asr",
        "manifest": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "raw_output": str(output.resolve()),
        "raw_output_sha256": sha256_file(output),
        "rows": len(rows),
        "ok_rows": len(rows) - len(error_rows),
        "error_rows": len(error_rows),
        "error_ids": error_rows,
        "batch_size": 1,
        "model_load_s": model_load_s,
        "total_inference_s": total_s,
        "audio_duration_s": audio_total_s,
        "rtf": total_s / audio_total_s if audio_total_s else None,
        "asr_calls": len(rows),
        "no_retry": True,
        **memory,
    }
    write_json(args.receipt, result)
    return result


def validate_raw_schema(rows: list[dict[str, Any]], expected_ids: list[str]) -> None:
    if [str(row.get("row_id")) for row in rows] != expected_ids:
        raise ValueError("MiMo raw ids/order do not match the neutral manifest")
    for index, row in enumerate(rows):
        if set(row) != RAW_FIELDS:
            raise ValueError(f"MiMo raw row {index} has forbidden/local fields: {sorted(row)}")


def failure_receipt(args: argparse.Namespace, exc: Exception) -> dict[str, Any]:
    result = {
        "schema_version": 1,
        "protocol_id": "XH-202615-V25a.2-mimo-runner-20260809",
        "candidate_id": "mimo_v2_5_asr",
        "decision": "PIVOT_TO_CONDITIONAL_TSE_PREFLIGHT",
        "error_type": type(exc).__name__,
        "error": str(exc),
        "python": sys.version,
        "official_repo": str(Path(args.official_repo).resolve()) if args.official_repo else None,
        "model_path": str(Path(args.model_path).resolve()) if args.model_path else None,
        "tokenizer_path": str(Path(args.tokenizer_path).resolve()) if args.tokenizer_path else None,
        "offline_only": True,
    }
    write_json(args.receipt if args.mode == "blind" else args.output, result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline MiMo-V2.5-ASR V25a.2 runner")
    parser.add_argument("--mode", choices=["smoke", "blind"], required=True)
    parser.add_argument("--official-repo", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--tokenizer-path", required=True)
    parser.add_argument("--audio-dir", default=None)
    parser.add_argument("--smoke-manifest", default=None)
    parser.add_argument("--smoke-count", type=int, default=16)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--output", required=True)
    parser.add_argument("--receipt", default="outputs/v25a2/mimo_receipt.json")
    parser.add_argument("--seed", type=int, default=20260809)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        if args.mode == "smoke":
            result = run_smoke(args)
        else:
            if not args.manifest:
                raise ValueError("--manifest is required in blind mode")
            result = run_blind(args)
    except Exception as exc:
        result = failure_receipt(args, exc)
    print(json.dumps({"decision": result.get("decision", "SMOKE_PASS"), "error": result.get("error")}, ensure_ascii=False))
    if result.get("decision") == "PIVOT_TO_CONDITIONAL_TSE_PREFLIGHT":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
