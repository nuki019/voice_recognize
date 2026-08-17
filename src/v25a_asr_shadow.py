"""V25a command-only blind ASR shadow runner.

The ``prepare-blind`` command is the only command in this module that reads
Dataset A metadata.  The ``run`` command accepts only the neutral manifest and
candidate configuration; it never imports ``src.infer`` or reads labels,
evaluation CSVs, wake text, or the A-derived lexicon.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import statistics
import time
import wave
from pathlib import Path
from typing import Any


FORBIDDEN_FIELDS = {
    "label",
    "cer",
    "ref_chars",
    "识别文本",
    "reference_text",
    "唤醒文本",
    "split",
    "pos",
    "neg",
}
RAW_ROW_FIELDS = {
    "row_id",
    "text",
    "status",
    "asr_latency_ms",
    "audio_duration_s",
    "asr_call_index",
    "error_type",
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
        "\n".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in rows) + "\n",
        encoding="utf-8",
    )


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"JSONL row {line_number} is not an object: {path}")
            rows.append(value)
    return rows


def audio_duration_seconds(path: str | Path) -> float:
    with wave.open(str(path), "rb") as handle:
        rate = handle.getframerate()
        frames = handle.getnframes()
    return float(frames / rate) if rate else 0.0


def source_path(data_root: Path, value: Any) -> Path:
    candidate = Path(str(value))
    if candidate.is_absolute():
        return candidate
    return data_root / candidate


def materialize_audio(source: Path, destination: Path) -> str:
    if not source.is_file():
        raise FileNotFoundError(f"Missing source audio: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    source_hash = sha256_file(source)
    if destination.exists():
        if sha256_file(destination) != source_hash:
            raise RuntimeError(f"Existing blind audio differs from source: {destination}")
        return "existing_equal"
    try:
        os.link(source, destination)
        return "hardlink"
    except OSError:
        shutil.copy2(source, destination)
        return "copy"


def assert_no_forbidden_fields(row: dict[str, Any], context: str) -> None:
    lowered = {str(key).lower() for key in row}
    forbidden_lowered = {field.lower() for field in FORBIDDEN_FIELDS}
    overlap = sorted(lowered & forbidden_lowered)
    if overlap:
        raise ValueError(f"Forbidden fields in {context}: {overlap}")


def prepare_blind(args: argparse.Namespace) -> dict[str, Any]:
    data_root = Path(args.data_root).resolve()
    output_root = Path(args.output_root).resolve()
    raw_manifest_path = output_root / "raw_manifest.jsonl"
    evaluation_key_path = output_root / "evaluation_key.jsonl"
    receipt_path = output_root / "blind_receipt.json"
    if raw_manifest_path.exists() or evaluation_key_path.exists() or receipt_path.exists():
        raise FileExistsError(
            f"Blind package already exists under {output_root}; refusing to rebuild or silently change the one-pass input."
        )

    source_specs = [(Path(args.pos_jsonl), "pos"), (Path(args.neg_jsonl), "neg")]
    source_rows: list[tuple[dict[str, Any], str, Path]] = []
    source_receipts: list[dict[str, Any]] = []
    for manifest_path, split in source_specs:
        rows = read_jsonl(manifest_path)
        source_receipts.append(
            {
                "path": str(manifest_path.resolve()),
                "split": split,
                "rows": len(rows),
                "sha256": sha256_file(manifest_path),
            }
        )
        for row in rows:
            source_rows.append((row, split, manifest_path))

    if len(source_rows) != 1838:
        raise ValueError(f"V25a requires 1838 rows, got {len(source_rows)}")
    original_ids = [str(row.get("id")) for row, _, _ in source_rows]
    if any(value in {"None", ""} for value in original_ids):
        raise ValueError("Every source row must have an id")
    if len(set(original_ids)) != len(original_ids):
        raise ValueError("Source ids are not globally unique")

    shuffled = list(source_rows)
    random.Random(args.seed).shuffle(shuffled)
    raw_rows: list[dict[str, Any]] = []
    evaluation_rows: list[dict[str, Any]] = []
    link_modes: dict[str, int] = {}
    for index, (row, split, source_manifest) in enumerate(shuffled):
        row_id = f"row_{index:08d}"
        command_source = source_path(data_root, row["识别音频"]).resolve()
        wake_source = source_path(data_root, row["唤醒音频"]).resolve()
        command_relative = Path("command_audio") / f"{row_id}.wav"
        command_destination = output_root / command_relative
        mode = materialize_audio(command_source, command_destination)
        link_modes[mode] = link_modes.get(mode, 0) + 1
        command_hash = sha256_file(command_destination)
        duration_s = audio_duration_seconds(command_destination)
        raw_row = {
            "row_id": row_id,
            "audio_path": command_relative.as_posix(),
            "audio_sha256": command_hash,
            "duration_s": round(duration_s, 9),
        }
        if any(part.lower() in {"pos", "neg"} for part in command_relative.parts):
            raise AssertionError(f"Semantic source path leaked into blind path: {command_relative}")
        raw_rows.append(raw_row)
        evaluation_rows.append(
            {
                "row_id": row_id,
                "original_id": str(row["id"]),
                "split": split,
                "reference_text": row.get("识别文本"),
                "wake_text": row.get("唤醒文本") or "",
                "command_source": str(command_source),
                "wake_source": str(wake_source),
                "command_sha256": command_hash,
                "source_manifest": str(source_manifest.resolve()),
            }
        )

    for row in raw_rows:
        if set(row) - {"row_id", "audio_path", "audio_sha256", "duration_s"}:
            raise AssertionError(f"Unexpected raw manifest fields: {row}")

    write_jsonl(raw_manifest_path, raw_rows)
    write_jsonl(evaluation_key_path, evaluation_rows)
    receipt = {
        "schema_version": 1,
        "protocol_id": "XH-202615-V25a-ASR-Shadow-20260809",
        "status": "blind_manifest_frozen",
        "seed": args.seed,
        "data_root": str(data_root),
        "rows": len(raw_rows),
        "split_counts": {
            "pos": sum(row["split"] == "pos" for row in evaluation_rows),
            "neg": sum(row["split"] == "neg" for row in evaluation_rows),
        },
        "source_manifests": source_receipts,
        "raw_manifest": str(raw_manifest_path),
        "evaluation_key": str(evaluation_key_path),
        "raw_manifest_sha256": sha256_file(raw_manifest_path),
        "evaluation_key_sha256": sha256_file(evaluation_key_path),
        "audio_sha256_unique": len({row["audio_sha256"] for row in raw_rows}),
        "audio_count": len(list((output_root / "command_audio").glob("*.wav"))),
        "link_modes": link_modes,
        "inference_boundary": {
            "runner_reads": ["raw_manifest.jsonl", "command_audio/*.wav", "candidate_config"],
            "runner_does_not_read": [
                "evaluation_key.jsonl",
                "pos/neg labels",
                "CER",
                "人工修正文",
                "A 标签词典",
            ],
        },
    }
    write_json(receipt_path, receipt)
    receipt["receipt_payload_sha256"] = sha256_file(receipt_path)
    write_json(receipt_path, receipt)
    Path(str(receipt_path) + ".sha256").write_text(
        f"{sha256_file(receipt_path)}  {receipt_path.name}\n", encoding="ascii"
    )
    return receipt


def read_json(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def load_candidate(config_path: Path, candidate_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    config = read_json(config_path)
    candidates = config.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("Candidate config has no candidates")
    if len(candidates) > int(config.get("candidate_limit", 3)) or len(candidates) > 3:
        raise ValueError("V25a candidate count exceeds the limit of three")
    matches = [item for item in candidates if item.get("id") == candidate_id]
    if len(matches) != 1:
        raise ValueError(f"Candidate id not found or duplicated: {candidate_id}")
    candidate = matches[0]
    if candidate.get("weight_sha256") in {None, "", "PENDING_AUDIT"}:
        raise ValueError(f"Candidate weight SHA256 is not frozen: {candidate_id}")
    model_path = Path(str(candidate.get("model_path", ""))).expanduser()
    if not model_path.is_dir():
        raise FileNotFoundError(f"Candidate model path is missing: {model_path}")
    weight_path = model_path / str(candidate.get("weight_file", "model.pt"))
    if not weight_path.is_file():
        raise FileNotFoundError(f"Candidate weight file is missing: {weight_path}")
    actual_weight_hash = sha256_file(weight_path)
    if actual_weight_hash != str(candidate["weight_sha256"]).upper():
        raise ValueError(
            f"Candidate weight SHA256 mismatch for {candidate_id}: "
            f"config={candidate['weight_sha256']} actual={actual_weight_hash}"
        )
    license_text = str(candidate.get("license", "")).strip()
    model_card = str(candidate.get("model_card", "")).strip()
    if not license_text or not model_card:
        raise ValueError(f"Candidate license/model card is incomplete: {candidate_id}")
    return config, candidate


def reset_rng(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed % (2**32 - 1))
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def cuda_synchronize(device: str) -> None:
    if not device.lower().startswith("cuda"):
        return
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


def cuda_memory(device: str) -> dict[str, float | None]:
    if not device.lower().startswith("cuda"):
        return {"cuda_peak_allocated_mb": None, "cuda_peak_reserved_mb": None}
    try:
        import torch

        if not torch.cuda.is_available():
            return {"cuda_peak_allocated_mb": None, "cuda_peak_reserved_mb": None}
        return {
            "cuda_peak_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 3),
            "cuda_peak_reserved_mb": round(torch.cuda.max_memory_reserved() / (1024**2), 3),
        }
    except Exception:
        return {"cuda_peak_allocated_mb": None, "cuda_peak_reserved_mb": None}


def rss_mb() -> float | None:
    try:
        import psutil

        return round(psutil.Process().memory_info().rss / (1024**2), 3)
    except Exception:
        return None


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return round(ordered[lower], 3)
    weight = position - lower
    return round(ordered[lower] * (1.0 - weight) + ordered[upper] * weight, 3)


def parse_asr_text(output: Any) -> str:
    if isinstance(output, dict):
        value = output.get("text")
        if value is None:
            value = output.get("sentence_info", "")
        return value if isinstance(value, str) else str(value or "")
    if isinstance(output, list):
        return parse_asr_text(output[0]) if output else ""
    if output is None:
        return ""
    return str(output)


def load_fun_asr(candidate: dict[str, Any], device: str):
    try:
        from funasr import AutoModel
    except ImportError as exc:
        raise RuntimeError("FunASR is not installed in the selected Python environment") from exc
    model_kwargs: dict[str, Any] = {
        "model": str(Path(str(candidate["model_path"])).expanduser()),
        "device": device,
        "disable_update": True,
        "disable_pbar": True,
        "log_level": "ERROR",
    }
    if candidate.get("trust_remote_code"):
        model_kwargs["trust_remote_code"] = True
    return AutoModel(**model_kwargs)


def count_parameters(model: Any) -> int | None:
    for owner in (model, getattr(model, "model", None)):
        if owner is None or not hasattr(owner, "parameters"):
            continue
        try:
            return int(sum(parameter.numel() for parameter in owner.parameters()))
        except Exception:
            continue
    return None


def run_candidate(args: argparse.Namespace) -> dict[str, Any]:
    manifest_path = Path(args.manifest).resolve()
    config_path = Path(args.candidate_config).resolve()
    manifest_rows = read_jsonl(manifest_path)
    if not manifest_rows:
        raise ValueError("Raw manifest is empty")
    expected_fields = {"row_id", "audio_path", "audio_sha256", "duration_s"}
    for index, row in enumerate(manifest_rows):
        if set(row) != expected_fields:
            raise ValueError(f"Raw manifest row {index} has unexpected fields: {sorted(row)}")
        if not str(row["row_id"]).startswith("row_"):
            raise ValueError(f"Non-neutral row id: {row['row_id']}")
        if any(token in str(row["audio_path"]).lower().split("/") for token in ("pos", "neg")):
            raise ValueError(f"Semantic path leaked into raw manifest: {row['audio_path']}")
    if len({row["row_id"] for row in manifest_rows}) != len(manifest_rows):
        raise ValueError("Raw manifest has duplicate row ids")
    manifest_root = manifest_path.parent
    audio_paths: list[Path] = []
    for row in manifest_rows:
        path = (manifest_root / str(row["audio_path"])).resolve()
        if not path.is_file() or sha256_file(path) != str(row["audio_sha256"]).upper():
            raise ValueError(f"Blind audio hash/path mismatch: {path}")
        audio_paths.append(path)

    config, candidate = load_candidate(config_path, args.candidate_id)
    device = str(args.device or candidate.get("device") or "cuda")
    if device.lower().startswith("cuda"):
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
    output_root = Path(args.output_root).resolve() / args.candidate_id
    raw_output_path = output_root / "raw.jsonl"
    receipt_path = output_root / "receipt.json"
    if raw_output_path.exists() or receipt_path.exists():
        raise FileExistsError(f"Candidate output already exists; refusing a second quality pass: {output_root}")
    output_root.mkdir(parents=True, exist_ok=False)

    reset_rng(args.seed)
    load_start = time.perf_counter()
    model = load_fun_asr(candidate, device)
    cuda_synchronize(device)
    model_load_s = time.perf_counter() - load_start
    try:
        import torch

        if device.lower().startswith("cuda") and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass

    quality = config.get("quality_pass", {})
    language = quality.get("language")
    use_itn = quality.get("use_itn")
    generate_kwargs: dict[str, Any] = {"disable_pbar": True}
    if language is not None:
        generate_kwargs["language"] = language
    if use_itn is not None:
        generate_kwargs["use_itn"] = bool(use_itn)

    raw_rows: list[dict[str, Any]] = []
    latencies: list[float] = []
    errors: list[str] = []
    rss_values: list[float] = []
    run_start = time.perf_counter()
    for index, (manifest_row, audio_path) in enumerate(zip(manifest_rows, audio_paths, strict=True)):
        reset_rng(args.seed + index)
        cuda_synchronize(device)
        started = time.perf_counter()
        status = "ok"
        text = ""
        error_type: str | None = None
        try:
            output = model.generate(input=str(audio_path), **generate_kwargs)
            text = parse_asr_text(output)
        except Exception as exc:
            status = "error"
            error_type = type(exc).__name__
            errors.append(str(manifest_row["row_id"]))
        cuda_synchronize(device)
        latency_ms = (time.perf_counter() - started) * 1000.0
        latencies.append(latency_ms)
        current_rss = rss_mb()
        if current_rss is not None:
            rss_values.append(current_rss)
        result_row: dict[str, Any] = {
            "row_id": manifest_row["row_id"],
            "text": text,
            "status": status,
            "asr_latency_ms": round(latency_ms, 3),
            "audio_duration_s": manifest_row["duration_s"],
            "asr_call_index": index,
        }
        if error_type is not None:
            result_row["error_type"] = error_type
        raw_rows.append(result_row)
        if (index + 1) % 100 == 0 or index + 1 == len(manifest_rows):
            print(
                f"[{args.candidate_id}] progress={index + 1}/{len(manifest_rows)} errors={len(errors)}",
                flush=True,
            )

    total_s = time.perf_counter() - run_start
    write_jsonl(raw_output_path, raw_rows)
    audio_total_s = sum(float(row["duration_s"]) for row in manifest_rows)
    warm_latencies = latencies[1:]
    runtime = {
        "batch_size": 1,
        "rows": len(raw_rows),
        "ok_rows": len(raw_rows) - len(errors),
        "error_rows": len(errors),
        "first_call_latency_ms": round(latencies[0], 3) if latencies else None,
        "latency_p50_ms": percentile(latencies, 0.50),
        "latency_p95_ms": percentile(latencies, 0.95),
        "warm_latency_p50_ms": percentile(warm_latencies, 0.50),
        "warm_latency_p95_ms": percentile(warm_latencies, 0.95),
        "total_inference_s": round(total_s, 6),
        "audio_duration_s": round(audio_total_s, 6),
        "rtf": round(total_s / audio_total_s, 8) if audio_total_s else None,
        "model_load_s": round(model_load_s, 6),
        "rss_after_load_mb": rss_values[0] if rss_values else rss_mb(),
        "rss_peak_mb": max(rss_values) if rss_values else rss_mb(),
        "asr_calls": len(raw_rows),
        "no_retry": True,
        **cuda_memory(device),
    }
    receipt = {
        "schema_version": 1,
        "protocol_id": config.get("protocol_id"),
        "candidate_id": args.candidate_id,
        "candidate": candidate,
        "candidate_config": str(config_path),
        "candidate_config_sha256": sha256_file(config_path),
        "blind_manifest": str(manifest_path),
        "blind_manifest_sha256": sha256_file(manifest_path),
        "raw_output": str(raw_output_path),
        "raw_output_sha256": sha256_file(raw_output_path),
        "runtime": runtime,
        "failed_row_ids": errors,
        "quality_pass_complete": len(raw_rows) == len(manifest_rows) and not errors,
        "raw_schema_fields": sorted(RAW_ROW_FIELDS),
        "no_lexicon": True,
        "no_postprocess": True,
        "no_labels_read": True,
        "model_parameter_count": count_parameters(model),
        "model_weight_sha256": candidate["weight_sha256"],
        "license": candidate.get("license"),
    }
    write_json(receipt_path, receipt)
    receipt_hash = sha256_file(receipt_path)
    Path(str(receipt_path) + ".sha256").write_text(
        f"{receipt_hash}  {receipt_path.name}\n", encoding="ascii"
    )
    print(json.dumps({"candidate_id": args.candidate_id, "receipt": str(receipt_path), "runtime": runtime}, ensure_ascii=False))
    return receipt


def validate_raw(args: argparse.Namespace) -> dict[str, Any]:
    manifest_rows = read_jsonl(args.manifest)
    raw_rows = read_jsonl(args.raw_output)
    errors: list[str] = []
    expected_ids = [row["row_id"] for row in manifest_rows]
    actual_ids = [row.get("row_id") for row in raw_rows]
    if expected_ids != actual_ids:
        errors.append("raw row order or ids differ from the blind manifest")
    for index, row in enumerate(raw_rows):
        if not set(row).issubset(RAW_ROW_FIELDS):
            errors.append(f"row {index} contains forbidden/raw-local fields")
        if any(str(key).lower() in {field.lower() for field in FORBIDDEN_FIELDS} for key in row):
            errors.append(f"row {index} contains a forbidden field")
    result = {
        "schema_version": 1,
        "ok": not errors and len(raw_rows) == len(manifest_rows),
        "manifest_rows": len(manifest_rows),
        "raw_rows": len(raw_rows),
        "errors": errors,
        "manifest_sha256": sha256_file(args.manifest),
        "raw_output_sha256": sha256_file(args.raw_output),
    }
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False))
    if not result["ok"]:
        raise SystemExit(2)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="XH-202615 V25a command-only blind ASR shadow runner")
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare-blind")
    prepare.add_argument("--data-root", default="datasetA")
    prepare.add_argument("--pos-jsonl", default="datasetA/pos.jsonl")
    prepare.add_argument("--neg-jsonl", default="datasetA/neg_new.jsonl")
    prepare.add_argument("--output-root", default="work/v25a_blind")
    prepare.add_argument("--seed", type=int, default=20260809)
    prepare.set_defaults(func=prepare_blind)

    run = subparsers.add_parser("run")
    run.add_argument("--manifest", required=True)
    run.add_argument("--candidate-config", default="configs/v25a_asr_candidates.json")
    run.add_argument("--candidate-id", required=True)
    run.add_argument("--output-root", default="outputs/v25a/raw")
    run.add_argument("--device", default="cuda")
    run.add_argument("--seed", type=int, default=20260809)
    run.set_defaults(func=run_candidate)

    validate = subparsers.add_parser("validate-raw")
    validate.add_argument("--manifest", required=True)
    validate.add_argument("--raw-output", required=True)
    validate.add_argument("--output", default=None)
    validate.set_defaults(func=validate_raw)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
