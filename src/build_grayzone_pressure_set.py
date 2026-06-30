from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from .data import read_jsonl
from .post_asr_router import to_bool
from .post_asr_router import to_float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a gray-zone/noise pressure subset for denoise and rescue experiments."
    )
    parser.add_argument("--baseline-csv", default="outputs/audit_rows_v14_domain_corrections.csv")
    parser.add_argument("--common-csv", default="outputs/common_error_samples.csv")
    parser.add_argument("--hard-csv", default="outputs/hard_error_samples_for_review.csv")
    parser.add_argument("--data-root", default="datasetA")
    parser.add_argument("--pos-jsonl", default="datasetA/pos.jsonl")
    parser.add_argument("--neg-jsonl", default="datasetA/neg_new.jsonl")
    parser.add_argument("--output-csv", default="outputs/grayzone_pressure_samples.csv")
    parser.add_argument("--output-dir", default="work/grayzone_pressure")
    parser.add_argument("--summary-json", default="outputs/grayzone_pressure_summary.json")
    parser.add_argument("--limit-per-bucket", type=int, default=60)
    parser.add_argument("--control-limit", type=int, default=30)
    parser.add_argument("--max-total", type=int, default=260)
    parser.add_argument("--speaker-low", type=float, default=0.22)
    parser.add_argument("--speaker-high", type=float, default=0.38)
    parser.add_argument("--calibrated-low", type=float, default=0.40)
    parser.add_argument("--calibrated-high", type=float, default=0.60)
    parser.add_argument("--segment-low", type=float, default=0.18)
    parser.add_argument("--segment-high", type=float, default=0.34)
    parser.add_argument("--low-snr-db", type=float, default=10.0)
    parser.add_argument("--low-speech-ratio", type=float, default=0.25)
    return parser.parse_args()


def read_csv(path: str | Path) -> list[dict[str, str]]:
    p = Path(path)
    if not p.exists():
        return []
    with p.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_jsonl_objects(path: str | Path) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            submit_id = Path(obj["识别音频"]).as_posix()
            output[submit_id] = obj
    return output


def in_band(value: float | None, low: float, high: float) -> bool:
    return value is not None and low <= value <= high


def id_set(path: str | Path) -> set[str]:
    return {row.get("id", "") for row in read_csv(path) if row.get("id")}


def classify_bucket(
    row: dict[str, str],
    common_ids: set[str],
    hard_ids: set[str],
    args: argparse.Namespace,
) -> tuple[str, list[str]]:
    speaker = to_float(row.get("speaker_score"))
    calibrated = to_float(row.get("calibrated_model_score"))
    segment = to_float(row.get("segment_mean_score"))
    snr = to_float(row.get("cmd_snr_db"))
    speech_ratio = to_float(row.get("cmd_speech_ratio"))
    split = (row.get("split") or "").lower()
    error = to_bool(row.get("error"))
    rejected = to_bool(row.get("rejected"))
    post_blocked = to_bool(row.get("post_asr_blocked"))

    tags: list[str] = []
    if in_band(speaker, args.speaker_low, args.speaker_high):
        tags.append("speaker_gray")
    if in_band(calibrated, args.calibrated_low, args.calibrated_high):
        tags.append("calibrated_gray")
    if in_band(segment, args.segment_low, args.segment_high):
        tags.append("segment_gray")
    if snr is not None and snr < args.low_snr_db:
        tags.append("low_snr")
    if speech_ratio is not None and speech_ratio < args.low_speech_ratio:
        tags.append("low_speech_ratio")
    if post_blocked:
        tags.append("post_asr_blocked")
    if row.get("id") in common_ids:
        tags.append("common_error_or_disagreement")
    if row.get("id") in hard_ids:
        tags.append("hard_review")

    if post_blocked:
        return "post_block_boundary", tags
    if split == "pos" and error and any(tag in tags for tag in ["speaker_gray", "segment_gray", "low_snr", "low_speech_ratio"]):
        return "positive_gray_or_noise_failure", tags
    if split == "neg" and error and any(tag in tags for tag in ["speaker_gray", "calibrated_gray", "segment_gray"]):
        return "negative_gray_false_accept", tags
    if "low_snr" in tags or "low_speech_ratio" in tags:
        return "low_snr_or_low_speech", tags
    if "speaker_gray" in tags:
        return "speaker_gray_band", tags
    if "calibrated_gray" in tags:
        return "calibrated_gray_band", tags
    if "segment_gray" in tags:
        return "segment_gray_band", tags
    if row.get("id") in hard_ids:
        return "hard_error_review", tags
    if row.get("id") in common_ids:
        return "common_error_review", tags
    if split == "pos" and not error and not rejected and speaker is not None and speaker >= args.speaker_high:
        return "positive_pass_control", tags
    if split == "neg" and not error and rejected and speaker is not None and speaker < args.speaker_low:
        return "negative_reject_control", tags
    return "", tags


def priority(row: dict[str, str], tags: list[str]) -> float:
    score = 0.0
    split = (row.get("split") or "").lower()
    error_type = row.get("error_type") or ""
    if split == "pos" and error_type == "positive_false_reject":
        score += 100
    elif split == "pos" and error_type == "positive_transcription_error":
        score += 80
    elif split == "neg" and error_type == "negative_false_accept":
        score += 90
    if "post_asr_blocked" in tags:
        score += 25
    if "hard_review" in tags:
        score += 18
    if "common_error_or_disagreement" in tags:
        score += 12
    if "low_snr" in tags:
        score += 10
    if "low_speech_ratio" in tags:
        score += 8
    segment = to_float(row.get("segment_mean_score"), default=1.0)
    if segment is not None:
        score += max(0.0, 0.40 - segment) * 10.0
    return score


def build_manifest_outputs(
    selected: list[dict[str, Any]],
    output_dir: Path,
    pos_objects: dict[str, dict[str, Any]],
    neg_objects: dict[str, dict[str, Any]],
) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "pos_jsonl": output_dir / "pos.jsonl",
        "neg_jsonl": output_dir / "neg.jsonl",
        "all_jsonl": output_dir / "all.jsonl",
    }
    handles = {name: path.open("w", encoding="utf-8") for name, path in paths.items()}
    try:
        for row in selected:
            row_id = str(row["id"])
            obj = pos_objects.get(row_id) if row.get("split") == "pos" else neg_objects.get(row_id)
            if obj is None:
                continue
            line = json.dumps(obj, ensure_ascii=False)
            handles["all_jsonl"].write(line + "\n")
            handles["pos_jsonl" if row.get("split") == "pos" else "neg_jsonl"].write(line + "\n")
    finally:
        for handle in handles.values():
            handle.close()
    return {name: str(path) for name, path in paths.items()}


def main() -> None:
    args = parse_args()
    baseline_rows = read_csv(args.baseline_csv)
    common_ids = id_set(args.common_csv)
    hard_ids = id_set(args.hard_csv)
    pos_objects = load_jsonl_objects(args.pos_jsonl)
    neg_objects = load_jsonl_objects(args.neg_jsonl)

    bucketed: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in baseline_rows:
        bucket, tags = classify_bucket(row, common_ids, hard_ids, args)
        if not bucket:
            continue
        if bucket.endswith("_control"):
            limit = args.control_limit
        else:
            limit = args.limit_per_bucket
        out = {
            "id": row.get("id") or "",
            "split": row.get("split") or "",
            "bucket": bucket,
            "tags": ";".join(tags),
            "priority": f"{priority(row, tags):.3f}",
            "error_type": row.get("error_type") or "",
            "error": row.get("error") or "",
            "rejected": row.get("rejected") or "",
            "label": row.get("label") or "",
            "content": row.get("content") or "",
            "raw_asr_text": row.get("raw_asr_text") or "",
            "reason": row.get("reason") or "",
            "speaker_score": row.get("speaker_score") or "",
            "calibrated_model_score": row.get("calibrated_model_score") or "",
            "segment_mean_score": row.get("segment_mean_score") or "",
            "segment_max_score": row.get("segment_max_score") or "",
            "domain_score": row.get("domain_score") or "",
            "cmd_snr_db": row.get("cmd_snr_db") or "",
            "cmd_speech_ratio": row.get("cmd_speech_ratio") or "",
            "cmd_duration_s": row.get("cmd_duration_s") or "",
            "post_asr_blocked": row.get("post_asr_blocked") or "",
            "audio_path": row.get("audio_path") or "",
            "kws_audio_path": row.get("kws_audio_path") or "",
        }
        bucketed[bucket].append(out)
        bucketed[bucket].sort(key=lambda item: (-float(item["priority"]), item["id"]))
        del bucketed[bucket][limit:]

    selected_by_id: dict[str, dict[str, Any]] = {}
    for bucket in sorted(bucketed):
        for row in bucketed[bucket]:
            selected_by_id.setdefault(str(row["id"]), row)
    selected = sorted(selected_by_id.values(), key=lambda item: (-float(item["priority"]), item["split"], item["id"]))
    if args.max_total > 0:
        selected = selected[: args.max_total]

    write_csv(args.output_csv, selected)
    manifest_paths = build_manifest_outputs(selected, Path(args.output_dir), pos_objects, neg_objects)

    bucket_counts: dict[str, int] = defaultdict(int)
    split_counts: dict[str, int] = defaultdict(int)
    for row in selected:
        bucket_counts[str(row["bucket"])] += 1
        split_counts[str(row["split"])] += 1
    summary = {
        "schema_version": 1,
        "baseline_csv": args.baseline_csv,
        "selected_rows": len(selected),
        "bucket_counts": dict(sorted(bucket_counts.items())),
        "split_counts": dict(sorted(split_counts.items())),
        "output_csv": args.output_csv,
        "manifest_paths": manifest_paths,
        "thresholds": {
            "speaker_low": args.speaker_low,
            "speaker_high": args.speaker_high,
            "calibrated_low": args.calibrated_low,
            "calibrated_high": args.calibrated_high,
            "segment_low": args.segment_low,
            "segment_high": args.segment_high,
            "low_snr_db": args.low_snr_db,
            "low_speech_ratio": args.low_speech_ratio,
        },
        "notes": [
            "This subset is for local A-set/stress development only.",
            "Labels and error types are audit metadata and must not be used as inference features.",
            "Use the generated JSONL files as fixed manifests for gray-zone rescue, denoise, and runtime experiments.",
        ],
    }
    summary_path = Path(args.summary_json)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
