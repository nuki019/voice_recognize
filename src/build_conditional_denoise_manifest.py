from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a manifest for fixed conditional-denoise trigger validation."
    )
    parser.add_argument("--raw-pos-errors", required=True)
    parser.add_argument("--raw-neg-errors", required=True)
    parser.add_argument("--pos-jsonl", default="datasetA/pos.jsonl")
    parser.add_argument("--neg-jsonl", default="datasetA/neg_new.jsonl")
    parser.add_argument("--output-dir", default="work/conditional_denoise_full_a_trigger")
    parser.add_argument("--output-csv", default="outputs/v15_conditional_denoise_full_a_trigger_samples.csv")
    parser.add_argument("--summary-json", default="outputs/v15_conditional_denoise_full_a_trigger_manifest_summary.json")
    parser.add_argument("--snr-threshold", type=float, default=10.0)
    return parser.parse_args()


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_jsonl(path: str | Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            rows[Path(obj["识别音频"]).as_posix()] = obj
    return rows


def as_float(value: str | None, default: float = 0.0) -> float:
    try:
        if value in {"", None}:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def is_true(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"true", "1", "yes"}


def triggered(row: dict[str, str], snr_threshold: float) -> bool:
    return is_true(row.get("post_asr_blocked")) and as_float(row.get("cmd_snr_db"), 99.0) <= snr_threshold


def write_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    pos_objects = load_jsonl(args.pos_jsonl)
    neg_objects = load_jsonl(args.neg_jsonl)
    selected: list[dict[str, Any]] = []

    for split, errors_path, objects in [
        ("pos", args.raw_pos_errors, pos_objects),
        ("neg", args.raw_neg_errors, neg_objects),
    ]:
        for row in read_csv(errors_path):
            if not triggered(row, args.snr_threshold):
                continue
            sample_id = Path(row["id"]).as_posix()
            if sample_id not in objects:
                raise ValueError(f"Missing {sample_id} in {split} jsonl")
            selected.append(
                {
                    "id": sample_id,
                    "split": split,
                    "rule": f"post_asr_blocked == true AND cmd_snr_db <= {args.snr_threshold:g}",
                    "label": row.get("label", ""),
                    "content": row.get("content", ""),
                    "raw_asr_text": row.get("raw_asr_text", ""),
                    "cer": row.get("cer", ""),
                    "rejected": row.get("rejected", ""),
                    "reason": row.get("reason", ""),
                    "post_asr_blocked": row.get("post_asr_blocked", ""),
                    "cmd_snr_db": row.get("cmd_snr_db", ""),
                    "cmd_speech_ratio": row.get("cmd_speech_ratio", ""),
                    "segment_mean_score": row.get("segment_mean_score", ""),
                    "domain_score": row.get("domain_score", ""),
                    "speaker_score": row.get("speaker_score", ""),
                    "calibrated_model_score": row.get("calibrated_model_score", ""),
                }
            )

    selected.sort(key=lambda row: (row["split"] != "pos", row["id"]))
    write_csv(args.output_csv, selected)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    handles = {
        "pos": (output_dir / "pos.jsonl").open("w", encoding="utf-8"),
        "neg": (output_dir / "neg.jsonl").open("w", encoding="utf-8"),
        "all": (output_dir / "all.jsonl").open("w", encoding="utf-8"),
    }
    try:
        for row in selected:
            source = pos_objects if row["split"] == "pos" else neg_objects
            obj = source[row["id"]]
            line = json.dumps(obj, ensure_ascii=False)
            handles[row["split"]].write(line + "\n")
            handles["all"].write(line + "\n")
    finally:
        for handle in handles.values():
            handle.close()

    split_counts: dict[str, int] = defaultdict(int)
    for row in selected:
        split_counts[str(row["split"])] += 1
    summary = {
        "schema_version": 1,
        "rule": f"post_asr_blocked == true AND cmd_snr_db <= {args.snr_threshold:g}",
        "snr_threshold": args.snr_threshold,
        "raw_pos_errors": args.raw_pos_errors,
        "raw_neg_errors": args.raw_neg_errors,
        "pos_jsonl": args.pos_jsonl,
        "neg_jsonl": args.neg_jsonl,
        "selected": len(selected),
        "split_counts": dict(split_counts),
        "output_csv": args.output_csv,
        "output_dir": args.output_dir,
        "output_pos_jsonl": str(output_dir / "pos.jsonl"),
        "output_neg_jsonl": str(output_dir / "neg.jsonl"),
        "output_all_jsonl": str(output_dir / "all.jsonl"),
        "notes": [
            "This manifest freezes the conditional-denoise trigger for validation.",
            "Do not tune snr_threshold on this same validation set after generating this manifest.",
        ],
    }
    Path(args.summary_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary_json).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
