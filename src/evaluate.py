from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .data import read_jsonl
from .metrics import cer_counts, normalize_text, rejection_correct


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a submission JSON against local jsonl labels.")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--input-jsonl", required=True)
    parser.add_argument("--submission", required=True)
    parser.add_argument("--no-normalize", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="Limit sample count for smoke evaluation.")
    parser.add_argument(
        "--failure-csv",
        default=None,
        help="Optional CSV path for samples that contribute to CER/RR failures.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    samples = read_jsonl(args.input_jsonl, args.data_root, limit=args.limit)
    payload = json.loads(Path(args.submission).read_text(encoding="utf-8"))
    result_rows = payload["result"]["results"]
    by_id = {row["id"]: row.get("content", "") for row in result_rows}

    edit_sum = 0
    ref_char_sum = 0
    pos_count = 0
    neg_count = 0
    neg_reject_count = 0
    missing = 0
    failure_rows: list[dict[str, object]] = []

    for sample in samples:
        if sample.submit_id not in by_id:
            missing += 1
            content = ""
        else:
            content = by_id[sample.submit_id]
        if sample.label is None:
            neg_count += 1
            if rejection_correct(sample.label, content):
                neg_reject_count += 1
            elif normalize_text(content):
                failure_rows.append(
                    {
                        "id": sample.submit_id,
                        "split": sample.split,
                        "error_type": "negative_false_accept",
                        "label": "",
                        "content": content,
                        "edits": "",
                        "ref_chars": "",
                        "audio_path": str(Path(args.data_root) / sample.cmd_audio),
                        "kws_audio_path": str(Path(args.data_root) / sample.kws_audio),
                    }
                )
        else:
            edits, ref_chars = cer_counts(sample.label, content, normalize=not args.no_normalize)
            edit_sum += edits
            ref_char_sum += ref_chars
            pos_count += 1
            if edits > 0:
                failure_rows.append(
                    {
                        "id": sample.submit_id,
                        "split": sample.split,
                        "error_type": (
                            "positive_false_reject"
                            if not normalize_text(content)
                            else "positive_transcription_error"
                        ),
                        "label": sample.label,
                        "content": content,
                        "edits": edits,
                        "ref_chars": ref_chars,
                        "audio_path": str(Path(args.data_root) / sample.cmd_audio),
                        "kws_audio_path": str(Path(args.data_root) / sample.kws_audio),
                    }
                )

    if ref_char_sum:
        print(f"CER: {edit_sum / ref_char_sum:.6f} ({edit_sum}/{ref_char_sum} chars, {pos_count} positive samples)")
    if neg_count:
        print(f"RR: {neg_reject_count / neg_count:.6f} ({neg_reject_count}/{neg_count})")
    if missing:
        print(f"missing submissions: {missing}")
    if args.failure_csv:
        failure_csv = Path(args.failure_csv)
        failure_csv.parent.mkdir(parents=True, exist_ok=True)
        with failure_csv.open("w", encoding="utf-8-sig", newline="") as f:
            fieldnames = [
                "id",
                "split",
                "error_type",
                "label",
                "content",
                "edits",
                "ref_chars",
                "audio_path",
                "kws_audio_path",
            ]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(failure_rows)
        print(f"failure_csv: {args.failure_csv}")


if __name__ == "__main__":
    main()
