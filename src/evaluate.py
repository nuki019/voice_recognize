from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import read_jsonl
from .metrics import cer_counts, rejection_correct


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a submission JSON against local jsonl labels.")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--input-jsonl", required=True)
    parser.add_argument("--submission", required=True)
    parser.add_argument("--no-normalize", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    samples = read_jsonl(args.input_jsonl, args.data_root)
    payload = json.loads(Path(args.submission).read_text(encoding="utf-8"))
    result_rows = payload["result"]["results"]
    by_id = {row["id"]: row.get("content", "") for row in result_rows}

    edit_sum = 0
    ref_char_sum = 0
    pos_count = 0
    neg_count = 0
    neg_reject_count = 0
    missing = 0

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
        else:
            edits, ref_chars = cer_counts(sample.label, content, normalize=not args.no_normalize)
            edit_sum += edits
            ref_char_sum += ref_chars
            pos_count += 1

    if ref_char_sum:
        print(f"CER: {edit_sum / ref_char_sum:.6f} ({edit_sum}/{ref_char_sum} chars, {pos_count} positive samples)")
    if neg_count:
        print(f"RR: {neg_reject_count / neg_count:.6f} ({neg_reject_count}/{neg_count})")
    if missing:
        print(f"missing submissions: {missing}")


if __name__ == "__main__":
    main()
