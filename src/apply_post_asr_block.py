from __future__ import annotations

import argparse
import csv
from pathlib import Path

from .metrics import cer
from .metrics import normalize_text
from .post_asr_block import PostAsrBlockRule
from .post_asr_block import parse_post_asr_block_rule
from .search_post_asr_block import feature_dict
from .search_post_asr_block import read_feature_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply a post-ASR block rule to existing error CSVs.")
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--rule", required=True, help="Rule string, e.g. 'text_len>=11 AND segment_mean_score<=0.28'.")
    parser.add_argument("--feature-csv", default=None, help="Optional CSV supplying inference-time feature fields by id.")
    return parser.parse_args()


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    args = parse_args()
    rule = parse_post_asr_block_rule(args.rule)
    if rule is None:
        raise ValueError("Rule must contain at least one atom.")
    rows = read_csv(args.input_csv)
    feature_rows = read_feature_rows(rows, args.feature_csv)

    output_rows: list[dict[str, str]] = []
    blocked = 0
    accepted_before = 0
    for row, feature_row in zip(rows, feature_rows):
        output = dict(row)
        original_content = row.get("content") or ""
        accepted = bool(normalize_text(original_content))
        should_block = accepted and rule.matches(feature_dict(feature_row))
        if accepted:
            accepted_before += 1
        if should_block:
            blocked += 1
            output["content"] = ""
            output["rejected"] = "True"
            reason = output.get("reason") or ""
            output["reason"] = f"post_asr_block:{rule.describe()}" if not reason else f"{reason}|post_asr_block"
            if row.get("label"):
                output["cer"] = f"{cer(row.get('label'), ''):.6f}"
        output["post_asr_blocked"] = str(bool(should_block))
        output["post_asr_block_rule"] = rule.describe()
        output["pre_post_asr_content"] = original_content
        output_rows.append(output)

    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(output_rows[0].keys()) if output_rows else []
    with output_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    print(f"accepted_before: {accepted_before}")
    print(f"blocked: {blocked}")
    print(f"wrote: {output_path}")


if __name__ == "__main__":
    main()
