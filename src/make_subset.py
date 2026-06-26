from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a jsonl subset by ids from an error CSV.")
    parser.add_argument("--source-jsonl", required=True)
    parser.add_argument("--error-csv", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--top", type=int, default=100)
    parser.add_argument("--sort-field", default="cer")
    parser.add_argument("--descending", action="store_true", default=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    errors = list(csv.DictReader(Path(args.error_csv).open("r", encoding="utf-8-sig", newline="")))
    errors.sort(key=lambda row: float(row.get(args.sort_field) or 0), reverse=args.descending)
    selected_ids = {row["id"] for row in errors[: args.top]}

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    with Path(args.source_jsonl).open("r", encoding="utf-8") as src, output.open(
        "w", encoding="utf-8", newline=""
    ) as out:
        for line in src:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["识别音频"] in selected_ids:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                kept += 1
    print(f"wrote {kept} rows: {output}")


if __name__ == "__main__":
    main()
