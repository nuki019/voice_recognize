from __future__ import annotations

import argparse
import collections
import csv
import json
import statistics
from pathlib import Path

from .audio import duration_seconds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize datasetA metadata and wav durations.")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--jsonl", nargs="+", required=True)
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def describe(values: list[float]) -> dict[str, float | int]:
    values = sorted(values)
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "min": round(values[0], 3),
        "p50": round(statistics.median(values), 3),
        "p90": round(values[int(0.9 * (len(values) - 1))], 3),
        "max": round(values[-1], 3),
        "mean": round(statistics.mean(values), 3),
        "sum_hours": round(sum(values) / 3600.0, 3),
    }


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root)
    summary_rows: list[dict[str, object]] = []

    for jsonl in args.jsonl:
        path = Path(jsonl)
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        kws_durations = [duration_seconds(data_root / row["唤醒音频"]) for row in rows]
        cmd_durations = [duration_seconds(data_root / row["识别音频"]) for row in rows]
        wake_counts = collections.Counter(row.get("唤醒文本") or "" for row in rows)
        labels = [row.get("识别文本") for row in rows if row.get("识别文本")]
        label_lengths = [len(text) for text in labels]

        print(f"\n== {path.name} ==")
        print(f"rows: {len(rows)}")
        print(f"unique numeric ids: {len(set(row.get('id') for row in rows))}")
        print(f"kws duration: {describe(kws_durations)}")
        print(f"cmd duration: {describe(cmd_durations)}")
        print(f"top wake texts: {wake_counts.most_common(10)}")
        if label_lengths:
            print(f"label chars: {describe([float(x) for x in label_lengths])}")

        summary_rows.append(
            {
                "jsonl": path.name,
                "rows": len(rows),
                "unique_numeric_ids": len(set(row.get("id") for row in rows)),
                "kws_mean_sec": describe(kws_durations).get("mean"),
                "cmd_mean_sec": describe(cmd_durations).get("mean"),
                "cmd_p90_sec": describe(cmd_durations).get("p90"),
                "top_wake_text": wake_counts.most_common(1)[0][0] if wake_counts else "",
            }
        )

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"\nwrote: {out}")


if __name__ == "__main__":
    main()
