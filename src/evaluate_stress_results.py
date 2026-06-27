from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from .metrics import cer_counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate stress eval CER/RR by SNR and overlap.")
    parser.add_argument("--manifest", default="outputs/stress_eval_manifest.csv")
    parser.add_argument("--pos-csv", default="outputs/stress_eval_pos_v42_errors.csv")
    parser.add_argument("--neg-csv", default="outputs/stress_eval_neg_v42_errors.csv")
    parser.add_argument("--output", default="outputs/stress_eval_metrics.csv")
    return parser.parse_args()


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: str | Path, rows: list[dict[str, object]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as f:
        fieldnames = list(rows[0].keys()) if rows else []
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    manifest_rows = read_csv(args.manifest)
    manifest = {row["cmd_audio"]: row for row in manifest_rows}
    pos_rows = read_csv(args.pos_csv)
    neg_rows = read_csv(args.neg_csv)
    groups: dict[tuple[str, str, str, str], dict[str, float | int]] = defaultdict(
        lambda: {
            "rows": 0,
            "edits": 0,
            "ref_chars": 0,
            "false_rejects": 0,
            "false_accepts": 0,
            "duration_sum": 0.0,
        }
    )

    for row in pos_rows:
        meta = manifest[row["id"]]
        keys = [
            ("pos", "overall", "all", "all"),
            ("pos", meta["noise_mode"], "all", "all"),
            ("pos", "all_modes", meta["snr_db"], "all"),
            ("pos", "all_modes", "all", meta["overlap_pct"]),
            ("pos", meta["noise_mode"], meta["snr_db"], meta["overlap_pct"]),
            ("pos", meta["noise_mode"], meta["snr_db"], "all"),
            ("pos", meta["noise_mode"], "all", meta["overlap_pct"]),
        ]
        edit, chars = cer_counts(row.get("label") or meta.get("label") or "", row.get("content") or "")
        for key in keys:
            group = groups[key]
            group["rows"] += 1
            group["edits"] += edit
            group["ref_chars"] += chars
            group["false_rejects"] += int(not bool(row.get("content")))

    for row in neg_rows:
        meta = manifest[row["id"]]
        keys = [
            ("neg", "overall", "all", "all"),
            ("neg", meta["noise_mode"], "all", "all"),
            ("neg", "all_modes", meta["snr_db"], "all"),
            ("neg", "all_modes", "all", meta["overlap_pct"]),
            ("neg", meta["noise_mode"], meta["snr_db"], meta["overlap_pct"]),
            ("neg", meta["noise_mode"], meta["snr_db"], "all"),
            ("neg", meta["noise_mode"], "all", meta["overlap_pct"]),
        ]
        accepted = bool(row.get("content"))
        for key in keys:
            group = groups[key]
            group["rows"] += 1
            group["false_accepts"] += int(accepted)

    output_rows: list[dict[str, object]] = []
    for (split, noise_mode, snr_db, overlap_pct), values in sorted(groups.items()):
        rows = int(values["rows"])
        edits = int(values["edits"])
        ref_chars = int(values["ref_chars"])
        false_accepts = int(values["false_accepts"])
        false_rejects = int(values["false_rejects"])
        output_rows.append(
            {
                "split": split,
                "noise_mode": noise_mode,
                "snr_db": snr_db,
                "overlap_pct": overlap_pct,
                "rows": rows,
                "cer": (edits / ref_chars) if ref_chars else "",
                "rr": (1.0 - false_accepts / rows) if split == "neg" and rows else "",
                "edits": edits if split == "pos" else "",
                "ref_chars": ref_chars if split == "pos" else "",
                "false_rejects": false_rejects if split == "pos" else "",
                "false_accepts": false_accepts if split == "neg" else "",
            }
        )
    write_csv(args.output, output_rows)
    print(f"wrote: {args.output} ({len(output_rows)} rows)")


if __name__ == "__main__":
    main()
