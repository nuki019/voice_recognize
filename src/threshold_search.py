from __future__ import annotations

import argparse
import csv
from pathlib import Path

from .command_lexicon import CommandLexicon
from .metrics import cer_counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search rejection thresholds from error CSV files.")
    parser.add_argument("--pos-csv", required=True, help="Error CSV from pos inference.")
    parser.add_argument("--neg-csv", required=True, help="Error CSV from neg inference.")
    parser.add_argument("--pos-speaker-csv", default=None, help="Optional CSV to provide pos speaker scores by id.")
    parser.add_argument("--command-lexicon-file", default=None, help="Optional command lexicon applied before CER search.")
    parser.add_argument("--lexicon-max-normalized-distance", type=float, default=0.45)
    parser.add_argument("--lexicon-max-length-ratio", type=float, default=2.4)
    parser.add_argument("--lexicon-min-input-chars", type=int, default=2)
    parser.add_argument("--output", default="outputs/threshold_search.csv")
    parser.add_argument("--step", type=float, default=0.01)
    return parser.parse_args()


def read_scores(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def to_float(value: str | None, default: float = 0.0) -> float:
    try:
        return float(value) if value not in {None, ""} else default
    except ValueError:
        return default


def main() -> None:
    args = parse_args()
    pos_rows = read_scores(args.pos_csv)
    neg_rows = read_scores(args.neg_csv)
    if args.pos_speaker_csv:
        speaker_rows = read_scores(args.pos_speaker_csv)
        speaker_by_id = {row["id"]: row.get("speaker_score", "") for row in speaker_rows}
        for row in pos_rows:
            if row.get("id") in speaker_by_id:
                row["speaker_score"] = speaker_by_id[row["id"]]

    command_lexicon = None
    if args.command_lexicon_file:
        command_lexicon = CommandLexicon.from_file(
            args.command_lexicon_file,
            max_normalized_distance=args.lexicon_max_normalized_distance,
            max_length_ratio=args.lexicon_max_length_ratio,
            min_input_chars=args.lexicon_min_input_chars,
        )

    for row in pos_rows:
        if command_lexicon is not None:
            corrected = command_lexicon.correct(row.get("content") or "").text
            edits, ref_chars = cer_counts(row.get("label"), corrected)
            row["_effective_edits"] = str(edits)
            row["_effective_ref_chars"] = str(ref_chars)
        else:
            ref_chars = to_float(row.get("ref_chars"), default=len(row.get("label") or ""))
            row["_effective_edits"] = str(to_float(row.get("cer")) * ref_chars)
            row["_effective_ref_chars"] = str(ref_chars)

    thresholds = []
    value = 0.0
    while value <= 1.000001:
        thresholds.append(round(value, 6))
        value += args.step

    results = []
    for threshold in thresholds:
        edit_sum = 0.0
        ref_char_sum = 0.0
        for row in pos_rows:
            score = to_float(row.get("speaker_score"))
            ref_chars = to_float(row.get("_effective_ref_chars"), default=len(row.get("label") or ""))
            if score < threshold:
                edit_sum += ref_chars
            else:
                edit_sum += to_float(row.get("_effective_edits"))
            ref_char_sum += ref_chars
        pos_cer = edit_sum / max(ref_char_sum, 1.0)

        rr_hits = sum(1 for row in neg_rows if to_float(row.get("speaker_score")) < threshold)
        rr = rr_hits / max(len(neg_rows), 1)
        # A simple tracking score: lower CER and higher RR are both good.
        objective = 0.4 * (1.0 - min(pos_cer, 1.0)) + 0.4 * rr
        results.append(
            {
                "threshold": threshold,
                "pos_cer_if_reject_below_threshold": round(pos_cer, 6),
                "neg_rr": round(rr, 6),
                "objective_wo_efficiency": round(objective, 6),
            }
        )

    results.sort(key=lambda row: row["objective_wo_efficiency"], reverse=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print(f"best: {results[0]}")
    print(f"wrote: {output}")


if __name__ == "__main__":
    main()
