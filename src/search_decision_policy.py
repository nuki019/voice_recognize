from __future__ import annotations

import argparse
import csv
from pathlib import Path

from .metrics import cer_counts, normalize_text


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search speaker/domain decision policies from error CSV files.")
    parser.add_argument("--pos-csv", required=True, help="Positive-set error CSV.")
    parser.add_argument("--neg-csv", required=True, help="Negative-set error CSV.")
    parser.add_argument("--output", default="outputs/decision_policy_search.csv")
    parser.add_argument("--speaker-start", type=float, default=0.20)
    parser.add_argument("--speaker-stop", type=float, default=0.36)
    parser.add_argument("--speaker-step", type=float, default=0.01)
    parser.add_argument("--gray-width", type=float, default=0.06)
    parser.add_argument("--domain-start", type=float, default=0.0)
    parser.add_argument("--domain-stop", type=float, default=0.8)
    parser.add_argument("--domain-step", type=float, default=0.05)
    return parser.parse_args()


def read_rows(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def to_float(value: str | None, default: float = 0.0) -> float:
    try:
        return float(value) if value not in {None, ""} else default
    except ValueError:
        return default


def values(start: float, stop: float, step: float) -> list[float]:
    out = []
    value = start
    while value <= stop + 1e-9:
        out.append(round(value, 6))
        value += step
    return out


def candidate_text(row: dict[str, str]) -> str:
    return row.get("raw_asr_text") or row.get("content") or ""


def should_reject(row: dict[str, str], reject_threshold: float, gray_high: float, domain_threshold: float) -> bool:
    speaker_score = to_float(row.get("speaker_score"))
    if speaker_score < reject_threshold:
        return True
    if speaker_score < gray_high and to_float(row.get("domain_score")) < domain_threshold:
        return True
    return normalize_text(candidate_text(row)) == ""


def main() -> None:
    args = parse_args()
    pos_rows = read_rows(args.pos_csv)
    neg_rows = read_rows(args.neg_csv)
    results: list[dict[str, float | int]] = []

    for reject_threshold in values(args.speaker_start, args.speaker_stop, args.speaker_step):
        gray_high = round(reject_threshold + args.gray_width, 6)
        for domain_threshold in values(args.domain_start, args.domain_stop, args.domain_step):
            edit_sum = 0
            ref_char_sum = 0
            pos_rejects = 0
            for row in pos_rows:
                label = row.get("label") or ""
                if should_reject(row, reject_threshold, gray_high, domain_threshold):
                    content = ""
                    pos_rejects += 1
                else:
                    content = candidate_text(row)
                edits, ref_chars = cer_counts(label, content)
                edit_sum += edits
                ref_char_sum += ref_chars
            pos_cer = edit_sum / max(ref_char_sum, 1)

            neg_rejects = sum(
                1 for row in neg_rows if should_reject(row, reject_threshold, gray_high, domain_threshold)
            )
            neg_rr = neg_rejects / max(len(neg_rows), 1)
            objective = 0.4 * (1.0 - min(pos_cer, 1.0)) + 0.4 * neg_rr
            results.append(
                {
                    "reject_threshold": reject_threshold,
                    "gray_high": gray_high,
                    "domain_threshold": domain_threshold,
                    "pos_cer": round(pos_cer, 6),
                    "neg_rr": round(neg_rr, 6),
                    "objective_wo_efficiency": round(objective, 6),
                    "pos_rejects": pos_rejects,
                    "neg_rejects": neg_rejects,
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
