from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from .domain_grammar import score_domain_command
from .metrics import cer_counts, normalize_text


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Replay and search dynamic rejection policies from error CSV files.")
    parser.add_argument("--pos-csv", required=True, help="Positive-set error CSV with labels.")
    parser.add_argument("--neg-csv", required=True, help="Negative-set error CSV.")
    parser.add_argument("--output", default="outputs/decision_policy_search.csv")
    parser.add_argument("--top-k", type=int, default=200)
    parser.add_argument("--min-rr", type=float, default=0.0)
    parser.add_argument("--max-cer", type=float, default=1.0)
    parser.add_argument(
        "--preset",
        default="focused",
        choices=["focused", "broad"],
        help="focused searches the current calibrated policy neighborhood; broad scans a larger grid.",
    )
    return parser.parse_args()


def read_rows(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def to_float(value: str | None, default: float = 0.0) -> float:
    try:
        return float(value) if value not in {None, ""} else default
    except ValueError:
        return default


def candidate_text(row: dict[str, str]) -> str:
    return row.get("raw_asr_text") or row.get("content") or ""


def text_features(text: str) -> tuple[bool, int, float, float]:
    normalized = normalize_text(text)
    signals = score_domain_command(normalized)
    unique_ratio = len(set(normalized)) / max(len(normalized), 1) if normalized else 0.0
    return bool(text.strip()), len(normalized), signals.score, unique_ratio


def text_ok(
    nonempty: np.ndarray,
    length: np.ndarray,
    domain_score: np.ndarray,
    unique_ratio: np.ndarray,
    domain_threshold: float,
    max_chars: int,
    min_unique_char_ratio: float,
    repetitive_min_chars: int,
) -> np.ndarray:
    return (
        nonempty
        & (length <= max_chars)
        & (domain_score >= domain_threshold)
        & ((length < repetitive_min_chars) | (unique_ratio >= min_unique_char_ratio))
    )


def values(items: list[float]) -> list[float]:
    return [round(item, 6) for item in items]


def main() -> None:
    args = parse_args()
    pos_rows = read_rows(args.pos_csv)
    neg_rows = read_rows(args.neg_csv)

    pos_scores: list[float] = []
    pos_accept_edits: list[int] = []
    pos_reject_edits: list[int] = []
    pos_ref_chars: list[int] = []
    pos_nonempty: list[bool] = []
    pos_lengths: list[int] = []
    pos_domain_scores: list[float] = []
    pos_unique_ratios: list[float] = []
    for row in pos_rows:
        text = candidate_text(row)
        accept_edits, ref_chars = cer_counts(row.get("label") or "", text)
        reject_edits, _ = cer_counts(row.get("label") or "", "")
        nonempty, length, domain_score, unique_ratio = text_features(text)
        pos_scores.append(to_float(row.get("speaker_score")))
        pos_accept_edits.append(accept_edits)
        pos_reject_edits.append(reject_edits)
        pos_ref_chars.append(ref_chars)
        pos_nonempty.append(nonempty)
        pos_lengths.append(length)
        pos_domain_scores.append(domain_score)
        pos_unique_ratios.append(unique_ratio)

    neg_scores: list[float] = []
    neg_nonempty: list[bool] = []
    neg_lengths: list[int] = []
    neg_domain_scores: list[float] = []
    neg_unique_ratios: list[float] = []
    for row in neg_rows:
        nonempty, length, domain_score, unique_ratio = text_features(candidate_text(row))
        neg_scores.append(to_float(row.get("speaker_score")))
        neg_nonempty.append(nonempty)
        neg_lengths.append(length)
        neg_domain_scores.append(domain_score)
        neg_unique_ratios.append(unique_ratio)

    ps = np.array(pos_scores)
    pae = np.array(pos_accept_edits, dtype=np.int64)
    pre = np.array(pos_reject_edits, dtype=np.int64)
    pref = np.array(pos_ref_chars, dtype=np.int64)
    pne = np.array(pos_nonempty, dtype=bool)
    plen = np.array(pos_lengths, dtype=np.int64)
    pdom = np.array(pos_domain_scores)
    puni = np.array(pos_unique_ratios)

    ns = np.array(neg_scores)
    nne = np.array(neg_nonempty, dtype=bool)
    nlen = np.array(neg_lengths, dtype=np.int64)
    ndom = np.array(neg_domain_scores)
    nuni = np.array(neg_unique_ratios)

    ref_sum = max(int(pref.sum()), 1)
    results: list[dict[str, float | int | bool]] = []
    if args.preset == "broad":
        low_values = values([0.16, 0.18, 0.20, 0.22, 0.24, 0.26, 0.28])
        high_values = values([0.30, 0.32, 0.34, 0.36, 0.38, 0.40, 0.45])
        domain_values = values([0.0, 0.1, 0.25, 0.30, 0.35, 0.45, 0.55, 0.65, 0.8])
        low_domain_values = values([0.45, 0.55, 0.65, 0.8, 0.95, 1.01])
        rescue_min_values = values([0.0, 0.05, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.24])
        max_char_values = [32, 40, 60, 999]
    else:
        low_values = values([0.20, 0.22, 0.24, 0.26])
        high_values = values([0.34, 0.36, 0.38, 0.40])
        domain_values = values([0.0, 0.1, 0.25, 0.30, 0.35])
        low_domain_values = values([0.55, 0.65, 0.8])
        rescue_min_values = values([0.12, 0.14, 0.16, 0.18])
        max_char_values = [60, 999]

    for gray_zone_low in low_values:
        for gray_zone_high in high_values:
            if gray_zone_high <= gray_zone_low:
                continue
            for gray_domain in domain_values:
                for high_domain in domain_values + [1.01]:
                    for low_domain in low_domain_values:
                        for rescue_min in rescue_min_values:
                            for max_chars in max_char_values:
                                p_low_accept = (
                                    (ps >= rescue_min)
                                    & text_ok(pne, plen, pdom, puni, low_domain, max_chars, 0.30, 12)
                                )
                                p_accept = np.where(
                                    ps < gray_zone_low,
                                    p_low_accept,
                                    np.where(
                                        ps < gray_zone_high,
                                        text_ok(pne, plen, pdom, puni, gray_domain, max_chars, 0.30, 12),
                                        text_ok(pne, plen, pdom, puni, high_domain, max_chars, 0.30, 12),
                                    ),
                                )
                                n_low_accept = (
                                    (ns >= rescue_min)
                                    & text_ok(nne, nlen, ndom, nuni, low_domain, max_chars, 0.30, 12)
                                )
                                n_accept = np.where(
                                    ns < gray_zone_low,
                                    n_low_accept,
                                    np.where(
                                        ns < gray_zone_high,
                                        text_ok(nne, nlen, ndom, nuni, gray_domain, max_chars, 0.30, 12),
                                        text_ok(nne, nlen, ndom, nuni, high_domain, max_chars, 0.30, 12),
                                    ),
                                )
                                pos_cer = float(np.where(p_accept, pae, pre).sum() / ref_sum)
                                neg_false_accepts = int(n_accept.sum())
                                neg_rr = 1.0 - neg_false_accepts / max(len(neg_rows), 1)
                                if pos_cer > args.max_cer or neg_rr < args.min_rr:
                                    continue
                                objective = 0.4 * (1.0 - min(pos_cer, 1.0)) + 0.4 * neg_rr
                                results.append(
                                    {
                                        "objective_wo_efficiency": round(objective, 6),
                                        "pos_cer": round(pos_cer, 6),
                                        "neg_rr": round(neg_rr, 6),
                                        "pos_rejects": int((~p_accept).sum()),
                                        "neg_false_accepts": neg_false_accepts,
                                        "gray_zone_low": gray_zone_low,
                                        "gray_zone_high": gray_zone_high,
                                        "dynamic_gray_domain_threshold": gray_domain,
                                        "dynamic_high_domain_threshold": high_domain,
                                        "dynamic_low_domain_threshold": low_domain,
                                        "dynamic_low_rescue_min_speaker_score": rescue_min,
                                        "dynamic_max_command_chars": max_chars,
                                        "dynamic_allow_low_score_rescue": True,
                                    }
                                )

    results.sort(
        key=lambda row: (
            row["objective_wo_efficiency"],
            -row["pos_cer"],
            row["neg_rr"],
        ),
        reverse=True,
    )
    if args.top_k > 0:
        results = results[: args.top_k]

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "objective_wo_efficiency",
        "pos_cer",
        "neg_rr",
        "pos_rejects",
        "neg_false_accepts",
        "gray_zone_low",
        "gray_zone_high",
        "dynamic_gray_domain_threshold",
        "dynamic_high_domain_threshold",
        "dynamic_low_domain_threshold",
        "dynamic_low_rescue_min_speaker_score",
        "dynamic_max_command_chars",
        "dynamic_allow_low_score_rescue",
    ]
    with output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    if results:
        print(f"best: {results[0]}")
    print(f"wrote: {output}")


if __name__ == "__main__":
    main()
