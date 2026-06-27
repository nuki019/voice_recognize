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
    parser.add_argument(
        "--use-quality-gates",
        action="store_true",
        help="Search optional audio quality gates when cmd_* quality columns exist in both CSV files.",
    )
    parser.add_argument(
        "--use-segment-evidence",
        action="store_true",
        help="Search optional segment evidence gates when segment_* columns exist in both CSV files.",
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


def quality_ok(
    duration_s: np.ndarray,
    rms: np.ndarray,
    speech_ratio: np.ndarray,
    snr_db: np.ndarray,
    clipped_ratio: np.ndarray,
    min_duration_s: float | None,
    max_duration_s: float | None,
    min_rms: float | None,
    min_speech_ratio: float | None,
    min_snr_db: float | None,
    max_clipped_ratio: float | None,
) -> np.ndarray:
    result = np.ones(duration_s.shape, dtype=bool)
    if min_duration_s is not None:
        result &= duration_s >= min_duration_s
    if max_duration_s is not None:
        result &= duration_s <= max_duration_s
    if min_rms is not None:
        result &= rms >= min_rms
    if min_speech_ratio is not None:
        result &= speech_ratio >= min_speech_ratio
    if min_snr_db is not None:
        result &= snr_db >= min_snr_db
    if max_clipped_ratio is not None:
        result &= clipped_ratio <= max_clipped_ratio
    return result


def segment_ok(
    max_score: np.ndarray,
    top2_mean_score: np.ndarray,
    kept_ratio: np.ndarray,
    min_max_score: float | None,
    min_top2_mean_score: float | None,
    min_kept_ratio: float | None,
) -> np.ndarray:
    result = np.ones(max_score.shape, dtype=bool)
    if min_max_score is not None:
        result &= max_score >= min_max_score
    if min_top2_mean_score is not None:
        result &= top2_mean_score >= min_top2_mean_score
    if min_kept_ratio is not None:
        result &= kept_ratio >= min_kept_ratio
    return result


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
    pos_duration_s: list[float] = []
    pos_rms: list[float] = []
    pos_speech_ratio: list[float] = []
    pos_snr_db: list[float] = []
    pos_clipped_ratio: list[float] = []
    pos_segment_max: list[float] = []
    pos_segment_top2: list[float] = []
    pos_segment_kept_ratio: list[float] = []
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
        pos_duration_s.append(to_float(row.get("cmd_duration_s")))
        pos_rms.append(to_float(row.get("cmd_rms")))
        pos_speech_ratio.append(to_float(row.get("cmd_speech_ratio")))
        pos_snr_db.append(to_float(row.get("cmd_snr_db")))
        pos_clipped_ratio.append(to_float(row.get("cmd_clipped_ratio")))
        pos_segment_max.append(to_float(row.get("segment_max_score"), default=-1.0))
        pos_segment_top2.append(to_float(row.get("segment_top2_mean_score"), default=-1.0))
        pos_segment_kept_ratio.append(to_float(row.get("segment_kept_ratio"), default=0.0))

    neg_scores: list[float] = []
    neg_nonempty: list[bool] = []
    neg_lengths: list[int] = []
    neg_domain_scores: list[float] = []
    neg_unique_ratios: list[float] = []
    neg_duration_s: list[float] = []
    neg_rms: list[float] = []
    neg_speech_ratio: list[float] = []
    neg_snr_db: list[float] = []
    neg_clipped_ratio: list[float] = []
    neg_segment_max: list[float] = []
    neg_segment_top2: list[float] = []
    neg_segment_kept_ratio: list[float] = []
    for row in neg_rows:
        nonempty, length, domain_score, unique_ratio = text_features(candidate_text(row))
        neg_scores.append(to_float(row.get("speaker_score")))
        neg_nonempty.append(nonempty)
        neg_lengths.append(length)
        neg_domain_scores.append(domain_score)
        neg_unique_ratios.append(unique_ratio)
        neg_duration_s.append(to_float(row.get("cmd_duration_s")))
        neg_rms.append(to_float(row.get("cmd_rms")))
        neg_speech_ratio.append(to_float(row.get("cmd_speech_ratio")))
        neg_snr_db.append(to_float(row.get("cmd_snr_db")))
        neg_clipped_ratio.append(to_float(row.get("cmd_clipped_ratio")))
        neg_segment_max.append(to_float(row.get("segment_max_score"), default=-1.0))
        neg_segment_top2.append(to_float(row.get("segment_top2_mean_score"), default=-1.0))
        neg_segment_kept_ratio.append(to_float(row.get("segment_kept_ratio"), default=0.0))

    ps = np.array(pos_scores)
    pae = np.array(pos_accept_edits, dtype=np.int64)
    pre = np.array(pos_reject_edits, dtype=np.int64)
    pref = np.array(pos_ref_chars, dtype=np.int64)
    pne = np.array(pos_nonempty, dtype=bool)
    plen = np.array(pos_lengths, dtype=np.int64)
    pdom = np.array(pos_domain_scores)
    puni = np.array(pos_unique_ratios)
    pdur = np.array(pos_duration_s)
    prms = np.array(pos_rms)
    pspeech = np.array(pos_speech_ratio)
    psnr = np.array(pos_snr_db)
    pclipped = np.array(pos_clipped_ratio)
    psegmax = np.array(pos_segment_max)
    psegtop2 = np.array(pos_segment_top2)
    psegkept = np.array(pos_segment_kept_ratio)

    ns = np.array(neg_scores)
    nne = np.array(neg_nonempty, dtype=bool)
    nlen = np.array(neg_lengths, dtype=np.int64)
    ndom = np.array(neg_domain_scores)
    nuni = np.array(neg_unique_ratios)
    ndur = np.array(neg_duration_s)
    nrms = np.array(neg_rms)
    nspeech = np.array(neg_speech_ratio)
    nsnr = np.array(neg_snr_db)
    nclipped = np.array(neg_clipped_ratio)
    nsegmax = np.array(neg_segment_max)
    nsegtop2 = np.array(neg_segment_top2)
    nsegkept = np.array(neg_segment_kept_ratio)

    quality_columns_present = all(
        "cmd_duration_s" in row and "cmd_rms" in row and "cmd_speech_ratio" in row and "cmd_snr_db" in row
        for row in (pos_rows[:1] + neg_rows[:1])
    )
    search_quality = args.use_quality_gates and quality_columns_present
    segment_columns_present = all(
        "segment_max_score" in row and "segment_top2_mean_score" in row and "segment_kept_ratio" in row
        for row in (pos_rows[:1] + neg_rows[:1])
    )
    search_segment = args.use_segment_evidence and segment_columns_present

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

    if search_quality and args.preset == "broad":
        min_duration_values: list[float | None] = [None, 0.3, 0.5]
        max_duration_values: list[float | None] = [None, 6.0, 8.0]
        min_rms_values: list[float | None] = [None, 0.003, 0.006, 0.01]
        min_speech_values: list[float | None] = [None, 0.08, 0.12, 0.18]
        min_snr_values: list[float | None] = [None, 8.0, 10.0]
        max_clipped_values: list[float | None] = [None, 0.02, 0.05]
    elif search_quality:
        min_duration_values = [None]
        max_duration_values = [None, 6.0]
        min_rms_values = [None, 0.006]
        min_speech_values = [None, 0.12]
        min_snr_values = [None, 10.0]
        max_clipped_values = [None]
    else:
        min_duration_values = [None]
        max_duration_values = [None]
        min_rms_values = [None]
        min_speech_values = [None]
        min_snr_values = [None]
        max_clipped_values = [None]

    if search_segment and args.preset == "broad":
        min_segment_max_values: list[float | None] = [None, 0.08, 0.12, 0.16, 0.22, 0.28, 0.34, 0.40]
        low_min_segment_max_values: list[float | None] = [None, 0.08, 0.10, 0.12, 0.16, 0.22, 0.28, 0.34]
        min_segment_top2_values: list[float | None] = [None, 0.18, 0.24, 0.30]
        min_segment_kept_ratio_values: list[float | None] = [None, 0.20, 0.35]
    elif search_segment:
        min_segment_max_values = [None, 0.08, 0.12, 0.16, 0.28, 0.34]
        low_min_segment_max_values = [None, 0.08, 0.10, 0.12, 0.16, 0.28, 0.34]
        min_segment_top2_values = [None, 0.24]
        min_segment_kept_ratio_values = [None]
    else:
        min_segment_max_values = [None]
        low_min_segment_max_values = [None]
        min_segment_top2_values = [None]
        min_segment_kept_ratio_values = [None]

    for gray_zone_low in low_values:
        for gray_zone_high in high_values:
            if gray_zone_high <= gray_zone_low:
                continue
            for gray_domain in domain_values:
                for high_domain in domain_values + [1.01]:
                    for low_domain in low_domain_values:
                        for rescue_min in rescue_min_values:
                            for max_chars in max_char_values:
                                for min_duration in min_duration_values:
                                    for max_duration in max_duration_values:
                                        for min_rms in min_rms_values:
                                            for min_speech in min_speech_values:
                                                for min_snr in min_snr_values:
                                                    for max_clipped in max_clipped_values:
                                                        for min_segment_max in min_segment_max_values:
                                                            for low_min_segment_max in low_min_segment_max_values:
                                                                for min_segment_top2 in min_segment_top2_values:
                                                                    for min_segment_kept in min_segment_kept_ratio_values:
                                                                        p_quality = quality_ok(
                                                                            pdur,
                                                                            prms,
                                                                            pspeech,
                                                                            psnr,
                                                                            pclipped,
                                                                            min_duration,
                                                                            max_duration,
                                                                            min_rms,
                                                                            min_speech,
                                                                            min_snr,
                                                                            max_clipped,
                                                                        )
                                                                        n_quality = quality_ok(
                                                                            ndur,
                                                                            nrms,
                                                                            nspeech,
                                                                            nsnr,
                                                                            nclipped,
                                                                            min_duration,
                                                                            max_duration,
                                                                            min_rms,
                                                                            min_speech,
                                                                            min_snr,
                                                                            max_clipped,
                                                                        )
                                                                        p_segment = segment_ok(
                                                                            psegmax,
                                                                            psegtop2,
                                                                            psegkept,
                                                                            min_segment_max,
                                                                            min_segment_top2,
                                                                            min_segment_kept,
                                                                        )
                                                                        n_segment = segment_ok(
                                                                            nsegmax,
                                                                            nsegtop2,
                                                                            nsegkept,
                                                                            min_segment_max,
                                                                            min_segment_top2,
                                                                            min_segment_kept,
                                                                        )
                                                                        p_low_segment = segment_ok(
                                                                            psegmax,
                                                                            psegtop2,
                                                                            psegkept,
                                                                            low_min_segment_max,
                                                                            min_segment_top2,
                                                                            min_segment_kept,
                                                                        )
                                                                        n_low_segment = segment_ok(
                                                                            nsegmax,
                                                                            nsegtop2,
                                                                            nsegkept,
                                                                            low_min_segment_max,
                                                                            min_segment_top2,
                                                                            min_segment_kept,
                                                                        )
                                                                        p_low_accept = (
                                                                            (ps >= rescue_min)
                                                                            & p_quality
                                                                            & p_low_segment
                                                                            & text_ok(
                                                                                pne,
                                                                                plen,
                                                                                pdom,
                                                                                puni,
                                                                                low_domain,
                                                                                max_chars,
                                                                                0.30,
                                                                                12,
                                                                            )
                                                                        )
                                                                        p_accept = np.where(
                                                                            ps < gray_zone_low,
                                                                            p_low_accept,
                                                                            np.where(
                                                                                ps < gray_zone_high,
                                                                                p_quality
                                                                                & p_segment
                                                                                & text_ok(
                                                                                    pne,
                                                                                    plen,
                                                                                    pdom,
                                                                                    puni,
                                                                                    gray_domain,
                                                                                    max_chars,
                                                                                    0.30,
                                                                                    12,
                                                                                ),
                                                                                p_quality
                                                                                & p_segment
                                                                                & text_ok(
                                                                                    pne,
                                                                                    plen,
                                                                                    pdom,
                                                                                    puni,
                                                                                    high_domain,
                                                                                    max_chars,
                                                                                    0.30,
                                                                                    12,
                                                                                ),
                                                                            ),
                                                                        )
                                                                        n_low_accept = (
                                                                            (ns >= rescue_min)
                                                                            & n_quality
                                                                            & n_low_segment
                                                                            & text_ok(
                                                                                nne,
                                                                                nlen,
                                                                                ndom,
                                                                                nuni,
                                                                                low_domain,
                                                                                max_chars,
                                                                                0.30,
                                                                                12,
                                                                            )
                                                                        )
                                                                        n_accept = np.where(
                                                                            ns < gray_zone_low,
                                                                            n_low_accept,
                                                                            np.where(
                                                                                ns < gray_zone_high,
                                                                                n_quality
                                                                                & n_segment
                                                                                & text_ok(
                                                                                    nne,
                                                                                    nlen,
                                                                                    ndom,
                                                                                    nuni,
                                                                                    gray_domain,
                                                                                    max_chars,
                                                                                    0.30,
                                                                                    12,
                                                                                ),
                                                                                n_quality
                                                                                & n_segment
                                                                                & text_ok(
                                                                                    nne,
                                                                                    nlen,
                                                                                    ndom,
                                                                                    nuni,
                                                                                    high_domain,
                                                                                    max_chars,
                                                                                    0.30,
                                                                                    12,
                                                                                ),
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
                                                                                "dynamic_min_duration_s": min_duration,
                                                                                "dynamic_max_duration_s": max_duration,
                                                                                "dynamic_min_cmd_rms": min_rms,
                                                                                "dynamic_min_speech_ratio": min_speech,
                                                                                "dynamic_min_snr_db": min_snr,
                                                                                "dynamic_max_clipped_ratio": max_clipped,
                                                                                "dynamic_min_segment_max_score": min_segment_max,
                                                                                "dynamic_low_min_segment_max_score": low_min_segment_max,
                                                                                "dynamic_min_segment_top2_mean_score": min_segment_top2,
                                                                                "dynamic_min_segment_kept_ratio": min_segment_kept,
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
        "dynamic_min_duration_s",
        "dynamic_max_duration_s",
        "dynamic_min_cmd_rms",
        "dynamic_min_speech_ratio",
        "dynamic_min_snr_db",
        "dynamic_max_clipped_ratio",
        "dynamic_min_segment_max_score",
        "dynamic_low_min_segment_max_score",
        "dynamic_min_segment_top2_mean_score",
        "dynamic_min_segment_kept_ratio",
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
