from __future__ import annotations

import argparse
import csv
import time
from dataclasses import dataclass
from pathlib import Path

from tqdm import tqdm

from .data import Sample, read_jsonl, resolve_audio_path
from .speaker import SpeakerScore, build_speaker_verifier


NEW_FIELDS = [
    "eres2net_score",
    "score_gap",
    "score_mean",
    "score_min",
    "score_max",
    "eres2net_status",
    "eres2net_latency_ms",
]


@dataclass(frozen=True)
class TriggerDecision:
    triggered: bool
    reason: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Append gray-zone ERes2NetV2 speaker scores to V4 error CSV rows.")
    parser.add_argument("--data-root", default="datasetA")
    parser.add_argument("--pos-jsonl", default="datasetA/pos.jsonl")
    parser.add_argument("--neg-jsonl", default="datasetA/neg_new.jsonl")
    parser.add_argument("--pos-csv", default="outputs/pos_v4_online_full_errors.csv")
    parser.add_argument("--neg-csv", default="outputs/neg_v4_online_full_errors.csv")
    parser.add_argument("--output", default="outputs/v41_eres2net_enriched.csv")
    parser.add_argument("--speaker-backend", default="funasr_eres2netv2")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--gray-low", type=float, default=0.16)
    parser.add_argument("--gray-high", type=float, default=0.36)
    parser.add_argument("--max-trigger-rate", type=float, default=0.30)
    parser.add_argument("--risk-score-threshold", type=float, default=None)
    parser.add_argument("--risk-domain-threshold", type=float, default=None)
    parser.add_argument("--limit-rows", type=int, default=None)
    parser.add_argument(
        "--limit-scored",
        type=int,
        default=None,
        help="Score at most this many triggered rows. Useful for smoke tests.",
    )
    parser.add_argument(
        "--allow-over-trigger-rate",
        action="store_true",
        help="Proceed even if the selected trigger policy exceeds max-trigger-rate.",
    )
    return parser.parse_args()


def read_csv(path: str | Path, limit: int | None = None) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if limit is not None:
        return rows[:limit]
    return rows


def write_csv(path: str | Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def to_float(value: object, default: float = 0.0) -> float:
    try:
        if value in {None, ""}:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def load_sample_map(data_root: str | Path, pos_jsonl: str | Path, neg_jsonl: str | Path) -> dict[str, Sample]:
    samples = read_jsonl(pos_jsonl, data_root) + read_jsonl(neg_jsonl, data_root)
    return {sample.submit_id: sample for sample in samples}


def decide_trigger(row: dict[str, str], args: argparse.Namespace) -> TriggerDecision:
    speaker_score = to_float(row.get("speaker_score"))
    if args.gray_low <= speaker_score <= args.gray_high:
        return TriggerDecision(True, "speaker_gray_band")
    if row.get("rejected") != "True":
        if args.risk_score_threshold is not None:
            posterior = to_float(row.get("calibrated_model_score"), default=1.0)
            if posterior < args.risk_score_threshold:
                return TriggerDecision(True, "accepted_low_calibrated_score")
        if args.risk_domain_threshold is not None:
            domain_score = to_float(row.get("domain_score"), default=1.0)
            if domain_score < args.risk_domain_threshold:
                return TriggerDecision(True, "accepted_low_domain_score")
    return TriggerDecision(False, "not_triggered")


def score_row(
    row: dict[str, str],
    sample: Sample,
    data_root: str | Path,
    scorer,
) -> tuple[SpeakerScore, float]:
    kws_path = resolve_audio_path(data_root, sample.kws_audio)
    cmd_path = resolve_audio_path(data_root, sample.cmd_audio)
    start = time.perf_counter()
    score = scorer.score(kws_path, cmd_path)
    latency_ms = (time.perf_counter() - start) * 1000.0
    return score, latency_ms


def add_score_fields(
    row: dict[str, str],
    status: str,
    eres_score: float | None = None,
    latency_ms: float | None = None,
) -> dict[str, object]:
    output: dict[str, object] = dict(row)
    campp_score = to_float(row.get("speaker_score"))
    if eres_score is None:
        output.update(
            {
                "eres2net_score": "",
                "score_gap": "",
                "score_mean": "",
                "score_min": "",
                "score_max": "",
                "eres2net_status": status,
                "eres2net_latency_ms": "" if latency_ms is None else f"{latency_ms:.3f}",
            }
        )
        return output
    values = [campp_score, eres_score]
    output.update(
        {
            "eres2net_score": f"{eres_score:.10f}",
            "score_gap": f"{(eres_score - campp_score):.10f}",
            "score_mean": f"{(sum(values) / len(values)):.10f}",
            "score_min": f"{min(values):.10f}",
            "score_max": f"{max(values):.10f}",
            "eres2net_status": status,
            "eres2net_latency_ms": "" if latency_ms is None else f"{latency_ms:.3f}",
        }
    )
    return output


def main() -> None:
    args = parse_args()
    pos_rows = read_csv(args.pos_csv)
    neg_rows = read_csv(args.neg_csv)
    rows = pos_rows + neg_rows
    if args.limit_rows is not None:
        rows = rows[: args.limit_rows]

    trigger_decisions = [decide_trigger(row, args) for row in rows]
    trigger_count = sum(decision.triggered for decision in trigger_decisions)
    trigger_rate = trigger_count / max(len(rows), 1)
    if trigger_rate > args.max_trigger_rate and not args.allow_over_trigger_rate:
        raise SystemExit(
            f"trigger rate {trigger_rate:.4f} exceeds max {args.max_trigger_rate:.4f}; "
            "narrow gray band or pass --allow-over-trigger-rate"
        )

    sample_map = load_sample_map(args.data_root, args.pos_jsonl, args.neg_jsonl)
    scorer = build_speaker_verifier(args.speaker_backend, device=args.device) if trigger_count else None

    output_rows: list[dict[str, object]] = []
    scored = 0
    errors = 0
    skipped_limit = 0
    for row, trigger in tqdm(list(zip(rows, trigger_decisions, strict=True)), desc="eres2net", unit="row"):
        if not trigger.triggered:
            output_rows.append(add_score_fields(row, f"skipped_{trigger.reason}"))
            continue
        if args.limit_scored is not None and scored >= args.limit_scored:
            skipped_limit += 1
            output_rows.append(add_score_fields(row, "skipped_limit"))
            continue
        sample = sample_map.get(row.get("id") or "")
        if sample is None:
            errors += 1
            output_rows.append(add_score_fields(row, "error_missing_sample"))
            continue
        try:
            assert scorer is not None
            score, latency_ms = score_row(row, sample, args.data_root, scorer)
            scored += 1
            output_rows.append(add_score_fields(row, f"scored_{trigger.reason}", score.score, latency_ms))
        except Exception as exc:  # noqa: BLE001 - batch enrichment must degrade per-row.
            errors += 1
            failed = add_score_fields(row, f"error_{type(exc).__name__}")
            failed["eres2net_error"] = str(exc)[:300]
            output_rows.append(failed)

    original_fields = list(rows[0].keys()) if rows else []
    fieldnames = original_fields + [field for field in NEW_FIELDS if field not in original_fields]
    if any("eres2net_error" in row for row in output_rows):
        fieldnames.append("eres2net_error")
    write_csv(args.output, output_rows, fieldnames)
    print(f"wrote: {args.output}")
    print(f"rows: {len(rows)}")
    print(f"triggered: {trigger_count} ({trigger_rate:.4f})")
    print(f"scored: {scored}")
    print(f"errors: {errors}")
    print(f"skipped_limit: {skipped_limit}")


if __name__ == "__main__":
    main()
