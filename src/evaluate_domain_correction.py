from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

from .domain_grammar import correct_domain_text
from .metrics import cer_counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline ablation for domain grammar correction.")
    parser.add_argument("--pos-csv", default="outputs/pos_v4_online_full_errors.csv")
    parser.add_argument("--neg-csv", default="outputs/neg_v4_online_full_errors.csv")
    parser.add_argument("--output", default="outputs/domain_grammar_correction_eval.csv")
    parser.add_argument("--diff-output", default="outputs/domain_grammar_correction_diff.csv")
    parser.add_argument("--entity-file", default="configs/domain_entities.yaml")
    parser.add_argument(
        "--mode",
        choices=["accepted_only", "raw_asr_all"],
        default="accepted_only",
        help="accepted_only preserves rejection decisions; raw_asr_all estimates ASR-only correction.",
    )
    parser.add_argument(
        "--reject-blacklist",
        action="store_true",
        help="Reject accepted negative rows if corrected text hits the grammar blacklist.",
    )
    return parser.parse_args()


def read_rows(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: str | Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest().upper()


def baseline_text(row: dict[str, str], mode: str) -> str:
    if mode == "raw_asr_all":
        return row.get("raw_asr_text") or row.get("content") or ""
    if row.get("rejected") == "True":
        return ""
    return row.get("content") or ""


def corrected_text(row: dict[str, str], mode: str, entity_file: str, reject_blacklist: bool) -> tuple[str, object]:
    text = baseline_text(row, mode)
    if not text:
        correction = correct_domain_text("", entity_file)
        return "", correction
    correction = correct_domain_text(text, entity_file)
    if reject_blacklist and correction.blacklist_hits > 0:
        return "", correction
    return correction.text, correction


def eval_rows(rows: list[dict[str, str]], mode: str, entity_file: str, reject_blacklist: bool, positive: bool) -> tuple[dict[str, float | int], list[dict[str, object]]]:
    baseline_edits = 0
    corrected_edits = 0
    ref_chars = 0
    baseline_accepts = 0
    corrected_accepts = 0
    changed_rows: list[dict[str, object]] = []
    for row in rows:
        base_text = baseline_text(row, mode)
        corr_text, correction = corrected_text(row, mode, entity_file, reject_blacklist)
        if positive:
            label = row.get("label") or ""
            base_edit, chars = cer_counts(label, base_text)
            corr_edit, _ = cer_counts(label, corr_text)
            baseline_edits += base_edit
            corrected_edits += corr_edit
            ref_chars += chars
            changed = base_text != corr_text or base_edit != corr_edit
        else:
            base_accept = bool(base_text)
            corr_accept = bool(corr_text)
            baseline_accepts += int(base_accept)
            corrected_accepts += int(corr_accept)
            changed = base_accept != corr_accept or base_text != corr_text
        if changed:
            changed_rows.append(
                {
                    "id": row.get("id"),
                    "split": row.get("split"),
                    "label": row.get("label") or "",
                    "baseline_text": base_text,
                    "corrected_text": corr_text,
                    "raw_asr_text": row.get("raw_asr_text") or "",
                    "was_rejected": row.get("rejected"),
                    "changed": correction.changed,
                    "replacements": ";".join(correction.replacements),
                    "blacklist_hits": correction.blacklist_hits,
                    "syntax_valid": correction.syntax_valid,
                    "domain_score": correction.signals.score,
                    "domain_reason": correction.signals.reason,
                }
            )
    if positive:
        return (
            {
                "cer": corrected_edits / max(ref_chars, 1),
                "baseline_cer": baseline_edits / max(ref_chars, 1),
                "edits": corrected_edits,
                "baseline_edits": baseline_edits,
                "ref_chars": ref_chars,
                "changed_rows": len(changed_rows),
            },
            changed_rows,
        )
    return (
        {
            "rr": 1.0 - corrected_accepts / max(len(rows), 1),
            "baseline_rr": 1.0 - baseline_accepts / max(len(rows), 1),
            "false_accepts": corrected_accepts,
            "baseline_false_accepts": baseline_accepts,
            "changed_rows": len(changed_rows),
        },
        changed_rows,
    )


def main() -> None:
    args = parse_args()
    pos_rows = read_rows(args.pos_csv)
    neg_rows = read_rows(args.neg_csv)
    pos_metrics, pos_diff = eval_rows(pos_rows, args.mode, args.entity_file, args.reject_blacklist, positive=True)
    neg_metrics, neg_diff = eval_rows(neg_rows, args.mode, args.entity_file, args.reject_blacklist, positive=False)
    summary = [
        {
            "mode": args.mode,
            "reject_blacklist": args.reject_blacklist,
            "pos_csv": args.pos_csv,
            "neg_csv": args.neg_csv,
            "pos_sha256": sha256(args.pos_csv),
            "neg_sha256": sha256(args.neg_csv),
            "pos_rows": len(pos_rows),
            "neg_rows": len(neg_rows),
            "baseline_cer": pos_metrics["baseline_cer"],
            "cer": pos_metrics["cer"],
            "delta_cer": float(pos_metrics["cer"]) - float(pos_metrics["baseline_cer"]),
            "baseline_rr": neg_metrics["baseline_rr"],
            "rr": neg_metrics["rr"],
            "delta_rr": float(neg_metrics["rr"]) - float(neg_metrics["baseline_rr"]),
            "baseline_false_accepts": neg_metrics["baseline_false_accepts"],
            "false_accepts": neg_metrics["false_accepts"],
            "pos_changed_rows": pos_metrics["changed_rows"],
            "neg_changed_rows": neg_metrics["changed_rows"],
        }
    ]
    write_csv(args.output, summary, list(summary[0].keys()))
    diff_rows = pos_diff + neg_diff
    write_csv(
        args.diff_output,
        diff_rows,
        [
            "id",
            "split",
            "label",
            "baseline_text",
            "corrected_text",
            "raw_asr_text",
            "was_rejected",
            "changed",
            "replacements",
            "blacklist_hits",
            "syntax_valid",
            "domain_score",
            "domain_reason",
        ],
    )
    print(f"wrote: {args.output}")
    print(f"wrote: {args.diff_output}")
    print(summary[0])


if __name__ == "__main__":
    main()
