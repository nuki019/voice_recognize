from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from .metrics import cer_counts
from .metrics import normalize_text


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare baseline and post-ASR block metrics by stress groups.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--baseline-pos-csv", required=True)
    parser.add_argument("--baseline-neg-csv", required=True)
    parser.add_argument("--candidate-pos-csv", required=True)
    parser.add_argument("--candidate-neg-csv", required=True)
    parser.add_argument("--output", default="outputs/post_block_stability.csv")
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


def target_index(stress_id: str) -> str:
    parts = stress_id.split("_")
    return parts[1] if len(parts) > 1 else ""


def group_keys(meta: dict[str, str]) -> list[tuple[str, str]]:
    noise = meta["noise_mode"]
    snr = meta["snr_db"]
    overlap = meta["overlap_pct"]
    target = meta["target_cmd_audio"]
    index = target_index(meta["stress_id"])
    return [
        ("overall", "all"),
        ("noise_mode", noise),
        ("snr_db", snr),
        ("overlap_pct", overlap),
        ("target_index", index),
        ("target_cmd_audio", target),
        ("noise_snr", f"{noise}|snr={snr}"),
        ("noise_overlap", f"{noise}|overlap={overlap}"),
        ("snr_overlap", f"snr={snr}|overlap={overlap}"),
    ]


def empty_stats() -> dict[str, int]:
    return {
        "rows": 0,
        "baseline_edits": 0,
        "candidate_edits": 0,
        "ref_chars": 0,
        "baseline_false_rejects": 0,
        "candidate_false_rejects": 0,
        "baseline_false_accepts": 0,
        "candidate_false_accepts": 0,
        "post_asr_blocked": 0,
    }


def is_blocked(row: dict[str, str]) -> bool:
    return str(row.get("post_asr_blocked") or "").strip().lower() in {"1", "true", "yes"}


def main() -> None:
    args = parse_args()
    manifest_rows = read_csv(args.manifest)
    manifest = {row["cmd_audio"]: row for row in manifest_rows}
    baseline_pos = {row["id"]: row for row in read_csv(args.baseline_pos_csv)}
    baseline_neg = {row["id"]: row for row in read_csv(args.baseline_neg_csv)}
    candidate_pos = {row["id"]: row for row in read_csv(args.candidate_pos_csv)}
    candidate_neg = {row["id"]: row for row in read_csv(args.candidate_neg_csv)}

    groups: dict[tuple[str, str, str], dict[str, int]] = defaultdict(empty_stats)

    for item_id, baseline in baseline_pos.items():
        candidate = candidate_pos[item_id]
        meta = manifest[item_id]
        label = baseline.get("label") or meta.get("label") or ""
        base_edits, ref_chars = cer_counts(label, baseline.get("content") or "")
        cand_edits, _ = cer_counts(label, candidate.get("content") or "")
        base_reject = not bool(normalize_text(baseline.get("content") or ""))
        cand_reject = not bool(normalize_text(candidate.get("content") or ""))
        for group_type, group_key in group_keys(meta):
            stats = groups[("pos", group_type, group_key)]
            stats["rows"] += 1
            stats["baseline_edits"] += base_edits
            stats["candidate_edits"] += cand_edits
            stats["ref_chars"] += ref_chars
            stats["baseline_false_rejects"] += int(base_reject)
            stats["candidate_false_rejects"] += int(cand_reject)
            stats["post_asr_blocked"] += int(is_blocked(candidate))

    for item_id, baseline in baseline_neg.items():
        candidate = candidate_neg[item_id]
        meta = manifest[item_id]
        base_accept = bool(normalize_text(baseline.get("content") or ""))
        cand_accept = bool(normalize_text(candidate.get("content") or ""))
        for group_type, group_key in group_keys(meta):
            stats = groups[("neg", group_type, group_key)]
            stats["rows"] += 1
            stats["baseline_false_accepts"] += int(base_accept)
            stats["candidate_false_accepts"] += int(cand_accept)
            stats["post_asr_blocked"] += int(is_blocked(candidate))

    output_rows: list[dict[str, object]] = []
    for (split, group_type, group_key), stats in sorted(groups.items()):
        rows = stats["rows"]
        ref_chars = stats["ref_chars"]
        baseline_cer = stats["baseline_edits"] / ref_chars if split == "pos" and ref_chars else ""
        candidate_cer = stats["candidate_edits"] / ref_chars if split == "pos" and ref_chars else ""
        baseline_rr = (
            1.0 - stats["baseline_false_accepts"] / rows if split == "neg" and rows else ""
        )
        candidate_rr = (
            1.0 - stats["candidate_false_accepts"] / rows if split == "neg" and rows else ""
        )
        output_rows.append(
            {
                "split": split,
                "group_type": group_type,
                "group_key": group_key,
                "rows": rows,
                "baseline_cer": baseline_cer,
                "candidate_cer": candidate_cer,
                "cer_delta": (candidate_cer - baseline_cer) if split == "pos" and ref_chars else "",
                "baseline_rr": baseline_rr,
                "candidate_rr": candidate_rr,
                "rr_delta": (candidate_rr - baseline_rr) if split == "neg" and rows else "",
                "baseline_false_rejects": stats["baseline_false_rejects"] if split == "pos" else "",
                "candidate_false_rejects": stats["candidate_false_rejects"] if split == "pos" else "",
                "baseline_false_accepts": stats["baseline_false_accepts"] if split == "neg" else "",
                "candidate_false_accepts": stats["candidate_false_accepts"] if split == "neg" else "",
                "post_asr_blocked": stats["post_asr_blocked"],
            }
        )

    write_csv(args.output, output_rows)

    pos_groups = [
        row for row in output_rows if row["split"] == "pos" and row["group_type"] in {"noise_mode", "snr_db", "overlap_pct", "target_index"}
    ]
    neg_groups = [
        row for row in output_rows if row["split"] == "neg" and row["group_type"] in {"noise_mode", "snr_db", "overlap_pct", "target_index"}
    ]
    pos_improved = sum(1 for row in pos_groups if float(row["cer_delta"]) <= 0.0)
    neg_improved = sum(1 for row in neg_groups if float(row["rr_delta"]) >= 0.0)
    print(f"wrote: {args.output} ({len(output_rows)} rows)")
    print(f"positive groups non-worse CER: {pos_improved}/{len(pos_groups)}")
    print(f"negative groups non-worse RR: {neg_improved}/{len(neg_groups)}")


if __name__ == "__main__":
    main()
