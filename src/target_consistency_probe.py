from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from .metrics import cer_counts
from .metrics import edit_distance
from .metrics import normalize_text
from .slot_confidence import score_slot_confidence


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline V6.1 target-consistency probe for paired ASR CSVs.")
    parser.add_argument("--baseline-pos-csv", required=True)
    parser.add_argument("--baseline-neg-csv", required=True)
    parser.add_argument("--target-pos-csv", required=True)
    parser.add_argument("--target-neg-csv", required=True)
    parser.add_argument("--pos-output", required=True)
    parser.add_argument("--neg-output", required=True)
    parser.add_argument("--summary-output", required=True)
    parser.add_argument("--entity-file", default="configs/domain_entities.yaml")
    parser.add_argument("--min-similarity", type=float, default=0.55)
    parser.add_argument("--long-text-threshold", type=int, default=11)
    parser.add_argument("--low-segment-threshold", type=float, default=0.30)
    return parser.parse_args()


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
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


def accepted(row: dict[str, str]) -> bool:
    return bool(normalize_text(row.get("content") or ""))


def similarity(left: str, right: str) -> float:
    left_norm = normalize_text(left)
    right_norm = normalize_text(right)
    denom = max(len(left_norm), len(right_norm), 1)
    if not left_norm and not right_norm:
        return 1.0
    return max(0.0, 1.0 - edit_distance(left_norm, right_norm) / denom)


def slot_signature(text: str, entity_file: str | Path | None) -> tuple[int, int, int, int, int, int, bool]:
    slot = score_slot_confidence(text, entity_file=entity_file)
    return (
        slot.device_hits,
        slot.action_hits,
        slot.unit_hits,
        slot.scene_hits,
        slot.media_hits,
        slot.life_hits,
        slot.slot_complete,
    )


def analyze_pair(
    baseline: dict[str, str],
    target: dict[str, str],
    args: argparse.Namespace,
    split: str,
) -> dict[str, Any]:
    base_text = baseline.get("content") or ""
    target_text = target.get("content") or ""
    base_raw = baseline.get("raw_asr_text") or base_text
    target_raw = target.get("raw_asr_text") or target_text
    base_slot = score_slot_confidence(base_text, entity_file=args.entity_file)
    target_slot = score_slot_confidence(target_text, entity_file=args.entity_file)
    text_similarity = similarity(base_text, target_text)
    raw_similarity = similarity(base_raw, target_raw)
    base_sig = slot_signature(base_text, args.entity_file)
    target_sig = slot_signature(target_text, args.entity_file)
    slot_consistent = base_sig == target_sig
    target_empty_after_base_accept = accepted(baseline) and not accepted(target)
    base_long = base_slot.text_len >= args.long_text_threshold
    low_segment = to_float(baseline.get("segment_mean_score"), default=1.0) <= args.low_segment_threshold
    risky_disagreement = (
        accepted(baseline)
        and (
            text_similarity < args.min_similarity
            or not slot_consistent
            or target_empty_after_base_accept
        )
        and (base_long or low_segment or base_slot.reject_risk_score >= 0.35)
    )
    row: dict[str, Any] = {
        "id": baseline.get("id"),
        "split": split,
        "label": baseline.get("label") or target.get("label") or "",
        "baseline_content": base_text,
        "target_content": target_text,
        "baseline_raw_asr_text": base_raw,
        "target_raw_asr_text": target_raw,
        "baseline_accepted": str(accepted(baseline)),
        "target_accepted": str(accepted(target)),
        "text_similarity": f"{text_similarity:.8f}",
        "raw_text_similarity": f"{raw_similarity:.8f}",
        "slot_consistent": str(slot_consistent),
        "target_empty_after_base_accept": str(target_empty_after_base_accept),
        "baseline_slot_complete": str(base_slot.slot_complete),
        "target_slot_complete": str(target_slot.slot_complete),
        "baseline_command_like_score": f"{base_slot.command_like_score:.6f}",
        "target_command_like_score": f"{target_slot.command_like_score:.6f}",
        "baseline_reject_risk_score": f"{base_slot.reject_risk_score:.6f}",
        "target_reject_risk_score": f"{target_slot.reject_risk_score:.6f}",
        "baseline_reason": base_slot.reason,
        "target_reason": target_slot.reason,
        "baseline_segment_mean_score": baseline.get("segment_mean_score") or "",
        "target_segment_mean_score": target.get("segment_mean_score") or "",
        "baseline_enhancer_backend": baseline.get("enhancer_backend") or "",
        "target_enhancer_backend": target.get("enhancer_backend") or "",
        "risky_disagreement": str(risky_disagreement),
    }
    if split == "pos":
        base_edits, ref_chars = cer_counts(row["label"], base_text)
        target_edits, _ = cer_counts(row["label"], target_text)
        row["baseline_edits"] = base_edits
        row["target_edits"] = target_edits
        row["ref_chars"] = ref_chars
        row["target_better_than_baseline"] = str(target_edits < base_edits)
        row["target_worse_than_baseline"] = str(target_edits > base_edits)
    return row


def paired_rows(baseline_rows: list[dict[str, str]], target_rows: list[dict[str, str]]) -> list[tuple[dict[str, str], dict[str, str]]]:
    target_by_id = {row.get("id", ""): row for row in target_rows}
    output: list[tuple[dict[str, str], dict[str, str]]] = []
    for baseline in baseline_rows:
        item_id = baseline.get("id", "")
        if item_id in target_by_id:
            output.append((baseline, target_by_id[item_id]))
    return output


def summarize(pos_rows: list[dict[str, Any]], neg_rows: list[dict[str, Any]]) -> dict[str, Any]:
    def bool_count(rows: list[dict[str, Any]], field: str) -> int:
        return sum(1 for row in rows if str(row.get(field)).lower() == "true")

    def avg(rows: list[dict[str, Any]], field: str) -> float:
        values = [float(row[field]) for row in rows if row.get(field) not in {None, ""}]
        return sum(values) / max(len(values), 1)

    pos_ref = sum(int(row.get("ref_chars") or 0) for row in pos_rows)
    base_edits = sum(int(row.get("baseline_edits") or 0) for row in pos_rows)
    target_edits = sum(int(row.get("target_edits") or 0) for row in pos_rows)
    base_neg_accepts = bool_count(neg_rows, "baseline_accepted")
    target_neg_accepts = bool_count(neg_rows, "target_accepted")
    return {
        "pos_pairs": len(pos_rows),
        "neg_pairs": len(neg_rows),
        "pos_ref_chars": pos_ref,
        "baseline_pos_cer": base_edits / max(pos_ref, 1),
        "target_pos_cer": target_edits / max(pos_ref, 1),
        "pos_target_better": bool_count(pos_rows, "target_better_than_baseline"),
        "pos_target_worse": bool_count(pos_rows, "target_worse_than_baseline"),
        "pos_risky_disagreement": bool_count(pos_rows, "risky_disagreement"),
        "neg_baseline_false_accepts": base_neg_accepts,
        "neg_target_false_accepts": target_neg_accepts,
        "neg_baseline_rr": 1.0 - base_neg_accepts / max(len(neg_rows), 1),
        "neg_target_rr": 1.0 - target_neg_accepts / max(len(neg_rows), 1),
        "neg_risky_disagreement": bool_count(neg_rows, "risky_disagreement"),
        "pos_text_similarity_mean": avg(pos_rows, "text_similarity"),
        "neg_text_similarity_mean": avg(neg_rows, "text_similarity"),
        "pos_slot_inconsistent": len(pos_rows) - bool_count(pos_rows, "slot_consistent"),
        "neg_slot_inconsistent": len(neg_rows) - bool_count(neg_rows, "slot_consistent"),
    }


def main() -> None:
    args = parse_args()
    baseline_pos = read_csv(args.baseline_pos_csv)
    baseline_neg = read_csv(args.baseline_neg_csv)
    target_pos = read_csv(args.target_pos_csv)
    target_neg = read_csv(args.target_neg_csv)
    pos_output = [
        analyze_pair(baseline, target, args, "pos")
        for baseline, target in paired_rows(baseline_pos, target_pos)
    ]
    neg_output = [
        analyze_pair(baseline, target, args, "neg")
        for baseline, target in paired_rows(baseline_neg, target_neg)
    ]
    write_csv(args.pos_output, pos_output)
    write_csv(args.neg_output, neg_output)
    summary = {
        "schema_version": 1,
        "profile": "v61_target_consistency_probe",
        "status": "offline_research_not_default",
        "default_recommended": False,
        "baseline_pos_csv": args.baseline_pos_csv,
        "baseline_neg_csv": args.baseline_neg_csv,
        "target_pos_csv": args.target_pos_csv,
        "target_neg_csv": args.target_neg_csv,
        "thresholds": {
            "min_similarity": args.min_similarity,
            "long_text_threshold": args.long_text_threshold,
            "low_segment_threshold": args.low_segment_threshold,
        },
        "summary": summarize(pos_output, neg_output),
        "notes": [
            "Offline paired analysis only; this script does not run ASR or alter submission decisions.",
            "Target CSV is expected to come from a target-weighted or soft-gated ASR run.",
            "Do not promote to default unless paired Full A and locked stress metrics beat v5_post_block under runtime constraints.",
        ],
    }
    output = Path(args.summary_output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote: {args.pos_output}")
    print(f"wrote: {args.neg_output}")
    print(f"wrote: {args.summary_output}")
    print(json.dumps(summary["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
