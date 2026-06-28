from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from .metrics import cer_counts
from .metrics import normalize_text
from .post_asr_router import to_float
from .slot_confidence import score_slot_confidence


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline V9 slot-level confidence analysis on existing error CSVs.")
    parser.add_argument("--pos-csv", required=True)
    parser.add_argument("--neg-csv", required=True)
    parser.add_argument("--pos-output", required=True)
    parser.add_argument("--neg-output", required=True)
    parser.add_argument("--summary-output", required=True)
    parser.add_argument("--entity-file", default="configs/domain_entities.yaml")
    parser.add_argument(
        "--candidate",
        choices=["none", "conservative_block", "wide_block"],
        default="conservative_block",
        help="Offline-only candidate rule to replay after the existing decision.",
    )
    parser.add_argument("--segment-mean-threshold", type=float, default=0.34)
    parser.add_argument("--text-len-threshold", type=int, default=11)
    parser.add_argument("--reject-risk-threshold", type=float, default=0.45)
    return parser.parse_args()


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: str | Path, rows: list[dict[str, str]]) -> None:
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


def accepted(row: dict[str, str]) -> bool:
    return bool(normalize_text(row.get("content") or ""))


def apply_candidate(row: dict[str, str], slot: Any, args: argparse.Namespace) -> tuple[bool, str]:
    if args.candidate == "none":
        return False, "disabled"
    segment_mean = to_float(row.get("segment_mean_score"), default=1.0)
    low_segment = segment_mean <= args.segment_mean_threshold
    long_text = slot.text_len >= args.text_len_threshold
    if args.candidate == "conservative_block":
        should_block = (
            long_text
            and low_segment
            and not slot.slot_complete
            and slot.reject_risk_score >= args.reject_risk_threshold
        )
        return should_block, (
            "long_low_segment_incomplete_high_risk" if should_block else "not_matching_conservative_block"
        )
    should_block = long_text and low_segment and (
        (not slot.slot_complete and slot.reject_risk_score >= args.reject_risk_threshold)
        or (slot.chatty_text_risk and slot.command_like_score < 0.55)
        or (slot.blacklist_hits > 0 and slot.command_like_score < 0.55)
    )
    return should_block, "matching_wide_block" if should_block else "not_matching_wide_block"


def enrich_rows(rows: list[dict[str, str]], args: argparse.Namespace, is_pos: bool) -> list[dict[str, str]]:
    output_rows: list[dict[str, str]] = []
    for row in rows:
        output = dict(row)
        original_content = row.get("content") or ""
        slot = score_slot_confidence(original_content, entity_file=args.entity_file)
        should_block, reason = apply_candidate(row, slot, args) if accepted(row) else (False, "not_accepted")
        output["v9_slot_text_len"] = str(slot.text_len)
        output["v9_slot_complete"] = str(slot.slot_complete)
        output["v9_device_action_complete"] = str(slot.device_action_complete)
        output["v9_media_action_complete"] = str(slot.media_action_complete)
        output["v9_life_query_like"] = str(slot.life_query_like)
        output["v9_value_unit_like"] = str(slot.value_unit_like)
        output["v9_command_like_score"] = f"{slot.command_like_score:.6f}"
        output["v9_reject_risk_score"] = f"{slot.reject_risk_score:.6f}"
        output["v9_blacklist_hits"] = str(slot.blacklist_hits)
        output["v9_long_text_risk"] = str(slot.long_text_risk)
        output["v9_chatty_text_risk"] = str(slot.chatty_text_risk)
        output["v9_multi_command_risk"] = str(slot.multi_command_risk)
        output["v9_value_without_unit_risk"] = str(slot.value_without_unit_risk)
        output["v9_unit_without_value_risk"] = str(slot.unit_without_value_risk)
        output["v9_reason"] = slot.reason
        output["v9_candidate"] = args.candidate
        output["v9_candidate_blocked"] = str(bool(should_block))
        output["v9_candidate_reason"] = reason
        output["v9_pre_candidate_content"] = original_content
        if should_block:
            output["content"] = ""
            output["rejected"] = "True"
            previous_reason = output.get("reason") or ""
            output["reason"] = "v9_slot_confidence_block" if not previous_reason else f"{previous_reason}|v9_slot_confidence_block"
            if is_pos:
                edits, chars = cer_counts(row.get("label") or "", "")
                output["cer"] = f"{(edits / max(chars, 1)):.6f}"
        output_rows.append(output)
    return output_rows


def metrics(pos_rows: list[dict[str, str]], neg_rows: list[dict[str, str]]) -> dict[str, Any]:
    edits = 0
    ref_chars = 0
    false_rejects = 0
    for row in pos_rows:
        row_edits, chars = cer_counts(row.get("label") or "", row.get("content") or "")
        edits += row_edits
        ref_chars += chars
        false_rejects += int(not accepted(row))
    false_accepts = sum(1 for row in neg_rows if accepted(row))
    return {
        "pos_rows": len(pos_rows),
        "neg_rows": len(neg_rows),
        "ref_chars": ref_chars,
        "cer": edits / max(ref_chars, 1),
        "rr": 1.0 - false_accepts / max(len(neg_rows), 1),
        "false_rejects": false_rejects,
        "false_accepts": false_accepts,
        "accepted_pos": sum(1 for row in pos_rows if accepted(row)),
        "accepted_neg": sum(1 for row in neg_rows if accepted(row)),
        "quality_score_no_efficiency": 0.4 * (1.0 - edits / max(ref_chars, 1))
        + 0.4 * (1.0 - false_accepts / max(len(neg_rows), 1)),
    }


def distribution_summary(rows: list[dict[str, str]], entity_file: str) -> dict[str, Any]:
    accepted_slots = [score_slot_confidence(row.get("content") or "", entity_file=entity_file) for row in rows if accepted(row)]
    if not accepted_slots:
        return {"accepted": 0}
    counters = {
        "accepted": len(accepted_slots),
        "slot_complete": sum(1 for slot in accepted_slots if slot.slot_complete),
        "device_action_complete": sum(1 for slot in accepted_slots if slot.device_action_complete),
        "media_action_complete": sum(1 for slot in accepted_slots if slot.media_action_complete),
        "life_query_like": sum(1 for slot in accepted_slots if slot.life_query_like),
        "value_unit_like": sum(1 for slot in accepted_slots if slot.value_unit_like),
        "blacklist_hits": sum(1 for slot in accepted_slots if slot.blacklist_hits > 0),
        "long_text_risk": sum(1 for slot in accepted_slots if slot.long_text_risk),
        "chatty_text_risk": sum(1 for slot in accepted_slots if slot.chatty_text_risk),
        "multi_command_risk": sum(1 for slot in accepted_slots if slot.multi_command_risk),
    }
    for key in (
        "slot_complete",
        "device_action_complete",
        "media_action_complete",
        "life_query_like",
        "value_unit_like",
        "blacklist_hits",
        "long_text_risk",
        "chatty_text_risk",
        "multi_command_risk",
    ):
        counters[f"{key}_rate"] = counters[key] / max(counters["accepted"], 1)
    for metric in ("text_len", "command_like_score", "reject_risk_score"):
        values = sorted(float(getattr(slot, metric)) for slot in accepted_slots)
        counters[f"{metric}_mean"] = sum(values) / len(values)
        counters[f"{metric}_p50"] = values[len(values) // 2]
        counters[f"{metric}_p90"] = values[int(0.9 * (len(values) - 1))]
    reason_counts: dict[str, int] = defaultdict(int)
    for slot in accepted_slots:
        reason_counts[slot.reason] += 1
    counters["top_reasons"] = sorted(reason_counts.items(), key=lambda item: (-item[1], item[0]))[:10]
    return counters


def block_summary(rows: list[dict[str, str]]) -> dict[str, Any]:
    blocked = [row for row in rows if str(row.get("v9_candidate_blocked")).lower() == "true"]
    return {
        "blocked": len(blocked),
        "examples": [
            {
                "id": row.get("id"),
                "label": row.get("label"),
                "pre_candidate_content": row.get("v9_pre_candidate_content"),
                "v9_reason": row.get("v9_reason"),
                "segment_mean_score": row.get("segment_mean_score"),
            }
            for row in blocked[:12]
        ],
    }


def main() -> None:
    args = parse_args()
    pos_rows = read_csv(args.pos_csv)
    neg_rows = read_csv(args.neg_csv)
    candidate_pos = enrich_rows(pos_rows, args, is_pos=True)
    candidate_neg = enrich_rows(neg_rows, args, is_pos=False)
    write_csv(args.pos_output, candidate_pos)
    write_csv(args.neg_output, candidate_neg)
    summary = {
        "schema_version": 1,
        "profile": "v9_slot_confidence_offline",
        "status": "offline_research_not_default",
        "default_recommended": False,
        "candidate": args.candidate,
        "pos_csv": args.pos_csv,
        "neg_csv": args.neg_csv,
        "entity_file": args.entity_file,
        "thresholds": {
            "segment_mean_threshold": args.segment_mean_threshold,
            "text_len_threshold": args.text_len_threshold,
            "reject_risk_threshold": args.reject_risk_threshold,
        },
        "baseline": metrics(pos_rows, neg_rows),
        "candidate_metrics": metrics(candidate_pos, candidate_neg),
        "pos_distribution": distribution_summary(pos_rows, args.entity_file),
        "neg_distribution": distribution_summary(neg_rows, args.entity_file),
        "pos_block_summary": block_summary(candidate_pos),
        "neg_block_summary": block_summary(candidate_neg),
        "leakage_fields_excluded_from_features": ["label", "cer", "ref_chars"],
        "notes": [
            "Offline V9 slot-confidence replay only; not wired into run_final.ps1.",
            "Rules are based on domain slots and inference-time text/audio features, not full dev-label nearest-neighbor matching.",
        ],
    }
    output = Path(args.summary_output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote: {output}")
    print(json.dumps({"baseline": summary["baseline"], "candidate": summary["candidate_metrics"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
