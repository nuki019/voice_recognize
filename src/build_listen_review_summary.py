from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from .metrics import cer_counts
from .metrics import normalize_text
from .post_asr_router import to_bool
from .post_asr_router import to_float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build manual listen-review action summary from A-set audit outputs.")
    parser.add_argument("--listen-csv", default="outputs/acoustic_features_listen_review.csv")
    parser.add_argument("--full-features-csv", default="outputs/v11_full_a_v5_acoustic_features.csv")
    parser.add_argument("--local-rescue-pos-csv", default="outputs/v11_local_post_block_rescue_pos_errors.csv")
    parser.add_argument("--local-rescue-neg-csv", default="outputs/v11_local_post_block_rescue_neg_errors.csv")
    parser.add_argument("--action-output", default="outputs/listen_review_action_items.csv")
    parser.add_argument("--summary-json", default="outputs/listen_review_summary.json")
    parser.add_argument("--summary-md", default="docs/listen_review_summary.md")
    parser.add_argument("--top-n", type=int, default=50)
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


def by_id(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    return {row.get("id") or "": row for row in rows}


def is_positive(row: dict[str, str]) -> bool:
    return str(row.get("split") or "").lower() == "pos"


def is_negative(row: dict[str, str]) -> bool:
    return str(row.get("split") or "").lower() == "neg"


def candidate_text(row: dict[str, str], full_row: dict[str, str] | None) -> str:
    for key in ["candidate_content", "raw_asr_text", "v5_content"]:
        value = row.get(key) or (full_row or {}).get(key) or ""
        if normalize_text(value):
            return value
    return ""


def delta_if_candidate(row: dict[str, str], full_row: dict[str, str] | None) -> tuple[int, int, float]:
    if not is_positive(row):
        return 0, 0, 0.0
    label = row.get("label") or (full_row or {}).get("label") or ""
    cand = candidate_text(row, full_row)
    empty_edits, chars = cer_counts(label, "")
    cand_edits, _ = cer_counts(label, cand)
    delta = empty_edits - cand_edits
    cand_cer = cand_edits / max(chars, 1)
    return delta, chars, cand_cer


def local_rescue_ids(pos_rows: list[dict[str, str]], neg_rows: list[dict[str, str]]) -> tuple[set[str], set[str]]:
    pos = {row.get("id") or "" for row in pos_rows if to_bool(row.get("v11_local_rescue_applied"))}
    neg = {row.get("id") or "" for row in neg_rows if to_bool(row.get("v11_local_rescue_applied"))}
    return pos, neg


def action_for(row: dict[str, str], full_row: dict[str, str] | None, rescued_pos: set[str], rescued_neg: set[str]) -> tuple[str, str, str]:
    row_id = row.get("id") or ""
    delta, _, cand_cer = delta_if_candidate(row, full_row)
    noise = to_bool(row.get("noise_floor_flag"))
    failed = row.get("profiles_failed") or ""
    if row_id in rescued_pos:
        return (
            "post_block_rescue_candidate_stress_failed",
            "listen_only_do_not_promote_rule",
            "A-set rescue looked good, but the same rule failed locked stress.",
        )
    if row_id in rescued_neg:
        return (
            "stress_false_accept_guard",
            "must_block",
            "The local rescue family can release similar negative samples under stress.",
        )
    if is_negative(row):
        if "v5_post_block" in failed:
            return (
                "negative_false_accept",
                "must_block",
                "Negative sample produced content; FAQ scores this only through RR.",
            )
        return (
            "negative_review",
            "listen_and_keep_blocked_by_default",
            "Negative sample near a profile disagreement; do not loosen without audio proof.",
        )
    if is_positive(row):
        if delta > 0 and cand_cer <= 0.25:
            return (
                "positive_rescue_high_value",
                "manual_listen_candidate_rescue",
                "Candidate text materially reduces deletion-error CER if audio confirms target speaker.",
            )
        if delta > 0:
            return (
                "positive_rescue_low_value",
                "manual_listen_low_priority",
                "Candidate text helps relative to empty output but remains noisy.",
            )
        if noise:
            return (
                "positive_noise_hard_case",
                "collect_for_future_enhancement",
                "Noise flag is active and candidate text does not clearly improve CER.",
            )
        return (
            "positive_hard_error",
            "keep_v5_and_collect_case",
            "Candidate text does not beat empty rejection under local labels.",
        )
    return ("unknown", "manual_review", "Unrecognized row type.")


def build_actions(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    listen_rows = read_csv(args.listen_csv)[: args.top_n]
    full_by_id = by_id(read_csv(args.full_features_csv))
    rescued_pos, rescued_neg = local_rescue_ids(read_csv(args.local_rescue_pos_csv), read_csv(args.local_rescue_neg_csv))
    actions: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for rank, row in enumerate(listen_rows, start=1):
        full_row = full_by_id.get(row.get("id") or "")
        category, action, rationale = action_for(row, full_row, rescued_pos, rescued_neg)
        delta, ref_chars, cand_cer = delta_if_candidate(row, full_row)
        counts[category] = counts.get(category, 0) + 1
        actions.append(
            {
                "rank": rank,
                "id": row.get("id") or "",
                "split": row.get("split") or "",
                "category": category,
                "recommended_action": action,
                "rationale": rationale,
                "label": row.get("label") or (full_row or {}).get("label") or "",
                "v5_content": row.get("v5_content") or (full_row or {}).get("content") or "",
                "candidate_content": candidate_text(row, full_row),
                "candidate_delta_edits_vs_empty": delta,
                "candidate_cer": f"{cand_cer:.6f}" if ref_chars else "",
                "profiles_failed": row.get("profiles_failed") or "",
                "profiles_passed": row.get("profiles_passed") or "",
                "speaker_score": row.get("speaker_score") or "",
                "segment_mean_score": row.get("segment_mean_score") or "",
                "f0_similarity": row.get("f0_similarity") or "",
                "hnr_similarity": row.get("hnr_similarity") or "",
                "noise_floor_flag": row.get("noise_floor_flag") or "",
                "cmd_snr_db": row.get("cmd_snr_db") or "",
                "cmd_spectral_flatness_mean": row.get("cmd_spectral_flatness_mean") or "",
                "audio_path": row.get("audio_path") or "",
                "kws_audio_path": row.get("kws_audio_path") or "",
            }
        )
    summary = {
        "rows": len(actions),
        "category_counts": dict(sorted(counts.items())),
        "listen_csv": args.listen_csv,
        "action_output": args.action_output,
        "summary_md": args.summary_md,
    }
    return actions, summary


def render_markdown(path: str | Path, actions: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    lines: list[str] = []
    lines.append("# XH-202615 A 集人工试听复盘清单")
    lines.append("")
    lines.append("本文档把 Top 50 高优先级样本整理成试听动作清单。当前没有自动人工听音结论；所有 `manual_listen_*` 项都需要真实试听后才能进入规则或报告。")
    lines.append("")
    lines.append("## 1. 结论先行")
    lines.append("")
    lines.append("- 默认策略继续保持 `v5_post_block`。")
    lines.append("- V11 全局声学融合 OOF 未超过 V5。")
    lines.append("- A 集局部 post-block rescue 虽然救回 5 条正样本，但 locked stress 释放 26 条额外负样本，已经判定为过拟合，不应接入默认。")
    lines.append("- 下一步只能做人工试听确认和难例归档，不应继续围绕该局部规则调阈值。")
    lines.append("")
    lines.append("## 2. 分类统计")
    lines.append("")
    lines.append("| Category | Count |")
    lines.append("| --- | ---: |")
    for key, value in summary["category_counts"].items():
        lines.append(f"| {key} | {value} |")
    lines.append("")
    lines.append("## 3. Top 20 动作项")
    lines.append("")
    lines.append("| Rank | ID | Split | Category | Action | Delta edits | Candidate CER | Noise |")
    lines.append("| ---: | --- | --- | --- | --- | ---: | ---: | --- |")
    for row in actions[:20]:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["rank"]),
                    f"`{row['id']}`",
                    str(row["split"]),
                    str(row["category"]),
                    str(row["recommended_action"]),
                    str(row["candidate_delta_edits_vs_empty"]),
                    str(row["candidate_cer"]),
                    str(row["noise_floor_flag"]),
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append("## 4. 试听要求")
    lines.append("")
    lines.append("- 对 `positive_rescue_high_value`：先听唤醒音频和识别音频是否同一目标人，再判断 candidate 文本是否应救。")
    lines.append("- 对 `negative_false_accept`：优先确认是否确实是非目标人或拒识类音频；若是，任何放行规则都应禁止。")
    lines.append("- 对 `post_block_rescue_candidate_stress_failed`：只作为案例分析，不作为规则上线依据。")
    lines.append("- 对 `positive_noise_hard_case`：归档给后续 TSE/增强研究，不应靠文本规则硬救。")
    lines.append("")
    lines.append("## 5. 文件")
    lines.append("")
    lines.append(f"- 动作 CSV：`{summary['action_output']}`")
    lines.append(f"- 输入 Top 50：`{summary['listen_csv']}`")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    actions, summary = build_actions(args)
    write_csv(args.action_output, actions)
    Path(args.summary_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary_json).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    render_markdown(args.summary_md, actions, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
