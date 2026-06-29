from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from collections import defaultdict
from pathlib import Path
from typing import Any


ACOUSTIC_TAGS = {
    "acoustic_noise_floor",
    "low_f0_similarity",
    "low_hnr_similarity",
    "high_spectral_flatness",
    "low_voiced_ratio",
    "low_snr",
    "low_speech_ratio",
}

USE_PRIORITY = {
    "rr_guard_hard_negative_review": 0,
    "rr_guard_candidate": 1,
    "frontend_denoise_or_asr_robustness_research": 2,
    "target_speaker_consistency_research": 3,
    "grayzone_rescue_research_only": 4,
    "audit_feature_only": 5,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize acoustic-risk buckets from A-set failure case CSVs."
    )
    parser.add_argument("--input", default="outputs/failure_case_all_samples.csv")
    parser.add_argument("--bucket-output", default="outputs/acoustic_risk_bucket_summary.csv")
    parser.add_argument("--sample-output", default="outputs/acoustic_risk_action_candidates.csv")
    parser.add_argument("--summary-json", default="outputs/acoustic_risk_bucket_summary.json")
    parser.add_argument("--report-md", default="docs/a_set_acoustic_risk_bucket_report.md")
    parser.add_argument("--sample-limit-per-bucket", type=int, default=12)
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


def to_float(value: object, default: float | None = None) -> float | None:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def tags(row: dict[str, str]) -> set[str]:
    return {item for item in str(row.get("feature_tags") or "").split(";") if item}


def acoustic_tags(row: dict[str, str]) -> set[str]:
    return tags(row).intersection(ACOUSTIC_TAGS)


def manual_tags(row: dict[str, str]) -> set[str]:
    return {item for item in str(row.get("manual_tags") or "").split(";") if item}


def row_priority(row: dict[str, str]) -> float:
    score = float(to_float(row.get("failed_profile_count"), 0.0) or 0.0) * 10.0
    if row.get("case_family") == "all_profiles_fail":
        score += 80.0
    if row.get("split") == "pos" and row.get("primary_error_type") == "positive_false_reject":
        score += 20.0
    if row.get("split") == "neg" and row.get("primary_error_type") == "negative_false_accept":
        score += 18.0
    if acoustic_tags(row):
        score += 8.0
    if manual_tags(row):
        score += 6.0
    return score


def classify_recommended_use(row: dict[str, str], tag: str) -> str:
    split = row.get("split") or ""
    action = row.get("next_action") or ""
    error = row.get("primary_error_type") or ""
    manual = manual_tags(row)
    if split == "neg" or error == "negative_false_accept":
        if manual.intersection({"radio_broadcast", "monologue_no_command", "non_target_media", "no_command"}):
            return "rr_guard_hard_negative_review"
        return "rr_guard_candidate"
    if action == "asr_text_robustness_review" and tag in {"acoustic_noise_floor", "high_spectral_flatness", "low_snr"}:
        return "frontend_denoise_or_asr_robustness_research"
    if action == "decision_rescue_risk_review" and tag in {"low_f0_similarity", "low_hnr_similarity"}:
        return "target_speaker_consistency_research"
    if action == "decision_rescue_risk_review":
        return "grayzone_rescue_research_only"
    return "audit_feature_only"


def tag_bucket_rows(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    buckets: dict[tuple[str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        row_tags = acoustic_tags(row)
        if not row_tags:
            buckets[(row.get("split", ""), row.get("next_action", ""), row.get("primary_error_type", ""), "no_acoustic_tag")].append(row)
            continue
        for tag in sorted(row_tags):
            buckets[(row.get("split", ""), row.get("next_action", ""), row.get("primary_error_type", ""), tag)].append(row)

    output: list[dict[str, Any]] = []
    for (split, action, error, tag), bucket_rows in buckets.items():
        family_counts = Counter(row.get("case_family") or "" for row in bucket_rows)
        manual_counter = Counter(tag for row in bucket_rows for tag in manual_tags(row))
        use_counter = Counter(classify_recommended_use(row, tag) for row in bucket_rows)
        f0_values = [to_float(row.get("f0_similarity")) for row in bucket_rows]
        hnr_values = [to_float(row.get("hnr_similarity")) for row in bucket_rows]
        segment_values = [to_float(row.get("segment_mean_score")) for row in bucket_rows]
        clean_f0 = [value for value in f0_values if value is not None]
        clean_hnr = [value for value in hnr_values if value is not None]
        clean_segment = [value for value in segment_values if value is not None]
        output.append(
            {
                "count": len(bucket_rows),
                "split": split,
                "next_action": action,
                "primary_error_type": error,
                "acoustic_tag": tag,
                "dominant_case_family": family_counts.most_common(1)[0][0] if family_counts else "",
                "dominant_recommended_use": use_counter.most_common(1)[0][0] if use_counter else "",
                "manual_tag_top": ";".join(f"{name}:{count}" for name, count in manual_counter.most_common(5)),
                "mean_f0_similarity": sum(clean_f0) / len(clean_f0) if clean_f0 else None,
                "mean_hnr_similarity": sum(clean_hnr) / len(clean_hnr) if clean_hnr else None,
                "mean_segment_mean_score": sum(clean_segment) / len(clean_segment) if clean_segment else None,
            }
        )
    output.sort(key=lambda row: (-int(row["count"]), row["split"], row["next_action"], row["acoustic_tag"]))
    return output


def candidate_rows(rows: list[dict[str, str]], limit_per_bucket: int) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        row_tags = acoustic_tags(row)
        if not row_tags:
            grouped["no_acoustic_tag"].append(row)
            continue
        for tag in row_tags:
            grouped[tag].append(row)
    output: list[dict[str, Any]] = []
    for tag, bucket_rows in grouped.items():
        ranked = sorted(bucket_rows, key=lambda row: (-row_priority(row), row.get("id") or ""))
        for row in ranked[:limit_per_bucket]:
            output.append(
                {
                    "acoustic_tag": tag,
                    "recommended_use": classify_recommended_use(row, tag),
                    "priority": f"{row_priority(row):.1f}",
                    "id": row.get("id", ""),
                    "split": row.get("split", ""),
                    "case_family": row.get("case_family", ""),
                    "next_action": row.get("next_action", ""),
                    "primary_error_type": row.get("primary_error_type", ""),
                    "failed_profile_count": row.get("failed_profile_count", ""),
                    "feature_tags": row.get("feature_tags", ""),
                    "manual_tags": row.get("manual_tags", ""),
                    "manual_engineering_decision": row.get("manual_engineering_decision", ""),
                    "f0_similarity": row.get("f0_similarity", ""),
                    "hnr_similarity": row.get("hnr_similarity", ""),
                    "noise_floor_flag": row.get("noise_floor_flag", ""),
                    "cmd_spectral_flatness_mean": row.get("cmd_spectral_flatness_mean", ""),
                    "segment_mean_score": row.get("segment_mean_score", ""),
                    "domain_score": row.get("domain_score", ""),
                    "cmd_snr_db": row.get("cmd_snr_db", ""),
                    "cmd_speech_ratio": row.get("cmd_speech_ratio", ""),
                    "audio_path": row.get("audio_path", ""),
                    "kws_audio_path": row.get("kws_audio_path", ""),
                }
            )
    output.sort(
        key=lambda row: (
            USE_PRIORITY.get(str(row["recommended_use"]), 99),
            row["acoustic_tag"],
            -float(row["priority"]),
            row["id"],
        )
    )
    return output


def make_summary(rows: list[dict[str, str]], bucket_rows: list[dict[str, Any]]) -> dict[str, Any]:
    acoustic_counter = Counter(tag for row in rows for tag in acoustic_tags(row))
    recommended_counter: Counter[str] = Counter()
    for row in rows:
        row_tags = acoustic_tags(row) or {"no_acoustic_tag"}
        for tag in row_tags:
            recommended_counter[classify_recommended_use(row, tag)] += 1
    split_counter = Counter(row.get("split") or "" for row in rows)
    return {
        "schema_version": 1,
        "input_rows": len(rows),
        "split_counts": dict(split_counter),
        "acoustic_tag_counts": dict(acoustic_counter.most_common()),
        "recommended_use_bucket_counts": dict(recommended_counter.most_common()),
        "top_bucket_count": bucket_rows[0]["count"] if bucket_rows else 0,
        "top_bucket_tag": bucket_rows[0]["acoustic_tag"] if bucket_rows else "",
    }


def fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_report(
    path: str | Path,
    summary: dict[str, Any],
    bucket_rows: list[dict[str, Any]],
    sample_rows: list[dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    lines = [
        "# XH-202615 A 集声学风险分桶报告",
        "",
        "本文档基于已有失败样本和声学特征生成，只用于离线归因和后续 V11/灰区实验设计；不修改默认推理链路，不把人工试听结论写入规则。",
        "",
        "## 1. 结论",
        "",
        "- 全局 V11 声学融合已经证明没有超过 V5，因此声学特征不应直接替换默认决策器。",
        "- 声学风险标签更适合做失败归因、人工复核排序、灰区触发候选，而不是单独阈值规则。",
        "- 任何基于这些标签的新策略都必须重新跑 V2/V4.2/V5/V14 同 manifest 对比，并同时报告 CER、RR、耗时和失败样本清单。",
        "",
        "## 2. 标签统计",
        "",
        "| Tag | Count |",
        "| --- | ---: |",
    ]
    for tag, count in summary["acoustic_tag_counts"].items():
        lines.append(f"| `{tag}` | {count} |")
    lines.extend(
        [
            "",
            "## 3. Top 声学风险分桶",
            "",
            "| Count | Split | Action | Error | Tag | Recommended use | Manual tags | Mean F0 sim | Mean segment |",
            "| ---: | --- | --- | --- | --- | --- | --- | ---: | ---: |",
        ]
    )
    for row in bucket_rows[:20]:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["count"]),
                    str(row["split"]),
                    str(row["next_action"]),
                    str(row["primary_error_type"]),
                    f"`{row['acoustic_tag']}`",
                    str(row["dominant_recommended_use"]),
                    str(row["manual_tag_top"]),
                    fmt(row.get("mean_f0_similarity")),
                    fmt(row.get("mean_segment_mean_score")),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## 4. 推荐用途边界",
            "",
            "- `rr_guard_candidate` / `rr_guard_hard_negative_review`：只说明这类样本应优先保护 RR，不能直接扩大接受范围。",
            "- `frontend_denoise_or_asr_robustness_research`：适合继续做前端降噪或 ASR 文本鲁棒性实验，但必须防止 speech interference 退化。",
            "- `target_speaker_consistency_research`：适合后续灰区目标说话人一致性验证，不能作为单阈值拒识规则。",
            "- `grayzone_rescue_research_only`：只允许离线 replay 和独立 stress 验证，不进入默认 `run_final.ps1`。",
            "",
            "## 5. 样本候选",
            "",
            f"- 分桶候选样本已写入 `{args.sample_output}`。",
            f"- 分桶统计已写入 `{args.bucket_output}`。",
            f"- 摘要 JSON 已写入 `{args.summary_json}`。",
            "",
            "### Top 20 候选样本",
            "",
            "| ID | Split | Tag | Use | Priority | Error | Manual tags |",
            "| --- | --- | --- | --- | ---: | --- | --- |",
        ]
    )
    for row in sample_rows[:20]:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["id"]),
                    str(row["split"]),
                    f"`{row['acoustic_tag']}`",
                    str(row["recommended_use"]),
                    str(row["priority"]),
                    str(row["primary_error_type"]),
                    str(row["manual_tags"]),
                ]
            )
            + " |"
        )
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    rows = read_csv(args.input)
    bucket_rows = tag_bucket_rows(rows)
    samples = candidate_rows(rows, args.sample_limit_per_bucket)
    summary = make_summary(rows, bucket_rows)
    summary.update(
        {
            "input": args.input,
            "bucket_output": args.bucket_output,
            "sample_output": args.sample_output,
            "summary_json": args.summary_json,
            "report_md": args.report_md,
            "bucket_rows": len(bucket_rows),
            "sample_rows": len(samples),
        }
    )
    write_csv(args.bucket_output, bucket_rows)
    write_csv(args.sample_output, samples)
    Path(args.summary_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary_json).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    render_report(args.report_md, summary, bucket_rows, samples, args)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
