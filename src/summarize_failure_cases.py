from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .post_asr_router import to_bool


DEFAULT_PROFILES = [
    "v2_safe",
    "v42_balanced",
    "v5_post_block",
    "v12_text_postprocess",
    "v13_numeric_normalization",
    "v14_domain_corrections",
    "v9_slot",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize A-set metric failures into hard-case buckets and next-step evidence."
    )
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--docs-output", default="docs/a_set_failure_case_summary_and_next_steps.md")
    parser.add_argument("--audit-summary", default="outputs/a_set_error_audit_summary.json")
    parser.add_argument("--baseline-profile", default="v14_domain_corrections")
    parser.add_argument("--manual-notes", default="outputs/listen_review_manual_notes_round1.csv")
    parser.add_argument("--acoustic-features", default="outputs/acoustic_features_common_errors.csv")
    parser.add_argument("--profile", action="append", default=None)
    parser.add_argument("--top-limit", type=int, default=120)
    return parser.parse_args()


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: str | Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_optional_index(path: str | Path, key: str) -> dict[str, dict[str, str]]:
    input_path = Path(path)
    if not input_path.exists():
        return {}
    output: dict[str, dict[str, str]] = {}
    for row in read_csv(input_path):
        row_key = row.get(key) or row.get("id") or row.get("sample_id") or ""
        if row_key:
            output[row_key] = row
    return output


def to_float(value: object, default: float | None = None) -> float | None:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def bool_text(value: bool) -> str:
    return "True" if value else "False"


def bin_score(value: object) -> str:
    score = to_float(value)
    if score is None:
        return "missing"
    if score < 0.20:
        return "<0.20"
    if score < 0.28:
        return "0.20-0.28"
    if score < 0.34:
        return "0.28-0.34"
    if score < 0.50:
        return "0.34-0.50"
    return ">=0.50"


def bin_snr(value: object) -> str:
    snr = to_float(value)
    if snr is None:
        return "missing"
    if snr < 5:
        return "<5dB"
    if snr < 10:
        return "5-10dB"
    if snr < 20:
        return "10-20dB"
    return ">=20dB"


def bin_ratio(value: object) -> str:
    ratio = to_float(value)
    if ratio is None:
        return "missing"
    if ratio < 0.20:
        return "<0.20"
    if ratio < 0.50:
        return "0.20-0.50"
    if ratio < 0.80:
        return "0.50-0.80"
    return ">=0.80"


def bin_duration(value: object) -> str:
    duration = to_float(value)
    if duration is None:
        return "missing"
    if duration < 1.0:
        return "<1s"
    if duration < 3.0:
        return "1-3s"
    if duration < 6.0:
        return "3-6s"
    return ">=6s"


def failed(row: dict[str, str] | None) -> bool:
    return bool(row and row.get("error") == "True")


def profile_error_type(row: dict[str, str] | None) -> str:
    if not row:
        return "missing"
    return row.get("error_type") or "unknown"


def profile_content(row: dict[str, str] | None) -> str:
    return (row or {}).get("content", "")


def profile_reason(row: dict[str, str] | None) -> str:
    return (row or {}).get("reason", "")


def feature_tags(row: dict[str, str]) -> list[str]:
    tags: list[str] = []
    segment = to_float(row.get("segment_mean_score"))
    domain = to_float(row.get("domain_score"))
    snr = to_float(row.get("cmd_snr_db"))
    speech_ratio = to_float(row.get("cmd_speech_ratio"))
    text_len = to_float(row.get("text_len"))
    if segment is not None and segment < 0.28:
        tags.append("low_segment_score")
    if segment is not None and segment >= 0.34:
        tags.append("high_segment_score")
    if domain is not None and domain < 0.20:
        tags.append("low_domain_score")
    if domain is not None and domain >= 0.50:
        tags.append("high_domain_score")
    if snr is not None and snr < 10:
        tags.append("low_snr")
    if speech_ratio is not None and speech_ratio < 0.35:
        tags.append("low_speech_ratio")
    if text_len is not None and text_len >= 11:
        tags.append("long_output_text")
    if to_bool(row.get("post_asr_blocked")):
        tags.append("post_asr_blocked")
    return tags


def acoustic_tags(row: dict[str, str]) -> list[str]:
    tags: list[str] = []
    if str(row.get("noise_floor_flag") or "").strip().lower() == "true":
        tags.append("acoustic_noise_floor")
    f0_similarity = to_float(row.get("f0_similarity"))
    hnr_similarity = to_float(row.get("hnr_similarity"))
    flatness = to_float(row.get("cmd_spectral_flatness_mean"))
    voiced_ratio = to_float(row.get("cmd_f0_voiced_ratio"))
    if f0_similarity is not None and f0_similarity < 0.45:
        tags.append("low_f0_similarity")
    if hnr_similarity is not None and hnr_similarity < 0.65:
        tags.append("low_hnr_similarity")
    if flatness is not None and flatness > 0.45:
        tags.append("high_spectral_flatness")
    if voiced_ratio is not None and voiced_ratio < 0.25:
        tags.append("low_voiced_ratio")
    return tags


def classify_case(
    split: str,
    profile_count: int,
    failed_profiles: list[str],
    passed_profiles: list[str],
    baseline_failed: bool,
    baseline_error: str,
    tags: list[str],
) -> tuple[str, str]:
    failed_count = len(failed_profiles)
    if failed_count == profile_count:
        family = "all_profiles_fail"
    elif baseline_failed and passed_profiles:
        family = "baseline_fail_some_profiles_pass"
    elif not baseline_failed and failed_profiles:
        family = "baseline_pass_some_profiles_fail"
    elif failed_count >= max(2, profile_count // 2 + 1):
        family = "majority_profiles_fail"
    else:
        family = "minority_profiles_fail"

    if split == "pos" and "positive_false_reject" in baseline_error:
        if "post_asr_blocked" in tags or "low_segment_score" in tags:
            action = "decision_rescue_risk_review"
        else:
            action = "speaker_acceptance_review"
    elif split == "pos":
        action = "asr_text_robustness_review"
    elif split == "neg" and "high_domain_score" in tags:
        action = "hard_negative_semantic_false_accept"
    elif split == "neg":
        action = "speaker_rejection_hard_negative"
    else:
        action = "manual_review"
    return family, action


def load_audits(output_dir: Path, profiles: list[str]) -> dict[str, dict[str, dict[str, str]]]:
    audits: dict[str, dict[str, dict[str, str]]] = {}
    for profile in profiles:
        path = output_dir / f"audit_rows_{profile}.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        audits[profile] = {row["id"]: row for row in read_csv(path)}
    return audits


def build_case_rows(
    audits: dict[str, dict[str, dict[str, str]]],
    profiles: list[str],
    baseline: str,
    manual_notes: dict[str, dict[str, str]],
    acoustic_features: dict[str, dict[str, str]],
) -> list[dict[str, Any]]:
    all_ids = sorted({row_id for rows in audits.values() for row_id in rows})
    rows: list[dict[str, Any]] = []
    for row_id in all_ids:
        present = {profile: audits[profile].get(row_id) for profile in profiles}
        failed_profiles = [profile for profile, row in present.items() if failed(row)]
        if not failed_profiles:
            continue
        passed_profiles = [profile for profile, row in present.items() if row and not failed(row)]
        baseline_row = present.get(baseline) or next((row for row in present.values() if row), {})
        split = baseline_row.get("split") or ""
        error_counts = Counter(profile_error_type(present[profile]) for profile in failed_profiles)
        primary_error_type = error_counts.most_common(1)[0][0] if error_counts else "unknown"
        tags = feature_tags(baseline_row)
        manual_row = manual_notes.get(row_id, {})
        acoustic_row = acoustic_features.get(row_id, {})
        tags.extend(acoustic_tags(acoustic_row))
        if manual_row.get("tags"):
            tags.extend(f"manual_{tag}" for tag in str(manual_row["tags"]).split(";") if tag)
        tags = sorted(dict.fromkeys(tags))
        family, next_action = classify_case(
            split=split,
            profile_count=len(profiles),
            failed_profiles=failed_profiles,
            passed_profiles=passed_profiles,
            baseline_failed=failed(baseline_row),
            baseline_error=profile_error_type(baseline_row),
            tags=tags,
        )
        rows.append(
            {
                "id": row_id,
                "split": split,
                "case_family": family,
                "next_action": next_action,
                "failed_profile_count": len(failed_profiles),
                "passed_profile_count": len(passed_profiles),
                "failed_profiles": ";".join(failed_profiles),
                "passed_profiles": ";".join(passed_profiles),
                "primary_error_type": primary_error_type,
                "profile_error_types": ";".join(f"{name}:{count}" for name, count in sorted(error_counts.items())),
                "baseline_profile": baseline,
                "baseline_error_type": profile_error_type(baseline_row),
                "baseline_content": profile_content(baseline_row),
                "baseline_reason": profile_reason(baseline_row),
                "label": baseline_row.get("label") or "",
                "feature_tags": ";".join(tags),
                "manual_action": manual_row.get("action") or "",
                "manual_tags": manual_row.get("tags") or "",
                "manual_engineering_decision": manual_row.get("engineering_decision") or "",
                "manual_kws_note": manual_row.get("kws_note") or "",
                "manual_cmd_note": manual_row.get("cmd_note") or "",
                "f0_similarity": acoustic_row.get("f0_similarity") or "",
                "hnr_similarity": acoustic_row.get("hnr_similarity") or "",
                "noise_floor_flag": acoustic_row.get("noise_floor_flag") or "",
                "cmd_spectral_flatness_mean": acoustic_row.get("cmd_spectral_flatness_mean") or "",
                "cmd_f0_voiced_ratio": acoustic_row.get("cmd_f0_voiced_ratio") or "",
                "cmd_hnr_mean_db": acoustic_row.get("cmd_hnr_mean_db") or "",
                "segment_mean_score": baseline_row.get("segment_mean_score") or "",
                "domain_score": baseline_row.get("domain_score") or "",
                "cmd_snr_db": baseline_row.get("cmd_snr_db") or "",
                "cmd_speech_ratio": baseline_row.get("cmd_speech_ratio") or "",
                "cmd_duration_s": baseline_row.get("cmd_duration_s") or "",
                "text_len": baseline_row.get("text_len") or "",
                "post_asr_blocked": baseline_row.get("post_asr_blocked") or "",
                "audio_path": baseline_row.get("audio_path") or row_id,
                "kws_audio_path": baseline_row.get("kws_audio_path") or "",
            }
        )
    return rows


def case_priority(row: dict[str, Any]) -> float:
    score = 0.0
    if row["case_family"] == "all_profiles_fail":
        score += 100
    elif row["case_family"] == "baseline_fail_some_profiles_pass":
        score += 85
    elif row["case_family"] == "baseline_pass_some_profiles_fail":
        score += 65
    score += float(row["failed_profile_count"]) * 8
    if row["split"] == "pos" and row["primary_error_type"] == "positive_false_reject":
        score += 20
    if row["split"] == "neg" and row["primary_error_type"] == "negative_false_accept":
        score += 18
    tags = str(row.get("feature_tags") or "")
    if "post_asr_blocked" in tags:
        score += 8
    if "low_segment_score" in tags:
        score += 5
    return score


def build_bucket_rows(case_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    buckets: dict[tuple[str, ...], int] = defaultdict(int)
    for row in case_rows:
        key = (
            row["split"],
            row["case_family"],
            row["next_action"],
            row["primary_error_type"],
            str(row["failed_profile_count"]),
            bin_score(row.get("segment_mean_score")),
            bin_score(row.get("domain_score")),
            bin_snr(row.get("cmd_snr_db")),
            bin_ratio(row.get("cmd_speech_ratio")),
            bin_duration(row.get("cmd_duration_s")),
            bool_text(to_bool(row.get("post_asr_blocked"))),
        )
        buckets[key] += 1
    rows: list[dict[str, Any]] = []
    for key, count in buckets.items():
        (
            split,
            case_family,
            next_action,
            primary_error_type,
            failed_profile_count,
            segment_bin,
            domain_bin,
            snr_bin,
            speech_ratio_bin,
            duration_bin,
            post_asr_blocked,
        ) = key
        rows.append(
            {
                "count": count,
                "split": split,
                "case_family": case_family,
                "next_action": next_action,
                "primary_error_type": primary_error_type,
                "failed_profile_count": failed_profile_count,
                "segment_mean_bin": segment_bin,
                "domain_score_bin": domain_bin,
                "cmd_snr_bin": snr_bin,
                "cmd_speech_ratio_bin": speech_ratio_bin,
                "cmd_duration_bin": duration_bin,
                "post_asr_blocked": post_asr_blocked,
            }
        )
    rows.sort(key=lambda item: (-int(item["count"]), item["split"], item["case_family"]))
    return rows


def fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def write_report(
    path: str | Path,
    audit_summary: dict[str, Any],
    profiles: list[str],
    baseline: str,
    case_rows: list[dict[str, Any]],
    bucket_rows: list[dict[str, Any]],
    hard_rows: list[dict[str, Any]],
    outputs: dict[str, str],
    manual_notes_path: str,
    acoustic_features_path: str,
) -> None:
    profile_metrics = audit_summary.get("profiles", {})
    split_counts = Counter(row["split"] for row in case_rows)
    family_counts = Counter(row["case_family"] for row in case_rows)
    action_counts = Counter(row["next_action"] for row in case_rows)
    manual_rows = [row for row in case_rows if row.get("manual_action")]
    acoustic_rows = [row for row in case_rows if row.get("f0_similarity") or row.get("noise_floor_flag")]
    manual_tag_counts = Counter(
        tag
        for row in manual_rows
        for tag in str(row.get("manual_tags") or "").split(";")
        if tag
    )
    acoustic_tag_counts = Counter(
        tag
        for row in acoustic_rows
        for tag in str(row.get("feature_tags") or "").split(";")
        if tag.startswith("acoustic_") or tag in {"low_f0_similarity", "low_hnr_similarity", "high_spectral_flatness", "low_voiced_ratio"}
    )

    lines: list[str] = []
    lines.append("# XH-202615 A 集失败样本统一汇总与下一步优化依据")
    lines.append("")
    lines.append("本文档基于现有 A 集审计 CSV 自动生成，只做失败结构归因和下一步优先级排序，不新增推理规则。")
    lines.append("")
    lines.append("## 1. 赛题与 FAQ 约束")
    lines.append("")
    lines.append("- 正样本只计 CER；正样本被拒识按删除错误计入 CER。")
    lines.append("- 负样本只计 RR；负样本输出非空内容就是 RR 失败。")
    lines.append("- 最终综合看 CER 40%、RR 40%、效率 20%，效率包含推理时间和内存。")
    lines.append("- 最终 JSON 不需要 RR、内存、`label`、`cer`、`ref_chars` 等本地字段。")
    lines.append("- 测试数据关注 -5dB 到 5dB SNR、0-100% 重叠语音、最多 2 个说话人。")
    lines.append("")
    lines.append("## 2. 当前 profile 指标")
    lines.append("")
    lines.append("| Profile | CER | RR | 近似质量分 | 正样本误拒 | 负样本误接受 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for profile in profiles:
        metrics = profile_metrics.get(profile, {})
        lines.append(
            "| "
            + " | ".join(
                [
                    profile,
                    fmt(metrics.get("cer")),
                    fmt(metrics.get("rr")),
                    fmt(metrics.get("quality")),
                    str(metrics.get("false_rejects", "-")),
                    str(metrics.get("false_accepts", "-")),
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append(f"当前汇总 baseline：`{baseline}`。")
    lines.append("")
    lines.append("## 3. 失败结构")
    lines.append("")
    lines.append(f"- 指标失败样本去重后共 `{len(case_rows)}` 条。")
    lines.append(f"- 正样本失败 `{split_counts.get('pos', 0)}` 条，负样本失败 `{split_counts.get('neg', 0)}` 条。")
    for family, count in family_counts.most_common():
        lines.append(f"- `{family}`：`{count}` 条。")
    lines.append("")
    lines.append("### 下一步动作分桶")
    lines.append("")
    for action, count in action_counts.most_common():
        lines.append(f"- `{action}`：`{count}` 条。")
    lines.append("")
    lines.append("### Top 15 失败分桶")
    lines.append("")
    lines.append("| Count | Split | Family | Action | Error | Failed profiles | Segment | Domain | SNR | Speech ratio | Duration | Post block |")
    lines.append("| ---: | --- | --- | --- | --- | ---: | --- | --- | --- | --- | --- | --- |")
    for row in bucket_rows[:15]:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["count"]),
                    str(row["split"]),
                    str(row["case_family"]),
                    str(row["next_action"]),
                    str(row["primary_error_type"]),
                    str(row["failed_profile_count"]),
                    str(row["segment_mean_bin"]),
                    str(row["domain_score_bin"]),
                    str(row["cmd_snr_bin"]),
                    str(row["cmd_speech_ratio_bin"]),
                    str(row["cmd_duration_bin"]),
                    str(row["post_asr_blocked"]),
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append("## 4. 结论")
    lines.append("")
    lines.append("- 最大失败面仍是跨 profile 共同失败，说明主要瓶颈不是单个阈值可解。")
    lines.append("- 正样本失败中同时存在误拒和识别文本错误；误拒会直接按删除错误增加 CER，不能只追求 RR。")
    lines.append("- 负样本 false accept 中有一部分领域分数较高，说明单靠领域语义或词典不能兜住 RR。")
    lines.append("- V14 只做 after-decision 文本归一化，不改变拒识决策；V9 类更强拦截能减少部分 false accept，但也带来正样本误拒风险，不能直接替换默认提交策略。")
    lines.append("- 后续人工试听只用于确认失败原因类别，例如低音量、噪声、重叠语音、方言发音、广播/独白干扰；不能直接把听感写成规则。")
    lines.append("")
    lines.append("## 5. 人工粗听与声学特征覆盖")
    lines.append("")
    lines.append(f"- 人工 notes 输入：`{manual_notes_path}`，覆盖失败样本 `{len(manual_rows)}` 条。")
    lines.append(f"- 声学特征输入：`{acoustic_features_path}`，覆盖失败样本 `{len(acoustic_rows)}` 条。")
    if manual_tag_counts:
        lines.append("- 人工粗听标签 Top：")
        for tag, count in manual_tag_counts.most_common(10):
            lines.append(f"  - `{tag}`：`{count}` 条。")
    if acoustic_tag_counts:
        lines.append("- 声学风险标签 Top：")
        for tag, count in acoustic_tag_counts.most_common(10):
            lines.append(f"  - `{tag}`：`{count}` 条。")
    lines.append("- 人工 notes 与声学特征只用于归因和排序，不作为 `run_final.ps1` 的推理输入。")
    lines.append("")
    lines.append("## 6. 下一步计划")
    lines.append("")
    lines.append("1. 保持 `v5_post_block` 入口和 V14 文本后处理作为当前默认链路，不继续调 post-block 阈值。")
    lines.append("2. 每次 full-A、stress 或候选 replay 计算 CER/RR 时，同步输出 `metric_failures_*.csv` 或 `--failure-csv`，明确记录本轮哪条跑不过。")
    lines.append("3. 先处理 `hard_error_samples_for_review.csv` 中的 all-profile 正样本文本错误，寻找不依赖完整 dev 标签词典的通用文本归一化。")
    lines.append("4. 对 all-profile 负样本误接受，优先查 speaker/segment 证据与高 domain score 的冲突，不使用标签或人工听感做推理特征。")
    lines.append("5. 若要新增策略，必须在 V2 / V4.2 / V5 / V12 / V13 / V14 / V9 同 manifest 上重新输出 CER、RR、耗时、显存和失败样本清单。")
    lines.append("6. 若下一轮收益只来自 A 集边界规则，必须进入 research-only，不替换最终默认 profile。")
    lines.append("")
    lines.append("## 7. 输出文件")
    lines.append("")
    for name, output_path in outputs.items():
        lines.append(f"- `{name}`: `{output_path}`")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    profiles = args.profile or DEFAULT_PROFILES
    audit_summary = json.loads(Path(args.audit_summary).read_text(encoding="utf-8"))
    audits = load_audits(output_dir, profiles)
    manual_notes = read_optional_index(args.manual_notes, "sample_id")
    acoustic_features = read_optional_index(args.acoustic_features, "id")
    case_rows = build_case_rows(
        audits,
        profiles,
        args.baseline_profile,
        manual_notes=manual_notes,
        acoustic_features=acoustic_features,
    )
    bucket_rows = build_bucket_rows(case_rows)
    hard_rows = sorted(case_rows, key=lambda row: (-case_priority(row), row["id"]))[: args.top_limit]

    case_fields = [
        "id",
        "split",
        "case_family",
        "next_action",
        "failed_profile_count",
        "passed_profile_count",
        "failed_profiles",
        "passed_profiles",
        "primary_error_type",
        "profile_error_types",
        "baseline_profile",
        "baseline_error_type",
        "baseline_content",
        "baseline_reason",
        "label",
        "feature_tags",
        "manual_action",
        "manual_tags",
        "manual_engineering_decision",
        "manual_kws_note",
        "manual_cmd_note",
        "f0_similarity",
        "hnr_similarity",
        "noise_floor_flag",
        "cmd_spectral_flatness_mean",
        "cmd_f0_voiced_ratio",
        "cmd_hnr_mean_db",
        "segment_mean_score",
        "domain_score",
        "cmd_snr_db",
        "cmd_speech_ratio",
        "cmd_duration_s",
        "text_len",
        "post_asr_blocked",
        "audio_path",
        "kws_audio_path",
    ]
    bucket_fields = [
        "count",
        "split",
        "case_family",
        "next_action",
        "primary_error_type",
        "failed_profile_count",
        "segment_mean_bin",
        "domain_score_bin",
        "cmd_snr_bin",
        "cmd_speech_ratio_bin",
        "cmd_duration_bin",
        "post_asr_blocked",
    ]
    outputs = {
        "failure_case_all_samples": str(output_dir / "failure_case_all_samples.csv"),
        "failure_case_summary_by_bucket": str(output_dir / "failure_case_summary_by_bucket.csv"),
        "hard_error_samples_for_review": str(output_dir / "hard_error_samples_for_review.csv"),
        "docs_report": args.docs_output,
    }
    write_csv(outputs["failure_case_all_samples"], case_rows, case_fields)
    write_csv(outputs["failure_case_summary_by_bucket"], bucket_rows, bucket_fields)
    write_csv(outputs["hard_error_samples_for_review"], hard_rows, case_fields)
    write_report(
        args.docs_output,
        audit_summary=audit_summary,
        profiles=profiles,
        baseline=args.baseline_profile,
        case_rows=case_rows,
        bucket_rows=bucket_rows,
        hard_rows=hard_rows,
        outputs=outputs,
        manual_notes_path=args.manual_notes,
        acoustic_features_path=args.acoustic_features,
    )
    payload = {
        "profiles": profiles,
        "baseline_profile": args.baseline_profile,
        "case_rows": len(case_rows),
        "bucket_rows": len(bucket_rows),
        "hard_rows": len(hard_rows),
        "manual_note_rows_loaded": len(manual_notes),
        "manual_note_rows_matched": sum(1 for row in case_rows if row.get("manual_action")),
        "acoustic_feature_rows_loaded": len(acoustic_features),
        "acoustic_feature_rows_matched": sum(
            1 for row in case_rows if row.get("f0_similarity") or row.get("noise_floor_flag")
        ),
        "outputs": outputs,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
