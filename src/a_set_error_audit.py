from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .metrics import cer_counts
from .metrics import normalize_text
from .post_asr_router import to_bool
from .post_asr_router import to_float


DEFAULT_PROFILES = [
    (
        "v2_safe",
        "outputs/pos_v2_default_full_errors.csv",
        "outputs/neg_v2_default_full_errors.csv",
    ),
    (
        "v42_balanced",
        "outputs/pos_v4_grammar_online_full_errors.csv",
        "outputs/neg_v4_grammar_online_full_errors.csv",
    ),
    (
        "v5_post_block",
        "outputs/pos_v5_post_block_online_full_errors.csv",
        "outputs/neg_v5_post_block_online_full_errors.csv",
    ),
    (
        "v12_text_postprocess",
        "outputs/v12_full_a_pos_errors.csv",
        "outputs/v12_full_a_neg_errors.csv",
    ),
    (
        "v13_numeric_normalization",
        "outputs/v13_full_a_pos_errors.csv",
        "outputs/v13_full_a_neg_errors.csv",
    ),
    (
        "v14_domain_corrections",
        "outputs/v14_full_a_pos_errors.csv",
        "outputs/v14_full_a_neg_errors.csv",
    ),
    (
        "v9_slot",
        "outputs/v9_slot_full_a_pos_errors.csv",
        "outputs/v9_slot_full_a_neg_errors.csv",
    ),
]

AUDIT_FIELDS = [
    "id",
    "split",
    "profile",
    "label",
    "content",
    "raw_asr_text",
    "rejected",
    "error",
    "error_type",
    "reason",
    "speaker_score",
    "decision_speaker_score",
    "calibrated_model_score",
    "segment_mean_score",
    "segment_max_score",
    "segment_top2_mean_score",
    "segment_kept_ratio",
    "domain_score",
    "domain_grammar_score",
    "text_len",
    "cer",
    "cmd_duration_s",
    "cmd_snr_db",
    "cmd_speech_ratio",
    "post_asr_blocked",
    "post_asr_block_rule",
    "audio_path",
    "kws_audio_path",
]


@dataclass(frozen=True)
class ProfileSpec:
    name: str
    pos_csv: Path
    neg_csv: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build A-set error audit CSVs from existing profile error reports."
    )
    parser.add_argument("--data-root", default="datasetA")
    parser.add_argument("--pos-jsonl", default="datasetA/pos.jsonl")
    parser.add_argument("--neg-jsonl", default="datasetA/neg_new.jsonl")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--summary", default="docs/a_set_error_audit_results.md")
    parser.add_argument("--summary-json", default="outputs/a_set_error_audit_summary.json")
    parser.add_argument("--experiment-matrix", default="outputs/experiment_matrix.csv")
    parser.add_argument("--listen-limit", type=int, default=50)
    parser.add_argument(
        "--profile",
        action="append",
        default=None,
        help="Optional profile spec NAME,POS_CSV,NEG_CSV. If omitted, known A-set profiles are used.",
    )
    return parser.parse_args()


def parse_profiles(values: list[str] | None) -> list[ProfileSpec]:
    specs = values or [",".join(item) for item in DEFAULT_PROFILES]
    output: list[ProfileSpec] = []
    for value in specs:
        parts = [part.strip() for part in value.split(",", 2)]
        if len(parts) != 3 or not all(parts):
            raise ValueError(f"--profile must be NAME,POS_CSV,NEG_CSV, got: {value}")
        output.append(ProfileSpec(parts[0], Path(parts[1]), Path(parts[2])))
    return output


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: str | Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        seen: set[str] = set()
        for row in rows:
            for key in row:
                if key not in seen:
                    seen.add(key)
                    fieldnames.append(key)
    with output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_manifest(paths: list[str | Path], data_root: str | Path) -> dict[str, dict[str, str]]:
    data_root_path = Path(data_root)
    manifest: dict[str, dict[str, str]] = {}
    for path in paths:
        jsonl = Path(path)
        if not jsonl.exists():
            continue
        with jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                cmd_audio = str(obj.get("识别音频") or "")
                if not cmd_audio:
                    continue
                kws_audio = str(obj.get("唤醒音频") or "")
                manifest[Path(cmd_audio).as_posix()] = {
                    "audio_path": str(data_root_path / cmd_audio),
                    "kws_audio_path": str(data_root_path / kws_audio) if kws_audio else "",
                }
    return manifest


def bool_text(value: bool) -> str:
    return "True" if value else "False"


def text_len(row: dict[str, str]) -> int:
    return len(normalize_text(row.get("content") or ""))


def is_positive(row: dict[str, str]) -> bool:
    return str(row.get("split") or "").strip().lower() == "pos"


def is_negative(row: dict[str, str]) -> bool:
    return str(row.get("split") or "").strip().lower() == "neg"


def is_rejected(row: dict[str, str]) -> bool:
    return to_bool(row.get("rejected"))


def has_output(row: dict[str, str]) -> bool:
    return bool(normalize_text(row.get("content") or ""))


def row_error(row: dict[str, str]) -> bool:
    if is_positive(row):
        if is_rejected(row):
            return True
        cer = to_float(row.get("cer"), default=0.0)
        if cer > 0.0:
            return True
        label = normalize_text(row.get("label") or "")
        content = normalize_text(row.get("content") or "")
        return bool(label) and content != label
    if is_negative(row):
        return (not is_rejected(row)) and has_output(row)
    return False


def error_type(row: dict[str, str]) -> str:
    if is_positive(row):
        if is_rejected(row):
            return "positive_false_reject"
        if row_error(row):
            return "positive_transcription_error"
        return "pass"
    if is_negative(row):
        if row_error(row):
            return "negative_false_accept"
        return "pass"
    return "unknown"


def audit_row(profile: str, row: dict[str, str], manifest: dict[str, dict[str, str]]) -> dict[str, Any]:
    row_id = Path(row.get("id") or "").as_posix()
    paths = manifest.get(row_id, {})
    return {
        "id": row_id,
        "split": row.get("split") or "",
        "profile": profile,
        "label": row.get("label") or "",
        "content": row.get("content") or "",
        "raw_asr_text": row.get("raw_asr_text") or "",
        "rejected": bool_text(is_rejected(row)),
        "error": bool_text(row_error(row)),
        "error_type": error_type(row),
        "reason": row.get("reason") or row.get("v9_candidate_reason") or "",
        "speaker_score": row.get("speaker_score") or "",
        "decision_speaker_score": row.get("decision_speaker_score") or "",
        "calibrated_model_score": row.get("calibrated_model_score") or "",
        "segment_mean_score": row.get("segment_mean_score") or "",
        "segment_max_score": row.get("segment_max_score") or "",
        "segment_top2_mean_score": row.get("segment_top2_mean_score") or "",
        "segment_kept_ratio": row.get("segment_kept_ratio") or "",
        "domain_score": row.get("domain_score") or "",
        "domain_grammar_score": row.get("domain_grammar_score") or "",
        "text_len": str(text_len(row)),
        "cer": row.get("cer") or "",
        "cmd_duration_s": row.get("cmd_duration_s") or "",
        "cmd_snr_db": row.get("cmd_snr_db") or "",
        "cmd_speech_ratio": row.get("cmd_speech_ratio") or "",
        "post_asr_blocked": row.get("post_asr_blocked") or "",
        "post_asr_block_rule": row.get("post_asr_block_rule") or "",
        "audio_path": paths.get("audio_path", row_id),
        "kws_audio_path": paths.get("kws_audio_path", ""),
    }


def profile_rows(spec: ProfileSpec) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path, split in [(spec.pos_csv, "pos"), (spec.neg_csv, "neg")]:
        if not path.exists():
            raise FileNotFoundError(path)
        for row in read_csv(path):
            row = dict(row)
            row.setdefault("split", split)
            rows.append(row)
    return rows


def normalize_path_text(path: str | Path) -> str:
    return Path(str(path).replace("\\", "/")).as_posix()


def read_experiment_metrics(path: str | Path) -> dict[tuple[str, str], dict[str, Any]]:
    matrix = Path(path)
    if not matrix.exists():
        return {}
    metrics: dict[tuple[str, str], dict[str, Any]] = {}
    for row in read_csv(matrix):
        pos_csv = normalize_path_text(row.get("input_pos_csv") or "")
        neg_csv = normalize_path_text(row.get("input_neg_csv") or "")
        if not pos_csv or not neg_csv:
            continue
        cer_value = to_float(row.get("cer"), default=-1.0)
        rr_value = to_float(row.get("rr"), default=-1.0)
        canonical: dict[str, Any] = {"metric_source": "experiment_matrix"}
        if cer_value >= 0:
            canonical["cer"] = cer_value
        if rr_value >= 0:
            canonical["rr"] = rr_value
        if row.get("false_rejects") not in {None, "", "NA"}:
            canonical["false_rejects"] = int(to_float(row.get("false_rejects"), default=0.0))
        if row.get("false_accepts") not in {None, "", "NA"}:
            canonical["false_accepts"] = int(to_float(row.get("false_accepts"), default=0.0))
        if canonical.get("cer") is not None and canonical.get("rr") is not None:
            canonical["quality"] = 0.4 * (1.0 - float(canonical["cer"])) + 0.4 * float(canonical["rr"])
        metrics[(pos_csv, neg_csv)] = canonical
    return metrics


def apply_canonical_metrics(metrics: dict[str, Any], spec: ProfileSpec, canonical_by_paths: dict[tuple[str, str], dict[str, Any]]) -> dict[str, Any]:
    key = (normalize_path_text(spec.pos_csv), normalize_path_text(spec.neg_csv))
    canonical = canonical_by_paths.get(key)
    if not canonical:
        metrics["metric_source"] = "error_csv_recomputed"
        return metrics
    merged = dict(metrics)
    merged.update(canonical)
    return merged


def profile_metrics(rows: list[dict[str, str]]) -> dict[str, Any]:
    pos_rows = [row for row in rows if is_positive(row)]
    neg_rows = [row for row in rows if is_negative(row)]
    false_rejects = sum(1 for row in pos_rows if is_rejected(row))
    false_accepts = sum(1 for row in neg_rows if row_error(row))
    pos_error_rows = sum(1 for row in pos_rows if row_error(row))
    neg_error_rows = false_accepts
    ref_chars = 0
    edits = 0
    for row in pos_rows:
        hyp = "" if is_rejected(row) else (row.get("content") or "")
        edit_count, ref = cer_counts(row.get("label") or "", hyp)
        ref_chars += ref
        edits += edit_count
    cer_value = edits / ref_chars if ref_chars > 0 else None
    rr_value = 1.0 - (false_accepts / len(neg_rows)) if neg_rows else None
    quality = None
    if cer_value is not None and rr_value is not None:
        quality = 0.4 * (1.0 - cer_value) + 0.4 * rr_value
    return {
        "pos_rows": len(pos_rows),
        "neg_rows": len(neg_rows),
        "pos_error_rows": pos_error_rows,
        "neg_error_rows": neg_error_rows,
        "false_rejects": false_rejects,
        "false_accepts": false_accepts,
        "cer": cer_value,
        "rr": rr_value,
        "quality": quality,
        "metric_source": "error_csv_recomputed",
    }


def build_common_errors(
    profile_audits: dict[str, dict[str, dict[str, Any]]],
    baseline: str = "v14_domain_corrections",
) -> list[dict[str, Any]]:
    all_ids = sorted({row_id for rows in profile_audits.values() for row_id in rows})
    rows: list[dict[str, Any]] = []
    for row_id in all_ids:
        present = {name: audits[row_id] for name, audits in profile_audits.items() if row_id in audits}
        if not present:
            continue
        failed = [name for name, row in present.items() if row.get("error") == "True"]
        passed = [name for name, row in present.items() if row.get("error") != "True"]
        if len(failed) < 2 and not (
            baseline in present and any(name != baseline for name in present if present[name].get("error") != present[baseline].get("error"))
        ):
            continue
        base_row = present.get(baseline) or next(iter(present.values()))
        candidate_name = next((name for name in present if name != baseline and present[name].get("error") != base_row.get("error")), "")
        candidate_row = present.get(candidate_name, {})
        split = base_row.get("split") or candidate_row.get("split") or ""
        base_failed = base_row.get("error") == "True"
        candidate_failed = candidate_row.get("error") == "True" if candidate_row else False
        if len(failed) == len(present):
            category = "all_profiles_fail"
        elif split == "pos" and any(present[name].get("error_type") == "positive_false_reject" for name in failed):
            category = "positive_false_reject"
        elif split == "neg" and any(present[name].get("error_type") == "negative_false_accept" for name in failed):
            category = "negative_false_accept"
        elif candidate_name and base_failed and not candidate_failed:
            category = f"{baseline}_fail_candidate_pass"
        elif candidate_name and not base_failed and candidate_failed:
            category = f"{baseline}_pass_candidate_fail"
        else:
            category = "multi_profile_disagreement"
        rows.append(
            {
                "id": row_id,
                "split": split,
                "error_type": category,
                "profiles_failed": ";".join(failed),
                "profiles_passed": ";".join(passed),
                "label": base_row.get("label") or candidate_row.get("label") or "",
                "baseline_profile": baseline,
                "baseline_content": (present.get(baseline) or {}).get("content", ""),
                "candidate_profile": candidate_name,
                "candidate_content": candidate_row.get("content", ""),
                "baseline_reason": (present.get(baseline) or {}).get("reason", ""),
                "candidate_reason": candidate_row.get("reason", ""),
                "speaker_score": base_row.get("speaker_score") or candidate_row.get("speaker_score") or "",
                "segment_mean_score": base_row.get("segment_mean_score") or candidate_row.get("segment_mean_score") or "",
                "f0_similarity": "",
                "hnr_similarity": "",
                "noise_floor_flag": "",
                "audio_path": base_row.get("audio_path") or candidate_row.get("audio_path") or "",
                "kws_audio_path": base_row.get("kws_audio_path") or candidate_row.get("kws_audio_path") or "",
            }
        )
    return rows


def review_reasons(row: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    split = str(row.get("split") or "")
    error_type_value = str(row.get("error_type") or "")
    if split == "pos" and "false_reject" in error_type_value:
        reasons.append("positive false reject hurts CER directly")
    if split == "neg" and "false_accept" in error_type_value:
        reasons.append("negative false accept hurts RR directly")
    failed = str(row.get("profiles_failed") or "")
    if failed.count(";") >= 2:
        reasons.append("multiple profiles fail")
    if row.get("candidate_profile"):
        reasons.append("baseline decision differs from another profile")
    seg = to_float(row.get("segment_mean_score"), default=1.0)
    if split == "pos" and seg <= 0.28:
        reasons.append("low segment mean on positive sample")
    content_len = len(normalize_text(str(row.get("baseline_content") or row.get("candidate_content") or "")))
    if split == "pos" and content_len >= 11:
        reasons.append("long positive text near post-block rule")
    return reasons


def review_priority(row: dict[str, Any]) -> float:
    score = 0.0
    split = str(row.get("split") or "")
    error_type_value = str(row.get("error_type") or "")
    if split == "pos" and "false_reject" in error_type_value:
        score += 100
    if split == "neg" and "false_accept" in error_type_value:
        score += 90
    failed_count = len([item for item in str(row.get("profiles_failed") or "").split(";") if item])
    score += failed_count * 10
    if row.get("candidate_profile"):
        score += 15
    seg = to_float(row.get("segment_mean_score"), default=1.0)
    if split == "pos" and seg <= 0.28:
        score += 8
    if split == "pos" and len(normalize_text(str(row.get("baseline_content") or row.get("candidate_content") or ""))) >= 11:
        score += 5
    return score


def build_listen_review(common_rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    enriched: list[dict[str, Any]] = []
    for row in common_rows:
        reasons = review_reasons(row)
        if not reasons:
            continue
        enriched.append(
            {
                **row,
                "review_priority": f"{review_priority(row):.1f}",
                "review_reason": "; ".join(reasons),
            }
        )
    enriched.sort(key=lambda item: (-float(item["review_priority"]), item["id"]))
    return enriched[:limit]


def fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_summary(
    path: str | Path,
    profile_metrics_map: dict[str, dict[str, Any]],
    reject_counts: dict[str, int],
    common_rows: list[dict[str, Any]],
    listen_rows: list[dict[str, Any]],
    outputs: dict[str, str],
) -> None:
    lines: list[str] = []
    lines.append("# XH-202615 A 集错误审计结果")
    lines.append("")
    lines.append("本文档由 `python -m src.a_set_error_audit` 基于现有 full-A error CSV 生成，不重新跑模型、不修改阈值、不引入新的推理特征。")
    lines.append("")
    lines.append("## 1. 审计口径")
    lines.append("")
    lines.append("- 当前目标仍是先把 A 集做强；B 集只作为后续外部复核，不作为本轮排序依据。")
    lines.append("- 正样本错误定义：`rejected=True`、`cer>0` 或最终文本与本地标签不一致。")
    lines.append("- 负样本错误定义：`rejected=False` 且最终 `content` 非空。")
    lines.append("- 指标优先使用 `outputs/experiment_matrix.csv` 中已登记的 canonical CER/RR；未登记的 profile 使用 error CSV 行级重算值。")
    lines.append("- `common_error_samples.csv` 中的 `f0_similarity`、`hnr_similarity`、`noise_floor_flag` 是占位列；声学值由后续 `python -m src.acoustic_features` 单独生成，不在审计阶段伪造。")
    lines.append("- V4.2 默认使用 `pos/neg_v4_grammar_online_full_errors.csv`；`pos/neg_v42_post_block_textlen_segmean_errors.csv` 与 V5 post-block 逐行一致，不作为 V4.2 对照。")
    lines.append("")
    lines.append("## 2. Profile 指标汇总")
    lines.append("")
    lines.append("| Profile | Pos rows | Neg rows | CER | RR | 近似 A 分 | 正样本误拒 | 负样本误接受 | 错误行 | 拒识行 | 指标来源 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for profile, metrics in profile_metrics_map.items():
        error_rows = metrics["pos_error_rows"] + metrics["neg_error_rows"]
        lines.append(
            "| "
            + " | ".join(
                [
                    profile,
                    str(metrics["pos_rows"]),
                    str(metrics["neg_rows"]),
                    fmt(metrics["cer"]),
                    fmt(metrics["rr"]),
                    fmt(metrics["quality"]),
                    str(metrics["false_rejects"]),
                    str(metrics["false_accepts"]),
                    str(error_rows),
                    str(reject_counts.get(profile, 0)),
                    str(metrics.get("metric_source") or ""),
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append("## 3. 输出文件")
    lines.append("")
    for name, output_path in outputs.items():
        lines.append(f"- `{name}`: `{output_path}`")
    lines.append("")
    lines.append("## 4. 共错与试听优先级")
    lines.append("")
    lines.append(f"- 共错/分歧样本数：`{len(common_rows)}`。")
    lines.append(f"- 人工试听 Top {len(listen_rows)} 已写入 `{outputs['listen_review_samples']}`。")
    lines.append("- 试听优先级最高的是正样本误拒和负样本误接受，因为它们分别直接伤 CER 和 RR。")
    lines.append("")
    lines.append("### Top 20 试听样本")
    lines.append("")
    lines.append("| Rank | ID | Split | Type | Failed profiles | Candidate | Priority | Reason |")
    lines.append("| ---: | --- | --- | --- | --- | --- | ---: | --- |")
    for idx, row in enumerate(listen_rows[:20], start=1):
        lines.append(
            "| "
            + " | ".join(
                [
                    str(idx),
                    str(row.get("id") or ""),
                    str(row.get("split") or ""),
                    str(row.get("error_type") or ""),
                    str(row.get("profiles_failed") or ""),
                    str(row.get("candidate_profile") or ""),
                    str(row.get("review_priority") or ""),
                    str(row.get("review_reason") or ""),
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append("## 5. 下一步")
    lines.append("")
    lines.append("1. 先人工试听 `listen_review_samples.csv` 前 50 条，确认哪些是可救的目标人命令，哪些是必须拒识的干扰文本。")
    lines.append("2. 再实现物理声学特征提取，只补充可从音频本身得到的 `F0/HNR/谱平坦度/噪声基底`，不要使用 `label/cer/ref_chars` 做推理特征。")
    lines.append("3. 新融合判决器必须与 V2、V4.2、V5 在同一 A 集 manifest 上 paired 对比，并同时报告 CER、RR、耗时和显存。")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_summary_clean(
    path: str | Path,
    profile_metrics_map: dict[str, dict[str, Any]],
    reject_counts: dict[str, int],
    common_rows: list[dict[str, Any]],
    listen_rows: list[dict[str, Any]],
    outputs: dict[str, str],
) -> None:
    lines: list[str] = []
    lines.append("# XH-202615 A 集错误审计与失败样本追踪")
    lines.append("")
    lines.append(
        "本文档由 `python -m src.a_set_error_audit` 基于已有 full-A error CSV 生成，"
        "不重新跑模型、不修改阈值、不把人工试听结论写入推理规则。"
    )
    lines.append("")
    lines.append("## 1. 审计原则")
    lines.append("")
    lines.append("- 正样本只按 CER 计分；正样本被拒识会按删除错误计入 CER。")
    lines.append("- 负样本只按 RR 计分；负样本输出非空文本即视为 false accept。")
    lines.append("- `run_final.ps1 -WithLabel -ErrorCsv ...` 会自动生成同名前缀的 `_metric_failures.csv`。")
    lines.append("- `python -m src.evaluate ... --failure-csv ...` 可对已有 submission JSON 生成同样口径的失败清单。")
    lines.append("- 每个 profile 都输出 `metric_failures_<profile>.csv`，逐条记录本次 CER/RR 失败样本。")
    lines.append("- 多个 profile 都跑不过或决策相互冲突的样本统一写入 `common_error_samples.csv`。")
    lines.append("- `listen_review_samples.csv` 只作为后续人工试听队列，不直接作为规则调参依据。")
    lines.append("- `label`、`cer`、`ref_chars` 只用于本地 A 集审计，不允许进入正式提交 JSON 或推理特征。")
    lines.append("")
    lines.append("## 2. Profile 指标汇总")
    lines.append("")
    lines.append(
        "| Profile | Pos rows | Neg rows | CER | RR | 近似质量分 | 正样本误拒 | 负样本误接受 | 指标失败行 | 拒识行 | 指标来源 |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for profile, metrics in profile_metrics_map.items():
        error_rows = metrics["pos_error_rows"] + metrics["neg_error_rows"]
        lines.append(
            "| "
            + " | ".join(
                [
                    profile,
                    str(metrics["pos_rows"]),
                    str(metrics["neg_rows"]),
                    fmt(metrics["cer"]),
                    fmt(metrics["rr"]),
                    fmt(metrics["quality"]),
                    str(metrics["false_rejects"]),
                    str(metrics["false_accepts"]),
                    str(error_rows),
                    str(reject_counts.get(profile, 0)),
                    str(metrics.get("metric_source") or ""),
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append("## 3. 输出文件")
    lines.append("")
    for name, output_path in outputs.items():
        lines.append(f"- `{name}`: `{output_path}`")
    lines.append("")
    lines.append("## 4. 失败样本解释")
    lines.append("")
    lines.append("- `metric_failures_<profile>.csv` 是每次计算 CER/RR 后的主追踪文件。")
    lines.append("- `positive_false_reject`：正样本被拒识，直接增加 CER 删除错误。")
    lines.append("- `positive_transcription_error`：正样本未拒识但文本与本地标签不一致，直接增加 CER。")
    lines.append("- `negative_false_accept`：负样本输出了非空文本，直接降低 RR。")
    lines.append("- `reject_samples_<profile>.csv` 只表示被拒识样本集合，不等同于指标失败集合。")
    lines.append("")
    lines.append("## 5. 共错与试听队列")
    lines.append("")
    lines.append(f"- 共错/分歧样本数：`{len(common_rows)}`。")
    lines.append(f"- 人工试听队列：Top `{len(listen_rows)}` 已写入 `{outputs['listen_review_samples']}`。")
    lines.append("- 试听时只需要粗略判断失败原因，例如低音量、噪声、重叠语音、方言发音、广播/独白干扰等。")
    lines.append("- 试听结论先进入统一汇总，不直接改阈值；只有跨 profile 稳定失败的类别才进入下一阶段方案。")
    lines.append("")
    lines.append("### Top 20 试听样本")
    lines.append("")
    lines.append("| Rank | ID | Split | Type | Failed profiles | Passed profiles | Priority | Reason |")
    lines.append("| ---: | --- | --- | --- | --- | --- | ---: | --- |")
    for idx, row in enumerate(listen_rows[:20], start=1):
        lines.append(
            "| "
            + " | ".join(
                [
                    str(idx),
                    str(row.get("id") or ""),
                    str(row.get("split") or ""),
                    str(row.get("error_type") or ""),
                    str(row.get("profiles_failed") or ""),
                    str(row.get("profiles_passed") or ""),
                    str(row.get("review_priority") or ""),
                    str(row.get("review_reason") or ""),
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append("## 6. 后续使用方式")
    lines.append("")
    lines.append("1. 每次 full-A 或 stress 计算 CER/RR 后，先保留对应 error CSV。")
    lines.append("2. 若通过 `run_final.ps1 -WithLabel -ErrorCsv ...` 推理，本轮失败样本会自动落在 `_metric_failures.csv`。")
    lines.append("3. 若只评估已有 JSON，使用 `python -m src.evaluate ... --failure-csv ...` 单独生成失败清单。")
    lines.append("4. 对多个 profile 做汇总时，重新运行 `python -m src.a_set_error_audit --listen-limit 80`。")
    lines.append("5. 运行 `python -m src.summarize_failure_cases` 生成跨模型失败分桶和下一步优化依据。")
    lines.append("6. 查看 `metric_failures_<profile>.csv` 定位单模型失败样本。")
    lines.append("7. 查看 `common_error_samples.csv` 定位多模型共同失败样本。")
    lines.append("8. 现有计划完成后，把这些失败样本和人工粗听原因合并成下一轮计划依据。")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    specs = parse_profiles(args.profile)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = read_manifest([args.pos_jsonl, args.neg_jsonl], args.data_root)
    canonical_by_paths = read_experiment_metrics(args.experiment_matrix)

    profile_audits: dict[str, dict[str, dict[str, Any]]] = {}
    profile_metrics_map: dict[str, dict[str, Any]] = {}
    reject_counts: dict[str, int] = {}
    outputs: dict[str, str] = {}

    for spec in specs:
        rows = profile_rows(spec)
        audits = [audit_row(spec.name, row, manifest) for row in rows]
        profile_audits[spec.name] = {str(row["id"]): row for row in audits}
        profile_metrics_map[spec.name] = apply_canonical_metrics(profile_metrics(rows), spec, canonical_by_paths)
        audit_path = output_dir / f"audit_rows_{spec.name}.csv"
        write_csv(audit_path, audits, AUDIT_FIELDS)
        outputs[f"audit_rows_{spec.name}"] = str(audit_path)
        rejects = [row for row in audits if row["rejected"] == "True"]
        rejects.sort(
            key=lambda row: (
                0 if row["error_type"] == "positive_false_reject" else 1,
                row["split"],
                row["id"],
            )
        )
        reject_counts[spec.name] = len(rejects)
        reject_path = output_dir / f"reject_samples_{spec.name}.csv"
        write_csv(reject_path, rejects, AUDIT_FIELDS)
        outputs[f"reject_samples_{spec.name}"] = str(reject_path)
        metric_failures = [row for row in audits if row["error"] == "True"]
        metric_failures.sort(
            key=lambda row: (
                row["split"],
                row["error_type"],
                row["id"],
            )
        )
        metric_failure_path = output_dir / f"metric_failures_{spec.name}.csv"
        write_csv(metric_failure_path, metric_failures, AUDIT_FIELDS)
        outputs[f"metric_failures_{spec.name}"] = str(metric_failure_path)

    common_rows = build_common_errors(profile_audits)
    common_path = output_dir / "common_error_samples.csv"
    common_fields = [
        "id",
        "split",
        "error_type",
        "profiles_failed",
        "profiles_passed",
        "label",
        "baseline_profile",
        "baseline_content",
        "candidate_profile",
        "candidate_content",
        "baseline_reason",
        "candidate_reason",
        "speaker_score",
        "segment_mean_score",
        "f0_similarity",
        "hnr_similarity",
        "noise_floor_flag",
        "audio_path",
        "kws_audio_path",
    ]
    write_csv(common_path, common_rows, common_fields)
    outputs["common_error_samples"] = str(common_path)

    listen_rows = build_listen_review(common_rows, args.listen_limit)
    listen_path = output_dir / "listen_review_samples.csv"
    write_csv(
        listen_path,
        listen_rows,
        ["review_priority", "review_reason", *common_fields],
    )
    outputs["listen_review_samples"] = str(listen_path)

    summary_payload = {
        "profiles": profile_metrics_map,
        "reject_counts": reject_counts,
        "common_error_rows": len(common_rows),
        "listen_review_rows": len(listen_rows),
        "outputs": outputs,
    }
    summary_json_path = Path(args.summary_json)
    summary_json_path.parent.mkdir(parents=True, exist_ok=True)
    summary_json_path.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    outputs["summary_json"] = str(summary_json_path)

    render_summary_clean(args.summary, profile_metrics_map, reject_counts, common_rows, listen_rows, outputs)
    print(json.dumps(summary_payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
