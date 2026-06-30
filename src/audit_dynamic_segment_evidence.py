from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import defaultdict
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .audio import read_wav_mono
from .data import read_jsonl
from .data import resolve_audio_path
from .segment_evidence import detect_speech_segments
from .segment_evidence import select_longest_segments


DEFAULT_DATASETS = [
    (
        "full_a_pos",
        "datasetA/pos.jsonl",
        "datasetA",
        "outputs/v17_route_shadow_full_a.csv",
    ),
    (
        "full_a_neg",
        "datasetA/neg_new.jsonl",
        "datasetA",
        "outputs/v17_route_shadow_full_a.csv",
    ),
    (
        "locked_stress_pos",
        "outputs/stress_eval_pos_locked_b.jsonl",
        ".",
        "outputs/v17_route_shadow_locked_b.csv",
    ),
    (
        "locked_stress_neg",
        "outputs/stress_eval_neg_locked_b.jsonl",
        ".",
        "outputs/v17_route_shadow_locked_b.csv",
    ),
]


@dataclass(frozen=True)
class SegmentAuditParams:
    frame_ms: float = 25.0
    hop_ms: float = 10.0
    min_rms: float = 0.001
    threshold_ratio: float = 1.8
    min_segment_s: float = 0.18
    merge_gap_s: float = 0.25
    pad_s: float = 0.12
    baseline_max_segments: int = 8
    short_audio_s: float = 3.0
    long_audio_s: float = 6.0
    fastpath_window_scale: float = 0.5
    short_audio_window_scale: float = 0.75
    long_audio_top_k: int = 3
    normalpath_top_k: int = 4
    hardpath_full: bool = True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit V18 dynamic segment evidence window-count opportunities without scoring segments "
            "or changing inference output."
        )
    )
    parser.add_argument(
        "--dataset",
        action="append",
        default=None,
        help="Dataset spec NAME,MANIFEST_JSONL,DATA_ROOT,ROUTE_CSV. Defaults cover full A and locked stress.",
    )
    parser.add_argument("--output-csv", default="outputs/v18_segment_window_audit.csv")
    parser.add_argument("--summary-json", default="outputs/v18_dynamic_segment_evidence_summary.json")
    parser.add_argument("--report-md", default="docs/v18_dynamic_segment_evidence_results.md")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--frame-ms", type=float, default=25.0)
    parser.add_argument("--hop-ms", type=float, default=10.0)
    parser.add_argument("--min-rms", type=float, default=0.001)
    parser.add_argument("--threshold-ratio", type=float, default=1.8)
    parser.add_argument("--min-segment-s", type=float, default=0.18)
    parser.add_argument("--merge-gap-s", type=float, default=0.25)
    parser.add_argument("--pad-s", type=float, default=0.12)
    parser.add_argument("--baseline-max-segments", type=int, default=8)
    parser.add_argument("--short-audio-s", type=float, default=3.0)
    parser.add_argument("--long-audio-s", type=float, default=6.0)
    parser.add_argument("--fastpath-window-scale", type=float, default=0.5)
    parser.add_argument("--short-audio-window-scale", type=float, default=0.75)
    parser.add_argument("--long-audio-top-k", type=int, default=3)
    parser.add_argument("--normalpath-top-k", type=int, default=4)
    parser.add_argument("--hardpath-full", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-report-rows", type=int, default=16)
    return parser.parse_args()


def params_from_args(args: argparse.Namespace) -> SegmentAuditParams:
    return SegmentAuditParams(
        frame_ms=args.frame_ms,
        hop_ms=args.hop_ms,
        min_rms=args.min_rms,
        threshold_ratio=args.threshold_ratio,
        min_segment_s=args.min_segment_s,
        merge_gap_s=args.merge_gap_s,
        pad_s=args.pad_s,
        baseline_max_segments=args.baseline_max_segments,
        short_audio_s=args.short_audio_s,
        long_audio_s=args.long_audio_s,
        fastpath_window_scale=args.fastpath_window_scale,
        short_audio_window_scale=args.short_audio_window_scale,
        long_audio_top_k=args.long_audio_top_k,
        normalpath_top_k=args.normalpath_top_k,
        hardpath_full=args.hardpath_full,
    )


def parse_dataset_specs(values: list[str] | None) -> list[tuple[str, str, str, str]]:
    if not values:
        return DEFAULT_DATASETS
    specs: list[tuple[str, str, str, str]] = []
    for value in values:
        parts = [item.strip() for item in value.split(",")]
        if len(parts) != 4:
            raise ValueError(f"--dataset must be NAME,MANIFEST_JSONL,DATA_ROOT,ROUTE_CSV, got: {value}")
        specs.append((parts[0], parts[1], parts[2], parts[3]))
    return specs


def norm_key(value: str | Path | None) -> str:
    text = str(value or "").strip().replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    return text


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


def load_route_map(route_csv: str | Path) -> dict[str, dict[str, str]]:
    route_map: dict[str, dict[str, str]] = {}
    for row in read_csv(route_csv):
        key = norm_key(row.get("id"))
        if key:
            route_map[key] = row
    return route_map


def lookup_route(
    route_map: dict[str, dict[str, str]],
    submit_id: str,
    cmd_path: Path,
    data_root: str | Path,
    sample_cmd_audio: Path,
) -> tuple[dict[str, str], str]:
    candidates = [
        submit_id,
        sample_cmd_audio.as_posix(),
        norm_key(cmd_path),
    ]
    try:
        candidates.append(cmd_path.resolve().relative_to(Path.cwd().resolve()).as_posix())
    except ValueError:
        pass
    try:
        candidates.append(cmd_path.resolve().relative_to(Path(data_root).resolve()).as_posix())
    except ValueError:
        pass
    for candidate in candidates:
        key = norm_key(candidate)
        if key in route_map:
            return route_map[key], key
    return {}, ""


def _scaled_calls(baseline_calls: int, scale: float) -> int:
    if baseline_calls <= 0:
        return 0
    return max(1, min(baseline_calls, int(math.ceil(baseline_calls * scale))))


def plan_metric_safe_calls(
    route_tag: str,
    baseline_calls: int,
    duration_s: float,
    route_missing: bool,
    params: SegmentAuditParams,
) -> tuple[int, str]:
    if baseline_calls <= 0:
        return 0, "no_detected_segment_or_fallback"
    if route_missing:
        return baseline_calls, "full_missing_route"
    if params.hardpath_full and route_tag == "HardPath":
        return baseline_calls, "full_hardpath"
    if duration_s <= params.short_audio_s:
        return _scaled_calls(baseline_calls, params.short_audio_window_scale), "short_audio_scaled"
    if duration_s >= params.long_audio_s:
        return min(baseline_calls, params.long_audio_top_k), "long_audio_topk"
    if route_tag == "FastPath":
        return _scaled_calls(baseline_calls, params.fastpath_window_scale), "fastpath_scaled"
    return min(baseline_calls, params.normalpath_top_k), "normalpath_topk"


def audit_dataset(
    name: str,
    manifest_jsonl: str,
    data_root: str,
    route_csv: str,
    params: SegmentAuditParams,
    limit: int | None,
) -> list[dict[str, Any]]:
    route_map = load_route_map(route_csv)
    rows: list[dict[str, Any]] = []
    samples = read_jsonl(manifest_jsonl, data_root, limit=limit)
    for sample in samples:
        started = time.perf_counter()
        cmd_path = resolve_audio_path(data_root, sample.cmd_audio)
        route_row, route_match_key = lookup_route(route_map, sample.submit_id, cmd_path, data_root, sample.cmd_audio)
        route_tag = route_row.get("route_tag") or "unknown"
        difficulty = route_row.get("difficulty_bucket") or "unknown"
        missing_route = not bool(route_row)
        audio, sample_rate = read_wav_mono(cmd_path)
        duration_s = float(audio.size / sample_rate) if sample_rate > 0 else 0.0
        detected_segments = detect_speech_segments(
            audio=audio,
            sample_rate=sample_rate,
            frame_ms=params.frame_ms,
            hop_ms=params.hop_ms,
            min_rms=params.min_rms,
            threshold_ratio=params.threshold_ratio,
            min_segment_s=params.min_segment_s,
            merge_gap_s=params.merge_gap_s,
            pad_s=params.pad_s,
        )
        baseline_segments = select_longest_segments(detected_segments, params.baseline_max_segments)
        baseline_calls = len(baseline_segments)
        metric_safe_calls, plan_reason = plan_metric_safe_calls(
            route_tag=route_tag,
            baseline_calls=baseline_calls,
            duration_s=duration_s,
            route_missing=missing_route,
            params=params,
        )
        # Offline detection cannot prove that a reduced window set preserves segment_mean/max/top2.
        # Exact-output mode is therefore a no-op until an online equality run proves otherwise.
        exact_calls = baseline_calls
        rows.append(
            {
                "dataset": name,
                "id": sample.submit_id,
                "cmd_audio_path": str(cmd_path),
                "route_match_key": route_match_key,
                "route_missing": missing_route,
                "route_tag": route_tag,
                "difficulty_bucket": difficulty,
                "label_present": sample.label is not None,
                "duration_s": duration_s,
                "sample_rate": sample_rate,
                "detected_segment_count": len(detected_segments),
                "baseline_max_segments": params.baseline_max_segments,
                "baseline_score_calls": baseline_calls,
                "exact_candidate_score_calls": exact_calls,
                "exact_candidate_saved_calls": baseline_calls - exact_calls,
                "metric_safe_score_calls": metric_safe_calls,
                "metric_safe_saved_calls": baseline_calls - metric_safe_calls,
                "metric_safe_plan_reason": plan_reason,
                "metric_safe_changes_segment_features": metric_safe_calls < baseline_calls,
                "audit_ms": (time.perf_counter() - started) * 1000.0,
            }
        )
    return rows


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    baseline_calls = sum(int(row["baseline_score_calls"]) for row in rows)
    exact_calls = sum(int(row["exact_candidate_score_calls"]) for row in rows)
    metric_calls = sum(int(row["metric_safe_score_calls"]) for row in rows)
    changed_rows = sum(1 for row in rows if row["metric_safe_changes_segment_features"])
    missing_route_rows = sum(1 for row in rows if row["route_missing"])
    return {
        "rows": len(rows),
        "baseline_score_calls": baseline_calls,
        "exact_candidate_score_calls": exact_calls,
        "exact_candidate_saved_calls": baseline_calls - exact_calls,
        "exact_candidate_saved_rate": ((baseline_calls - exact_calls) / baseline_calls) if baseline_calls else 0.0,
        "metric_safe_score_calls": metric_calls,
        "metric_safe_saved_calls": baseline_calls - metric_calls,
        "metric_safe_saved_rate": ((baseline_calls - metric_calls) / baseline_calls) if baseline_calls else 0.0,
        "metric_safe_changed_rows": changed_rows,
        "metric_safe_changed_rate": changed_rows / len(rows) if rows else 0.0,
        "route_missing_rows": missing_route_rows,
        "route_missing_rate": missing_route_rows / len(rows) if rows else 0.0,
        "audit_avg_ms": (sum(float(row["audit_ms"]) for row in rows) / len(rows)) if rows else 0.0,
    }


def group_summary(rows: list[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get(key) or "unknown")].append(row)
    return {
        name: summarize_rows(group_rows)
        for name, group_rows in sorted(grouped.items(), key=lambda item: item[0])
    }


def fmt(value: Any, digits: int = 4) -> str:
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_group_table(summary: dict[str, dict[str, Any]], max_rows: int) -> list[str]:
    lines = [
        "| Bucket | Rows | Baseline calls | Exact saved | Metric-safe calls | Metric-safe saved | Changed rows | Missing route |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    ordered = sorted(summary.items(), key=lambda item: int(item[1].get("rows") or 0), reverse=True)
    for name, item in ordered[:max_rows]:
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{name}`",
                    str(item["rows"]),
                    str(item["baseline_score_calls"]),
                    f"{item['exact_candidate_saved_calls']} ({fmt(item['exact_candidate_saved_rate'])})",
                    str(item["metric_safe_score_calls"]),
                    f"{item['metric_safe_saved_calls']} ({fmt(item['metric_safe_saved_rate'])})",
                    f"{item['metric_safe_changed_rows']} ({fmt(item['metric_safe_changed_rate'])})",
                    f"{item['route_missing_rows']} ({fmt(item['route_missing_rate'])})",
                ]
            )
            + " |"
        )
    return lines


def render_report(summary: dict[str, Any], max_rows: int) -> str:
    overall = summary["overall"]
    lines = [
        "# XH-202615 V18 Dynamic Segment Evidence Audit",
        "",
        "本文档记录 V18a segment evidence 自适应计算的离线窗口审计。该阶段只统计候选窗口数量，不调用 speaker 模型打分，不生成或修改提交 JSON，也不接入 `run_final.ps1` 默认 profile。",
        "",
        "## 1. FAQ 与边界",
        "",
        "- A 集用于开发和调参；最终仍看 B 集、脚本核查和效率。",
        "- CER/RR 权重最高，效率占 20%；因此 V18 目标是减少无效 segment evidence 计算，但不能牺牲 CER/RR。",
        "- 提交 JSON 不需要也不应增加 RR、内存、runtime 或本地标签字段。",
        "- 唤醒音频只作为目标说话人/相似度条件，不执行识别统计。",
        "- 当前默认提交仍是 `v5_post_block`，本报告不改变最终提交 profile。",
        "",
        "## 2. 参数",
        "",
        "```json",
        json.dumps(summary["params"], ensure_ascii=False, indent=2),
        "```",
        "",
        "## 3. 总体窗口审计",
        "",
        "| Rows | Baseline calls | Exact saved | Metric-safe calls | Metric-safe saved | Changed rows | Missing route |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        "| "
        + " | ".join(
            [
                str(overall["rows"]),
                str(overall["baseline_score_calls"]),
                f"{overall['exact_candidate_saved_calls']} ({fmt(overall['exact_candidate_saved_rate'])})",
                str(overall["metric_safe_score_calls"]),
                f"{overall['metric_safe_saved_calls']} ({fmt(overall['metric_safe_saved_rate'])})",
                f"{overall['metric_safe_changed_rows']} ({fmt(overall['metric_safe_changed_rate'])})",
                f"{overall['route_missing_rows']} ({fmt(overall['route_missing_rate'])})",
            ]
        )
        + " |",
        "",
        "解释：",
        "",
        "- `exact` 当前是 no-op，因为离线删窗口无法证明 `segment_mean_score/segment_max_score/top2` 与原始全量计算逐条一致。",
        "- `metric-safe` 是候选节省空间：它会改变部分样本的 segment 特征，只能在后续 online full A + locked stress 复跑后决定是否晋级。",
        "- 如果 `metric-safe` 窗口节省率很低，则不应进入 online wiring；这会把风险转移到 CER/RR，却无法兑现 FAQ 中效率占比的实际收益。",
        "",
        "## 4. By Dataset",
        "",
    ]
    lines.extend(render_group_table(summary["by_dataset"], max_rows))
    lines.extend(["", "## 5. By Route", ""])
    lines.extend(render_group_table(summary["by_route_tag"], max_rows))
    lines.extend(["", "## 6. By Difficulty", ""])
    lines.extend(render_group_table(summary["by_difficulty_bucket"], max_rows))
    lines.extend(["", "## 7. By Plan Reason", ""])
    lines.extend(render_group_table(summary["by_metric_safe_plan_reason"], max_rows))
    lines.extend(
        [
            "",
            "## 8. 判定",
            "",
            f"- 当前判定：`{summary['verdict']}`。",
            f"- metric-safe 窗口节省率：`{fmt(overall['metric_safe_saved_rate'])}`。",
            "- 可以继续推进 V18b，但必须先新增 pre-segment router 或 online research profile，不能直接复用含 `segment_mean_score` 的 V17 完整 route 做真实推理路由。",
            "- 若节省率低于 `5%`，建议不做 V18b online wiring，改攻 ASR 调用、speaker score 批处理/缓存或 HardPath 声学增强。",
            "- 若未来重启 V18b，验收必须包含 full A 与 locked stress 的逐条输出对比、CER/RR、segment evidence calls、duration、RTF、CUDA/RSS 内存。",
            "",
            "## 9. 下一步",
            "",
            "1. 新增 pre-segment route：只允许使用 `speaker_score`、音频时长、SNR、speech ratio、flatness、F0/HNR proxy、ASR 前可得字段。",
            "2. 在 `src/infer.py` 增加 research-only `--dynamic-segment-mode metric_safe`，默认仍为 `off`。",
            "3. 对 V18b 跑小样本 smoke，再跑 full A + locked stress；若 CER/RR 任一退化或效率收益不可测，继续保持 research-only。",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    params = params_from_args(args)
    specs = parse_dataset_specs(args.dataset)
    all_rows: list[dict[str, Any]] = []
    dataset_status: list[dict[str, Any]] = []
    for name, manifest_jsonl, data_root, route_csv in specs:
        if not Path(manifest_jsonl).exists() or not Path(route_csv).exists():
            dataset_status.append(
                {
                    "name": name,
                    "manifest_jsonl": manifest_jsonl,
                    "route_csv": route_csv,
                    "exists": False,
                }
            )
            continue
        rows = audit_dataset(name, manifest_jsonl, data_root, route_csv, params, args.limit)
        all_rows.extend(rows)
        dataset_status.append(
            {
                "name": name,
                "manifest_jsonl": manifest_jsonl,
                "data_root": data_root,
                "route_csv": route_csv,
                "exists": True,
                "rows": len(rows),
            }
        )
    overall = summarize_rows(all_rows)
    if overall["metric_safe_saved_rate"] < 0.05:
        verdict = "audit_passed_but_do_not_promote_window_pruning_negligible_savings"
    else:
        verdict = "audit_passed_metric_safe_candidate_requires_online_validation"
    summary = {
        "schema_version": 1,
        "profile": "v18_dynamic_segment_evidence_audit",
        "status": "audit_only_not_default",
        "default_profile_unchanged": "v5_post_block",
        "params": asdict(params),
        "datasets": dataset_status,
        "overall": overall,
        "by_dataset": group_summary(all_rows, "dataset"),
        "by_route_tag": group_summary(all_rows, "route_tag"),
        "by_difficulty_bucket": group_summary(all_rows, "difficulty_bucket"),
        "by_metric_safe_plan_reason": group_summary(all_rows, "metric_safe_plan_reason"),
        "output_csv": args.output_csv,
        "report_md": args.report_md,
        "verdict": verdict,
        "notes": [
            "No speaker model segment scoring is performed by this audit.",
            "Exact-output mode remains no-op until online equality validation proves reduced windows are equivalent.",
            "Metric-safe candidate changes segment features and requires full metric validation before promotion.",
        ],
    }
    write_csv(args.output_csv, all_rows)
    summary_path = Path(args.summary_json)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report_path = Path(args.report_md)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_report(summary, args.max_report_rows), encoding="utf-8")
    print(f"wrote: {args.output_csv}")
    print(f"wrote: {args.summary_json}")
    print(f"wrote: {args.report_md}")
    print(json.dumps(summary["overall"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
