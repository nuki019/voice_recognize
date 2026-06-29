from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


DEFAULT_RUNS = [
    ("full_a_v14_pos", "outputs/v14_full_a_pos_runtime.json"),
    ("full_a_v14_neg", "outputs/v14_full_a_neg_runtime.json"),
    ("v14_smoke_final", "outputs/v14_domain_correction_smoke_final_runtime.json"),
    ("full_a_v5_pos", "outputs/run_final_v5_full_pos_runtime.json"),
    ("full_a_v5_neg", "outputs/run_final_v5_full_neg_runtime.json"),
    ("locked_b_v2_pos", "outputs/stress_eval_pos_locked_b_v2_runtime.json"),
    ("locked_b_v2_neg", "outputs/stress_eval_neg_locked_b_v2_runtime.json"),
    ("locked_b_v42_pos", "outputs/stress_eval_pos_locked_b_v42_runtime.json"),
    ("locked_b_v42_neg", "outputs/stress_eval_neg_locked_b_v42_runtime.json"),
    ("locked_b_v5_pos", "outputs/stress_eval_pos_locked_b_v5_post_block_runtime.json"),
    ("locked_b_v5_neg_rerun", "outputs/stress_eval_neg_locked_b_v5_post_block_rerun1_runtime.json"),
    ("stress_20x20_v42_pos", "outputs/stress_eval_pos_20x20_v42_runtime.json"),
    ("stress_20x20_v42_neg", "outputs/stress_eval_neg_20x20_v42_runtime.json"),
    ("stress_20x20_soft_default_pos", "outputs/stress_eval_pos_20x20_soft_default_runtime.json"),
    ("stress_20x20_soft_default_neg", "outputs/stress_eval_neg_20x20_soft_default_runtime.json"),
    ("stress_20x20_soft_strict_pos", "outputs/stress_eval_pos_20x20_soft_strict_runtime.json"),
    ("stress_20x20_soft_strict_neg", "outputs/stress_eval_neg_20x20_soft_strict_runtime.json"),
    ("v14_cpu_fallback_smoke", "outputs/v14_cpu_fallback_smoke_runtime.json"),
    ("v14_stage_timing_smoke", "outputs/v14_stage_timing_smoke_runtime.json"),
    ("locked_v5_warm_pos", "outputs/v15_online_eval_locked_v5_pos_warm_runtime.json"),
    ("locked_v5_warm_neg", "outputs/v15_online_eval_locked_v5_neg_warm_runtime.json"),
    ("locked_v16_cache_pos", "outputs/v16_cache_locked_pos_runtime.json"),
    ("locked_v16_cache_neg", "outputs/v16_cache_locked_neg_runtime.json"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit existing runtime reports without changing inference outputs.")
    parser.add_argument("--output-csv", default="outputs/v10_runtime_audit.csv")
    parser.add_argument("--summary-output", default="outputs/v10_runtime_audit_summary.json")
    parser.add_argument("--report-md", default="docs/v10_runtime_stage_timing_audit.md")
    parser.add_argument(
        "--run",
        action="append",
        default=None,
        help="Optional NAME=PATH runtime report entry. Defaults to known repository reports.",
    )
    return parser.parse_args()


def read_json(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object.")
    return payload


def parse_runs(values: list[str] | None) -> list[tuple[str, str]]:
    if not values:
        return DEFAULT_RUNS
    output: list[tuple[str, str]] = []
    for value in values:
        if "=" not in value:
            raise ValueError(f"--run must be NAME=PATH, got: {value}")
        name, path = value.split("=", 1)
        output.append((name.strip(), path.strip()))
    return output


def entry(name: str, path: str) -> dict[str, Any]:
    runtime = read_json(path)
    rows = int(runtime.get("rows") or 0)
    asr_calls = int(runtime.get("asr_calls") or 0)
    segment_calls = int(runtime.get("segment_evidence_calls") or 0)
    duration_s = float(runtime.get("duration_s") or 0.0)
    total_audio_s = float(runtime.get("total_cmd_audio_s") or 0.0)
    stage_seconds = runtime.get("stage_seconds") if isinstance(runtime.get("stage_seconds"), dict) else {}
    stage_percent = (
        runtime.get("stage_percent_of_duration")
        if isinstance(runtime.get("stage_percent_of_duration"), dict)
        else {}
    )
    stage_average = runtime.get("stage_average_s") if isinstance(runtime.get("stage_average_s"), dict) else {}
    row = {
        "name": name,
        "path": path,
        "exists": True,
        "rows": rows,
        "positive_rows": int(runtime.get("positive_rows") or 0),
        "negative_rows": int(runtime.get("negative_rows") or 0),
        "final_cer": runtime.get("final_cer"),
        "rr": runtime.get("rr"),
        "duration_s": duration_s,
        "average_latency_s": runtime.get("average_latency_s"),
        "rtf": runtime.get("rtf"),
        "total_cmd_audio_s": total_audio_s,
        "asr_calls": asr_calls,
        "asr_skipped": int(runtime.get("asr_skipped") or 0),
        "duration_cache_hits": int(runtime.get("duration_cache_hits") or 0),
        "duration_cache_misses": int(runtime.get("duration_cache_misses") or 0),
        "duration_cache_size": int(runtime.get("duration_cache_size") or 0),
        "audio_quality_cache_hits": int(runtime.get("audio_quality_cache_hits") or 0),
        "audio_quality_cache_misses": int(runtime.get("audio_quality_cache_misses") or 0),
        "audio_quality_cache_size": int(runtime.get("audio_quality_cache_size") or 0),
        "asr_call_rate": asr_calls / max(rows, 1),
        "segment_evidence_calls": segment_calls,
        "segment_evidence_trigger_rate": runtime.get("segment_evidence_trigger_rate"),
        "segment_evidence_call_rate": segment_calls / max(rows, 1),
        "enhancer_backend": runtime.get("enhancer_backend"),
        "enhancer_calls": int(runtime.get("enhancer_calls") or 0),
        "enhancer_trigger_rate": runtime.get("enhancer_trigger_rate"),
        "post_asr_blocked": int(runtime.get("post_asr_blocked") or 0),
        "post_asr_block_rule": runtime.get("post_asr_block_rule"),
        "cuda_peak_allocated_mb": runtime.get("cuda_peak_allocated_mb"),
        "cuda_peak_reserved_mb": runtime.get("cuda_peak_reserved_mb"),
        "process_rss_mb": runtime.get("process_rss_mb"),
        "speaker_backend": runtime.get("speaker_backend"),
        "decision_policy": runtime.get("decision_policy"),
        "seconds_per_asr_call": duration_s / max(asr_calls, 1),
        "seconds_per_segment_call": duration_s / max(segment_calls, 1),
        "speed_audio_x": total_audio_s / duration_s if duration_s > 0 else None,
        "stage_timing_schema_version": runtime.get("stage_timing_schema_version"),
        "stage_total_s": runtime.get("stage_total_s"),
        "stage_unattributed_s": runtime.get("stage_unattributed_s"),
    }
    for key in [
        "audio_duration_probe",
        "speaker_score",
        "audio_quality",
        "segment_evidence",
        "enhancer",
        "asr",
        "post_asr_processing",
    ]:
        row[f"stage_{key}_s"] = stage_seconds.get(key)
        row[f"stage_{key}_pct"] = stage_percent.get(key)
    for key, value in stage_average.items():
        row[f"stage_avg_{key}"] = value
    return row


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


def find_row(rows: list[dict[str, Any]], name: str) -> dict[str, Any] | None:
    return next((row for row in rows if row.get("name") == name), None)


def pair_summary(rows: list[dict[str, Any]], prefix: str, left: str, right: str) -> dict[str, Any]:
    left_row = find_row(rows, left)
    right_row = find_row(rows, right)
    if not left_row or not right_row:
        return {f"{prefix}_available": False}
    left_duration = float(left_row["duration_s"])
    right_duration = float(right_row["duration_s"])
    return {
        f"{prefix}_available": True,
        f"{prefix}_left": left,
        f"{prefix}_right": right,
        f"{prefix}_left_duration_s": left_duration,
        f"{prefix}_right_duration_s": right_duration,
        f"{prefix}_duration_delta_s": right_duration - left_duration,
        f"{prefix}_duration_ratio_right_over_left": right_duration / max(left_duration, 1e-9),
        f"{prefix}_left_rtf": left_row.get("rtf"),
        f"{prefix}_right_rtf": right_row.get("rtf"),
        f"{prefix}_left_cuda_peak_allocated_mb": left_row.get("cuda_peak_allocated_mb"),
        f"{prefix}_right_cuda_peak_allocated_mb": right_row.get("cuda_peak_allocated_mb"),
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    available = [row for row in rows if row.get("exists")]
    full_a_v14_pos = find_row(available, "full_a_v14_pos")
    full_a_v14_neg = find_row(available, "full_a_v14_neg")
    full_a_v5_pos = find_row(available, "full_a_v5_pos")
    full_a_v5_neg = find_row(available, "full_a_v5_neg")
    locked_v5_pos = find_row(available, "locked_b_v5_pos")
    locked_v5_neg = find_row(available, "locked_b_v5_neg_rerun")
    full_a_v5_total = None
    if full_a_v5_pos and full_a_v5_neg:
        full_a_v5_total = float(full_a_v5_pos["duration_s"]) + float(full_a_v5_neg["duration_s"])
    full_a_v14_total = None
    if full_a_v14_pos and full_a_v14_neg:
        full_a_v14_total = float(full_a_v14_pos["duration_s"]) + float(full_a_v14_neg["duration_s"])
    locked_v5_total = None
    if locked_v5_pos and locked_v5_neg:
        locked_v5_total = float(locked_v5_pos["duration_s"]) + float(locked_v5_neg["duration_s"])

    max_cuda = max(
        (float(row["cuda_peak_allocated_mb"]) for row in available if row.get("cuda_peak_allocated_mb") is not None),
        default=0.0,
    )
    summary: dict[str, Any] = {
        "schema_version": 1,
        "profile": "v10_runtime_audit",
        "status": "offline_audit_not_default",
        "default_recommended": False,
        "runs_loaded": len(available),
        "full_a_v14_total_duration_s": full_a_v14_total,
        "full_a_v5_total_duration_s": full_a_v5_total,
        "locked_b_v5_validated_total_duration_s": locked_v5_total,
        "max_cuda_peak_allocated_mb": max_cuda,
        "segment_evidence_full_trigger_runs": [
            row["name"]
            for row in available
            if float(row.get("segment_evidence_call_rate") or 0.0) >= 0.999
        ],
        "enhancer_runs": [
            row["name"]
            for row in available
            if str(row.get("enhancer_backend") or "none").lower() not in {"none", "noop", ""}
        ],
        "stage_timing_runs": [
            row["name"]
            for row in available
            if row.get("stage_timing_schema_version") is not None
        ],
        "stage_timing_top_components": stage_timing_top_components(available),
        "comparisons": {
            **pair_summary(available, "locked_v42_to_v5_pos", "locked_b_v42_pos", "locked_b_v5_pos"),
            **pair_summary(available, "locked_v42_to_v5_neg", "locked_b_v42_neg", "locked_b_v5_neg_rerun"),
            **pair_summary(available, "full_a_v5_to_v14_pos", "full_a_v5_pos", "full_a_v14_pos"),
            **pair_summary(available, "full_a_v5_to_v14_neg", "full_a_v5_neg", "full_a_v14_neg"),
            **pair_summary(available, "soft_default_vs_v42_pos", "stress_20x20_v42_pos", "stress_20x20_soft_default_pos"),
            **pair_summary(available, "soft_default_vs_v42_neg", "stress_20x20_v42_neg", "stress_20x20_soft_default_neg"),
            **pair_summary(available, "locked_v5_warm_to_v16_cache_pos", "locked_v5_warm_pos", "locked_v16_cache_pos"),
            **pair_summary(available, "locked_v5_warm_to_v16_cache_neg", "locked_v5_warm_neg", "locked_v16_cache_neg"),
        },
        "recommendations": [
            "Keep v5_post_block as default; do not use ONNX/TensorRT/FP16 without full metric reruns.",
            "The safest V10 work is reporting, caching, and submission reproducibility; avoid numeric-changing acceleration before final submission.",
            "Segment evidence currently runs on every sample for V4.2/V5; skipping it could change V5 post-block behavior and requires a full paired validation.",
            "Soft gate/enhancer runs add complexity without enough quality gain; do not optimize or enable them as default.",
        ],
    }
    return summary


def fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def stage_timing_top_components(rows: list[dict[str, Any]], limit: int = 20) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    components = [
        "audio_duration_probe",
        "speaker_score",
        "audio_quality",
        "segment_evidence",
        "enhancer",
        "asr",
        "post_asr_processing",
    ]
    for row in rows:
        if row.get("stage_timing_schema_version") is None:
            continue
        for component in components:
            seconds = row.get(f"stage_{component}_s")
            if seconds is None:
                continue
            items.append(
                {
                    "run": row["name"],
                    "component": component,
                    "seconds": seconds,
                    "percent_of_duration": row.get(f"stage_{component}_pct"),
                }
            )
    items.sort(key=lambda item: float(item.get("seconds") or 0.0), reverse=True)
    return items[:limit]


def render_report(rows: list[dict[str, Any]], summary: dict[str, Any]) -> str:
    lines = [
        "# XH-202615 V10 Runtime Audit 效率审计报告",
        "",
        "本文档汇总已有 runtime report，不运行模型、不修改推理策略。阶段耗时字段只用于定位瓶颈，不参与 CER/RR 决策。",
        "",
        "## 结论",
        "",
        "- 默认提交仍保持 `run_final.ps1 -Profile v5_post_block`。",
        "- ONNX/TensorRT/FP16、跳过 segment evidence 仍属于数值型优化，必须 full A + locked stress 复跑后才能考虑。",
        "- 新版 runtime report 若包含 `stage_seconds`，本审计会展开 ASR、speaker score、segment evidence 等阶段耗时，便于后续判断优化优先级。",
        "- 若 runtime report 包含 V16 cache 字段，本审计会显示 cache hit/miss；cache 命中只说明重复特征复用，不代表端到端显著加速。",
        "",
        "## 运行概览",
        "",
        "| run | rows | duration | rtf | asr calls | segment calls | cache hits | cuda peak | stage timing |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        if not row.get("exists"):
            lines.append(f"| `{row['name']}` |  | missing |  |  |  |  | no |")
            continue
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{row['name']}`",
                    str(row.get("rows", "")),
                    f"{fmt(row.get('duration_s'), 3)}s",
                    fmt(row.get("rtf"), 4),
                    str(row.get("asr_calls", "")),
                    str(row.get("segment_evidence_calls", "")),
                    str(
                        int(row.get("duration_cache_hits") or 0)
                        + int(row.get("audio_quality_cache_hits") or 0)
                    ),
                    fmt(row.get("cuda_peak_allocated_mb"), 3),
                    "yes" if row.get("stage_timing_schema_version") is not None else "no",
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## 阶段耗时 Top 组件",
            "",
            "| run | component | seconds | percent of duration |",
            "| --- | --- | ---: | ---: |",
        ]
    )
    top_components = summary.get("stage_timing_top_components", [])
    if top_components:
        for item in top_components:
            lines.append(
                "| "
                + " | ".join(
                    [
                        f"`{item['run']}`",
                        f"`{item['component']}`",
                        f"{fmt(item.get('seconds'), 6)}s",
                        fmt(item.get("percent_of_duration"), 4),
                    ]
                )
                + " |"
            )
    else:
        lines.append("|  | 当前输入 runtime 未包含阶段耗时字段 |  |  |")

    lines.extend(
        [
            "",
            "## V16 Cache 对照",
            "",
            "| pair | left duration | right duration | delta | left rtf | right rtf |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    comparisons = summary.get("comparisons", {})
    for prefix in ["locked_v5_warm_to_v16_cache_pos", "locked_v5_warm_to_v16_cache_neg"]:
        if comparisons.get(f"{prefix}_available"):
            lines.append(
                "| "
                + " | ".join(
                    [
                        f"`{prefix}`",
                        f"{fmt(comparisons.get(f'{prefix}_left_duration_s'), 3)}s",
                        f"{fmt(comparisons.get(f'{prefix}_right_duration_s'), 3)}s",
                        f"{fmt(comparisons.get(f'{prefix}_duration_delta_s'), 3)}s",
                        fmt(comparisons.get(f"{prefix}_left_rtf"), 6),
                        fmt(comparisons.get(f"{prefix}_right_rtf"), 6),
                    ]
                )
                + " |"
            )
    if not any(comparisons.get(f"{prefix}_available") for prefix in ["locked_v5_warm_to_v16_cache_pos", "locked_v5_warm_to_v16_cache_neg"]):
        lines.append("|  |  |  |  |  |  |")

    lines.extend(
        [
            "",
            "## 当前决策",
            "",
            "```text",
            "runtime audit: keep",
            "default profile: keep v5_post_block",
            "stage timing: audit-only, not a decision feature",
            "numeric-changing acceleration: still blocked until paired full-A and locked-stress validation",
            "```",
            "",
            "## 输出产物",
            "",
            "```text",
            f"{summary.get('output_csv', 'outputs/v10_runtime_audit.csv')}",
            f"{summary.get('summary_output', 'outputs/v10_runtime_audit_summary.json')}",
            f"{summary.get('report_md', 'docs/v10_runtime_stage_timing_audit.md')}",
            "```",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    rows: list[dict[str, Any]] = []
    for name, path in parse_runs(args.run):
        if not Path(path).exists():
            rows.append({"name": name, "path": path, "exists": False})
            continue
        rows.append(entry(name, path))
    write_csv(args.output_csv, rows)
    summary = summarize(rows)
    summary["output_csv"] = args.output_csv
    summary["summary_output"] = args.summary_output
    summary["report_md"] = args.report_md
    summary["missing_runs"] = [row for row in rows if not row.get("exists")]
    output = Path(args.summary_output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = Path(args.report_md)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(render_report(rows, summary), encoding="utf-8")
    print(f"wrote: {args.output_csv}")
    print(f"wrote: {args.summary_output}")
    print(f"wrote: {args.report_md}")
    print(
        json.dumps(
            {
                k: summary[k]
                for k in [
                    "runs_loaded",
                    "full_a_v14_total_duration_s",
                    "full_a_v5_total_duration_s",
                    "locked_b_v5_validated_total_duration_s",
                    "max_cuda_peak_allocated_mb",
                ]
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
