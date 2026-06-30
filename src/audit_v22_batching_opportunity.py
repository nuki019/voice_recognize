from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


DEFAULT_RUNS = [
    ("full_a_pos", "full_a", "outputs/run_final_v5_full_pos_runtime.json"),
    ("full_a_neg", "full_a", "outputs/run_final_v5_full_neg_runtime.json"),
    ("locked_v16_pos", "locked_stress", "outputs/v16_cache_locked_pos_runtime.json"),
    ("locked_v16_neg", "locked_stress", "outputs/v16_cache_locked_neg_runtime.json"),
]

STAGES = [
    "asr",
    "speaker_score",
    "segment_evidence",
    "audio_quality",
    "audio_duration_probe",
    "post_asr_processing",
]

SPEEDUP_ASSUMPTIONS = {
    "conservative": 0.15,
    "target": 0.30,
    "aggressive": 0.45,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit V22 batching and cross-stage cache opportunities from existing runtime reports. "
            "This is audit-only and does not run models or change inference output."
        )
    )
    parser.add_argument(
        "--run",
        action="append",
        default=None,
        help="Runtime spec NAME,DATASET,RUNTIME_JSON. Defaults cover full A and locked stress V16/V5 reports.",
    )
    parser.add_argument("--summary-json", default="outputs/v22_batching_opportunity_summary.json")
    parser.add_argument("--report-md", default="docs/v22_batching_opportunity_results.md")
    parser.add_argument("--min-target-saving-rate", type=float, default=0.05)
    return parser.parse_args()


def parse_run_specs(values: list[str] | None) -> list[tuple[str, str, str]]:
    if not values:
        return DEFAULT_RUNS
    specs: list[tuple[str, str, str]] = []
    for value in values:
        parts = [item.strip() for item in value.split(",", 2)]
        if len(parts) != 3:
            raise ValueError(f"--run must be NAME,DATASET,RUNTIME_JSON, got: {value}")
        specs.append((parts[0], parts[1], parts[2]))
    return specs


def read_json(path: str | Path) -> dict[str, Any] | None:
    file_path = Path(path)
    if not file_path.exists():
        return None
    return json.loads(file_path.read_text(encoding="utf-8"))


def to_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or str(value).strip() == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def to_int(value: Any, default: int = 0) -> int:
    try:
        if value is None or str(value).strip() == "":
            return default
        return int(float(value))
    except (TypeError, ValueError):
        return default


def load_runs(specs: list[tuple[str, str, str]]) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for name, dataset, path in specs:
        data = read_json(path)
        if data is None:
            runs.append({"name": name, "dataset": dataset, "runtime_path": path, "exists": False})
            continue
        stage_seconds = data.get("stage_seconds") if isinstance(data.get("stage_seconds"), dict) else {}
        runs.append(
            {
                "name": name,
                "dataset": dataset,
                "runtime_path": path,
                "exists": True,
                "rows": to_int(data.get("rows")),
                "duration_s": to_float(data.get("duration_s")),
                "rtf": to_float(data.get("rtf")),
                "total_cmd_audio_s": to_float(data.get("total_cmd_audio_s")),
                "asr_calls": to_int(data.get("asr_calls")),
                "asr_skipped": to_int(data.get("asr_skipped")),
                "segment_evidence_calls": to_int(data.get("segment_evidence_calls")),
                "cuda_peak_allocated_mb": data.get("cuda_peak_allocated_mb"),
                "cuda_peak_reserved_mb": data.get("cuda_peak_reserved_mb"),
                "process_rss_mb": data.get("process_rss_mb"),
                "stage_seconds_measured": {key: to_float(stage_seconds.get(key)) for key in STAGES},
                "has_stage_seconds": bool(stage_seconds),
            }
        )
    return runs


def measured_stage_rates(runs: list[dict[str, Any]]) -> dict[str, Any]:
    measured = [run for run in runs if run.get("exists") and run.get("has_stage_seconds")]
    totals = defaultdict(float)
    denominators = defaultdict(float)
    for run in measured:
        totals["asr"] += run["stage_seconds_measured"].get("asr", 0.0)
        denominators["asr"] += max(run.get("asr_calls", 0), 0)
        totals["segment_evidence"] += run["stage_seconds_measured"].get("segment_evidence", 0.0)
        denominators["segment_evidence"] += max(run.get("segment_evidence_calls", 0), 0)
        for stage in ["speaker_score", "audio_quality", "audio_duration_probe", "post_asr_processing"]:
            totals[stage] += run["stage_seconds_measured"].get(stage, 0.0)
            denominators[stage] += max(run.get("rows", 0), 0)
    rates: dict[str, Any] = {}
    for stage in STAGES:
        denominator = denominators.get(stage, 0.0)
        rates[f"{stage}_per_unit_s"] = totals[stage] / denominator if denominator else None
    rates["source_runs"] = [run["name"] for run in measured]
    return rates


def estimate_stage_seconds(run: dict[str, Any], rates: dict[str, Any]) -> tuple[dict[str, float], dict[str, str]]:
    stages: dict[str, float] = {}
    sources: dict[str, str] = {}
    measured = run.get("stage_seconds_measured") or {}
    for stage in STAGES:
        measured_value = measured.get(stage, 0.0)
        if run.get("has_stage_seconds") and measured_value is not None:
            stages[stage] = float(measured_value)
            sources[stage] = "measured"
            continue
        rate = rates.get(f"{stage}_per_unit_s")
        if rate is None:
            stages[stage] = 0.0
            sources[stage] = "missing"
            continue
        unit_count = run.get("rows", 0)
        if stage == "asr":
            unit_count = run.get("asr_calls", 0)
        elif stage == "segment_evidence":
            unit_count = run.get("segment_evidence_calls", 0)
        stages[stage] = float(rate) * max(int(unit_count), 0)
        sources[stage] = "estimated_from_stage_timing_per_unit"
    return stages, sources


def attach_stage_estimates(runs: list[dict[str, Any]], rates: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for run in runs:
        item = dict(run)
        if not run.get("exists"):
            item["stage_seconds"] = {stage: 0.0 for stage in STAGES}
            item["stage_sources"] = {stage: "missing_runtime" for stage in STAGES}
        else:
            stages, sources = estimate_stage_seconds(run, rates)
            item["stage_seconds"] = stages
            item["stage_sources"] = sources
        out.append(item)
    return out


def aggregate_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    existing = [run for run in runs if run.get("exists")]
    total_duration = sum(float(run.get("duration_s") or 0.0) for run in existing)
    total_audio = sum(float(run.get("total_cmd_audio_s") or 0.0) for run in existing)
    stage_totals = {stage: sum(float((run.get("stage_seconds") or {}).get(stage) or 0.0) for run in existing) for stage in STAGES}
    return {
        "runs": len(existing),
        "rows": sum(int(run.get("rows") or 0) for run in existing),
        "duration_s": total_duration,
        "total_cmd_audio_s": total_audio,
        "rtf": total_duration / total_audio if total_audio else None,
        "asr_calls": sum(int(run.get("asr_calls") or 0) for run in existing),
        "segment_evidence_calls": sum(int(run.get("segment_evidence_calls") or 0) for run in existing),
        "stage_seconds": stage_totals,
        "stage_share": {stage: stage_totals[stage] / total_duration if total_duration else 0.0 for stage in STAGES},
        "cuda_peak_allocated_mb": max(
            [
                float(run["cuda_peak_allocated_mb"])
                for run in existing
                if isinstance(run.get("cuda_peak_allocated_mb"), (int, float))
            ],
            default=None,
        ),
    }


def aggregate_by_dataset(runs: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for run in runs:
        grouped[str(run.get("dataset") or "unknown")].append(run)
    return {name: aggregate_runs(items) for name, items in sorted(grouped.items())}


def estimate_opportunity(name: str, components: list[str], aggregate: dict[str, Any]) -> dict[str, Any]:
    component_seconds = sum(float(aggregate["stage_seconds"].get(component) or 0.0) for component in components)
    duration = float(aggregate.get("duration_s") or 0.0)
    estimates = {}
    for label, speedup in SPEEDUP_ASSUMPTIONS.items():
        saving_s = component_seconds * speedup
        estimates[label] = {
            "speedup_fraction": speedup,
            "saving_s": saving_s,
            "saving_rate": saving_s / duration if duration else 0.0,
        }
    return {
        "name": name,
        "components": components,
        "component_seconds": component_seconds,
        "component_share": component_seconds / duration if duration else 0.0,
        "estimates": estimates,
    }


def build_opportunities(aggregate: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        estimate_opportunity("asr_batch_generate", ["asr"], aggregate),
        estimate_opportunity("speaker_full_score_batch", ["speaker_score"], aggregate),
        estimate_opportunity("segment_evidence_embedding_batch", ["segment_evidence"], aggregate),
        estimate_opportunity("speaker_plus_segment_embedding_batch", ["speaker_score", "segment_evidence"], aggregate),
        estimate_opportunity("audio_probe_cache_only", ["audio_duration_probe", "audio_quality"], aggregate),
    ]


def gate_opportunities(opportunities: list[dict[str, Any]], min_target_saving_rate: float) -> list[dict[str, Any]]:
    gated = []
    for item in opportunities:
        target_rate = float(item["estimates"]["target"]["saving_rate"])
        gate = "implementation_candidate" if target_rate >= min_target_saving_rate else "audit_only_low_saving"
        risk = "medium_requires_exact_output_regression"
        if item["name"] == "audio_probe_cache_only":
            risk = "low_but_low_saving"
        if item["name"] == "speaker_plus_segment_embedding_batch":
            risk = "medium_requires_campp_embedding_identity"
        gated.append({**item, "promotion_gate": gate, "risk": risk})
    return sorted(
        gated,
        key=lambda item: float(item["estimates"]["target"]["saving_rate"]),
        reverse=True,
    )


def fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_report(summary: dict[str, Any]) -> str:
    lines = [
        "# XH-202615 V22 批处理与跨阶段缓存收益审计",
        "",
        "本文档记录 V22 对 ASR、CAM++ speaker score、segment evidence 的批处理/缓存重构收益上界审计。本阶段不运行模型、不修改推理策略、不生成提交 JSON，也不接入 `run_final.ps1` 默认 profile。",
        "",
        "## 1. 边界",
        "",
        "- 默认提交仍为 `v5_post_block`，回退链路仍为 `v5_post_block -> v42_balanced -> v2_safe`。",
        "- FAQ 权重为 CER 40%、RR 40%、效率 20%；效率值得优化，但不能牺牲 CER/RR。",
        "- 批处理类优化必须以逐条输出一致性或 CER/RR delta 验收，不能只看理论速度。",
        "- 提交 JSON 不得增加 `label`、`cer`、`ref_chars`、runtime、内存等本地字段。",
        "",
        "## 2. Runtime 输入",
        "",
        "| Run | Dataset | Rows | Duration | RTF | ASR calls | Segment calls | Stage source |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for run in summary["runs"]:
        source = "measured" if run.get("has_stage_seconds") else "estimated"
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{run['name']}`",
                    f"`{run['dataset']}`",
                    str(run.get("rows", 0)),
                    f"{fmt(run.get('duration_s'), 3)}s",
                    fmt(run.get("rtf")),
                    str(run.get("asr_calls", 0)),
                    str(run.get("segment_evidence_calls", 0)),
                    source,
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "说明：Full A 的旧 runtime report 没有 `stage_seconds`，因此本报告用 locked V16 stage timing 的 per-call/per-row 均值估算 Full A 阶段耗时；locked V16 使用实测 stage timing。",
            "",
            "## 3. 阶段耗时汇总",
            "",
            "| Scope | Duration | ASR | Speaker score | Segment evidence | Audio probe+quality | Post-ASR |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    aggregate_rows = [("overall", summary["overall"])] + list(summary["by_dataset"].items())
    for name, item in aggregate_rows:
        stages = item["stage_seconds"]
        shares = item["stage_share"]
        audio_probe = stages.get("audio_duration_probe", 0.0) + stages.get("audio_quality", 0.0)
        audio_share = shares.get("audio_duration_probe", 0.0) + shares.get("audio_quality", 0.0)
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{name}`",
                    f"{fmt(item['duration_s'], 3)}s",
                    f"{fmt(stages.get('asr'), 3)}s ({fmt(shares.get('asr'))})",
                    f"{fmt(stages.get('speaker_score'), 3)}s ({fmt(shares.get('speaker_score'))})",
                    f"{fmt(stages.get('segment_evidence'), 3)}s ({fmt(shares.get('segment_evidence'))})",
                    f"{fmt(audio_probe, 3)}s ({fmt(audio_share)})",
                    f"{fmt(stages.get('post_asr_processing'), 3)}s ({fmt(shares.get('post_asr_processing'))})",
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## 4. 收益上界",
            "",
            "| Opportunity | Components | Share | Saving @15% | Saving @30% | Saving @45% | Gate | Risk |",
            "| --- | --- | ---: | ---: | ---: | ---: | --- | --- |",
        ]
    )
    for item in summary["opportunities"]:
        estimates = item["estimates"]
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{item['name']}`",
                    ", ".join(f"`{component}`" for component in item["components"]),
                    fmt(item["component_share"]),
                    f"{fmt(estimates['conservative']['saving_s'], 3)}s ({fmt(estimates['conservative']['saving_rate'])})",
                    f"{fmt(estimates['target']['saving_s'], 3)}s ({fmt(estimates['target']['saving_rate'])})",
                    f"{fmt(estimates['aggressive']['saving_s'], 3)}s ({fmt(estimates['aggressive']['saving_rate'])})",
                    f"`{item['promotion_gate']}`",
                    item["risk"],
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## 5. 判定",
            "",
            f"- 当前判定：`{summary['verdict']}`。",
            "- V18 已证明“减少 segment 窗口数”收益太小；V22 的方向应改为“同样证据、批量执行”。",
            "- 最高优先级是 `speaker_plus_segment_embedding_batch`：它覆盖 CAM++ 全段 speaker score 与 segment evidence 两个大阶段，理论收益明显高于 FastPath FP16。",
            "- 第二优先级是 `asr_batch_generate`：需要验证 FunASR/SenseVoice 批量输入后文本逐条一致或 CER/RR delta 在门槛内。",
            "- `audio_probe_cache_only` 风险低但收益上界小，不应作为下一轮主线。",
            "",
            "## 6. V22a 实施门槛",
            "",
            "1. 先实现 research-only 批处理后端，不改变 `run_final.ps1` 默认 profile。",
            "2. 小样本要求：逐条输出 JSON 完全一致，或差异样本全部进入 failure CSV 审计。",
            "3. Full A + locked stress 要求：CER/RR 绝对差 `<0.002`，runtime target saving `>=5%`，显存峰值增幅可解释。",
            "4. 若 CAM++ 批量 embedding 导致分数浮动，必须先做 score delta 分布审计，再决定是否允许进入在线 profile。",
            "5. 任一门槛不满足，则继续保持 V22 audit-only，默认提交仍为 `v5_post_block`。",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    specs = parse_run_specs(args.run)
    raw_runs = load_runs(specs)
    rates = measured_stage_rates(raw_runs)
    runs = attach_stage_estimates(raw_runs, rates)
    overall = aggregate_runs(runs)
    by_dataset = aggregate_by_dataset(runs)
    opportunities = gate_opportunities(build_opportunities(overall), args.min_target_saving_rate)
    implementation_candidates = [item for item in opportunities if item["promotion_gate"] == "implementation_candidate"]
    summary = {
        "schema_version": 1,
        "profile": "v22_batching_opportunity_audit",
        "status": "audit_only_not_default",
        "default_profile_unchanged": "v5_post_block",
        "min_target_saving_rate": args.min_target_saving_rate,
        "stage_rate_source": rates,
        "runs": runs,
        "overall": overall,
        "by_dataset": by_dataset,
        "opportunities": opportunities,
        "implementation_candidates": [item["name"] for item in implementation_candidates],
        "verdict": (
            "batching_research_candidate_found_not_default"
            if implementation_candidates
            else "do_not_promote_batching_low_estimated_saving"
        ),
        "outputs": {
            "summary_json": args.summary_json,
            "report_md": args.report_md,
        },
        "notes": [
            "Full A stage seconds are estimated if old runtime reports do not contain stage_seconds.",
            "This audit does not run ASR, CAM++, or segment evidence models.",
            "Any batching implementation requires exact-output or paired CER/RR regression before promotion.",
        ],
    }
    summary_path = Path(args.summary_json)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report_path = Path(args.report_md)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_report(summary), encoding="utf-8")
    print(
        json.dumps(
            {
                "status": summary["status"],
                "verdict": summary["verdict"],
                "implementation_candidates": summary["implementation_candidates"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(f"wrote: {args.summary_json}")
    print(f"wrote: {args.report_md}")


if __name__ == "__main__":
    main()
