from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from .metrics import cer_counts
from .metrics import normalize_text


DEFAULT_DATASETS = [
    (
        "full_a",
        "outputs/v17_route_shadow_full_a.csv",
        "outputs/run_final_v5_full_pos_runtime.json",
        "outputs/run_final_v5_full_neg_runtime.json",
    ),
    (
        "locked_stress",
        "outputs/v17_route_shadow_locked_b.csv",
        "outputs/v16_cache_locked_pos_runtime.json",
        "outputs/v16_cache_locked_neg_runtime.json",
    ),
]

SPEEDUP_FRACTIONS = [0.25, 0.50, 0.75]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit V20 FastPath FP16/ONNX acceleration opportunity without changing inference."
        )
    )
    parser.add_argument(
        "--dataset",
        action="append",
        default=None,
        help="Dataset spec NAME,ROUTE_CSV,POS_RUNTIME_JSON,NEG_RUNTIME_JSON.",
    )
    parser.add_argument("--output-csv", default="outputs/v20_fastpath_acceleration_audit.csv")
    parser.add_argument("--summary-json", default="outputs/v20_fastpath_acceleration_summary.json")
    parser.add_argument("--report-md", default="docs/v20_fastpath_acceleration_results.md")
    parser.add_argument("--min-global-saving-rate", type=float, default=0.03)
    return parser.parse_args()


def parse_dataset_specs(values: list[str] | None) -> list[tuple[str, str, str, str]]:
    if not values:
        return DEFAULT_DATASETS
    specs: list[tuple[str, str, str, str]] = []
    for value in values:
        parts = [item.strip() for item in value.split(",")]
        if len(parts) != 4:
            raise ValueError(f"--dataset must be NAME,ROUTE_CSV,POS_RUNTIME_JSON,NEG_RUNTIME_JSON, got: {value}")
        specs.append((parts[0], parts[1], parts[2], parts[3]))
    return specs


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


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


def to_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or str(value).strip() == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def is_positive(row: dict[str, Any]) -> bool:
    return bool(str(row.get("label") or "").strip())


def route_metric(rows: list[dict[str, str]]) -> dict[str, Any]:
    positive = [row for row in rows if is_positive(row)]
    negative = [row for row in rows if not is_positive(row)]
    edits = 0
    ref_chars = 0
    false_rejects = 0
    for row in positive:
        edit, chars = cer_counts(row.get("label"), row.get("content"))
        edits += edit
        ref_chars += chars
        false_rejects += int(not normalize_text(row.get("content")))
    false_accepts = sum(1 for row in negative if normalize_text(row.get("content")))
    return {
        "rows": len(rows),
        "positive_rows": len(positive),
        "negative_rows": len(negative),
        "cmd_audio_s": sum(to_float(row.get("cmd_duration_s")) for row in rows),
        "cer": edits / ref_chars if ref_chars else None,
        "edits": edits,
        "ref_chars": ref_chars,
        "false_rejects": false_rejects,
        "rr": (len(negative) - false_accepts) / len(negative) if negative else None,
        "false_accepts": false_accepts,
    }


def stage_share(pos_runtime: dict[str, Any], neg_runtime: dict[str, Any], stage: str) -> tuple[float | None, str]:
    total_duration = float(pos_runtime.get("duration_s") or 0.0) + float(neg_runtime.get("duration_s") or 0.0)
    stage_sum = 0.0
    available = False
    for runtime in [pos_runtime, neg_runtime]:
        stage_seconds = runtime.get("stage_seconds")
        if isinstance(stage_seconds, dict) and stage in stage_seconds:
            stage_sum += float(stage_seconds.get(stage) or 0.0)
            available = True
    if available and total_duration > 0:
        return stage_sum / total_duration, "measured"
    return None, "missing"


def combined_runtime(pos_runtime: dict[str, Any], neg_runtime: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in [
        "rows",
        "duration_s",
        "total_cmd_audio_s",
        "asr_calls",
        "asr_skipped",
        "segment_evidence_calls",
    ]:
        out[key] = float(pos_runtime.get(key) or 0.0) + float(neg_runtime.get(key) or 0.0)
    cuda_values = [
        value
        for value in [pos_runtime.get("cuda_peak_allocated_mb"), neg_runtime.get("cuda_peak_allocated_mb")]
        if isinstance(value, (int, float))
    ]
    out["cuda_peak_allocated_mb"] = max(cuda_values) if cuda_values else None
    out["rtf"] = out["duration_s"] / out["total_cmd_audio_s"] if out["total_cmd_audio_s"] else None
    return out


def summarize_dataset(
    name: str,
    route_csv: str,
    pos_runtime_path: str,
    neg_runtime_path: str,
    proxy_asr_stage_share: float | None,
) -> dict[str, Any]:
    rows = read_csv(route_csv)
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("route_tag") or "unknown")].append(row)
    route_summaries = {route: route_metric(items) for route, items in sorted(grouped.items())}
    overall = route_metric(rows)
    fast = route_summaries.get("FastPath", route_metric([]))
    pos_runtime = read_json(pos_runtime_path)
    neg_runtime = read_json(neg_runtime_path)
    runtime = combined_runtime(pos_runtime, neg_runtime)
    measured_asr_share, asr_share_source = stage_share(pos_runtime, neg_runtime, "asr")
    measured_speaker_share, speaker_share_source = stage_share(pos_runtime, neg_runtime, "speaker_score")
    measured_segment_share, segment_share_source = stage_share(pos_runtime, neg_runtime, "segment_evidence")
    asr_share_for_estimate = measured_asr_share if measured_asr_share is not None else proxy_asr_stage_share
    asr_share_estimate_source = asr_share_source if measured_asr_share is not None else "proxy_from_other_stage_timing"
    fast_audio_share = fast["cmd_audio_s"] / overall["cmd_audio_s"] if overall["cmd_audio_s"] else 0.0
    estimates: dict[str, Any] = {}
    for fraction in SPEEDUP_FRACTIONS:
        key = f"fastpath_asr_speedup_{int(fraction * 100)}pct"
        if asr_share_for_estimate is None:
            estimates[f"{key}_saving_s"] = None
            estimates[f"{key}_saving_rate"] = None
            continue
        saving_rate = asr_share_for_estimate * fast_audio_share * fraction
        estimates[f"{key}_saving_s"] = runtime["duration_s"] * saving_rate
        estimates[f"{key}_saving_rate"] = saving_rate
    return {
        "dataset": name,
        "route_csv": route_csv,
        "pos_runtime": pos_runtime_path,
        "neg_runtime": neg_runtime_path,
        "overall": overall,
        "routes": route_summaries,
        "runtime": runtime,
        "fastpath_row_rate": fast["rows"] / overall["rows"] if overall["rows"] else 0.0,
        "fastpath_audio_share": fast_audio_share,
        "measured_asr_stage_share": measured_asr_share,
        "asr_stage_share_source": asr_share_estimate_source,
        "measured_speaker_stage_share": measured_speaker_share,
        "speaker_stage_share_source": speaker_share_source,
        "measured_segment_stage_share": measured_segment_share,
        "segment_stage_share_source": segment_share_source,
        "estimates": estimates,
    }


def flatten_rows(datasets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for dataset in datasets:
        for route, item in dataset["routes"].items():
            rows.append(
                {
                    "dataset": dataset["dataset"],
                    "route_tag": route,
                    "rows": item["rows"],
                    "row_rate": item["rows"] / dataset["overall"]["rows"] if dataset["overall"]["rows"] else 0.0,
                    "cmd_audio_s": item["cmd_audio_s"],
                    "audio_share": (
                        item["cmd_audio_s"] / dataset["overall"]["cmd_audio_s"]
                        if dataset["overall"]["cmd_audio_s"]
                        else 0.0
                    ),
                    "positive_rows": item["positive_rows"],
                    "negative_rows": item["negative_rows"],
                    "cer": item["cer"],
                    "rr": item["rr"],
                    "false_rejects": item["false_rejects"],
                    "false_accepts": item["false_accepts"],
                }
            )
    return rows


def fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_report(summary: dict[str, Any]) -> str:
    lines = [
        "# XH-202615 V20 FastPath Acceleration Audit",
        "",
        "本文档记录 V20 FastPath FP16/ONNX/计算图裁剪的收益上界审计。本阶段不启用 FP16/ONNX，不修改 `run_final.ps1`，不生成提交 JSON。",
        "",
        "## 1. 边界",
        "",
        "- 默认提交仍为 `v5_post_block`。",
        "- 只评估 FastPath/Easy 样本，不触碰 Normal/Hard 边界样本。",
        "- 本报告是 opportunity audit，不是 FP16 或 ONNX 实测。",
        "- FAQ 中效率占 20%，但 CER/RR 权重最高；若加速收益上界很小，不应冒数值漂移风险。",
        "",
        "## 2. FastPath Coverage",
        "",
        "| Dataset | Rows | Fast rows | Fast row rate | Fast audio share | Fast CER | Fast RR | Fast false accepts |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for dataset in summary["datasets"]:
        fast = dataset["routes"].get("FastPath", {})
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{dataset['dataset']}`",
                    str(dataset["overall"]["rows"]),
                    str(fast.get("rows", 0)),
                    fmt(dataset["fastpath_row_rate"]),
                    fmt(dataset["fastpath_audio_share"]),
                    fmt(fast.get("cer")),
                    fmt(fast.get("rr")),
                    str(fast.get("false_accepts", 0)),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## 3. Runtime Upper Bound",
            "",
            "| Dataset | Duration | ASR share source | ASR share | Saving @25% | Saving @50% | Saving @75% |",
            "| --- | ---: | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for dataset in summary["datasets"]:
        estimates = dataset["estimates"]
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{dataset['dataset']}`",
                    f"{fmt(dataset['runtime']['duration_s'], 3)}s",
                    f"`{dataset['asr_stage_share_source']}`",
                    fmt(dataset.get("measured_asr_stage_share")),
                    f"{fmt(estimates.get('fastpath_asr_speedup_25pct_saving_s'), 3)}s ({fmt(estimates.get('fastpath_asr_speedup_25pct_saving_rate'))})",
                    f"{fmt(estimates.get('fastpath_asr_speedup_50pct_saving_s'), 3)}s ({fmt(estimates.get('fastpath_asr_speedup_50pct_saving_rate'))})",
                    f"{fmt(estimates.get('fastpath_asr_speedup_75pct_saving_s'), 3)}s ({fmt(estimates.get('fastpath_asr_speedup_75pct_saving_rate'))})",
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## 4. Gate 判定",
            "",
            "| Gate | Result | 说明 |",
            "| --- | --- | --- |",
            f"| Minimum global saving rate `{summary['min_global_saving_rate']}` | {summary['gates']['saving_gate']} | 使用 50% FastPath ASR 加速假设 |",
            f"| FastPath baseline risk review | {summary['gates']['fastpath_risk_review']} | 当前 FastPath 仍有错误，后续只能验 FP16/ONNX 相对 delta，不能假设 Easy 样本无风险 |",
            "| Online promotion | fail | 未做 FP16/ONNX 实测一致性，不允许接入默认 |",
            "",
            "## 5. 结论",
            "",
            f"- 当前判定：`{summary['verdict']}`。",
            "- FastPath 覆盖率太低，单独 FP16/ONNX 的全量收益上界有限。",
            "- 当前 FastPath 并非零错误桶；若未来做 FP16/ONNX，只能用逐条输出一致性或 CER/RR delta 验收，不能只看 route 标签。",
            "- 若后续继续 V20，应优先做小样本 `FastPath FP32 vs FP16` 输出一致性 smoke；但在没有可测全量收益前，不应进入默认提交。",
            "- 更有价值的效率方向可能是 ASR 批处理、speaker/segment evidence 批处理或跨阶段缓存，而不是仅 FastPath FP16。",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    specs = parse_dataset_specs(args.dataset)
    # Use locked stress stage timing as proxy for datasets whose older runtime reports
    # do not include stage_seconds.
    proxy_share: float | None = None
    proxy_candidates: list[float] = []
    for _, _, pos_runtime_path, neg_runtime_path in specs:
        pos_runtime = read_json(pos_runtime_path)
        neg_runtime = read_json(neg_runtime_path)
        share, source = stage_share(pos_runtime, neg_runtime, "asr")
        if source == "measured" and share is not None:
            proxy_candidates.append(share)
    if proxy_candidates:
        proxy_share = sum(proxy_candidates) / len(proxy_candidates)
    datasets = [
        summarize_dataset(name, route_csv, pos_runtime, neg_runtime, proxy_share)
        for name, route_csv, pos_runtime, neg_runtime in specs
    ]
    flat = flatten_rows(datasets)
    max_50pct_saving_rate = max(
        (
            float(dataset["estimates"].get("fastpath_asr_speedup_50pct_saving_rate") or 0.0)
            for dataset in datasets
        ),
        default=0.0,
    )
    observed_max_fastpath_cer = max(
        (
            float(dataset["routes"].get("FastPath", {}).get("cer") or 0.0)
            for dataset in datasets
            if dataset["routes"].get("FastPath", {}).get("cer") is not None
        ),
        default=0.0,
    )
    observed_max_fastpath_false_accepts = max(
        (int(dataset["routes"].get("FastPath", {}).get("false_accepts") or 0) for dataset in datasets),
        default=0,
    )
    saving_gate = "pass" if max_50pct_saving_rate >= args.min_global_saving_rate else "fail"
    risk_review = (
        "requires_delta_validation"
        if observed_max_fastpath_cer > 0.0 or observed_max_fastpath_false_accepts > 0
        else "low_baseline_risk"
    )
    summary = {
        "schema_version": 1,
        "profile": "v20_fastpath_acceleration_audit",
        "status": "audit_only_not_default",
        "default_profile_unchanged": "v5_post_block",
        "datasets": datasets,
        "proxy_asr_stage_share": proxy_share,
        "min_global_saving_rate": args.min_global_saving_rate,
        "max_50pct_saving_rate": max_50pct_saving_rate,
        "observed_max_fastpath_cer": observed_max_fastpath_cer,
        "observed_max_fastpath_false_accepts": observed_max_fastpath_false_accepts,
        "gates": {
            "saving_gate": saving_gate,
            "fastpath_risk_review": risk_review,
            "output_regression_gate": "not_run",
        },
        "verdict": (
            "do_not_promote_fastpath_acceleration_low_coverage"
            if saving_gate == "fail"
            else "audit_passed_requires_fp16_onnx_output_regression"
        ),
        "output_csv": args.output_csv,
        "report_md": args.report_md,
        "notes": [
            "No FP16 or ONNX inference is executed by this audit.",
            "Saving estimates assume ASR-stage-only speedup on FastPath audio share.",
            "Do not wire this path into run_final.ps1 default.",
        ],
    }
    write_csv(args.output_csv, flat)
    summary_path = Path(args.summary_json)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report_path = Path(args.report_md)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_report(summary), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ["verdict", "gates", "max_50pct_saving_rate"]}, ensure_ascii=False, indent=2))
    print(f"wrote: {args.output_csv}")
    print(f"wrote: {args.summary_json}")
    print(f"wrote: {args.report_md}")


if __name__ == "__main__":
    main()
