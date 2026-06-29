from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any


DEFAULT_RUNS = [
    ("v2_safe", "outputs/grayzone_acoustic_v2_safe_pos_runtime.json", "outputs/grayzone_acoustic_v2_safe_neg_runtime.json"),
    (
        "v42_balanced",
        "outputs/grayzone_acoustic_v42_balanced_pos_runtime.json",
        "outputs/grayzone_acoustic_v42_balanced_neg_runtime.json",
    ),
    (
        "v5_post_block",
        "outputs/grayzone_acoustic_v5_post_block_pos_runtime.json",
        "outputs/grayzone_acoustic_v5_post_block_neg_runtime.json",
    ),
    (
        "wiener_agc_v5_post_block",
        "outputs/grayzone_acoustic_wiener_agc_v5_post_block_pos_runtime.json",
        "outputs/grayzone_acoustic_wiener_agc_v5_post_block_neg_runtime.json",
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize V2/V4.2/V5/denoise gray-zone acoustic replay matrix."
    )
    parser.add_argument("--manifest-summary", default="outputs/grayzone_acoustic_candidate_manifest_summary.json")
    parser.add_argument("--denoise-summary", default="outputs/grayzone_acoustic_wiener_agc_ablation_summary.json")
    parser.add_argument("--runtime-audit", default="outputs/grayzone_acoustic_runtime_audit_summary.json")
    parser.add_argument("--output-csv", default="outputs/grayzone_acoustic_matrix_summary.csv")
    parser.add_argument("--summary-json", default="outputs/grayzone_acoustic_matrix_summary.json")
    parser.add_argument("--report-md", default="docs/a_set_grayzone_acoustic_matrix_results.md")
    parser.add_argument(
        "--run",
        action="append",
        default=None,
        help="Optional NAME=POS_RUNTIME=NEG_RUNTIME. Defaults to the grayzone acoustic replay matrix.",
    )
    return parser.parse_args()


def read_json(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object.")
    return payload


def read_csv(path: str | Path) -> list[dict[str, str]]:
    p = Path(path)
    if not p.exists():
        return []
    with p.open("r", encoding="utf-8-sig", newline="") as f:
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


def parse_runs(values: list[str] | None) -> list[tuple[str, str, str]]:
    if not values:
        return DEFAULT_RUNS
    runs: list[tuple[str, str, str]] = []
    for value in values:
        parts = value.split("=", 2)
        if len(parts) != 3:
            raise ValueError(f"--run must be NAME=POS_RUNTIME=NEG_RUNTIME, got: {value}")
        runs.append((parts[0].strip(), parts[1].strip(), parts[2].strip()))
    return runs


def safe_float(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def fmt(value: Any, digits: int = 6) -> str:
    number = safe_float(value)
    if number is None:
        return ""
    return f"{number:.{digits}f}"


def metric_failure_path(runtime_path: str, split: str) -> str:
    p = Path(runtime_path)
    name = p.name
    if name.endswith("_runtime.json"):
        stem = name[: -len("_runtime.json")]
        return str(p.with_name(f"{stem}_errors_metric_failures.csv"))
    return str(p.with_name(f"{p.stem}_{split}_metric_failures.csv"))


def combined_row(name: str, pos_runtime_path: str, neg_runtime_path: str) -> dict[str, Any]:
    pos = read_json(pos_runtime_path)
    neg = read_json(neg_runtime_path)
    duration = float(pos.get("duration_s") or 0.0) + float(neg.get("duration_s") or 0.0)
    cmd_audio = float(pos.get("total_cmd_audio_s") or 0.0) + float(neg.get("total_cmd_audio_s") or 0.0)
    rows = int(pos.get("rows") or 0) + int(neg.get("rows") or 0)
    pos_failures = read_csv(metric_failure_path(pos_runtime_path, "pos"))
    neg_failures = read_csv(metric_failure_path(neg_runtime_path, "neg"))
    pos_failure_types = Counter(row.get("error_type") or "" for row in pos_failures)
    neg_failure_types = Counter(row.get("error_type") or "" for row in neg_failures)
    cer = safe_float(pos.get("final_cer"))
    rr = safe_float(neg.get("rr"))
    return {
        "name": name,
        "pos_runtime": pos_runtime_path,
        "neg_runtime": neg_runtime_path,
        "pos_rows": int(pos.get("positive_rows") or pos.get("rows") or 0),
        "neg_rows": int(neg.get("negative_rows") or neg.get("rows") or 0),
        "cer": cer,
        "rr": rr,
        "quality_0_4_0_4": 0.4 * (1.0 - cer) + 0.4 * rr if cer is not None and rr is not None else None,
        "duration_s": duration,
        "rtf": duration / cmd_audio if cmd_audio else None,
        "average_latency_s": duration / rows if rows else None,
        "asr_calls": int(pos.get("asr_calls") or 0) + int(neg.get("asr_calls") or 0),
        "asr_skipped": int(pos.get("asr_skipped") or 0) + int(neg.get("asr_skipped") or 0),
        "segment_evidence_calls": int(pos.get("segment_evidence_calls") or 0)
        + int(neg.get("segment_evidence_calls") or 0),
        "post_asr_blocked": int(pos.get("post_asr_blocked") or 0) + int(neg.get("post_asr_blocked") or 0),
        "cuda_peak_allocated_mb": max(
            [
                value
                for value in [
                    safe_float(pos.get("cuda_peak_allocated_mb")),
                    safe_float(neg.get("cuda_peak_allocated_mb")),
                ]
                if value is not None
            ],
            default=None,
        ),
        "pos_failure_count": len(pos_failures),
        "neg_failure_count": len(neg_failures),
        "positive_false_reject": pos_failure_types.get("positive_false_reject", 0),
        "positive_transcription_error": pos_failure_types.get("positive_transcription_error", 0),
        "negative_false_accept": neg_failure_types.get("negative_false_accept", 0),
    }


def delta_row(candidate: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    keys = ["cer", "rr", "quality_0_4_0_4", "duration_s", "rtf", "average_latency_s", "asr_calls"]
    out = {"candidate": candidate["name"], "baseline": baseline["name"]}
    for key in keys:
        cand = safe_float(candidate.get(key))
        base = safe_float(baseline.get(key))
        out[f"delta_{key}"] = cand - base if cand is not None and base is not None else None
    return out


def render_report(path: str | Path, summary: dict[str, Any]) -> None:
    manifest = summary.get("manifest_summary", {})
    rows = summary["rows"]
    deltas = summary["deltas_vs_v5"]
    denoise = summary.get("denoise_summary")
    lines = [
        "# XH-202615 A 集灰区声学 Replay 矩阵结果",
        "",
        "本文档汇总固定 acoustic gray-zone manifest 上的 V2、V4.2、V5 与 `wiener_agc + V5` replay。该 manifest 是困难子集，不代表 full A 或 B 集总体分布；结论只用于决定下一轮灰区、降噪和效率实验是否值得继续。",
        "",
        "## 1. 固定输入",
        "",
        f"- manifest rows：`{manifest.get('selected_rows')}`",
        f"- split counts：`{manifest.get('split_counts')}`",
        f"- group counts：`{manifest.get('group_counts')}`",
        "",
        "## 2. 指标矩阵",
        "",
        "| Run | CER | RR | 0.4/0.4 Quality | Duration | RTF | ASR Calls | Segment Calls | CUDA MB | Main Failures |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        failures = (
            f"FR={row['positive_false_reject']}; "
            f"TE={row['positive_transcription_error']}; "
            f"FA={row['negative_false_accept']}"
        )
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{row['name']}`",
                    fmt(row["cer"]),
                    fmt(row["rr"]),
                    fmt(row["quality_0_4_0_4"]),
                    f"{fmt(row['duration_s'], 3)}s",
                    fmt(row["rtf"]),
                    str(row["asr_calls"]),
                    str(row["segment_evidence_calls"]),
                    fmt(row["cuda_peak_allocated_mb"], 3),
                    failures,
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## 3. 相对 V5 变化",
            "",
            "| Candidate | ΔCER | ΔRR | ΔQuality | ΔDuration | ΔRTF | ΔASR Calls |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in deltas:
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{row['candidate']}`",
                    fmt(row["delta_cer"]),
                    fmt(row["delta_rr"]),
                    fmt(row["delta_quality_0_4_0_4"]),
                    f"{fmt(row['delta_duration_s'], 3)}s",
                    fmt(row["delta_rtf"]),
                    fmt(row["delta_asr_calls"], 0),
                ]
            )
            + " |"
        )

    if isinstance(denoise, dict):
        sample_changes = denoise.get("sample_changes", {})
        delta = denoise.get("delta", {})
        lines.extend(
            [
                "",
                "## 4. Denoise Paired 结论",
                "",
                f"- `wiener_agc + V5` 相对 raw V5：CER `{fmt(delta.get('cer'))}`，RR `{fmt(delta.get('rr'))}`，耗时 `{fmt(delta.get('runtime', {}).get('duration_s'), 3)}s`。",
                f"- 正样本改善 `{sample_changes.get('pos_improved')}` 条，变差 `{sample_changes.get('pos_regressed')}` 条；负样本改善 `{sample_changes.get('neg_improved')}` 条，变差 `{sample_changes.get('neg_regressed')}` 条。",
                "- 这说明该困难子集上前端降噪有真实信号，但仍不能直接默认启用：它只在困难子集验证，还需要 full A 和 locked/independent stress 复核，并且要控制额外耗时。",
            ]
        )

    lines.extend(
        [
            "",
            "## 5. 决策",
            "",
            "- 当前默认提交策略仍保持 `v5_post_block`，不接入全量降噪。",
            "- 下一步应把 `wiener_agc` 作为低 SNR/灰区触发候选，而不是全量默认；触发条件不能在这 120 条困难子集上继续调。",
            "- 若继续推进，必须在 full A 与 locked/independent stress 上复跑 raw V5、条件触发降噪、全量降噪三者，并同步报告 CER、RR、runtime、RTF、显存和失败样本。",
        ]
    )
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    rows = [combined_row(name, pos, neg) for name, pos, neg in parse_runs(args.run)]
    baseline = next((row for row in rows if row["name"] == "v5_post_block"), rows[0])
    deltas = [delta_row(row, baseline) for row in rows if row["name"] != baseline["name"]]
    manifest_summary = read_json(args.manifest_summary) if Path(args.manifest_summary).exists() else {}
    denoise_summary = read_json(args.denoise_summary) if Path(args.denoise_summary).exists() else None
    runtime_audit = read_json(args.runtime_audit) if Path(args.runtime_audit).exists() else None
    summary = {
        "schema_version": 1,
        "manifest_summary": manifest_summary,
        "rows": rows,
        "baseline": baseline["name"],
        "deltas_vs_v5": deltas,
        "denoise_summary": denoise_summary,
        "runtime_audit_summary": runtime_audit,
        "notes": [
            "This matrix is a hard acoustic gray-zone subset, not a Full A or B estimate.",
            "Do not use labels or failure metadata as inference features.",
            "Default run_final.ps1 remains v5_post_block.",
        ],
    }
    write_csv(args.output_csv, rows)
    Path(args.summary_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary_json).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    render_report(args.report_md, summary)
    print(json.dumps({"rows": len(rows), "report_md": args.report_md, "baseline": baseline["name"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
