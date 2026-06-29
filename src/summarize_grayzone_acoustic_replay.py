from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from collections import defaultdict
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize gray-zone acoustic replay metrics, failures, groups, and runtime."
    )
    parser.add_argument("--profile", default="v5_post_block")
    parser.add_argument("--manifest-csv", default="outputs/grayzone_acoustic_candidate_manifest.csv")
    parser.add_argument(
        "--pos-runtime",
        default="outputs/grayzone_acoustic_v5_post_block_pos_runtime.json",
    )
    parser.add_argument(
        "--neg-runtime",
        default="outputs/grayzone_acoustic_v5_post_block_neg_runtime.json",
    )
    parser.add_argument(
        "--pos-failures",
        default="outputs/grayzone_acoustic_v5_post_block_pos_errors_metric_failures.csv",
    )
    parser.add_argument(
        "--neg-failures",
        default="outputs/grayzone_acoustic_v5_post_block_neg_errors_metric_failures.csv",
    )
    parser.add_argument(
        "--summary-json",
        default="outputs/grayzone_acoustic_v5_replay_summary.json",
    )
    parser.add_argument(
        "--group-csv",
        default="outputs/grayzone_acoustic_v5_replay_group_summary.csv",
    )
    parser.add_argument(
        "--report-md",
        default="docs/a_set_grayzone_acoustic_v5_replay_results.md",
    )
    parser.add_argument("--top-n", type=int, default=12)
    return parser.parse_args()


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_json(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object.")
    return payload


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


def group_summary_rows(
    manifest_rows: list[dict[str, str]],
    failure_rows: list[dict[str, str]],
) -> list[dict[str, Any]]:
    group_by_id = {
        str(row.get("id") or ""): {
            "manifest_group": row.get("manifest_group") or "",
            "split": row.get("split") or "",
            "feature_tags": row.get("feature_tags") or "",
            "recommended_use": row.get("recommended_use") or "",
        }
        for row in manifest_rows
    }
    selected_counts: Counter[tuple[str, str]] = Counter()
    for row in manifest_rows:
        selected_counts[(row.get("manifest_group") or "", row.get("split") or "")] += 1

    failure_counts: Counter[tuple[str, str, str]] = Counter()
    for row in failure_rows:
        meta = group_by_id.get(row.get("id") or "", {})
        group = meta.get("manifest_group", "unknown")
        split = row.get("split") or meta.get("split", "")
        failure_counts[(group, split, row.get("error_type") or "")] += 1

    output: list[dict[str, Any]] = []
    keys = sorted({(group, split) for group, split in selected_counts})
    for group, split in keys:
        selected = selected_counts[(group, split)]
        errors_for_group = {
            error_type: count
            for (failure_group, failure_split, error_type), count in failure_counts.items()
            if failure_group == group and failure_split == split
        }
        failed = sum(errors_for_group.values())
        row: dict[str, Any] = {
            "manifest_group": group,
            "split": split,
            "selected": selected,
            "metric_failures": failed,
            "failure_rate_in_subset": failed / selected if selected else None,
        }
        for error_type, count in sorted(errors_for_group.items()):
            row[f"errors_{error_type}"] = count
        output.append(row)
    return output


def combine_runtime(pos_runtime: dict[str, Any], neg_runtime: dict[str, Any]) -> dict[str, Any]:
    duration = float(pos_runtime.get("duration_s") or 0.0) + float(neg_runtime.get("duration_s") or 0.0)
    rows = int(pos_runtime.get("rows") or 0) + int(neg_runtime.get("rows") or 0)
    cmd_audio = float(pos_runtime.get("total_cmd_audio_s") or 0.0) + float(
        neg_runtime.get("total_cmd_audio_s") or 0.0
    )
    asr_calls = int(pos_runtime.get("asr_calls") or 0) + int(neg_runtime.get("asr_calls") or 0)
    segment_calls = int(pos_runtime.get("segment_evidence_calls") or 0) + int(
        neg_runtime.get("segment_evidence_calls") or 0
    )
    stage_seconds: dict[str, float] = defaultdict(float)
    for runtime in [pos_runtime, neg_runtime]:
        if isinstance(runtime.get("stage_seconds"), dict):
            for key, value in runtime["stage_seconds"].items():
                if isinstance(value, (int, float)):
                    stage_seconds[key] += float(value)
    return {
        "duration_s": duration,
        "rows": rows,
        "average_latency_s": duration / rows if rows else None,
        "total_cmd_audio_s": cmd_audio,
        "rtf": duration / cmd_audio if cmd_audio else None,
        "asr_calls": asr_calls,
        "asr_skipped": int(pos_runtime.get("asr_skipped") or 0) + int(neg_runtime.get("asr_skipped") or 0),
        "segment_evidence_calls": segment_calls,
        "segment_evidence_call_rate": segment_calls / rows if rows else None,
        "post_asr_blocked": int(pos_runtime.get("post_asr_blocked") or 0)
        + int(neg_runtime.get("post_asr_blocked") or 0),
        "cuda_peak_allocated_mb": max(
            [
                value
                for value in [
                    safe_float(pos_runtime.get("cuda_peak_allocated_mb")),
                    safe_float(neg_runtime.get("cuda_peak_allocated_mb")),
                ]
                if value is not None
            ],
            default=None,
        ),
        "cuda_peak_reserved_mb": max(
            [
                value
                for value in [
                    safe_float(pos_runtime.get("cuda_peak_reserved_mb")),
                    safe_float(neg_runtime.get("cuda_peak_reserved_mb")),
                ]
                if value is not None
            ],
            default=None,
        ),
        "stage_seconds": dict(sorted(stage_seconds.items())),
    }


def infer_ref_chars_from_cer(edits: int, cer: Any, fallback: int) -> int:
    value = safe_float(cer)
    if value is None or value <= 0:
        return fallback
    inferred = int(round(edits / value))
    return inferred if inferred >= fallback else fallback


def annotate_failures(
    rows: list[dict[str, str]],
    manifest_by_id: dict[str, dict[str, str]],
    top_n: int,
) -> list[dict[str, Any]]:
    annotated: list[dict[str, Any]] = []
    for row in rows[:top_n]:
        meta = manifest_by_id.get(row.get("id") or "", {})
        annotated.append(
            {
                "id": row.get("id") or "",
                "split": row.get("split") or meta.get("split", ""),
                "manifest_group": meta.get("manifest_group", ""),
                "error_type": row.get("error_type") or "",
                "content": row.get("content") or "",
                "edits": row.get("edits") or "",
                "ref_chars": row.get("ref_chars") or "",
                "feature_tags": meta.get("feature_tags", ""),
            }
        )
    return annotated


def render_report(path: str | Path, summary: dict[str, Any], group_rows: list[dict[str, Any]]) -> None:
    runtime = summary["combined_runtime"]
    lines = [
        "# XH-202615 A 集灰区声学 V5 Replay 结果",
        "",
        "本文档记录固定 acoustic gray-zone manifest 上的 V5 baseline replay。该子集是从失败样本和声学风险中刻意抽取的困难集，只用于后续灰区、前端降噪和效率实验的对照锚点，不代表 full A 或 B 集总体表现。",
        "",
        "## 1. 总体指标",
        "",
        "| 指标 | 数值 |",
        "| --- | ---: |",
        f"| 正样本 CER | {fmt(summary['pos']['cer'])} |",
        f"| 正样本 edits/ref | {summary['pos']['edits']}/{summary['pos']['ref_chars']} |",
        f"| 负样本 RR | {fmt(summary['neg']['rr'])} |",
        f"| 负样本拒识数 | {summary['neg']['rejects']}/{summary['neg']['total']} |",
        f"| 总耗时 | {fmt(runtime['duration_s'], 3)}s |",
        f"| 平均 latency | {fmt(runtime['average_latency_s'], 3)}s |",
        f"| RTF | {fmt(runtime['rtf'])} |",
        f"| ASR calls | {runtime['asr_calls']} |",
        f"| segment evidence calls | {runtime['segment_evidence_calls']} |",
        f"| CUDA peak allocated | {fmt(runtime['cuda_peak_allocated_mb'], 3)} MB |",
        "",
        "## 2. 分组失败情况",
        "",
        "| Group | Split | Selected | Failures | Failure Rate | Main Error Counts |",
        "| --- | --- | ---: | ---: | ---: | --- |",
    ]
    for row in group_rows:
        error_bits = [
            f"{key.removeprefix('errors_')}={value}"
            for key, value in row.items()
            if key.startswith("errors_") and value
        ]
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{row['manifest_group']}`",
                    f"`{row['split']}`",
                    str(row["selected"]),
                    str(row["metric_failures"]),
                    fmt(row["failure_rate_in_subset"]),
                    "; ".join(error_bits),
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## 3. 解释",
            "",
            "- `rr_guard` 负样本在本次 V5 replay 中 RR 为 `0/30`，说明这组确实是强误接受难例，适合作为后续拒识保护和前端降噪副作用的压力锚点。",
            "- 正样本困难组大多不是轻微错字，而是误拒或严重转写错误；如果后续降噪只提升负样本 RR 但继续拉高正样本 CER，不能进入默认链路。",
            "- 本次 replay 已记录 `_metric_failures.csv` 和 runtime report，满足后续 paired 对比所需的失败样本和效率证据。",
            "",
            "## 4. 后续固定顺序",
            "",
            "1. 继续跑 V2/V4.2 在同一 manifest 上的 pos/neg replay。",
            "2. 运行 `wiener_agc` prepare 与 denoised V5 replay。",
            "3. 用 `src.evaluate_denoise_ablation` 做 raw-vs-denoise paired 对比。",
            "4. 用 `src.runtime_audit` 汇总耗时、RTF、显存、ASR calls 和 segment evidence calls。",
            "5. 若结果只在该困难子集有效，不得接入默认 `run_final.ps1`。",
            "",
            "## 5. Top 失败样本",
            "",
            "| ID | Split | Group | Error | Edits | Ref Chars | Tags |",
            "| --- | --- | --- | --- | ---: | ---: | --- |",
        ]
    )
    for row in summary["top_failures"]:
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{row['id']}`",
                    f"`{row['split']}`",
                    f"`{row['manifest_group']}`",
                    row["error_type"],
                    str(row["edits"]),
                    str(row["ref_chars"]),
                    row["feature_tags"],
                ]
            )
            + " |"
        )
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    manifest_rows = read_csv(args.manifest_csv)
    pos_failures = read_csv(args.pos_failures)
    neg_failures = read_csv(args.neg_failures)
    all_failures = pos_failures + neg_failures
    pos_runtime = read_json(args.pos_runtime)
    neg_runtime = read_json(args.neg_runtime)
    group_rows = group_summary_rows(manifest_rows, all_failures)
    write_csv(args.group_csv, group_rows)

    manifest_by_id = {row.get("id") or "": row for row in manifest_rows}
    pos_edits = sum(int(row.get("edits") or 0) for row in pos_failures if row.get("edits"))
    failure_ref_chars = sum(int(row.get("ref_chars") or 0) for row in pos_failures if row.get("ref_chars"))
    pos_ref_chars = infer_ref_chars_from_cer(pos_edits, pos_runtime.get("final_cer"), failure_ref_chars)
    summary = {
        "schema_version": 1,
        "profile": args.profile,
        "manifest_csv": args.manifest_csv,
        "pos": {
            "rows": int(pos_runtime.get("positive_rows") or pos_runtime.get("rows") or 0),
            "cer": pos_runtime.get("final_cer"),
            "edits": pos_edits,
            "ref_chars": pos_ref_chars,
            "failure_ref_chars": failure_ref_chars,
            "failure_count": len(pos_failures),
            "failure_types": dict(Counter(row.get("error_type") or "" for row in pos_failures)),
        },
        "neg": {
            "rows": int(neg_runtime.get("negative_rows") or neg_runtime.get("rows") or 0),
            "rr": neg_runtime.get("rr"),
            "rejects": int((neg_runtime.get("rr") or 0.0) * int(neg_runtime.get("negative_rows") or 0)),
            "total": int(neg_runtime.get("negative_rows") or neg_runtime.get("rows") or 0),
            "failure_count": len(neg_failures),
            "failure_types": dict(Counter(row.get("error_type") or "" for row in neg_failures)),
        },
        "combined_runtime": combine_runtime(pos_runtime, neg_runtime),
        "group_summary_csv": args.group_csv,
        "top_failures": annotate_failures(all_failures, manifest_by_id, args.top_n),
        "notes": [
            "This is a hard acoustic gray-zone subset, not a full A or B estimate.",
            "Failure CSV fields and labels are local audit metadata only.",
            "Use this report as the raw V5 anchor for subsequent denoise and gray-zone rescue paired tests.",
        ],
    }
    Path(args.summary_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary_json).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    render_report(args.report_md, summary, group_rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
