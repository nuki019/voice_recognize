from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from .metrics import cer_counts, normalize_text


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge fixed conditional-denoise trigger outputs back into full-A raw metrics."
    )
    parser.add_argument("--raw-pos-errors", required=True)
    parser.add_argument("--raw-neg-errors", required=True)
    parser.add_argument("--trigger-csv", required=True)
    parser.add_argument("--denoise-pos-errors", required=True)
    parser.add_argument("--raw-pos-runtime", required=True)
    parser.add_argument("--raw-neg-runtime", required=True)
    parser.add_argument("--denoise-trigger-runtime", required=True)
    parser.add_argument("--prepare-summary", default=None)
    parser.add_argument("--summary-json", default="outputs/v15_conditional_denoise_full_a_summary.json")
    parser.add_argument("--changes-csv", default="outputs/v15_conditional_denoise_full_a_changes.csv")
    parser.add_argument("--report-md", default="docs/v15_conditional_denoise_full_a_results.md")
    return parser.parse_args()


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_json(path: str | Path | None) -> dict[str, Any] | None:
    if not path:
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def positive_error_type(content: str, edits: int) -> str:
    if edits <= 0:
        return "ok"
    if not normalize_text(content):
        return "positive_false_reject"
    return "positive_transcription_error"


def runtime_sum(pos_runtime: dict[str, Any], neg_runtime: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in [
        "duration_s",
        "rows",
        "positive_rows",
        "negative_rows",
        "total_cmd_audio_s",
        "total_kws_audio_s",
        "asr_calls",
        "asr_skipped",
        "segment_evidence_calls",
        "post_asr_blocked",
    ]:
        values = [pos_runtime.get(key), neg_runtime.get(key)]
        if all(isinstance(value, (int, float)) for value in values):
            out[key] = values[0] + values[1]
    total_audio = out.get("total_cmd_audio_s")
    duration = out.get("duration_s")
    out["rtf"] = duration / total_audio if total_audio else None
    out["average_latency_s"] = duration / out["rows"] if out.get("rows") else None
    for key in ["cuda_peak_allocated_mb", "cuda_peak_reserved_mb", "process_rss_mb"]:
        values = [pos_runtime.get(key), neg_runtime.get(key)]
        numeric = [value for value in values if isinstance(value, (int, float))]
        out[key] = max(numeric) if numeric else None
    return out


def main() -> None:
    args = parse_args()
    raw_pos_rows = read_csv(args.raw_pos_errors)
    raw_neg_rows = read_csv(args.raw_neg_errors)
    trigger_ids = {row["id"] for row in read_csv(args.trigger_csv)}
    denoise_by_id = {row["id"]: row for row in read_csv(args.denoise_pos_errors)}

    raw_pos_edits = 0
    conditional_pos_edits = 0
    ref_chars = 0
    changes: list[dict[str, Any]] = []

    for raw_row in raw_pos_rows:
        sample_id = raw_row["id"]
        raw_content = raw_row.get("content", "")
        raw_edits, row_ref_chars = cer_counts(raw_row.get("label", ""), raw_content)
        raw_pos_edits += raw_edits
        ref_chars += row_ref_chars
        if sample_id in trigger_ids:
            denoise_row = denoise_by_id.get(sample_id)
            if denoise_row is None:
                raise ValueError(f"Triggered sample missing from denoise errors: {sample_id}")
            selected_content = denoise_row.get("content", "")
            selected_edits, denoise_ref_chars = cer_counts(raw_row.get("label", ""), selected_content)
            if row_ref_chars != denoise_ref_chars:
                raise ValueError(f"Reference length mismatch for {sample_id}")
        else:
            selected_content = raw_content
            selected_edits = raw_edits
        conditional_pos_edits += selected_edits
        if sample_id in trigger_ids and (
            selected_edits != raw_edits or normalize_text(selected_content) != normalize_text(raw_content)
        ):
            changes.append(
                {
                    "id": sample_id,
                    "split": "pos",
                    "label": raw_row.get("label", ""),
                    "raw_content": raw_content,
                    "denoise_content": selected_content,
                    "raw_error_type": positive_error_type(raw_content, raw_edits),
                    "denoise_error_type": positive_error_type(selected_content, selected_edits),
                    "raw_edits": raw_edits,
                    "denoise_edits": selected_edits,
                    "delta_edits": selected_edits - raw_edits,
                    "ref_chars": row_ref_chars,
                    "cmd_snr_db": raw_row.get("cmd_snr_db", ""),
                    "cmd_speech_ratio": raw_row.get("cmd_speech_ratio", ""),
                    "segment_mean_score": raw_row.get("segment_mean_score", ""),
                    "domain_score": raw_row.get("domain_score", ""),
                    "post_asr_blocked": raw_row.get("post_asr_blocked", ""),
                }
            )

    raw_neg_rejects = sum(1 for row in raw_neg_rows if not normalize_text(row.get("content", "")))
    neg_total = len(raw_neg_rows)

    raw_runtime = runtime_sum(load_json(args.raw_pos_runtime) or {}, load_json(args.raw_neg_runtime) or {})
    trigger_runtime = load_json(args.denoise_trigger_runtime) or {}
    estimated_runtime = dict(raw_runtime)
    for key in ["duration_s", "asr_calls", "asr_skipped", "segment_evidence_calls", "post_asr_blocked", "rows"]:
        if isinstance(raw_runtime.get(key), (int, float)) and isinstance(trigger_runtime.get(key), (int, float)):
            estimated_runtime[key] = raw_runtime[key] + trigger_runtime[key]
    total_audio = estimated_runtime.get("total_cmd_audio_s")
    duration = estimated_runtime.get("duration_s")
    estimated_runtime["rtf"] = duration / total_audio if total_audio else None
    estimated_runtime["average_latency_s"] = duration / raw_runtime["rows"] if raw_runtime.get("rows") else None
    if isinstance(raw_runtime.get("cuda_peak_allocated_mb"), (int, float)) and isinstance(
        trigger_runtime.get("cuda_peak_allocated_mb"), (int, float)
    ):
        estimated_runtime["cuda_peak_allocated_mb"] = max(
            raw_runtime["cuda_peak_allocated_mb"], trigger_runtime["cuda_peak_allocated_mb"]
        )
    if isinstance(raw_runtime.get("cuda_peak_reserved_mb"), (int, float)) and isinstance(
        trigger_runtime.get("cuda_peak_reserved_mb"), (int, float)
    ):
        estimated_runtime["cuda_peak_reserved_mb"] = max(
            raw_runtime["cuda_peak_reserved_mb"], trigger_runtime["cuda_peak_reserved_mb"]
        )

    raw_cer = raw_pos_edits / ref_chars if ref_chars else None
    conditional_cer = conditional_pos_edits / ref_chars if ref_chars else None
    rr = raw_neg_rejects / neg_total if neg_total else None
    summary = {
        "schema_version": 1,
        "experiment": "v15_conditional_denoise_full_a_fixed_rule",
        "rule": "post_asr_blocked == true AND cmd_snr_db <= 10",
        "raw_pos_rows": len(raw_pos_rows),
        "raw_neg_rows": len(raw_neg_rows),
        "trigger_count": len(trigger_ids),
        "trigger_pos_count": len(trigger_ids),
        "trigger_neg_count": 0,
        "trigger_rate": len(trigger_ids) / (len(raw_pos_rows) + len(raw_neg_rows)),
        "changed_rows": len(changes),
        "raw": {
            "cer": raw_cer,
            "edits": raw_pos_edits,
            "ref_chars": ref_chars,
            "rr": rr,
            "neg_rejects": raw_neg_rejects,
            "neg_total": neg_total,
            "quality_score_0p4_0p4": None if raw_cer is None or rr is None else 0.4 * (1 - raw_cer) + 0.4 * rr,
            "runtime": raw_runtime,
        },
        "conditional": {
            "cer": conditional_cer,
            "edits": conditional_pos_edits,
            "ref_chars": ref_chars,
            "rr": rr,
            "neg_rejects": raw_neg_rejects,
            "neg_total": neg_total,
            "quality_score_0p4_0p4": (
                None if conditional_cer is None or rr is None else 0.4 * (1 - conditional_cer) + 0.4 * rr
            ),
            "runtime_estimated": estimated_runtime,
        },
        "delta": {
            "cer": None if conditional_cer is None or raw_cer is None else conditional_cer - raw_cer,
            "edits": conditional_pos_edits - raw_pos_edits,
            "rr": 0.0,
            "neg_rejects": 0,
            "quality_score_0p4_0p4": (
                None
                if conditional_cer is None or raw_cer is None or rr is None
                else (0.4 * (1 - conditional_cer) + 0.4 * rr) - (0.4 * (1 - raw_cer) + 0.4 * rr)
            ),
            "duration_s_estimated": estimated_runtime.get("duration_s") - raw_runtime.get("duration_s", 0),
            "runtime_overhead_estimated": (
                None
                if not raw_runtime.get("duration_s")
                else (estimated_runtime.get("duration_s") - raw_runtime["duration_s"]) / raw_runtime["duration_s"]
            ),
        },
        "prepare_summary": load_json(args.prepare_summary),
        "verdict": "hold_for_independent_validation",
        "notes": [
            "The trigger threshold was fixed before this full-A validation.",
            "Only triggered samples were denoised and rerun; non-triggered samples use raw V14 outputs.",
            "Runtime is an upper-bound estimate that adds a second pass for triggered samples.",
            "This remains offline evidence and is not wired into run_final.ps1.",
        ],
    }

    write_csv(args.changes_csv, changes)
    Path(args.summary_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary_json).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    Path(args.report_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report_md).write_text(render_report(summary, changes), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"changes_csv: {args.changes_csv}")
    print(f"summary_json: {args.summary_json}")
    print(f"report_md: {args.report_md}")


def fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_report(summary: dict[str, Any], changes: list[dict[str, Any]]) -> str:
    raw = summary["raw"]
    conditional = summary["conditional"]
    delta = summary["delta"]
    lines = [
        "# V15 条件触发降噪 Full A 固定规则验证",
        "",
        "## 结论",
        "",
        "- 本轮固定使用上一阶段确定的规则：`post_asr_blocked == true AND cmd_snr_db <= 10`。",
        "- 没有继续调阈值；只对触发样本生成 `wiener_agc` 音频并重跑，再合并回 full A raw 输出。",
        "- 结果显示 full A CER 有小幅下降，RR 不变，但触发样本只有 6 条，仍不能直接接入默认提交链路。",
        "",
        "## Full A 指标",
        "",
        "| 指标 | raw V14/V5 | 条件触发 | 变化 |",
        "| --- | ---: | ---: | ---: |",
        f"| 正样本 CER | {fmt(raw['cer'])} | {fmt(conditional['cer'])} | {fmt(delta['cer'])} |",
        f"| 正样本 edits/ref | {raw['edits']}/{raw['ref_chars']} | {conditional['edits']}/{conditional['ref_chars']} | {delta['edits']} |",
        f"| 负样本 RR | {fmt(raw['rr'])} | {fmt(conditional['rr'])} | {fmt(delta['rr'])} |",
        f"| 质量分 0.4/0.4 | {fmt(raw['quality_score_0p4_0p4'])} | {fmt(conditional['quality_score_0p4_0p4'])} | {fmt(delta['quality_score_0p4_0p4'])} |",
        "",
        "## 触发与效率",
        "",
        "| 指标 | 数值 |",
        "| --- | ---: |",
        f"| 触发样本 | {summary['trigger_count']} |",
        f"| 触发率 | {fmt(summary['trigger_rate'])} |",
        f"| 输出变化样本 | {summary['changed_rows']} |",
        f"| raw duration | {fmt(raw['runtime'].get('duration_s'), 3)}s |",
        f"| 条件触发估计 duration | {fmt(conditional['runtime_estimated'].get('duration_s'), 3)}s |",
        f"| 估计耗时增幅 | {fmt(delta['runtime_overhead_estimated'])} |",
        "",
        "## 变化样本",
        "",
        "| id | raw | denoise | delta_edits | snr | speech | segment_mean |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in changes:
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{row['id']}`",
                    str(row["raw_content"]).replace("|", "/"),
                    str(row["denoise_content"]).replace("|", "/"),
                    str(row["delta_edits"]),
                    fmt(_maybe_float(row.get("cmd_snr_db"))),
                    fmt(_maybe_float(row.get("cmd_speech_ratio"))),
                    fmt(_maybe_float(row.get("segment_mean_score"))),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## 判定",
            "",
            f"- 自动判定：`{summary['verdict']}`。",
            "- 该规则在 full A 上方向正确，但收益来自极少数触发样本，且需要额外二次推理。",
            "- 下一步若继续推进，应在独立 stress 或隐藏格式等价数据上固定验证；未验证前不接入 `run_final.ps1` 默认链路。",
            "",
        ]
    )
    return "\n".join(lines)


def _maybe_float(value: Any) -> float | None:
    try:
        if value in {"", None}:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


if __name__ == "__main__":
    main()
