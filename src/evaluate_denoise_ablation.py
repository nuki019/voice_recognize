from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from .data import read_jsonl
from .metrics import cer_counts, normalize_text


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare raw-audio and denoised-audio submissions on the same pressure manifests."
    )
    parser.add_argument("--data-root", default="datasetA")
    parser.add_argument("--pos-jsonl", required=True)
    parser.add_argument("--neg-jsonl", required=True)
    parser.add_argument("--raw-pos-submission", required=True)
    parser.add_argument("--raw-neg-submission", required=True)
    parser.add_argument("--denoise-pos-submission", required=True)
    parser.add_argument("--denoise-neg-submission", required=True)
    parser.add_argument("--raw-pos-runtime", required=True)
    parser.add_argument("--raw-neg-runtime", required=True)
    parser.add_argument("--denoise-pos-runtime", required=True)
    parser.add_argument("--denoise-neg-runtime", required=True)
    parser.add_argument("--prepare-summary", default=None)
    parser.add_argument("--changes-csv", default="outputs/v15_denoise_ablation_changes.csv")
    parser.add_argument("--summary-json", default="outputs/v15_denoise_ablation_summary.json")
    parser.add_argument("--report-md", default="docs/v15_denoise_ablation_results.md")
    parser.add_argument("--report-top-n", type=int, default=20)
    return parser.parse_args()


def load_submission(path: str | Path) -> dict[str, str]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = payload.get("result", {}).get("results", [])
    return {str(row.get("id", "")): str(row.get("content", "") or "") for row in rows}


def load_json(path: str | Path | None) -> dict[str, Any] | None:
    if not path:
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


def classify_positive(content: str, edits: int) -> str:
    if edits <= 0:
        return "ok"
    if not normalize_text(content):
        return "positive_false_reject"
    return "positive_transcription_error"


def classify_negative(content: str) -> str:
    return "ok" if not normalize_text(content) else "negative_false_accept"


def safe_delta(after: float | None, before: float | None) -> float | None:
    if after is None or before is None:
        return None
    return after - before


def runtime_pair(pos_runtime: dict[str, Any], neg_runtime: dict[str, Any]) -> dict[str, Any]:
    keys_sum = [
        "duration_s",
        "rows",
        "positive_rows",
        "negative_rows",
        "total_cmd_audio_s",
        "total_kws_audio_s",
        "asr_calls",
        "asr_skipped",
        "enhancer_calls",
        "segment_evidence_calls",
        "lexicon_changed",
        "domain_grammar_changed",
        "post_asr_blocked",
    ]
    out: dict[str, Any] = {}
    for key in keys_sum:
        values = [pos_runtime.get(key), neg_runtime.get(key)]
        if all(isinstance(v, (int, float)) for v in values):
            out[key] = values[0] + values[1]
    total_audio = out.get("total_cmd_audio_s")
    duration = out.get("duration_s")
    out["rtf"] = duration / total_audio if total_audio else None
    out["average_latency_s"] = duration / out["rows"] if out.get("rows") else None
    for key in ["cuda_peak_allocated_mb", "cuda_peak_reserved_mb", "process_rss_mb"]:
        values = [pos_runtime.get(key), neg_runtime.get(key)]
        numeric = [v for v in values if isinstance(v, (int, float))]
        out[key] = max(numeric) if numeric else None
    return out


def main() -> None:
    args = parse_args()

    pos_samples = read_jsonl(args.pos_jsonl, args.data_root)
    neg_samples = read_jsonl(args.neg_jsonl, args.data_root)
    raw_pos = load_submission(args.raw_pos_submission)
    raw_neg = load_submission(args.raw_neg_submission)
    denoise_pos = load_submission(args.denoise_pos_submission)
    denoise_neg = load_submission(args.denoise_neg_submission)

    changes: list[dict[str, Any]] = []
    pos_ref_chars = 0
    raw_pos_edits = 0
    denoise_pos_edits = 0
    pos_improved = 0
    pos_regressed = 0
    pos_unchanged = 0

    for sample in pos_samples:
        raw_content = raw_pos.get(sample.submit_id, "")
        denoise_content = denoise_pos.get(sample.submit_id, "")
        raw_edits, ref_chars = cer_counts(sample.label, raw_content)
        denoise_edits, denoise_ref_chars = cer_counts(sample.label, denoise_content)
        if ref_chars != denoise_ref_chars:
            raise ValueError(f"Reference length mismatch for {sample.submit_id}")
        pos_ref_chars += ref_chars
        raw_pos_edits += raw_edits
        denoise_pos_edits += denoise_edits
        delta_edits = denoise_edits - raw_edits
        if delta_edits < 0:
            pos_improved += 1
            change_type = "pos_improved"
        elif delta_edits > 0:
            pos_regressed += 1
            change_type = "pos_regressed"
        else:
            pos_unchanged += 1
            change_type = "pos_unchanged"
        if delta_edits != 0 or normalize_text(raw_content) != normalize_text(denoise_content):
            changes.append(
                {
                    "id": sample.submit_id,
                    "split": "pos",
                    "change_type": change_type,
                    "label": sample.label or "",
                    "raw_content": raw_content,
                    "denoise_content": denoise_content,
                    "raw_error_type": classify_positive(raw_content, raw_edits),
                    "denoise_error_type": classify_positive(denoise_content, denoise_edits),
                    "raw_edits": raw_edits,
                    "denoise_edits": denoise_edits,
                    "delta_edits": delta_edits,
                    "ref_chars": ref_chars,
                    "raw_rejected": not bool(normalize_text(raw_content)),
                    "denoise_rejected": not bool(normalize_text(denoise_content)),
                }
            )

    raw_neg_rejects = 0
    denoise_neg_rejects = 0
    neg_improved = 0
    neg_regressed = 0
    neg_unchanged = 0
    for sample in neg_samples:
        raw_content = raw_neg.get(sample.submit_id, "")
        denoise_content = denoise_neg.get(sample.submit_id, "")
        raw_rejected = not bool(normalize_text(raw_content))
        denoise_rejected = not bool(normalize_text(denoise_content))
        raw_neg_rejects += int(raw_rejected)
        denoise_neg_rejects += int(denoise_rejected)
        if not raw_rejected and denoise_rejected:
            neg_improved += 1
            change_type = "neg_improved"
        elif raw_rejected and not denoise_rejected:
            neg_regressed += 1
            change_type = "neg_regressed"
        else:
            neg_unchanged += 1
            change_type = "neg_unchanged"
        if raw_rejected != denoise_rejected or normalize_text(raw_content) != normalize_text(denoise_content):
            changes.append(
                {
                    "id": sample.submit_id,
                    "split": "neg",
                    "change_type": change_type,
                    "label": "",
                    "raw_content": raw_content,
                    "denoise_content": denoise_content,
                    "raw_error_type": classify_negative(raw_content),
                    "denoise_error_type": classify_negative(denoise_content),
                    "raw_edits": "",
                    "denoise_edits": "",
                    "delta_edits": "",
                    "ref_chars": "",
                    "raw_rejected": raw_rejected,
                    "denoise_rejected": denoise_rejected,
                }
            )

    raw_cer = raw_pos_edits / pos_ref_chars if pos_ref_chars else None
    denoise_cer = denoise_pos_edits / pos_ref_chars if pos_ref_chars else None
    raw_rr = raw_neg_rejects / len(neg_samples) if neg_samples else None
    denoise_rr = denoise_neg_rejects / len(neg_samples) if neg_samples else None

    raw_runtime = runtime_pair(load_json(args.raw_pos_runtime) or {}, load_json(args.raw_neg_runtime) or {})
    denoise_runtime = runtime_pair(
        load_json(args.denoise_pos_runtime) or {},
        load_json(args.denoise_neg_runtime) or {},
    )
    runtime_delta = {
        key: safe_delta(denoise_runtime.get(key), raw_runtime.get(key))
        for key in sorted(set(raw_runtime) | set(denoise_runtime))
    }
    prepare_summary = load_json(args.prepare_summary)

    summary: dict[str, Any] = {
        "schema_version": 1,
        "experiment": "v15_wiener_agc_pressure_ablation",
        "pos_jsonl": args.pos_jsonl,
        "neg_jsonl": args.neg_jsonl,
        "pos_samples": len(pos_samples),
        "neg_samples": len(neg_samples),
        "raw": {
            "cer": raw_cer,
            "edits": raw_pos_edits,
            "ref_chars": pos_ref_chars,
            "rr": raw_rr,
            "neg_rejects": raw_neg_rejects,
            "neg_total": len(neg_samples),
            "runtime": raw_runtime,
        },
        "denoise": {
            "cer": denoise_cer,
            "edits": denoise_pos_edits,
            "ref_chars": pos_ref_chars,
            "rr": denoise_rr,
            "neg_rejects": denoise_neg_rejects,
            "neg_total": len(neg_samples),
            "runtime": denoise_runtime,
        },
        "delta": {
            "cer": safe_delta(denoise_cer, raw_cer),
            "edits": denoise_pos_edits - raw_pos_edits,
            "rr": safe_delta(denoise_rr, raw_rr),
            "neg_rejects": denoise_neg_rejects - raw_neg_rejects,
            "runtime": runtime_delta,
        },
        "sample_changes": {
            "pos_improved": pos_improved,
            "pos_regressed": pos_regressed,
            "pos_unchanged": pos_unchanged,
            "neg_improved": neg_improved,
            "neg_regressed": neg_regressed,
            "neg_unchanged": neg_unchanged,
            "changed_rows": len(changes),
        },
        "prepare_summary": prepare_summary,
        "verdict": (
            "do_not_promote_to_default"
            if denoise_cer is not None and raw_cer is not None and denoise_cer > raw_cer
            else "needs_full_a_validation"
        ),
        "output_files": {
            "changes_csv": args.changes_csv,
            "summary_json": args.summary_json,
            "report_md": args.report_md,
        },
        "notes": [
            "The pressure subset is intentionally biased toward difficult samples; do not compare its absolute CER/RR to Full A.",
            "This ablation only tests offline denoised command audio with the existing v5_post_block inference chain.",
            "Do not wire denoise into the default submission path unless Full A and stress gates pass without CER/RR regression.",
        ],
    }

    changes_path = Path(args.changes_csv)
    changes_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "id",
        "split",
        "change_type",
        "label",
        "raw_content",
        "denoise_content",
        "raw_error_type",
        "denoise_error_type",
        "raw_edits",
        "denoise_edits",
        "delta_edits",
        "ref_chars",
        "raw_rejected",
        "denoise_rejected",
    ]
    with changes_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(changes)

    summary_path = Path(args.summary_json)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    report_path = Path(args.report_md)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_report(summary, changes, args.report_top_n), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"changes_csv: {changes_path}")
    print(f"summary_json: {summary_path}")
    print(f"report_md: {report_path}")


def fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_report(summary: dict[str, Any], changes: list[dict[str, Any]], top_n: int) -> str:
    raw = summary["raw"]
    denoise = summary["denoise"]
    delta = summary["delta"]
    sample_changes = summary["sample_changes"]
    raw_runtime = raw["runtime"]
    denoise_runtime = denoise["runtime"]
    runtime_delta = delta["runtime"]
    prepare = summary.get("prepare_summary") or {}
    output_files = summary.get("output_files") or {}
    cer_delta = safe_delta(denoise.get("cer"), raw.get("cer"))
    rr_delta = safe_delta(denoise.get("rr"), raw.get("rr"))
    duration_delta = safe_delta(denoise_runtime.get("duration_s"), raw_runtime.get("duration_s"))
    cer_improved = cer_delta is not None and cer_delta < 0
    cer_regressed = cer_delta is not None and cer_delta > 0
    rr_improved = rr_delta is not None and rr_delta > 0
    rr_regressed = rr_delta is not None and rr_delta < 0
    if cer_improved and not rr_regressed:
        finding = "降噪在该固定困难子集上降低了正样本 CER，且没有降低 RR。"
    elif cer_regressed and rr_improved:
        finding = "降噪提升了负样本拒识，但正样本 CER 变差。"
    elif cer_regressed or rr_regressed:
        finding = "降噪导致 CER 或 RR 退化。"
    else:
        finding = "降噪没有带来明确的 CER/RR 收益。"
    if summary["verdict"] == "do_not_promote_to_default":
        verdict_reason = "当前结果存在 CER/RR 退化，不能提升为默认策略。"
    else:
        verdict_reason = (
            "当前结果只证明困难子集上存在正向信号，仍必须经过 full A、locked/independent stress 和效率门禁；"
            "未通过前不得接入默认提交链路。"
        )

    lines = [
        "# V15 前端降噪压力集消融结果",
        "",
        "## 结论",
        "",
        "- 本次只验证 `wiener_agc` 离线前端降噪，不修改默认提交链路。",
        f"- {finding}",
        "- 该结果仅支持继续做条件触发验证，不支持全量默认开启降噪。",
        "",
        "## 数据与命令",
        "",
        f"- 正样本压力集：`{summary['pos_jsonl']}`，{summary['pos_samples']} 条。",
        f"- 负样本压力集：`{summary['neg_jsonl']}`，{summary['neg_samples']} 条。",
        "- 推理链路：现有 `v5_post_block`，`enhancer_backend=none`，未接入新模型。",
        "- 降噪方式：`wiener_agc`，仅处理待识别命令音频，唤醒音频保持原始拷贝。",
        "",
        "## 信号侧变化",
        "",
        "| 指标 | raw | wiener_agc | 变化 |",
        "| --- | ---: | ---: | ---: |",
        f"| cmd mean RMS | {fmt(prepare.get('cmd_mean_rms_before'))} | {fmt(prepare.get('cmd_mean_rms_after'))} | {fmt(safe_delta(prepare.get('cmd_mean_rms_after'), prepare.get('cmd_mean_rms_before')))} |",
        f"| cmd mean SNR | {fmt(prepare.get('cmd_mean_snr_before'))} | {fmt(prepare.get('cmd_mean_snr_after'))} | {fmt(safe_delta(prepare.get('cmd_mean_snr_after'), prepare.get('cmd_mean_snr_before')))} |",
        f"| cmd speech ratio | {fmt(prepare.get('cmd_mean_speech_ratio_before'))} | {fmt(prepare.get('cmd_mean_speech_ratio_after'))} | {fmt(safe_delta(prepare.get('cmd_mean_speech_ratio_after'), prepare.get('cmd_mean_speech_ratio_before')))} |",
        "",
        "## CER/RR 对比",
        "",
        "| 指标 | raw | wiener_agc | 变化 |",
        "| --- | ---: | ---: | ---: |",
        f"| 正样本 CER | {fmt(raw['cer'])} | {fmt(denoise['cer'])} | {fmt(delta['cer'])} |",
        f"| 正样本 edits/ref | {raw['edits']}/{raw['ref_chars']} | {denoise['edits']}/{denoise['ref_chars']} | {delta['edits']} |",
        f"| 负样本 RR | {fmt(raw['rr'])} | {fmt(denoise['rr'])} | {fmt(delta['rr'])} |",
        f"| 负样本拒识数 | {raw['neg_rejects']}/{raw['neg_total']} | {denoise['neg_rejects']}/{denoise['neg_total']} | {delta['neg_rejects']} |",
        "",
        "## 逐样本变化",
        "",
        "| 类别 | 数量 |",
        "| --- | ---: |",
        f"| 正样本改善 | {sample_changes['pos_improved']} |",
        f"| 正样本变差 | {sample_changes['pos_regressed']} |",
        f"| 正样本不变 | {sample_changes['pos_unchanged']} |",
        f"| 负样本改善 | {sample_changes['neg_improved']} |",
        f"| 负样本变差 | {sample_changes['neg_regressed']} |",
        f"| 负样本不变 | {sample_changes['neg_unchanged']} |",
        f"| 输出文本或决策发生变化的样本 | {sample_changes['changed_rows']} |",
        "",
        "## Runtime 对比",
        "",
        "| 指标 | raw | wiener_agc | 变化 |",
        "| --- | ---: | ---: | ---: |",
        f"| duration_s | {fmt(raw_runtime.get('duration_s'), 3)} | {fmt(denoise_runtime.get('duration_s'), 3)} | {fmt(runtime_delta.get('duration_s'), 3)} |",
        f"| rtf | {fmt(raw_runtime.get('rtf'))} | {fmt(denoise_runtime.get('rtf'))} | {fmt(runtime_delta.get('rtf'))} |",
        f"| average_latency_s | {fmt(raw_runtime.get('average_latency_s'))} | {fmt(denoise_runtime.get('average_latency_s'))} | {fmt(runtime_delta.get('average_latency_s'))} |",
        f"| asr_calls | {fmt(raw_runtime.get('asr_calls'), 0)} | {fmt(denoise_runtime.get('asr_calls'), 0)} | {fmt(runtime_delta.get('asr_calls'), 0)} |",
        f"| asr_skipped | {fmt(raw_runtime.get('asr_skipped'), 0)} | {fmt(denoise_runtime.get('asr_skipped'), 0)} | {fmt(runtime_delta.get('asr_skipped'), 0)} |",
        f"| segment_evidence_calls | {fmt(raw_runtime.get('segment_evidence_calls'), 0)} | {fmt(denoise_runtime.get('segment_evidence_calls'), 0)} | {fmt(runtime_delta.get('segment_evidence_calls'), 0)} |",
        f"| cuda_peak_allocated_mb | {fmt(raw_runtime.get('cuda_peak_allocated_mb'), 3)} | {fmt(denoise_runtime.get('cuda_peak_allocated_mb'), 3)} | {fmt(runtime_delta.get('cuda_peak_allocated_mb'), 3)} |",
        "",
        "## 典型变化样本",
        "",
        "| id | split | change_type | raw | wiener_agc | delta_edits |",
        "| --- | --- | --- | --- | --- | ---: |",
    ]

    ranked = sorted(
        changes,
        key=lambda row: (
            row["split"] != "pos",
            -abs(int(row["delta_edits"])) if str(row["delta_edits"]).strip() not in {"", "0"} else 0,
            row["id"],
        ),
    )
    for row in ranked[:top_n]:
        raw_text = str(row["raw_content"]).replace("|", "/")
        denoise_text = str(row["denoise_content"]).replace("|", "/")
        label = str(row["id"]).replace("|", "/")
        lines.append(
            f"| `{label}` | {row['split']} | {row['change_type']} | {raw_text} | {denoise_text} | {row['delta_edits']} |"
        )

    lines.extend(
        [
            "",
            "## 判定",
            "",
            f"- 自动判定：`{summary['verdict']}`。",
            f"- 原因：{verdict_reason}",
            f"- 当前耗时变化：`{fmt(duration_delta, 3)}s`；后续若做条件触发，必须同时报告 CER、RR、耗时、RTF 和显存。",
            "- 下一步：不全量接入降噪；只保留脚本与报告，作为后续灰区/低 SNR 条件触发的候选实验基础。",
            "",
            "## 生成文件",
            "",
            f"- `{output_files.get('summary_json', '')}`",
            f"- `{output_files.get('changes_csv', '')}`",
            f"- `{output_files.get('report_md', '')}`",
            "- `outputs/grayzone_*_errors_metric_failures.csv`：四组 CER/RR 失败样本明细。",
            "",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    main()
