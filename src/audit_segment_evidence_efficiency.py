from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit whether segment evidence can be safely optimized without changing inference."
    )
    parser.add_argument("--full-pos-errors", default="outputs/v14_full_a_pos_errors.csv")
    parser.add_argument("--full-neg-errors", default="outputs/v14_full_a_neg_errors.csv")
    parser.add_argument("--locked-pos-errors", default="outputs/stress_eval_pos_locked_b_v5_post_block_errors.csv")
    parser.add_argument("--locked-neg-errors", default="outputs/stress_eval_neg_locked_b_v5_post_block_rerun1_errors.csv")
    parser.add_argument("--full-pos-runtime", default="outputs/v14_full_a_pos_runtime.json")
    parser.add_argument("--full-neg-runtime", default="outputs/v14_full_a_neg_runtime.json")
    parser.add_argument("--locked-pos-runtime", default="outputs/stress_eval_pos_locked_b_v5_post_block_runtime.json")
    parser.add_argument("--locked-neg-runtime", default="outputs/stress_eval_neg_locked_b_v5_post_block_rerun1_runtime.json")
    parser.add_argument("--output-json", default="outputs/v15_segment_evidence_efficiency_audit.json")
    parser.add_argument("--output-csv", default="outputs/v15_segment_evidence_efficiency_audit.csv")
    parser.add_argument("--risk-csv", default="outputs/v15_segment_evidence_efficiency_risk_samples.csv")
    parser.add_argument("--report-md", default="docs/v15_segment_evidence_efficiency_audit.md")
    return parser.parse_args()


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def as_float(value: str | None, default: float = 0.0) -> float:
    try:
        if value in {"", None}:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def is_true(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"true", "1", "yes"}


def normalized_len(text: str | None) -> int:
    return len(str(text or "").replace(" ", ""))


def accepted_content(row: dict[str, str]) -> bool:
    return not is_true(row.get("rejected")) and bool(str(row.get("content") or "").strip())


def post_block_candidate(row: dict[str, str]) -> bool:
    return accepted_content(row) and normalized_len(row.get("content")) >= 11


def summarize_split(name: str, path: str, rows: list[dict[str, str]], runtime: dict[str, Any]) -> dict[str, Any]:
    total = len(rows)
    accepted = [row for row in rows if accepted_content(row)]
    candidates = [row for row in rows if post_block_candidate(row)]
    blocked = [row for row in rows if is_true(row.get("post_asr_blocked"))]
    fallback = [row for row in rows if is_true(row.get("segment_fallback_used"))]
    low_segment = [row for row in rows if as_float(row.get("segment_mean_score"), 1.0) <= 0.28]
    segment_calls = int(runtime.get("segment_evidence_calls") or 0)
    duration = float(runtime.get("duration_s") or 0.0)
    rows_per_call = total / max(segment_calls, 1)
    candidate_rate = len(candidates) / total if total else 0.0
    blocked_rate = len(blocked) / total if total else 0.0
    possible_skip_rate = 1.0 - candidate_rate
    naive_estimated_segment_seconds = duration * 0.35
    candidate_only_segment_seconds = naive_estimated_segment_seconds * candidate_rate
    naive_estimated_saved_seconds = naive_estimated_segment_seconds - candidate_only_segment_seconds
    return {
        "name": name,
        "path": path,
        "rows": total,
        "accepted_with_content": len(accepted),
        "post_block_candidates_text_len_ge_11": len(candidates),
        "post_block_candidates_rate": candidate_rate,
        "post_asr_blocked": len(blocked),
        "post_asr_blocked_rate": blocked_rate,
        "low_segment_mean_le_0p28": len(low_segment),
        "segment_fallback_used": len(fallback),
        "segment_evidence_calls": segment_calls,
        "segment_evidence_call_rate": segment_calls / total if total else 0.0,
        "rows_per_segment_call": rows_per_call,
        "duration_s": duration,
        "rtf": runtime.get("rtf"),
        "cuda_peak_allocated_mb": runtime.get("cuda_peak_allocated_mb"),
        "candidate_only_possible_skip_rate": possible_skip_rate,
        "candidate_only_segment_seconds_est_35pct": candidate_only_segment_seconds,
        "candidate_only_saved_seconds_est_35pct": naive_estimated_saved_seconds,
        "decision_risk": (
            "high"
            if len(candidates) < total
            else "none"
        ),
    }


def collect_risks(dataset: str, rows: list[dict[str, str]], limit: int = 60) -> list[dict[str, Any]]:
    risk_rows: list[dict[str, Any]] = []
    for row in rows:
        if not post_block_candidate(row) and not is_true(row.get("post_asr_blocked")):
            continue
        risk_rows.append(
            {
                "dataset": dataset,
                "id": row.get("id", ""),
                "split": row.get("split", ""),
                "label": row.get("label", ""),
                "content": row.get("content", ""),
                "rejected": row.get("rejected", ""),
                "reason": row.get("reason", ""),
                "post_asr_blocked": row.get("post_asr_blocked", ""),
                "text_len": normalized_len(row.get("content")),
                "segment_mean_score": row.get("segment_mean_score", ""),
                "segment_max_score": row.get("segment_max_score", ""),
                "segment_kept_ratio": row.get("segment_kept_ratio", ""),
                "segment_fallback_used": row.get("segment_fallback_used", ""),
                "calibrated_model_score": row.get("calibrated_model_score", ""),
                "domain_score": row.get("domain_score", ""),
                "cmd_snr_db": row.get("cmd_snr_db", ""),
                "cmd_speech_ratio": row.get("cmd_speech_ratio", ""),
            }
        )
    risk_rows.sort(
        key=lambda item: (
            str(item["post_asr_blocked"]).lower() != "true",
            -float(item["text_len"] or 0),
            item["id"],
        )
    )
    return risk_rows[:limit]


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


def fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_report(summary: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    lines = [
        "# V15 Segment Evidence 效率审计",
        "",
        "## 结论",
        "",
        "- `segment evidence` 当前不能直接关闭或跳过：V4 calibrated model 使用 `segment_max_score`、`segment_kept_ratio`、`segment_fallback_used`，V5 post-block 又依赖 `segment_mean_score`。",
        "- 从 full A 和 locked-B stress 看，segment evidence 是全样本调用，而 post-block 真正候选样本比例很低；理论上存在二阶段精算空间。",
        "- 但二阶段会改变 calibrated model 的输入特征，必须重新训练或固定 fallback 特征并做 full A + locked stress 在线复跑，不能只靠本报告替换默认链路。",
        "",
        "## 数据集审计",
        "",
        "| run | rows | segment calls | accepted content | text_len>=11 candidates | blocked | possible skip | duration |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{row['name']}`",
                    str(row["rows"]),
                    str(row["segment_evidence_calls"]),
                    str(row["accepted_with_content"]),
                    f"{row['post_block_candidates_text_len_ge_11']} ({fmt(row['post_block_candidates_rate'], 4)})",
                    f"{row['post_asr_blocked']} ({fmt(row['post_asr_blocked_rate'], 4)})",
                    fmt(row["candidate_only_possible_skip_rate"], 4),
                    f"{fmt(row['duration_s'], 3)}s",
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## 理论优化方向",
            "",
            "1. **不可直接跳过**：当前 calibrated model 是 rescue-only，但 rescue 判断需要 segment 特征；如果缺省为 empty evidence，rescue 概率会变，CER/RR 可能漂移。",
            "2. **可研究二阶段精算**：先用整段 CAM++、音频质量、ASR 文本长度做轻量决策；仅对 `text_len>=11` 或灰区样本计算 segment evidence，再执行 calibrated/post-block。",
            "3. **必须重新验证**：任何二阶段实现都要 full A 和 locked stress 复跑，验收线仍是 CER/RR 漂移 `<0.002` 且耗时下降。",
            "",
            "## 判定",
            "",
            f"- 自动判定：`{summary['verdict']}`。",
            "- 当前只形成效率优化设计依据，不改 `run_final.ps1`。",
            "- 下一步若继续效率方向，优先实现 no-op 等价的 runtime guard/CPU fallback；segment evidence 二阶段属于高风险优化。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    full_pos_rows = read_csv(args.full_pos_errors)
    full_neg_rows = read_csv(args.full_neg_errors)
    locked_pos_rows = read_csv(args.locked_pos_errors)
    locked_neg_rows = read_csv(args.locked_neg_errors)
    summaries = [
        summarize_split("full_a_pos", args.full_pos_errors, full_pos_rows, read_json(args.full_pos_runtime)),
        summarize_split("full_a_neg", args.full_neg_errors, full_neg_rows, read_json(args.full_neg_runtime)),
        summarize_split("locked_b_pos", args.locked_pos_errors, locked_pos_rows, read_json(args.locked_pos_runtime)),
        summarize_split("locked_b_neg", args.locked_neg_errors, locked_neg_rows, read_json(args.locked_neg_runtime)),
    ]
    risk_rows = (
        collect_risks("full_a_pos", full_pos_rows, 40)
        + collect_risks("full_a_neg", full_neg_rows, 40)
        + collect_risks("locked_b_pos", locked_pos_rows, 40)
        + collect_risks("locked_b_neg", locked_neg_rows, 40)
    )
    total_rows = sum(row["rows"] for row in summaries)
    total_segment_calls = sum(row["segment_evidence_calls"] for row in summaries)
    total_candidates = sum(row["post_block_candidates_text_len_ge_11"] for row in summaries)
    total_duration = sum(float(row["duration_s"]) for row in summaries)
    summary = {
        "schema_version": 1,
        "experiment": "v15_segment_evidence_efficiency_audit",
        "status": "audit_only_not_default",
        "total_rows": total_rows,
        "total_segment_evidence_calls": total_segment_calls,
        "total_post_block_candidates_text_len_ge_11": total_candidates,
        "candidate_only_call_rate": total_candidates / total_rows if total_rows else 0.0,
        "candidate_only_possible_skip_rate": 1.0 - (total_candidates / total_rows if total_rows else 0.0),
        "total_duration_s": total_duration,
        "model_segment_features": [
            "segment_max_score",
            "segment_kept_ratio",
            "segment_fallback_used",
            "segment_mean_score for post_asr_block",
        ],
        "verdict": "do_not_skip_segment_evidence_without_retraining_and_full_rerun",
        "runs": summaries,
        "risk_csv": args.risk_csv,
        "notes": [
            "The audit estimates opportunity only; it does not prove runtime savings.",
            "Skipping segment evidence would change calibrated model inputs and post-ASR block behavior.",
            "Any implementation must be validated with full A and locked stress metrics.",
        ],
    }
    write_csv(args.output_csv, summaries)
    write_csv(args.risk_csv, risk_rows)
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    Path(args.report_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report_md).write_text(render_report(summary, summaries), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"output_csv: {args.output_csv}")
    print(f"risk_csv: {args.risk_csv}")
    print(f"report_md: {args.report_md}")


if __name__ == "__main__":
    main()
