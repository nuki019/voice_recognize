from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize fixed conditional-denoise gates across pressure, Full A, and locked stress."
    )
    parser.add_argument("--config", default="configs/speaker_aware_v15_conditional_denoise_trigger.yaml")
    parser.add_argument(
        "--pressure-summary",
        default="outputs/grayzone_acoustic_wiener_agc_ablation_summary.json",
    )
    parser.add_argument(
        "--full-a-summary",
        default="outputs/v15_conditional_denoise_full_a_summary.json",
    )
    parser.add_argument(
        "--locked-stress-summary",
        default="outputs/v15_conditional_denoise_locked_b_summary.json",
    )
    parser.add_argument("--max-trigger-rate", type=float, default=0.10)
    parser.add_argument("--max-runtime-overhead", type=float, default=0.10)
    parser.add_argument(
        "--summary-json",
        default="outputs/v15_conditional_denoise_gate_review_summary.json",
    )
    parser.add_argument(
        "--report-md",
        default="docs/v15_conditional_denoise_gate_review.md",
    )
    return parser.parse_args()


def read_json(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object.")
    return payload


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


def metric_delta(summary: dict[str, Any], key: str) -> float | None:
    delta = summary.get("delta") if isinstance(summary.get("delta"), dict) else {}
    return safe_float(delta.get(key))


def runtime_overhead(summary: dict[str, Any]) -> float | None:
    delta = summary.get("delta") if isinstance(summary.get("delta"), dict) else {}
    return safe_float(delta.get("runtime_overhead_estimated"))


def pressure_row(summary: dict[str, Any]) -> dict[str, Any]:
    raw = summary.get("raw") if isinstance(summary.get("raw"), dict) else {}
    denoise = summary.get("denoise") if isinstance(summary.get("denoise"), dict) else {}
    delta = summary.get("delta") if isinstance(summary.get("delta"), dict) else {}
    runtime_delta = delta.get("runtime") if isinstance(delta.get("runtime"), dict) else {}
    return {
        "name": "acoustic_grayzone_full_denoise",
        "rule": "wiener_agc on all fixed acoustic grayzone samples",
        "raw_cer": raw.get("cer"),
        "candidate_cer": denoise.get("cer"),
        "delta_cer": delta.get("cer"),
        "raw_rr": raw.get("rr"),
        "candidate_rr": denoise.get("rr"),
        "delta_rr": delta.get("rr"),
        "trigger_count": summary.get("pos_samples", 0) + summary.get("neg_samples", 0),
        "trigger_rate": 1.0,
        "changed_rows": summary.get("sample_changes", {}).get("changed_rows"),
        "runtime_overhead": (
            safe_float(runtime_delta.get("duration_s")) / safe_float(raw.get("runtime", {}).get("duration_s"))
            if safe_float(raw.get("runtime", {}).get("duration_s"))
            else None
        ),
        "verdict": summary.get("verdict"),
        "role": "pressure_signal_only",
    }


def conditional_row(name: str, summary: dict[str, Any]) -> dict[str, Any]:
    raw = summary.get("raw") if isinstance(summary.get("raw"), dict) else {}
    conditional = summary.get("conditional") if isinstance(summary.get("conditional"), dict) else {}
    delta = summary.get("delta") if isinstance(summary.get("delta"), dict) else {}
    return {
        "name": name,
        "rule": summary.get("rule"),
        "raw_cer": raw.get("cer"),
        "candidate_cer": conditional.get("cer"),
        "delta_cer": delta.get("cer"),
        "raw_rr": raw.get("rr"),
        "candidate_rr": conditional.get("rr"),
        "delta_rr": delta.get("rr"),
        "trigger_count": summary.get("trigger_count"),
        "trigger_rate": summary.get("trigger_rate"),
        "changed_rows": summary.get("changed_rows"),
        "runtime_overhead": delta.get("runtime_overhead_estimated"),
        "verdict": summary.get("verdict"),
        "role": "fixed_rule_validation",
    }


def gate_passes(row: dict[str, Any], max_trigger_rate: float, max_runtime_overhead: float) -> dict[str, bool]:
    delta_cer = safe_float(row.get("delta_cer"))
    delta_rr = safe_float(row.get("delta_rr"))
    trigger_rate = safe_float(row.get("trigger_rate"))
    overhead = safe_float(row.get("runtime_overhead"))
    return {
        "cer_non_regression": delta_cer is not None and delta_cer <= 0.0,
        "rr_non_regression": delta_rr is not None and delta_rr >= 0.0,
        "trigger_rate_ok": trigger_rate is not None and trigger_rate <= max_trigger_rate,
        "runtime_overhead_ok": overhead is not None and overhead <= max_runtime_overhead,
    }


def render_report(summary: dict[str, Any]) -> None:
    rows = summary["rows"]
    gates = summary["gates"]
    lines = [
        "# XH-202615 V15 条件触发降噪 Gate Review",
        "",
        "本文档合并 `acoustic grayzone`、Full A 与 locked stress 的固定降噪证据。它只审查是否值得进入下一阶段，不修改默认 `run_final.ps1`，也不把 `wiener_agc` 接入正式提交链路。",
        "",
        "## 1. FAQ 边界",
        "",
        "- A 集是开发集，最终入围看 B 集、提交脚本核查和效率。",
        "- CER 40%、RR 40%、效率 20%；推理时间和内存都要计入最终考虑。",
        "- 正样本误拒按删除错误计入 CER；负样本非空输出计为 false accept。",
        "- 最终 JSON 不应额外加入 RR、内存、`label`、`cer`、`ref_chars` 等本地字段。",
        "- 唤醒音频不执行识别，统计的是待识别命令音频结果。",
        "",
        "## 2. 证据矩阵",
        "",
        "| Dataset | Rule | ΔCER | ΔRR | Trigger Rate | Changed | Runtime Overhead | Role | Verdict |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{row['name']}`",
                    str(row.get("rule") or ""),
                    fmt(row.get("delta_cer")),
                    fmt(row.get("delta_rr")),
                    fmt(row.get("trigger_rate")),
                    fmt(row.get("changed_rows"), 0),
                    fmt(row.get("runtime_overhead")),
                    row.get("role") or "",
                    str(row.get("verdict") or ""),
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## 3. Gate 判断",
            "",
            "| Gate | acoustic grayzone | full A | locked stress |",
            "| --- | --- | --- | --- |",
        ]
    )
    for gate_name in ["cer_non_regression", "rr_non_regression", "trigger_rate_ok", "runtime_overhead_ok"]:
        values = []
        for row_name in ["acoustic_grayzone_full_denoise", "full_a_fixed_rule", "locked_stress_fixed_rule"]:
            item = gates.get(row_name, {})
            values.append("pass" if item.get(gate_name) else "fail")
        lines.append(f"| `{gate_name}` | {' | '.join(values)} |")

    lines.extend(
        [
            "",
            "## 4. 结论",
            "",
            f"- 默认提交策略：`{summary['default_profile_decision']}`。",
            f"- 条件降噪候选状态：`{summary['candidate_status']}`。",
            "- `acoustic grayzone` 的全量降噪结果说明前端处理有真实信号，但它是困难子集，不是 full A 或 B 集分布。",
            "- Full A 固定规则收益很小，来自少数触发样本；locked stress 无退化但也无收益。",
            "- 因此当前只能进入“可选在线 wiring 实验”阶段，不能替换默认 `v5_post_block`。",
            "",
            "## 5. 下一步固定执行",
            "",
            "1. 若继续推进，只能实现一个非默认 profile，例如 `v15_conditional_denoise_online`，规则固定为 `post_asr_blocked == true AND cmd_snr_db <= 10`。",
            "2. online wiring 后必须重跑 full A 与 locked stress，且不得重新调阈值。",
            "3. 验收必须同时报告 CER、RR、触发率、总耗时、RTF、CUDA peak、ASR calls、segment evidence calls 和失败样本。",
            "4. 如果 online 结果相对 raw V5 的 CER/RR 漂移超过门禁，或耗时增幅超过 10%，保持 research-only。",
        ]
    )
    Path(summary["report_md"]).parent.mkdir(parents=True, exist_ok=True)
    Path(summary["report_md"]).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    pressure = read_json(args.pressure_summary)
    full_a = read_json(args.full_a_summary)
    locked = read_json(args.locked_stress_summary)
    rows = [
        pressure_row(pressure),
        conditional_row("full_a_fixed_rule", full_a),
        conditional_row("locked_stress_fixed_rule", locked),
    ]
    gates = {
        row["name"]: gate_passes(row, args.max_trigger_rate, args.max_runtime_overhead)
        for row in rows
    }
    full_a_gates = gates["full_a_fixed_rule"]
    locked_gates = gates["locked_stress_fixed_rule"]
    fixed_rule_metric_gates_pass = all(full_a_gates.values()) and all(locked_gates.values())
    summary = {
        "schema_version": 1,
        "config": args.config,
        "pressure_summary": args.pressure_summary,
        "full_a_summary": args.full_a_summary,
        "locked_stress_summary": args.locked_stress_summary,
        "max_trigger_rate": args.max_trigger_rate,
        "max_runtime_overhead": args.max_runtime_overhead,
        "rows": rows,
        "gates": gates,
        "fixed_rule_metric_gates_pass": fixed_rule_metric_gates_pass,
        "candidate_status": (
            "offline_candidate_passes_metric_gates_pending_online_wiring"
            if fixed_rule_metric_gates_pass
            else "research_only_until_metric_gates_pass"
        ),
        "default_profile_decision": "keep_v5_post_block",
        "report_md": args.report_md,
        "notes": [
            "This review combines fixed offline evidence only.",
            "The acoustic grayzone full-denoise row is a pressure signal, not the fixed Full A rule.",
            "Do not tune thresholds on these reviewed manifests.",
        ],
    }
    Path(args.summary_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary_json).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    render_report(summary)
    print(
        json.dumps(
            {
                "candidate_status": summary["candidate_status"],
                "default_profile_decision": summary["default_profile_decision"],
                "report_md": args.report_md,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
