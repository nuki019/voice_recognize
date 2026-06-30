from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_MODULES = {
    "v17": "outputs/v17_difficulty_router_shadow_summary.json",
    "v18": "outputs/v18_dynamic_segment_evidence_summary.json",
    "v19": "outputs/v19_hardpath_enhancement_summary.json",
    "v19b": "outputs/v19_target_preservation_summary.json",
    "v20": "outputs/v20_fastpath_acceleration_summary.json",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate whether V17-V20 evidence allows creating a V21 difficulty-aware "
            "runtime profile. This script is audit-only and does not run inference."
        )
    )
    parser.add_argument("--v17-summary", default=DEFAULT_MODULES["v17"])
    parser.add_argument("--v18-summary", default=DEFAULT_MODULES["v18"])
    parser.add_argument("--v19-summary", default=DEFAULT_MODULES["v19"])
    parser.add_argument("--v19b-summary", default=DEFAULT_MODULES["v19b"])
    parser.add_argument("--v20-summary", default=DEFAULT_MODULES["v20"])
    parser.add_argument("--summary-json", default="outputs/v21_difficulty_aware_integration_gate_summary.json")
    parser.add_argument("--report-md", default="docs/v21_difficulty_aware_integration_gate.md")
    return parser.parse_args()


def read_json(path: str | Path) -> dict[str, Any] | None:
    file_path = Path(path)
    if not file_path.exists():
        return None
    return json.loads(file_path.read_text(encoding="utf-8"))


def fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def status_is_not_default(data: dict[str, Any] | None) -> bool:
    if not data:
        return False
    return data.get("default_profile_unchanged") == "v5_post_block" and str(data.get("status", "")).endswith(
        "not_default"
    )


def evaluate_v17(data: dict[str, Any] | None, path: str) -> dict[str, Any]:
    if not data:
        return {
            "module": "V17 shadow router",
            "summary_path": path,
            "evidence_status": "missing",
            "promotion_gate": "fail",
            "key_metric": "-",
            "verdict": "missing_v17_shadow_summary",
            "reason": "缺少 V17 route shadow 证据，不能做统一路由集成。",
        }
    datasets = data.get("datasets") if isinstance(data.get("datasets"), list) else []
    existing = [item for item in datasets if item.get("exists")]
    missing_rate_ok = all(
        float((item.get("feature_missing_flags") or {}).get("missing_rate", 0.0) or 0.0) < 0.01
        for item in existing
    )
    rows = sum(int((item.get("overall") or {}).get("rows") or 0) for item in existing)
    gate = "pass_shadow_only" if status_is_not_default(data) and rows > 0 and missing_rate_ok else "fail"
    return {
        "module": "V17 shadow router",
        "summary_path": path,
        "evidence_status": data.get("status", "-"),
        "promotion_gate": gate,
        "key_metric": f"rows={rows}",
        "verdict": "shadow_tagging_available_not_runtime_profile" if gate == "pass_shadow_only" else "shadow_gate_failed",
        "reason": "已具备 route/difficulty 离线标签，可用于审计；但它只是不改输出的 shadow mode，不是可提交 profile。",
    }


def evaluate_v18(data: dict[str, Any] | None, path: str) -> dict[str, Any]:
    if not data:
        return {
            "module": "V18 dynamic segment evidence",
            "summary_path": path,
            "evidence_status": "missing",
            "promotion_gate": "fail",
            "key_metric": "-",
            "verdict": "missing_v18_summary",
            "reason": "缺少 segment evidence 窗口审计，不能证明效率收益。",
        }
    overall = data.get("overall") or {}
    saved_rate = float(overall.get("metric_safe_saved_rate") or 0.0)
    verdict = str(data.get("verdict") or "")
    gate = "fail" if "do_not_promote" in verdict or saved_rate < 0.05 else "requires_online_validation"
    return {
        "module": "V18 dynamic segment evidence",
        "summary_path": path,
        "evidence_status": data.get("status", "-"),
        "promotion_gate": gate,
        "key_metric": f"metric_safe_saved_rate={fmt(saved_rate)}",
        "verdict": verdict,
        "reason": "窗口节省率过低，且 metric-safe 会改变 segment 特征；收益不足以承担 CER/RR 风险。",
    }


def evaluate_v19(data: dict[str, Any] | None, path: str) -> dict[str, Any]:
    if not data:
        return {
            "module": "V19 hardpath trigger",
            "summary_path": path,
            "evidence_status": "missing",
            "promotion_gate": "fail",
            "key_metric": "-",
            "verdict": "missing_v19_summary",
            "reason": "缺少 HardPath 增强触发审计。",
        }
    gates = data.get("gates") or {}
    locked_gate = gates.get("v19_plan_literal_locked_stress")
    recommended = data.get("recommended_v19b_trigger") or {}
    locked_rate = recommended.get("locked_stress_trigger_rate")
    gate = "fail" if locked_gate == "fail" else "requires_enhancement_validation"
    return {
        "module": "V19 hardpath trigger",
        "summary_path": path,
        "evidence_status": data.get("status", "-"),
        "promotion_gate": gate,
        "key_metric": f"plan_locked_gate={locked_gate}; v19b_locked_rate={fmt(locked_rate)}",
        "verdict": data.get("verdict", "-"),
        "reason": "原计划触发条件在 locked stress 上过宽；窄触发只够进入 V19b 研究，不能直接集成。",
    }


def evaluate_v19b(data: dict[str, Any] | None, path: str) -> dict[str, Any]:
    if not data:
        return {
            "module": "V19b target preservation",
            "summary_path": path,
            "evidence_status": "missing",
            "promotion_gate": "fail",
            "key_metric": "-",
            "verdict": "missing_v19b_summary",
            "reason": "缺少目标保留性检查，不能进入增强后 ASR 复跑。",
        }
    pass_rate = float(data.get("preservation_pass_rate") or 0.0)
    verdict = str(data.get("verdict") or "")
    gate = "fail" if "do_not_promote" in verdict or pass_rate < 0.80 else "requires_online_asr_rerun"
    return {
        "module": "V19b target preservation",
        "summary_path": path,
        "evidence_status": data.get("status", "-"),
        "promotion_gate": gate,
        "key_metric": f"preservation_pass_rate={fmt(pass_rate)}",
        "verdict": verdict,
        "reason": "增强后目标保留通过率过低，未进入 ASR 复跑；不能作为 HardPath 在线增强。",
    }


def evaluate_v20(data: dict[str, Any] | None, path: str) -> dict[str, Any]:
    if not data:
        return {
            "module": "V20 fastpath acceleration",
            "summary_path": path,
            "evidence_status": "missing",
            "promotion_gate": "fail",
            "key_metric": "-",
            "verdict": "missing_v20_summary",
            "reason": "缺少 FastPath 加速收益上界审计。",
        }
    gates = data.get("gates") or {}
    saving_rate = float(data.get("max_50pct_saving_rate") or 0.0)
    verdict = str(data.get("verdict") or "")
    gate = "fail" if gates.get("saving_gate") == "fail" or "do_not_promote" in verdict else "requires_delta_validation"
    return {
        "module": "V20 fastpath acceleration",
        "summary_path": path,
        "evidence_status": data.get("status", "-"),
        "promotion_gate": gate,
        "key_metric": f"max_50pct_saving_rate={fmt(saving_rate)}",
        "verdict": verdict,
        "reason": "FastPath 覆盖率低，全量节省上界不足；未做 FP16/ONNX 逐条一致性验证。",
    }


def build_summary(args: argparse.Namespace) -> dict[str, Any]:
    paths = {
        "v17": args.v17_summary,
        "v18": args.v18_summary,
        "v19": args.v19_summary,
        "v19b": args.v19b_summary,
        "v20": args.v20_summary,
    }
    data = {key: read_json(path) for key, path in paths.items()}
    modules = [
        evaluate_v17(data["v17"], paths["v17"]),
        evaluate_v18(data["v18"], paths["v18"]),
        evaluate_v19(data["v19"], paths["v19"]),
        evaluate_v19b(data["v19b"], paths["v19b"]),
        evaluate_v20(data["v20"], paths["v20"]),
    ]
    failed = [item for item in modules if item["promotion_gate"] == "fail"]
    integration_allowed = not failed and all(
        item["promotion_gate"] in {"pass_shadow_only", "pass", "requires_delta_validation"}
        for item in modules
    )
    # V21 requires all underlying modules to be online-validated, not merely
    # audit candidates. The current evidence should therefore remain no-go.
    integration_allowed = False if any(item["promotion_gate"] != "pass" for item in modules[1:]) else integration_allowed
    verdict = (
        "allow_research_profile_after_full_online_validation"
        if integration_allowed
        else "do_not_create_v21_runtime_profile_dependency_gates_failed"
    )
    return {
        "schema_version": 1,
        "profile": "v21_difficulty_aware_integration_gate",
        "status": "integration_gate_failed_not_default" if not integration_allowed else "integration_candidate_not_default",
        "default_profile_unchanged": "v5_post_block",
        "fallback_order": ["v5_post_block", "v42_balanced", "v2_safe"],
        "faq_constraints": {
            "final_basis": "B set + script review + objective metrics",
            "weights": {"cer": 0.40, "rr": 0.40, "efficiency": 0.20},
            "efficiency_split": {"runtime": 0.10, "memory": 0.10},
            "submission_json_extra_fields": "not_required_and_should_not_add_local_fields",
            "wake_audio_scoring": "not_transcribed; only command audio is scored",
        },
        "module_gates": modules,
        "failed_modules": [item["module"] for item in failed],
        "integration_allowed": integration_allowed,
        "verdict": verdict,
        "decision": {
            "create_v21_runtime_profile": integration_allowed,
            "wire_run_final_default": False,
            "next_efficiency_direction": "batch ASR / batch speaker scoring / cross-stage cache",
            "next_quality_direction": "failure-case data loop before new enhancement modules",
        },
        "outputs": {
            "summary_json": args.summary_json,
            "report_md": args.report_md,
        },
    }


def render_report(summary: dict[str, Any]) -> str:
    lines = [
        "# XH-202615 V21 难度感知集成门禁报告",
        "",
        "本文档记录 V21 `v21_difficulty_aware` 是否允许进入运行链路的最终门禁判断。本阶段只做集成门禁审计，不创建在线 profile，不修改 `run_final.ps1`，不改变默认提交策略。",
        "",
        "## 1. FAQ 约束",
        "",
        "- A 集只用于开发和调参，最终入围依据是 B 集成绩、提交脚本核查和客观指标。",
        "- 客观权重为 CER 40%、RR 40%、效率 20%，其中推理时间 10%、内存占用 10%。",
        "- 正样本误拒按删除错误计入 CER；负样本只统计 RR。",
        "- 提交 JSON 不需要也不应额外增加 RR、内存、runtime、`label`、`cer`、`ref_chars` 等本地字段。",
        "- 唤醒音频不执行识别统计，只能作为目标说话人/相似度条件；待识别音频才参与评分。",
        "",
        "## 2. 默认提交边界",
        "",
        "```text",
        "default profile = v5_post_block",
        "fallback order = v5_post_block -> v42_balanced -> v2_safe",
        "V21 online wiring = disabled",
        "run_final.ps1 default = unchanged",
        "```",
        "",
        "## 3. 单模块门禁",
        "",
        "| Module | Evidence | Gate | Key metric | Verdict | Reason |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for item in summary["module_gates"]:
        lines.append(
            "| "
            + " | ".join(
                [
                    item["module"],
                    f"`{item['summary_path']}`",
                    f"`{item['promotion_gate']}`",
                    f"`{item['key_metric']}`",
                    f"`{item['verdict']}`",
                    item["reason"],
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## 4. 集成判定",
            "",
            f"- 当前判定：`{summary['verdict']}`。",
            f"- 是否允许创建 V21 runtime profile：`{str(summary['decision']['create_v21_runtime_profile']).lower()}`。",
            "- V17 只通过了 shadow tagging，适合继续做离线分桶和诊断。",
            "- V18、V19b、V20 没有通过晋级门槛；V19 原计划触发条件也未通过 locked stress 宽度门禁。",
            "- 因依赖门禁未过，不能把 `v21_difficulty_aware` 接入 `run_final.ps1`，也不能把它作为最终默认提交。",
            "",
            "## 5. 后续方向",
            "",
            "1. 质量方向：先围绕多模型共错样本和人工试听归因做数据闭环，不继续叠加未验证增强模块。",
            "2. 效率方向：优先研究 ASR 批处理、speaker/segment evidence 批处理、跨阶段缓存；不要只做 FastPath FP16。",
            "3. 若未来重启 V21，必须先让 V18/V19b/V20 各自通过 full A、locked/independent stress、runtime、显存和逐条 JSON 一致性门禁。",
            "4. 所有研究 profile 继续保持可一键回退，最终提交默认仍为 `v5_post_block`。",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    summary = build_summary(args)
    summary_path = Path(args.summary_json)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report_path = Path(args.report_md)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_report(summary), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ["status", "verdict", "failed_modules"]}, ensure_ascii=False, indent=2))
    print(f"wrote: {args.summary_json}")
    print(f"wrote: {args.report_md}")


if __name__ == "__main__":
    main()
