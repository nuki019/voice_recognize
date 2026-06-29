from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from collections import defaultdict
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .metrics import cer_counts
from .metrics import normalize_text


DEFAULT_DATASETS = [
    ("full_a", "outputs/v17_route_shadow_full_a.csv"),
    ("locked_stress", "outputs/v17_route_shadow_locked_b.csv"),
]


@dataclass(frozen=True)
class HardPathRule:
    name: str
    max_speech_ratio: float
    max_snr_db: float | None
    max_segment_mean: float | None
    max_speaker_score: float | None
    require_noise_floor: bool = True
    require_low_decision_margin: bool = False
    require_current_error: bool = False

    def describe(self) -> str:
        parts = ["route_tag == HardPath"]
        if self.require_noise_floor:
            parts.append("noise_floor_flag == true")
        parts.append(f"cmd_speech_ratio < {self.max_speech_ratio}")
        if self.max_snr_db is not None:
            parts.append(f"cmd_snr_db <= {self.max_snr_db}")
        if self.max_segment_mean is not None:
            parts.append(f"segment_mean_score <= {self.max_segment_mean}")
        if self.max_speaker_score is not None:
            parts.append(f"speaker_score <= {self.max_speaker_score}")
        if self.require_low_decision_margin:
            parts.append("decision_margin_bucket == low")
        if self.require_current_error:
            parts.append("metric_error_type != ok")
        return " AND ".join(parts)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit V19 HardPath enhancement triggers before implementing any online enhancement. "
            "Labels/metric_error_type are used only for offline scoring and upper-bound diagnostics."
        )
    )
    parser.add_argument(
        "--dataset",
        action="append",
        default=None,
        help="Dataset spec NAME,ROUTE_CSV. Defaults cover full A and locked stress V17 route CSVs.",
    )
    parser.add_argument("--trigger-csv", default="outputs/v19_hardpath_trigger_samples.csv")
    parser.add_argument("--summary-json", default="outputs/v19_hardpath_enhancement_summary.json")
    parser.add_argument("--report-md", default="docs/v19_hardpath_enhancement_results.md")
    parser.add_argument("--max-trigger-rate-full-a", type=float, default=0.15)
    parser.add_argument("--max-trigger-rate-locked-stress", type=float, default=0.15)
    parser.add_argument("--max-report-rows", type=int, default=32)
    return parser.parse_args()


def parse_dataset_specs(values: list[str] | None) -> list[tuple[str, str]]:
    if not values:
        return DEFAULT_DATASETS
    specs: list[tuple[str, str]] = []
    for value in values:
        parts = [item.strip() for item in value.split(",")]
        if len(parts) != 2:
            raise ValueError(f"--dataset must be NAME,ROUTE_CSV, got: {value}")
        specs.append((parts[0], parts[1]))
    return specs


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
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


def to_float(value: Any, default: float | None = None) -> float | None:
    try:
        if value is None or str(value).strip() == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def to_bool(value: Any) -> bool:
    return str(value or "").strip().lower() in {"true", "1", "yes", "y"}


def is_positive(row: dict[str, Any]) -> bool:
    return bool(str(row.get("label") or "").strip())


def current_error_type(row: dict[str, Any]) -> str:
    existing = str(row.get("metric_error_type") or "").strip()
    if existing:
        return existing
    if is_positive(row):
        edits, _ = cer_counts(str(row.get("label") or ""), str(row.get("content") or ""))
        if edits == 0:
            return "ok"
        if not normalize_text(str(row.get("content") or "")):
            return "positive_false_reject"
        return "positive_transcription_error"
    if normalize_text(str(row.get("content") or "")):
        return "negative_false_accept"
    return "ok"


def build_rules() -> list[HardPathRule]:
    return [
        HardPathRule(
            name="v19_plan_literal",
            max_speech_ratio=0.25,
            max_snr_db=None,
            max_segment_mean=None,
            max_speaker_score=None,
            require_noise_floor=True,
        ),
        HardPathRule(
            name="low_speech_low_snr",
            max_speech_ratio=0.15,
            max_snr_db=8.0,
            max_segment_mean=None,
            max_speaker_score=None,
            require_noise_floor=True,
        ),
        HardPathRule(
            name="low_speech_low_segment",
            max_speech_ratio=0.20,
            max_snr_db=None,
            max_segment_mean=0.28,
            max_speaker_score=None,
            require_noise_floor=True,
        ),
        HardPathRule(
            name="low_speech_low_margin",
            max_speech_ratio=0.20,
            max_snr_db=None,
            max_segment_mean=None,
            max_speaker_score=None,
            require_noise_floor=True,
            require_low_decision_margin=True,
        ),
        HardPathRule(
            name="very_low_speech_low_segment",
            max_speech_ratio=0.10,
            max_snr_db=None,
            max_segment_mean=0.28,
            max_speaker_score=None,
            require_noise_floor=True,
        ),
        HardPathRule(
            name="ultra_low_speech_snr6",
            max_speech_ratio=0.03,
            max_snr_db=6.0,
            max_segment_mean=None,
            max_speaker_score=None,
            require_noise_floor=True,
        ),
        HardPathRule(
            name="ultra_low_speech_snr6_low_speaker",
            max_speech_ratio=0.03,
            max_snr_db=6.0,
            max_segment_mean=None,
            max_speaker_score=0.40,
            require_noise_floor=True,
        ),
        HardPathRule(
            name="ultra_low_speech_snr5",
            max_speech_ratio=0.03,
            max_snr_db=5.0,
            max_segment_mean=None,
            max_speaker_score=None,
            require_noise_floor=True,
        ),
        HardPathRule(
            name="ultra_low_speech_snr5_low_segment",
            max_speech_ratio=0.03,
            max_snr_db=5.0,
            max_segment_mean=0.28,
            max_speaker_score=None,
            require_noise_floor=True,
        ),
        HardPathRule(
            name="low_speech_low_snr_low_segment",
            max_speech_ratio=0.15,
            max_snr_db=8.0,
            max_segment_mean=0.28,
            max_speaker_score=None,
            require_noise_floor=True,
        ),
        HardPathRule(
            name="low_speech_low_snr_low_speaker",
            max_speech_ratio=0.15,
            max_snr_db=8.0,
            max_segment_mean=None,
            max_speaker_score=0.42,
            require_noise_floor=True,
        ),
        HardPathRule(
            name="oracle_error_upper_bound",
            max_speech_ratio=0.25,
            max_snr_db=None,
            max_segment_mean=None,
            max_speaker_score=None,
            require_noise_floor=True,
            require_current_error=True,
        ),
    ]


def matches_rule(row: dict[str, Any], rule: HardPathRule) -> bool:
    if row.get("route_tag") != "HardPath":
        return False
    if rule.require_noise_floor and not to_bool(row.get("noise_floor_flag")):
        return False
    speech_ratio = to_float(row.get("cmd_speech_ratio"), 1.0)
    if speech_ratio is None or speech_ratio >= rule.max_speech_ratio:
        return False
    snr = to_float(row.get("cmd_snr_db"))
    if rule.max_snr_db is not None and (snr is None or snr > rule.max_snr_db):
        return False
    segment_mean = to_float(row.get("segment_mean_score"))
    if rule.max_segment_mean is not None and (segment_mean is None or segment_mean > rule.max_segment_mean):
        return False
    speaker_score = to_float(row.get("speaker_score"))
    if rule.max_speaker_score is not None and (speaker_score is None or speaker_score > rule.max_speaker_score):
        return False
    if rule.require_low_decision_margin and row.get("decision_margin_bucket") != "low":
        return False
    if rule.require_current_error and current_error_type(row) == "ok":
        return False
    return True


def summarize_base(rows: list[dict[str, Any]]) -> dict[str, Any]:
    positives = [row for row in rows if is_positive(row)]
    negatives = [row for row in rows if not is_positive(row)]
    pos_edits = 0
    pos_ref = 0
    for row in positives:
        edits, ref = cer_counts(str(row.get("label") or ""), str(row.get("content") or ""))
        pos_edits += edits
        pos_ref += ref
    neg_rejects = sum(1 for row in negatives if not normalize_text(str(row.get("content") or "")))
    return {
        "rows": len(rows),
        "positive_rows": len(positives),
        "negative_rows": len(negatives),
        "cer": pos_edits / pos_ref if pos_ref else None,
        "edits": pos_edits,
        "ref_chars": pos_ref,
        "rr": neg_rejects / len(negatives) if negatives else None,
        "negative_rejects": neg_rejects,
        "false_accepts": len(negatives) - neg_rejects,
    }


def evaluate_rule(dataset: str, rows: list[dict[str, Any]], rule: HardPathRule) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    triggered = [row for row in rows if matches_rule(row, rule)]
    positive = [row for row in triggered if is_positive(row)]
    negative = [row for row in triggered if not is_positive(row)]
    errors = Counter(current_error_type(row) for row in triggered)
    pos_error_rows = [row for row in positive if current_error_type(row) != "ok"]
    neg_error_rows = [row for row in negative if current_error_type(row) != "ok"]
    possible_pos_edit_reduction = 0
    possible_pos_ref = 0
    for row in pos_error_rows:
        edits, ref = cer_counts(str(row.get("label") or ""), str(row.get("content") or ""))
        possible_pos_edit_reduction += edits
        possible_pos_ref += ref
    trigger_rows: list[dict[str, Any]] = []
    for row in triggered:
        trigger_rows.append(
            {
                "dataset": dataset,
                "rule": rule.name,
                "id": row.get("id", ""),
                "split": "pos" if is_positive(row) else "neg",
                "metric_error_type": current_error_type(row),
                "label": row.get("label", ""),
                "content": row.get("content", ""),
                "route_reason": row.get("route_reason", ""),
                "cmd_speech_ratio": row.get("cmd_speech_ratio", ""),
                "cmd_snr_db": row.get("cmd_snr_db", ""),
                "noise_floor_flag": row.get("noise_floor_flag", ""),
                "speaker_score": row.get("speaker_score", ""),
                "segment_mean_score": row.get("segment_mean_score", ""),
                "segment_max_score": row.get("segment_max_score", ""),
                "decision_margin_bucket": row.get("decision_margin_bucket", ""),
                "domain_score": row.get("domain_score", ""),
            }
        )
    return (
        {
            "dataset": dataset,
            "rule": rule.name,
            "description": rule.describe(),
            "rows": len(rows),
            "trigger_count": len(triggered),
            "trigger_rate": len(triggered) / len(rows) if rows else 0.0,
            "pos_trigger_count": len(positive),
            "neg_trigger_count": len(negative),
            "ok_trigger_count": errors.get("ok", 0),
            "error_trigger_count": len(triggered) - errors.get("ok", 0),
            "precision_error_coverage": (len(triggered) - errors.get("ok", 0)) / len(triggered) if triggered else 0.0,
            "positive_error_triggers": len(pos_error_rows),
            "negative_false_accept_triggers": len(neg_error_rows),
            "possible_pos_edit_reduction_oracle": possible_pos_edit_reduction,
            "possible_pos_ref_chars": possible_pos_ref,
            "error_type_counts": dict(errors),
        },
        trigger_rows,
    )


def group_rule_summaries(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    by_rule: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in summaries:
        by_rule[item["rule"]].append(item)
    out: dict[str, Any] = {}
    for rule, items in sorted(by_rule.items()):
        rows = sum(int(item["rows"]) for item in items)
        triggers = sum(int(item["trigger_count"]) for item in items)
        error_triggers = sum(int(item["error_trigger_count"]) for item in items)
        out[rule] = {
            "rows": rows,
            "trigger_count": triggers,
            "trigger_rate": triggers / rows if rows else 0.0,
            "error_trigger_count": error_triggers,
            "precision_error_coverage": error_triggers / triggers if triggers else 0.0,
            "possible_pos_edit_reduction_oracle": sum(
                int(item["possible_pos_edit_reduction_oracle"]) for item in items
            ),
            "datasets": items,
        }
    return out


def fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_rule_table(rows: list[dict[str, Any]], max_rows: int) -> list[str]:
    lines = [
        "| Dataset | Rule | Triggers | Rate | Error precision | Pos error | Neg FA | Oracle pos edit reduction |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    rule_order = {
        "v19_plan_literal": 0,
        "very_low_speech_low_segment": 1,
        "low_speech_low_snr_low_segment": 2,
        "ultra_low_speech_snr6": 3,
        "ultra_low_speech_snr6_low_speaker": 4,
        "ultra_low_speech_snr5": 5,
        "ultra_low_speech_snr5_low_segment": 6,
        "low_speech_low_snr_low_speaker": 7,
        "low_speech_low_snr": 8,
        "low_speech_low_segment": 9,
        "low_speech_low_margin": 10,
        "oracle_error_upper_bound": 11,
    }
    dataset_order = {"full_a": 0, "locked_stress": 1}
    ordered = sorted(
        rows,
        key=lambda item: (
            rule_order.get(str(item["rule"]), 99),
            dataset_order.get(str(item["dataset"]), 99),
        ),
    )
    for item in ordered[:max_rows]:
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{item['dataset']}`",
                    f"`{item['rule']}`",
                    str(item["trigger_count"]),
                    fmt(item["trigger_rate"]),
                    fmt(item["precision_error_coverage"]),
                    str(item["positive_error_triggers"]),
                    str(item["negative_false_accept_triggers"]),
                    str(item["possible_pos_edit_reduction_oracle"]),
                ]
            )
            + " |"
        )
    return lines


def render_report(summary: dict[str, Any], max_rows: int) -> str:
    lines = [
        "# XH-202615 V19 HardPath Enhancement Trigger Audit",
        "",
        "本文档记录 V19 HardPath 条件增强的触发审计。当前只评估触发覆盖、风险和 oracle 上界，不执行降噪/软掩码，不生成或修改提交 JSON，也不接入 `run_final.ps1` 默认 profile。",
        "",
        "## 1. 边界",
        "",
        "- 默认提交仍为 `v5_post_block`。",
        "- FAQ 约束保持不变：最终看 B 集、CER/RR 和效率；提交 JSON 不添加本地字段。",
        "- 触发审计可使用 `label/metric_error_type` 计算上界，但这些字段不得进入真实推理规则。",
        "- V15 online 已显示降噪会带来 CER 轻微退化和耗时增加，因此 V19 必须先证明触发足够窄。",
        "",
        "## 2. Baseline",
        "",
        "| Dataset | Rows | Pos | CER | Neg | RR | False accepts |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for dataset, item in summary["baseline"].items():
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{dataset}`",
                    str(item["rows"]),
                    str(item["positive_rows"]),
                    fmt(item["cer"]),
                    str(item["negative_rows"]),
                    fmt(item["rr"]),
                    str(item["false_accepts"]),
                ]
            )
            + " |"
        )
    lines.extend(["", "## 3. Trigger Rules", ""])
    lines.extend(render_rule_table(summary["rule_dataset_summaries"], max_rows))
    lines.extend(
        [
            "",
            "## 4. Gate 判定",
            "",
            "| Gate | Result | 说明 |",
            "| --- | --- | --- |",
            f"| V19 plan literal full A trigger <= {summary['gates']['max_trigger_rate_full_a']} | {summary['gates']['v19_plan_literal_full_a']} | 触发率见规则表 |",
            f"| V19 plan literal locked stress trigger <= {summary['gates']['max_trigger_rate_locked_stress']} | {summary['gates']['v19_plan_literal_locked_stress']} | locked stress 上不能过宽 |",
            f"| Best fixed rule trigger gate | {summary['gates']['best_fixed_rule']} | 必须同时满足 full A 和 locked stress 触发率 |",
            "| Online promotion | fail | 本轮未做增强和目标保留性复核，不允许接入默认 |",
            "",
            "## 5. 结论",
            "",
            f"- 当前判定：`{summary['verdict']}`。",
            "- 原计划字面规则 `route_tag == HardPath AND cmd_speech_ratio < 0.25 AND noise_floor_flag == true` 在 locked stress 上过宽，不适合作为 online enhancement 触发。",
            f"- 推荐 V19b 研究触发：`{(summary.get('recommended_v19b_trigger') or {}).get('rule', 'none')}`。",
            "- 更窄规则只可作为 V19b 候选，必须先实现目标保留性检查：`speaker_score_after >= before - 0.03`、`segment_max_after >= before - 0.03`、ASR 文本不过度变长。",
            "- 若 V19b 增强仍无 CER/RR 收益或 runtime 增幅不可控，应转向 speaker score/ASR 侧效率优化。",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    specs = parse_dataset_specs(args.dataset)
    rules = build_rules()
    baseline: dict[str, Any] = {}
    all_summaries: list[dict[str, Any]] = []
    trigger_rows: list[dict[str, Any]] = []
    for dataset, csv_path in specs:
        rows = read_csv(csv_path)
        baseline[dataset] = summarize_base(rows)
        for rule in rules:
            summary, rows_for_rule = evaluate_rule(dataset, rows, rule)
            all_summaries.append(summary)
            trigger_rows.extend(rows_for_rule)

    by_rule = group_rule_summaries(all_summaries)
    by_dataset_rule = {(item["dataset"], item["rule"]): item for item in all_summaries}

    plan_full = by_dataset_rule.get(("full_a", "v19_plan_literal"), {})
    plan_locked = by_dataset_rule.get(("locked_stress", "v19_plan_literal"), {})
    plan_full_gate = "pass" if float(plan_full.get("trigger_rate", 1.0)) <= args.max_trigger_rate_full_a else "fail"
    plan_locked_gate = (
        "pass"
        if float(plan_locked.get("trigger_rate", 1.0)) <= args.max_trigger_rate_locked_stress
        else "fail"
    )
    fixed_rule_candidates: list[dict[str, Any]] = []
    for rule in rules:
        if rule.require_current_error:
            continue
        full_item = by_dataset_rule.get(("full_a", rule.name), {})
        locked_item = by_dataset_rule.get(("locked_stress", rule.name), {})
        if (
            full_item
            and locked_item
            and float(full_item.get("trigger_rate", 1.0)) <= args.max_trigger_rate_full_a
            and float(locked_item.get("trigger_rate", 1.0)) <= args.max_trigger_rate_locked_stress
        ):
            fixed_rule_candidates.append(
                {
                    "rule": rule.name,
                    "description": rule.describe(),
                    "full_a_trigger_rate": full_item["trigger_rate"],
                    "locked_stress_trigger_rate": locked_item["trigger_rate"],
                    "full_a_error_precision": full_item["precision_error_coverage"],
                    "locked_stress_error_precision": locked_item["precision_error_coverage"],
                    "oracle_pos_edit_reduction": full_item["possible_pos_edit_reduction_oracle"]
                    + locked_item["possible_pos_edit_reduction_oracle"],
                }
            )
    fixed_rule_candidates.sort(
        key=lambda item: (
            -float(item["oracle_pos_edit_reduction"]),
            -float(item["locked_stress_error_precision"]),
            float(item["locked_stress_trigger_rate"]),
        )
    )
    best_fixed = fixed_rule_candidates[0] if fixed_rule_candidates else None

    summary = {
        "schema_version": 1,
        "profile": "v19_hardpath_enhancement_trigger_audit",
        "status": "audit_only_not_default",
        "default_profile_unchanged": "v5_post_block",
        "baseline": baseline,
        "rules": [asdict(rule) | {"description": rule.describe()} for rule in rules],
        "rule_dataset_summaries": all_summaries,
        "rule_overall_summaries": by_rule,
        "fixed_rule_candidates": fixed_rule_candidates,
        "recommended_v19b_trigger": best_fixed,
        "gates": {
            "max_trigger_rate_full_a": args.max_trigger_rate_full_a,
            "max_trigger_rate_locked_stress": args.max_trigger_rate_locked_stress,
            "v19_plan_literal_full_a": plan_full_gate,
            "v19_plan_literal_locked_stress": plan_locked_gate,
            "best_fixed_rule": "pass" if best_fixed else "fail",
        },
        "trigger_csv": args.trigger_csv,
        "report_md": args.report_md,
        "verdict": (
            "plan_literal_rejected_v19b_trigger_candidate_found"
            if plan_locked_gate == "fail" and best_fixed
            else (
                "do_not_promote_plan_literal_trigger_too_broad"
                if plan_locked_gate == "fail"
                else "trigger_audit_passed_requires_enhancement_validation"
            )
        ),
        "notes": [
            "This audit does not perform denoise, soft masking, ASR rerun, or target preservation checks.",
            "metric_error_type and label are offline-only diagnostics.",
            "Any V19b online path must stay research-only until full A and locked stress pass quality and efficiency gates.",
        ],
    }

    write_csv(args.trigger_csv, trigger_rows)
    summary_path = Path(args.summary_json)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report_path = Path(args.report_md)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_report(summary, args.max_report_rows), encoding="utf-8")
    print(f"wrote: {args.trigger_csv}")
    print(f"wrote: {args.summary_json}")
    print(f"wrote: {args.report_md}")
    print(json.dumps(summary["gates"], ensure_ascii=False, indent=2))
    if best_fixed:
        print(json.dumps({"recommended_v19b_trigger": best_fixed}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
