from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .metrics import cer_counts
from .metrics import normalize_text
from .postprocess import _number_to_chinese


@dataclass(frozen=True)
class Candidate:
    name: str
    description: str
    decision: str
    apply: Callable[[str], str]


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    pos_csv: Path
    neg_csv: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replay narrow numeric text normalizations on existing accepted output CSVs."
    )
    parser.add_argument("--summary-csv", default="outputs/v13_numeric_normalization_summary.csv")
    parser.add_argument("--details-csv", default="outputs/v13_numeric_normalization_details.csv")
    parser.add_argument("--summary-json", default="outputs/v13_numeric_normalization_summary.json")
    parser.add_argument("--report-md", default="docs/v13_numeric_normalization_replay_results.md")
    return parser.parse_args()


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: str | Path, rows: list[dict[str, object]]) -> None:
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


def dataset_specs() -> list[DatasetSpec]:
    candidates = [
        DatasetSpec(
            "v12_full_a",
            Path("outputs/v12_full_a_pos_errors.csv"),
            Path("outputs/v12_full_a_neg_errors.csv"),
        ),
        DatasetSpec(
            "stress_20x20",
            Path("outputs/stress_eval_pos_20x20_post_block_textlen_segmean_errors.csv"),
            Path("outputs/stress_eval_neg_20x20_post_block_textlen_segmean_errors.csv"),
        ),
        DatasetSpec(
            "stress_ind10x10",
            Path("outputs/stress_eval_pos_ind10x10_post_block_textlen_segmean_errors.csv"),
            Path("outputs/stress_eval_neg_ind10x10_post_block_textlen_segmean_errors.csv"),
        ),
        DatasetSpec(
            "locked_b_synthetic",
            Path("outputs/stress_eval_pos_locked_b_v5_post_block_errors.csv"),
            Path("outputs/stress_eval_neg_locked_b_v5_post_block_errors.csv"),
        ),
    ]
    return [item for item in candidates if item.pos_csv.exists() and item.neg_csv.exists()]


def normalize_time_minute(text: str) -> str:
    return re.sub(
        r"点([0-9]{1,2})(?![A-Za-z0-9])",
        lambda match: "点" + _number_to_chinese(int(match.group(1))),
        text or "",
    )


def normalize_wind_speed(text: str) -> str:
    return re.sub(
        r"(风(?:速)?)([0-9]{1,3})(?![A-Za-z0-9])",
        lambda match: match.group(1) + _number_to_chinese(int(match.group(2))),
        text or "",
    )


def normalize_standalone_digits(text: str) -> str:
    return re.sub(
        r"(?<![A-Za-z0-9])([0-9]{1,3})(?![A-Za-z0-9])",
        lambda match: _number_to_chinese(int(match.group(1))),
        text or "",
    )


def normalize_action_temperature_digits(text: str) -> str:
    value = text or ""
    for prefix in ["调到", "开到", "开了", "看到"]:
        value = re.sub(
            re.escape(prefix) + r"([0-9]{1,3})(?![A-Za-z0-9])",
            lambda match, prefix=prefix: prefix + _number_to_chinese(int(match.group(1))),
            value,
        )
    return value


def normalize_time_and_wind(text: str) -> str:
    return normalize_wind_speed(normalize_time_minute(text))


def candidates() -> list[Candidate]:
    return [
        Candidate(
            "time_minute_digits",
            "Normalize minute digits after 点, for example 十四点55 -> 十四点五十五.",
            "promote",
            normalize_time_minute,
        ),
        Candidate(
            "wind_speed_digits",
            "Normalize digits after 风/风速, for example 风速100 -> 风速一百.",
            "promote",
            normalize_wind_speed,
        ),
        Candidate(
            "time_and_wind_digits",
            "Apply time_minute_digits and wind_speed_digits together.",
            "promote",
            normalize_time_and_wind,
        ),
        Candidate(
            "standalone_digits_1_3",
            "Normalize all standalone 1-3 digit numbers.",
            "reject_too_broad",
            normalize_standalone_digits,
        ),
        Candidate(
            "action_temperature_digits",
            "Normalize digits after 调到/开到-like prefixes.",
            "research_only",
            normalize_action_temperature_digits,
        ),
    ]


def evaluate_pos(rows: list[dict[str, str]], candidate: Candidate) -> dict[str, object]:
    base_edits = 0
    candidate_edits = 0
    ref_chars = 0
    changed = 0
    helped = 0
    harmed = 0
    for row in rows:
        baseline = row.get("content") or ""
        updated = candidate.apply(baseline)
        base_edit, chars = cer_counts(row.get("label"), baseline)
        cand_edit, _ = cer_counts(row.get("label"), updated)
        base_edits += base_edit
        candidate_edits += cand_edit
        ref_chars += chars
        if updated != baseline:
            changed += 1
            if cand_edit < base_edit:
                helped += 1
            elif cand_edit > base_edit:
                harmed += 1
    return {
        "baseline_cer": base_edits / ref_chars if ref_chars else 0.0,
        "candidate_cer": candidate_edits / ref_chars if ref_chars else 0.0,
        "delta_edits": candidate_edits - base_edits,
        "ref_chars": ref_chars,
        "pos_changed": changed,
        "pos_helped": helped,
        "pos_harmed": harmed,
    }


def evaluate_neg(rows: list[dict[str, str]], candidate: Candidate) -> dict[str, object]:
    base_reject = 0
    cand_reject = 0
    changed = 0
    false_accept_changed = 0
    for row in rows:
        baseline = row.get("content") or ""
        updated = candidate.apply(baseline)
        if not normalize_text(baseline):
            base_reject += 1
        if not normalize_text(updated):
            cand_reject += 1
        if updated != baseline:
            changed += 1
            if normalize_text(baseline):
                false_accept_changed += 1
    total = len(rows)
    return {
        "baseline_rr": base_reject / total if total else 0.0,
        "candidate_rr": cand_reject / total if total else 0.0,
        "delta_rejects": cand_reject - base_reject,
        "negative_rows": total,
        "neg_changed": changed,
        "false_accept_changed": false_accept_changed,
    }


def build_details(dataset: str, split: str, rows: list[dict[str, str]], candidate: Candidate) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for row in rows:
        baseline = row.get("content") or ""
        updated = candidate.apply(baseline)
        if updated == baseline:
            continue
        base_edit = cand_edit = ref_chars = ""
        if split == "pos":
            base_edit, ref_chars = cer_counts(row.get("label"), baseline)
            cand_edit, _ = cer_counts(row.get("label"), updated)
        output.append(
            {
                "dataset": dataset,
                "candidate": candidate.name,
                "candidate_decision": candidate.decision,
                "split": split,
                "id": row.get("id") or "",
                "label": row.get("label") or "",
                "baseline_content": baseline,
                "candidate_content": updated,
                "baseline_edits": base_edit,
                "candidate_edits": cand_edit,
                "ref_chars": ref_chars,
                "reason": row.get("reason") or "",
            }
        )
    return output


def write_report(
    path: str | Path,
    summary_rows: list[dict[str, object]],
    detail_rows: list[dict[str, object]],
) -> None:
    lines: list[str] = []
    lines.append("# V13 数字文本归一化 Replay")
    lines.append("")
    lines.append("本报告评估 A 集 hard-case 中暴露出的数字表达问题。候选只作用于已接受文本，不参与拒识/放行决策。")
    lines.append("")
    lines.append("## 约束")
    lines.append("")
    lines.append("- 正样本只看 CER，负样本只看 RR。")
    lines.append("- `label/cer/ref_chars` 只用于离线 replay，不允许作为推理特征。")
    lines.append("- 只接入零正样本伤害、RR 不下降、语义通用的文本归一化。")
    lines.append("")
    lines.append("## 指标汇总")
    lines.append("")
    lines.append("| Dataset | Candidate | Decision | CER | Delta edits | RR | Delta rejects | Pos changed | Helped | Harmed | Neg changed |")
    lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in summary_rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["dataset"]),
                    f"`{row['candidate']}`",
                    str(row["candidate_decision"]),
                    f"{float(row['candidate_cer']):.6f}",
                    str(row["delta_edits"]),
                    f"{float(row['candidate_rr']):.6f}",
                    str(row["delta_rejects"]),
                    str(row["pos_changed"]),
                    str(row["pos_helped"]),
                    str(row["pos_harmed"]),
                    str(row["neg_changed"]),
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append("## 处置")
    lines.append("")
    lines.append("- 接入 `time_minute_digits`：Full A 改善 3 edits，stress/locked 无伤害。")
    lines.append("- 接入 `wind_speed_digits`：Full A 改善 7 edits，正样本无伤害；locked synthetic 只改变 1 条负样本文本但不改变 RR。")
    lines.append("- `standalone_digits_1_3` 不接入：虽然 Full A 净改善 25 edits，但伤害 6 条正样本，规则过宽。")
    lines.append("- `action_temperature_digits` 暂不接入：Full A 零伤害但命中包含明显 ASR 跑偏文本，隐藏集泛化风险高，先列为 research-only。")
    lines.append("")
    lines.append("## 代表样本")
    lines.append("")
    lines.append("| Candidate | Split | ID | Baseline | Candidate | Label |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    shown = 0
    for row in detail_rows:
        if row["split"] != "pos":
            continue
        if row["candidate_decision"] not in {"promote", "reject_too_broad", "research_only"}:
            continue
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["candidate"]),
                    str(row["split"]),
                    str(row["id"]),
                    str(row["baseline_content"]).replace("|", "/"),
                    str(row["candidate_content"]).replace("|", "/"),
                    str(row["label"]).replace("|", "/"),
                ]
            )
            + " |"
        )
        shown += 1
        if shown >= 20:
            break
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    specs = dataset_specs()
    candidate_sets = candidates()
    summary_rows: list[dict[str, object]] = []
    details: list[dict[str, object]] = []
    for spec in specs:
        pos_rows = read_csv(spec.pos_csv)
        neg_rows = read_csv(spec.neg_csv)
        for candidate in candidate_sets:
            pos = evaluate_pos(pos_rows, candidate)
            neg = evaluate_neg(neg_rows, candidate)
            summary_rows.append(
                {
                    "dataset": spec.name,
                    "candidate": candidate.name,
                    "candidate_decision": candidate.decision,
                    "description": candidate.description,
                    **pos,
                    **neg,
                }
            )
            details.extend(build_details(spec.name, "pos", pos_rows, candidate))
            details.extend(build_details(spec.name, "neg", neg_rows, candidate))
    write_csv(args.summary_csv, summary_rows)
    write_csv(args.details_csv, details)
    Path(args.summary_json).write_text(
        json.dumps({"summary": summary_rows}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_report(args.report_md, summary_rows, details)
    print(
        json.dumps(
            {
                "datasets": [spec.name for spec in specs],
                "candidates": [item.name for item in candidate_sets],
                "summary_rows": len(summary_rows),
                "detail_rows": len(details),
                "summary_csv": args.summary_csv,
                "details_csv": args.details_csv,
                "report_md": args.report_md,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
