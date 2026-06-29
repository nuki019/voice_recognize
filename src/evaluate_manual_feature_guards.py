from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .metrics import cer_counts
from .metrics import normalize_text


@dataclass(frozen=True)
class Guard:
    name: str
    description: str
    predicate: Callable[[dict[str, str]], bool]


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    pos_csv: Path
    neg_csv: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Replay manual-listening-inspired post-ASR guards on existing error CSVs. "
            "This is an offline ablation; it does not change the default inference strategy."
        )
    )
    parser.add_argument("--output-summary", default="outputs/v12_manual_feature_guard_summary.csv")
    parser.add_argument("--output-details", default="outputs/v12_manual_feature_guard_details.csv")
    parser.add_argument("--output-json", default="outputs/v12_manual_feature_guard_summary.json")
    parser.add_argument("--report-md", default="docs/v12_manual_feature_guard_results.md")
    parser.add_argument(
        "--manual-notes",
        default="outputs/listen_review_manual_notes_round1.csv",
        help="Optional manual note CSV used only to report whether the guard covers known listened cases.",
    )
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


def to_float(row: dict[str, str], key: str, default: float = 0.0) -> float:
    try:
        value = row.get(key)
        if value is None or value == "":
            return default
        return float(value)
    except ValueError:
        return default


def to_int(row: dict[str, str], key: str, default: int = 0) -> int:
    return int(round(to_float(row, key, float(default))))


def text_len(row: dict[str, str]) -> int:
    return len(normalize_text(row.get("content") or row.get("raw_asr_text") or ""))


def is_accepted(row: dict[str, str]) -> bool:
    return normalize_text(row.get("content")) != ""


def no_strong_domain(row: dict[str, str]) -> bool:
    return (
        to_int(row, "domain_device_hits") == 0
        and to_int(row, "domain_unit_hits") == 0
        and to_int(row, "domain_scene_hits") == 0
        and to_int(row, "domain_media_hits") == 0
        and to_int(row, "domain_life_hits") == 0
    )


def weak_wake(row: dict[str, str]) -> bool:
    return to_float(row, "kws_rms") <= 0.005 or to_float(row, "kws_snr_db") <= 5.0


def manual_guards() -> list[Guard]:
    return [
        Guard(
            name="long_no_domain",
            description=(
                "Block accepted long text with no domain evidence. Targets radio/news/monologue outputs like "
                "manual sample 08 without touching domain-shaped commands."
            ),
            predicate=lambda r: is_accepted(r) and text_len(r) >= 14 and to_float(r, "domain_score") <= 0.10,
        ),
        Guard(
            name="long_action_only",
            description=(
                "Block accepted long text whose only domain cue is a generic action word. Targets manual samples "
                "06/07 where normal speech accidentally contains words such as control/continue."
            ),
            predicate=lambda r: (
                is_accepted(r)
                and text_len(r) >= 14
                and to_float(r, "domain_score") <= 0.45
                and no_strong_domain(r)
                and to_int(r, "domain_action_hits") <= 1
            ),
        ),
        Guard(
            name="weak_wake_long_no_strong_domain",
            description=(
                "Block accepted long text when wake audio is very weak and command text has no strong domain evidence. "
                "This is a stricter variant for weak-wake broadcast cases."
            ),
            predicate=lambda r: (
                is_accepted(r)
                and text_len(r) >= 8
                and weak_wake(r)
                and to_float(r, "domain_score") <= 0.45
                and no_strong_domain(r)
            ),
        ),
        Guard(
            name="manual_union_conservative",
            description=(
                "Union of long_no_domain and long_action_only. This is the first candidate worth considering only "
                "if it is non-worse on stress and locked validation."
            ),
            predicate=lambda r: (
                is_accepted(r)
                and text_len(r) >= 14
                and to_float(r, "domain_score") <= 0.45
                and no_strong_domain(r)
                and to_int(r, "domain_action_hits") <= 1
            ),
        ),
        Guard(
            name="manual_union_plus_weak_wake",
            description=(
                "manual_union_conservative plus weak-wake long text. Expected to be higher RR but riskier for CER."
            ),
            predicate=lambda r: (
                is_accepted(r)
                and (
                    (
                        text_len(r) >= 14
                        and to_float(r, "domain_score") <= 0.45
                        and no_strong_domain(r)
                        and to_int(r, "domain_action_hits") <= 1
                    )
                    or (
                        text_len(r) >= 8
                        and weak_wake(r)
                        and to_float(r, "domain_score") <= 0.45
                        and no_strong_domain(r)
                    )
                )
            ),
        ),
    ]


def dataset_specs() -> list[DatasetSpec]:
    candidates = [
        DatasetSpec(
            "full_a",
            Path("outputs/pos_v5_post_block_online_full_errors.csv"),
            Path("outputs/neg_v5_post_block_online_full_errors.csv"),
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
    return [spec for spec in candidates if spec.pos_csv.exists() and spec.neg_csv.exists()]


def metric_counts(pos_rows: list[dict[str, str]], neg_rows: list[dict[str, str]], guard: Guard | None = None) -> dict[str, object]:
    edits = 0
    chars = 0
    pos_guard_hits = 0
    pos_harmed = 0
    pos_helped = 0
    for row in pos_rows:
        baseline_content = row.get("content") or ""
        candidate_content = baseline_content
        if guard is not None and guard.predicate(row):
            candidate_content = ""
            pos_guard_hits += 1
        base_edits, ref_chars = cer_counts(row.get("label"), baseline_content)
        cand_edits, _ = cer_counts(row.get("label"), candidate_content)
        if cand_edits > base_edits:
            pos_harmed += 1
        elif cand_edits < base_edits:
            pos_helped += 1
        edits += cand_edits
        chars += ref_chars

    neg_reject = 0
    neg_guard_hits = 0
    neg_rescued = 0
    for row in neg_rows:
        baseline_content = row.get("content") or ""
        candidate_content = baseline_content
        if guard is not None and guard.predicate(row):
            candidate_content = ""
            neg_guard_hits += 1
            if normalize_text(baseline_content):
                neg_rescued += 1
        if not normalize_text(candidate_content):
            neg_reject += 1

    cer = edits / chars if chars else 0.0
    rr = neg_reject / len(neg_rows) if neg_rows else 0.0
    quality = 0.4 * (1.0 - cer) + 0.4 * rr
    return {
        "cer": cer,
        "rr": rr,
        "quality_wo_efficiency": quality,
        "edits": edits,
        "ref_chars": chars,
        "positive_rows": len(pos_rows),
        "negative_rows": len(neg_rows),
        "pos_guard_hits": pos_guard_hits,
        "pos_helped": pos_helped,
        "pos_harmed": pos_harmed,
        "neg_guard_hits": neg_guard_hits,
        "neg_rescued": neg_rescued,
        "neg_reject": neg_reject,
    }


def detail_rows(
    dataset_name: str,
    rows: list[dict[str, str]],
    split: str,
    guard: Guard,
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for row in rows:
        if not guard.predicate(row):
            continue
        before = row.get("content") or ""
        after = ""
        base_edits = cand_edits = ref_chars = None
        if split == "pos":
            base_edits, ref_chars = cer_counts(row.get("label"), before)
            cand_edits, _ = cer_counts(row.get("label"), after)
        output.append(
            {
                "dataset": dataset_name,
                "guard": guard.name,
                "split": split,
                "id": row.get("id") or "",
                "label": row.get("label") or "",
                "raw_asr_text": row.get("raw_asr_text") or "",
                "baseline_content": before,
                "candidate_content": after,
                "baseline_edits": base_edits,
                "candidate_edits": cand_edits,
                "ref_chars": ref_chars,
                "text_len": text_len(row),
                "speaker_score": row.get("speaker_score") or "",
                "segment_mean_score": row.get("segment_mean_score") or "",
                "domain_score": row.get("domain_score") or "",
                "domain_reason": row.get("domain_reason") or "",
                "domain_device_hits": row.get("domain_device_hits") or "",
                "domain_action_hits": row.get("domain_action_hits") or "",
                "domain_unit_hits": row.get("domain_unit_hits") or "",
                "domain_scene_hits": row.get("domain_scene_hits") or "",
                "domain_media_hits": row.get("domain_media_hits") or "",
                "domain_life_hits": row.get("domain_life_hits") or "",
                "kws_rms": row.get("kws_rms") or "",
                "kws_snr_db": row.get("kws_snr_db") or "",
                "cmd_snr_db": row.get("cmd_snr_db") or "",
            }
        )
    return output


def manual_coverage(manual_notes_path: Path, guard: Guard, rows_by_id: dict[str, dict[str, str]]) -> list[dict[str, object]]:
    if not manual_notes_path.exists():
        return []
    output: list[dict[str, object]] = []
    for note in read_csv(manual_notes_path):
        sample_id = note.get("sample_id") or ""
        row = rows_by_id.get(sample_id)
        output.append(
            {
                "package_rank": note.get("package_rank") or "",
                "sample_id": sample_id,
                "action": note.get("action") or "",
                "guard": guard.name,
                "hit": bool(row and guard.predicate(row)),
                "tags": note.get("tags") or "",
                "engineering_decision": note.get("engineering_decision") or "",
            }
        )
    return output


def write_report(
    path: str | Path,
    summary_rows: list[dict[str, object]],
    guard_descriptions: dict[str, str],
    manual_rows: list[dict[str, object]],
) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# V12 手工特征启发拒识 Guard 离线评估",
        "",
        "本实验承接 Round 1 试听结论：平翘舌/方言问题先不用于放宽拒识；长独白、广播、弱唤醒、无强领域证据优先作为拒识保护方向验证。",
        "",
        "该实验只基于已有 V5 error CSV replay：候选 guard 命中时把已接受文本改为空，再重新计算 CER/RR。它不改变默认 `v5_post_block` 推理策略。",
        "",
        "## Guard 定义",
        "",
    ]
    for name, description in guard_descriptions.items():
        lines.append(f"- `{name}`: {description}")

    lines.extend(
        [
            "",
            "## 指标汇总",
            "",
            "| Dataset | Guard | CER | RR | Quality(0.4/0.4) | ΔCER | ΔRR | Pos harmed | Neg rescued | Decision |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for row in summary_rows:
        lines.append(
            "| {dataset} | `{guard}` | {cer:.6f} | {rr:.6f} | {quality_wo_efficiency:.6f} | {delta_cer:+.6f} | {delta_rr:+.6f} | {pos_harmed} | {neg_rescued} | {decision} |".format(
                **row
            )
        )

    lines.extend(
        [
            "",
            "## Round 1 手工样本覆盖",
            "",
            "| Rank | ID | Guard | Hit | Tags | Decision |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for row in manual_rows:
        lines.append(
            f"| {row['package_rank']} | `{row['sample_id']}` | `{row['guard']}` | {row['hit']} | {row['tags']} | {row['engineering_decision']} |"
        )

    lines.extend(
        [
            "",
            "## 结论",
            "",
            "- 若某个 guard 在 Full A 改善 RR，但在 stress/locked 上伤害 CER 或收益不稳定，则只能保留为报告证据，不进入默认提交。",
            "- 方言/平翘舌纠错应另做 after-decision 文本实验，且只能作用于已经通过拒识门控的样本。",
            "- 当前默认提交仍保持 `v5_post_block`，除非后续候选在 Full A、20x20 stress、ind10x10、locked_b 上同时通过验收。",
            "",
        ]
    )
    output.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    guards = manual_guards()
    specs = dataset_specs()
    summary_rows: list[dict[str, object]] = []
    all_details: list[dict[str, object]] = []
    all_manual_rows: list[dict[str, object]] = []

    for spec in specs:
        pos_rows = read_csv(spec.pos_csv)
        neg_rows = read_csv(spec.neg_csv)
        baseline = metric_counts(pos_rows, neg_rows, guard=None)
        rows_by_id = {row.get("id") or "": row for row in [*pos_rows, *neg_rows]}
        for guard in guards:
            metrics = metric_counts(pos_rows, neg_rows, guard=guard)
            delta_cer = float(metrics["cer"]) - float(baseline["cer"])
            delta_rr = float(metrics["rr"]) - float(baseline["rr"])
            decision = "reject"
            if delta_rr > 0 and delta_cer <= 0.002 and int(metrics["pos_harmed"]) == 0:
                decision = "candidate"
            elif delta_rr > 0 and delta_cer <= 0.005:
                decision = "needs_stress_check"
            row = {
                "dataset": spec.name,
                "guard": guard.name,
                **metrics,
                "baseline_cer": baseline["cer"],
                "baseline_rr": baseline["rr"],
                "baseline_quality_wo_efficiency": baseline["quality_wo_efficiency"],
                "delta_cer": delta_cer,
                "delta_rr": delta_rr,
                "decision": decision,
            }
            summary_rows.append(row)
            all_details.extend(detail_rows(spec.name, pos_rows, "pos", guard))
            all_details.extend(detail_rows(spec.name, neg_rows, "neg", guard))
            if spec.name == "full_a":
                all_manual_rows.extend(manual_coverage(Path(args.manual_notes), guard, rows_by_id))

    write_csv(args.output_summary, summary_rows)
    write_csv(args.output_details, all_details)
    Path(args.output_json).write_text(
        json.dumps(
            {
                "datasets": [spec.name for spec in specs],
                "guards": {guard.name: guard.description for guard in guards},
                "summary": summary_rows,
                "manual_coverage": all_manual_rows,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    write_report(
        args.report_md,
        summary_rows,
        {guard.name: guard.description for guard in guards},
        all_manual_rows,
    )
    print(f"summary={args.output_summary}")
    print(f"details={args.output_details}")
    print(f"report={args.report_md}")
    print(f"datasets={len(specs)} guards={len(guards)} details={len(all_details)}")


if __name__ == "__main__":
    main()
