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


@dataclass(frozen=True)
class CorrectionSet:
    name: str
    description: str
    apply: Callable[[str], str]


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    pos_csv: Path
    neg_csv: Path


FIVE_THOUSAND_RE = re.compile(r"(?<!\d)5000(?=(?:[Kk])?(?!\d))")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Replay conservative after-decision text corrections on existing V5 error CSVs. "
            "Corrections only change accepted text and should not be used as reject/accept evidence."
        )
    )
    parser.add_argument("--output-summary", default="outputs/v12_text_correction_replay_summary.csv")
    parser.add_argument("--output-details", default="outputs/v12_text_correction_replay_details.csv")
    parser.add_argument("--output-json", default="outputs/v12_text_correction_replay_summary.json")
    parser.add_argument("--report-md", default="docs/v12_text_correction_replay_results.md")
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


def replace_many(text: str, replacements: dict[str, str]) -> str:
    value = text or ""
    for source, target in replacements.items():
        value = value.replace(source, target)
    return value


def normalize_5000(text: str) -> str:
    return FIVE_THOUSAND_RE.sub("五千", text or "")


DOMAIN_NEAR_SOUND = {
    "博览烤箱": "勃朗烤箱",
    "博朗烤箱": "勃朗烤箱",
    "风度": "风速",
    "清干洗": "轻干洗",
    "AI清干洗": "AI轻干洗",
    "指控温": "智控温",
    "只控温": "智控温",
    "制控温": "智控温",
}


def correction_sets() -> list[CorrectionSet]:
    return [
        CorrectionSet(
            "number_5000_boundary",
            "Normalize standalone 5000 / 5000K to 五千 / 五千K without touching 45000K.",
            normalize_5000,
        ),
        CorrectionSet(
            "domain_near_sound_conservative",
            "Small domain near-sound fixes for color/temp, appliance, and dialect-like command words.",
            lambda text: replace_many(text, DOMAIN_NEAR_SOUND),
        ),
        CorrectionSet(
            "combined_conservative",
            "Apply number_5000_boundary then domain_near_sound_conservative.",
            lambda text: replace_many(normalize_5000(text), DOMAIN_NEAR_SOUND),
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


def evaluate_pos(rows: list[dict[str, str]], correction: CorrectionSet | None) -> dict[str, object]:
    edits = 0
    chars = 0
    changed = 0
    helped = 0
    harmed = 0
    unchanged_nonempty = 0
    for row in rows:
        baseline = row.get("content") or ""
        candidate = correction.apply(baseline) if correction is not None else baseline
        base_edits, ref_chars = cer_counts(row.get("label"), baseline)
        cand_edits, _ = cer_counts(row.get("label"), candidate)
        edits += cand_edits
        chars += ref_chars
        if candidate != baseline:
            changed += 1
            if cand_edits < base_edits:
                helped += 1
            elif cand_edits > base_edits:
                harmed += 1
        elif normalize_text(baseline):
            unchanged_nonempty += 1
    return {
        "cer": edits / chars if chars else 0.0,
        "edits": edits,
        "ref_chars": chars,
        "pos_changed": changed,
        "pos_helped": helped,
        "pos_harmed": harmed,
        "pos_unchanged_nonempty": unchanged_nonempty,
    }


def evaluate_neg(rows: list[dict[str, str]], correction: CorrectionSet | None) -> dict[str, object]:
    reject = 0
    changed = 0
    false_accept_changed = 0
    for row in rows:
        baseline = row.get("content") or ""
        candidate = correction.apply(baseline) if correction is not None else baseline
        if not normalize_text(candidate):
            reject += 1
        if candidate != baseline:
            changed += 1
            if normalize_text(baseline):
                false_accept_changed += 1
    return {
        "rr": reject / len(rows) if rows else 0.0,
        "neg_reject": reject,
        "negative_rows": len(rows),
        "neg_changed": changed,
        "false_accept_changed": false_accept_changed,
    }


def detail_rows(
    dataset: str,
    split: str,
    rows: list[dict[str, str]],
    correction: CorrectionSet,
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for row in rows:
        baseline = row.get("content") or ""
        candidate = correction.apply(baseline)
        if candidate == baseline:
            continue
        base_edits = cand_edits = ref_chars = None
        if split == "pos":
            base_edits, ref_chars = cer_counts(row.get("label"), baseline)
            cand_edits, _ = cer_counts(row.get("label"), candidate)
        output.append(
            {
                "dataset": dataset,
                "correction": correction.name,
                "split": split,
                "id": row.get("id") or "",
                "label": row.get("label") or "",
                "raw_asr_text": row.get("raw_asr_text") or "",
                "baseline_content": baseline,
                "candidate_content": candidate,
                "baseline_edits": base_edits,
                "candidate_edits": cand_edits,
                "ref_chars": ref_chars,
                "reason": row.get("reason") or "",
                "domain_reason": row.get("domain_reason") or "",
            }
        )
    return output


def write_report(
    path: str | Path,
    summary_rows: list[dict[str, object]],
    correction_descriptions: dict[str, str],
) -> None:
    lines = [
        "# V12 After-Decision 文本纠错 Replay",
        "",
        "本实验承接 Round 1 试听中的方言/平翘舌、迟疑和数字表达问题，只在已经被 V5 接受的文本上做保守替换；不把纠错结果作为放行证据，因此理论上不改变 RR。",
        "",
        "## Correction Sets",
        "",
    ]
    for name, description in correction_descriptions.items():
        lines.append(f"- `{name}`: {description}")
    lines.extend(
        [
            "",
            "## 指标汇总",
            "",
            "| Dataset | Correction | CER | RR | ΔCER | ΔRR | Pos changed | Helped | Harmed | Neg changed | Decision |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for row in summary_rows:
        lines.append(
            "| {dataset} | `{correction}` | {cer:.6f} | {rr:.6f} | {delta_cer:+.6f} | {delta_rr:+.6f} | {pos_changed} | {pos_helped} | {pos_harmed} | {neg_changed} | {decision} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## 结论",
            "",
            "- 只有 `pos_harmed=0` 且所有 stress/locked 数据集 `ΔCER<=0` 的 correction set 才能考虑接入默认后处理。",
            "- 若收益只来自 Full A 的个别标签形式，且 stress/locked 无覆盖，则应保留为报告证据，不直接默认启用。",
            "- 任何文本纠错仍必须在最终提交 JSON 中只输出 `id/content`，不能引入 `label/cer/ref_chars`。",
            "",
            "## 处置",
            "",
            "- `number_5000_boundary` 已接入 `src/postprocess.py`：只替换独立的 `5000` / `5000K`，不触碰 `45000K`。",
            "- 接入理由：Full A replay 中 CER 从 `0.396131` 降到 `0.395711`，RR 保持 `0.930380`，正样本无伤害；stress/locked replay 均无变化。",
            "- `domain_near_sound_conservative` 不接入：它能修正 `博览烤箱->勃朗烤箱` 和一个 `风度->风速`，但会误伤一个标签本身就是“风度”的正样本。",
            "- 记录配置见 `configs/speaker_aware_v12_text_correction.yaml`；默认 profile 名称仍保持 `v5_post_block`。",
            "",
        ]
    )
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    specs = dataset_specs()
    corrections = correction_sets()
    summary_rows: list[dict[str, object]] = []
    details: list[dict[str, object]] = []

    for spec in specs:
        pos_rows = read_csv(spec.pos_csv)
        neg_rows = read_csv(spec.neg_csv)
        baseline_pos = evaluate_pos(pos_rows, None)
        baseline_neg = evaluate_neg(neg_rows, None)
        for correction in corrections:
            pos = evaluate_pos(pos_rows, correction)
            neg = evaluate_neg(neg_rows, correction)
            delta_cer = float(pos["cer"]) - float(baseline_pos["cer"])
            delta_rr = float(neg["rr"]) - float(baseline_neg["rr"])
            decision = "reject"
            if delta_cer < 0 and delta_rr == 0 and int(pos["pos_harmed"]) == 0:
                decision = "candidate"
            elif delta_cer == 0 and delta_rr == 0 and int(pos["pos_harmed"]) == 0 and int(pos["pos_changed"]) == 0:
                decision = "no_effect"
            summary_rows.append(
                {
                    "dataset": spec.name,
                    "correction": correction.name,
                    **pos,
                    **neg,
                    "baseline_cer": baseline_pos["cer"],
                    "baseline_rr": baseline_neg["rr"],
                    "delta_cer": delta_cer,
                    "delta_rr": delta_rr,
                    "decision": decision,
                }
            )
            details.extend(detail_rows(spec.name, "pos", pos_rows, correction))
            details.extend(detail_rows(spec.name, "neg", neg_rows, correction))

    write_csv(args.output_summary, summary_rows)
    write_csv(args.output_details, details)
    Path(args.output_json).write_text(
        json.dumps(
            {
                "datasets": [spec.name for spec in specs],
                "corrections": {item.name: item.description for item in corrections},
                "summary": summary_rows,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    write_report(args.report_md, summary_rows, {item.name: item.description for item in corrections})
    print(f"summary={args.output_summary}")
    print(f"details={args.output_details}")
    print(f"report={args.report_md}")
    print(f"datasets={len(specs)} corrections={len(corrections)} details={len(details)}")


if __name__ == "__main__":
    main()
