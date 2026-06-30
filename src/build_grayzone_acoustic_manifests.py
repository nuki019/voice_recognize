from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from collections import defaultdict
from pathlib import Path
from typing import Any

from .analyze_acoustic_risk_buckets import acoustic_tags
from .analyze_acoustic_risk_buckets import classify_recommended_use


GROUP_BY_USE = {
    "target_speaker_consistency_research": "target_consistency",
    "frontend_denoise_or_asr_robustness_research": "denoise_or_asr",
    "rr_guard_candidate": "rr_guard",
    "rr_guard_hard_negative_review": "rr_guard",
    "grayzone_rescue_research_only": "grayzone_rescue",
}

USE_ORDER = [
    "rr_guard_hard_negative_review",
    "rr_guard_candidate",
    "frontend_denoise_or_asr_robustness_research",
    "target_speaker_consistency_research",
    "grayzone_rescue_research_only",
    "audit_feature_only",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build fixed JSONL manifests from acoustic-risk gray-zone candidates."
    )
    parser.add_argument("--candidates", default="outputs/failure_case_all_samples.csv")
    parser.add_argument("--pos-jsonl", default="datasetA/pos.jsonl")
    parser.add_argument("--neg-jsonl", default="datasetA/neg_new.jsonl")
    parser.add_argument("--output-dir", default="work/grayzone_acoustic_candidates")
    parser.add_argument("--output-csv", default="outputs/grayzone_acoustic_candidate_manifest.csv")
    parser.add_argument("--summary-json", default="outputs/grayzone_acoustic_candidate_manifest_summary.json")
    parser.add_argument("--report-md", default="docs/a_set_grayzone_acoustic_candidate_plan.md")
    parser.add_argument("--limit-per-group", type=int, default=30)
    parser.add_argument("--max-total", type=int, default=120)
    return parser.parse_args()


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


def load_jsonl(path: str | Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            rows[Path(obj["识别音频"]).as_posix()] = obj
    return rows


def priority(row: dict[str, str]) -> float:
    if row.get("priority"):
        try:
            return float(row.get("priority") or 0.0)
        except (TypeError, ValueError):
            return 0.0
    score = 10.0 * float(row.get("failed_profile_count") or 0.0)
    if row.get("case_family") == "all_profiles_fail":
        score += 80.0
    if row.get("primary_error_type") == "positive_false_reject":
        score += 20.0
    if row.get("primary_error_type") == "negative_false_accept":
        score += 18.0
    if acoustic_tags(row):
        score += 8.0
    if row.get("manual_tags"):
        score += 6.0
    return score


def recommended_use_for(row: dict[str, str]) -> str:
    if row.get("recommended_use"):
        return row.get("recommended_use") or ""
    candidate_tags = sorted(acoustic_tags(row) or {"no_acoustic_tag"})
    uses = [classify_recommended_use(row, tag) for tag in candidate_tags]
    uses.sort(key=lambda item: USE_ORDER.index(item) if item in USE_ORDER else 99)
    return uses[0] if uses else ""


def group_for(row: dict[str, str]) -> str:
    return GROUP_BY_USE.get(recommended_use_for(row), "audit_only")


def select_rows(rows: list[dict[str, str]], limit_per_group: int, max_total: int) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        group = group_for(row)
        if group == "audit_only":
            continue
        grouped[group].append(row)

    selected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    group_order = ["rr_guard", "denoise_or_asr", "target_consistency", "grayzone_rescue"]
    for group in group_order:
        ranked = sorted(grouped.get(group, []), key=lambda item: (-priority(item), item.get("id") or ""))
        group_count = 0
        for row in ranked:
            row_id = row.get("id") or ""
            if not row_id or row_id in seen_ids:
                continue
            out = dict(row)
            out["manifest_group"] = group
            out["manifest_priority"] = f"{priority(row):.3f}"
            out["recommended_use"] = recommended_use_for(row)
            selected.append(out)
            seen_ids.add(row_id)
            group_count += 1
            if group_count >= limit_per_group:
                break
        if max_total > 0 and len(selected) >= max_total:
            break
    return selected[:max_total] if max_total > 0 else selected


def write_jsonl_manifests(
    selected: list[dict[str, Any]],
    output_dir: Path,
    pos_objects: dict[str, dict[str, Any]],
    neg_objects: dict[str, dict[str, Any]],
) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    path_map: dict[str, Path] = {
        "all": output_dir / "all.jsonl",
        "pos": output_dir / "pos.jsonl",
        "neg": output_dir / "neg.jsonl",
    }
    groups = sorted({str(row["manifest_group"]) for row in selected})
    for group in groups:
        path_map[group] = output_dir / f"{group}.jsonl"
        path_map[f"{group}_pos"] = output_dir / f"{group}_pos.jsonl"
        path_map[f"{group}_neg"] = output_dir / f"{group}_neg.jsonl"

    handles = {name: path.open("w", encoding="utf-8") for name, path in path_map.items()}
    try:
        for row in selected:
            row_id = Path(str(row["id"])).as_posix()
            split = str(row.get("split") or "")
            obj = pos_objects.get(row_id) if split == "pos" else neg_objects.get(row_id)
            if obj is None:
                continue
            line = json.dumps(obj, ensure_ascii=False)
            handles["all"].write(line + "\n")
            if split in handles:
                handles[split].write(line + "\n")
            group = str(row["manifest_group"])
            handles[group].write(line + "\n")
            group_split = f"{group}_{split}"
            if group_split in handles:
                handles[group_split].write(line + "\n")
    finally:
        for handle in handles.values():
            handle.close()
    return {name: str(path) for name, path in path_map.items()}


def render_report(
    path: str | Path,
    selected: list[dict[str, Any]],
    summary: dict[str, Any],
) -> None:
    group_counts = Counter(row["manifest_group"] for row in selected)
    split_counts = Counter(row.get("split") or "" for row in selected)
    group_split_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for row in selected:
        group_split_counts[str(row["manifest_group"])][str(row.get("split") or "")] += 1
    lines = [
        "# XH-202615 A 集灰区声学候选 Manifest 计划",
        "",
        "本文档由 `python -m src.build_grayzone_acoustic_manifests` 生成。它只固定后续离线 replay 的候选样本，不修改默认 `run_final.ps1`，也不把标签、人工试听或错误类型接入推理。",
        "",
        "## 1. 生成结果",
        "",
        f"- 候选输入：`{summary['candidates']}`",
        f"- 选中样本：`{summary['selected_rows']}`",
        f"- 输出 CSV：`{summary['output_csv']}`",
        f"- 输出目录：`{summary['output_dir']}`",
        "",
        "### 分组统计",
        "",
        "| Group | Count | Purpose |",
        "| --- | ---: | --- |",
    ]
    purposes = {
        "rr_guard": "验证负样本保护和强拒识，不允许扩大接受范围",
        "denoise_or_asr": "验证前端降噪或 ASR 鲁棒性是否能降低正样本文本错误",
        "target_consistency": "验证唤醒/命令目标说话人一致性特征是否能解释误拒",
        "grayzone_rescue": "只做灰区救援离线研究，必须同时守住 RR",
    }
    for group, count in sorted(group_counts.items()):
        lines.append(f"| `{group}` | {count} | {purposes.get(group, '')} |")
    lines.extend(
        [
            "",
            "### 分组/Split 统计",
            "",
            "| Group | Pos | Neg |",
            "| --- | ---: | ---: |",
        ]
    )
    for group in sorted(group_counts):
        counts = group_split_counts[group]
        lines.append(f"| `{group}` | {counts.get('pos', 0)} | {counts.get('neg', 0)} |")
    lines.extend(
        [
            "",
            "### Split 统计",
            "",
            "| Split | Count |",
            "| --- | ---: |",
        ]
    )
    for split, count in sorted(split_counts.items()):
        lines.append(f"| `{split}` | {count} |")
    lines.extend(
        [
            "",
            "## 2. 使用边界",
            "",
            "- 这些 manifest 只能用于 A 集和合成 stress 的固定离线实验。",
            "- `rr_guard` 组优先保护 RR，不能作为低分救援样本。",
            "- `denoise_or_asr` 组若验证前端降噪，必须同时报告正样本 CER 和负样本 RR，防止 speech interference 退化。",
            "- `target_consistency` 和 `grayzone_rescue` 只允许灰区触发，不允许全量默认启用。",
            "- 若任何策略只在这些样本上有效，但 full A 或 locked stress 不稳定，必须保持 research-only。",
            "",
            "## 3. 固定命令",
            "",
            "```powershell",
            "python -m src.build_grayzone_acoustic_manifests",
            "```",
            "",
            "后续 replay 可直接使用：",
            "",
            "```text",
        ]
    )
    for name, manifest_path in summary["manifest_paths"].items():
        lines.append(f"{name}: {manifest_path}")
    lines.extend(
        [
            "```",
            "",
            "## 4. Top 20 样本",
            "",
            "| ID | Split | Group | Use | Priority | Tags |",
            "| --- | --- | --- | --- | ---: | --- |",
        ]
    )
    for row in selected[:20]:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row.get("id") or ""),
                    str(row.get("split") or ""),
                    f"`{row.get('manifest_group')}`",
                    str(row.get("recommended_use") or ""),
                    str(row.get("manifest_priority") or ""),
                    str(row.get("feature_tags") or ""),
                ]
            )
            + " |"
        )
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    rows = read_csv(args.candidates)
    selected = select_rows(rows, args.limit_per_group, args.max_total)
    pos_objects = load_jsonl(args.pos_jsonl)
    neg_objects = load_jsonl(args.neg_jsonl)
    write_csv(args.output_csv, selected)
    manifest_paths = write_jsonl_manifests(selected, Path(args.output_dir), pos_objects, neg_objects)
    group_counts = Counter(row["manifest_group"] for row in selected)
    split_counts = Counter(row.get("split") or "" for row in selected)
    group_split_counts: dict[str, dict[str, int]] = {}
    for row in selected:
        group = str(row["manifest_group"])
        split = str(row.get("split") or "")
        group_split_counts.setdefault(group, {})
        group_split_counts[group][split] = group_split_counts[group].get(split, 0) + 1
    summary = {
        "schema_version": 1,
        "candidates": args.candidates,
        "selected_rows": len(selected),
        "group_counts": dict(sorted(group_counts.items())),
        "split_counts": dict(sorted(split_counts.items())),
        "group_split_counts": {
            group: dict(sorted(counts.items())) for group, counts in sorted(group_split_counts.items())
        },
        "output_csv": args.output_csv,
        "output_dir": args.output_dir,
        "manifest_paths": manifest_paths,
        "limits": {
            "limit_per_group": args.limit_per_group,
            "max_total": args.max_total,
        },
        "notes": [
            "Manifest is for offline A-set/stress experiments only.",
            "Audit fields in CSV must not be used as inference features.",
            "Default run_final.ps1 remains unchanged.",
        ],
    }
    Path(args.summary_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary_json).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    render_report(args.report_md, selected, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
