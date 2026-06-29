from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .metrics import cer_counts, normalize_text


@dataclass(frozen=True)
class Condition:
    name: str
    description: str
    predicate: Callable[[dict[str, Any]], bool]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Offline replay search for conditional denoise routing. Predicates use only "
            "online-available raw inference fields; labels are used only for scoring."
        )
    )
    parser.add_argument("--raw-pos-errors", required=True)
    parser.add_argument("--raw-neg-errors", required=True)
    parser.add_argument("--denoise-pos-errors", required=True)
    parser.add_argument("--denoise-neg-errors", required=True)
    parser.add_argument("--ablation-summary", default=None)
    parser.add_argument("--search-csv", default="outputs/v15_conditional_denoise_trigger_search.csv")
    parser.add_argument("--best-changes-csv", default="outputs/v15_conditional_denoise_trigger_best_changes.csv")
    parser.add_argument("--summary-json", default="outputs/v15_conditional_denoise_trigger_summary.json")
    parser.add_argument("--report-md", default="docs/v15_conditional_denoise_trigger_results.md")
    parser.add_argument("--max-trigger-rate", type=float, default=0.10)
    parser.add_argument("--max-runtime-overhead", type=float, default=0.10)
    parser.add_argument("--report-top-n", type=int, default=12)
    return parser.parse_args()


def read_csv(path: str | Path) -> dict[str, dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        return {row["id"]: row for row in csv.DictReader(f)}


def as_float(row: dict[str, Any], key: str, default: float = 0.0) -> float:
    try:
        value = row.get(key, "")
        if value in {"", None}:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def as_bool(row: dict[str, Any], key: str) -> bool:
    return str(row.get(key, "")).strip().lower() in {"true", "1", "yes"}


def load_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    file_pairs = [
        ("pos", args.raw_pos_errors, args.denoise_pos_errors),
        ("neg", args.raw_neg_errors, args.denoise_neg_errors),
    ]
    rows: list[dict[str, Any]] = []
    for split, raw_path, denoise_path in file_pairs:
        raw = read_csv(raw_path)
        denoise = read_csv(denoise_path)
        if set(raw) != set(denoise):
            missing_raw = sorted(set(denoise) - set(raw))[:5]
            missing_denoise = sorted(set(raw) - set(denoise))[:5]
            raise ValueError(
                f"Mismatched IDs for {split}: missing_raw={missing_raw}, missing_denoise={missing_denoise}"
            )
        for sample_id, raw_row in raw.items():
            denoise_row = denoise[sample_id]
            label = raw_row.get("label", "")
            raw_content = raw_row.get("content", "")
            denoise_content = denoise_row.get("content", "")
            if split == "pos":
                raw_edits, ref_chars = cer_counts(label, raw_content)
                denoise_edits, denoise_ref_chars = cer_counts(label, denoise_content)
                if ref_chars != denoise_ref_chars:
                    raise ValueError(f"Reference length mismatch for {sample_id}")
            else:
                raw_edits = 0 if not normalize_text(raw_content) else 1
                denoise_edits = 0 if not normalize_text(denoise_content) else 1
                ref_chars = 1
            rows.append(
                {
                    "id": sample_id,
                    "split": split,
                    "label": label,
                    "raw_content": raw_content,
                    "denoise_content": denoise_content,
                    "raw_edits": raw_edits,
                    "denoise_edits": denoise_edits,
                    "ref_chars": ref_chars,
                    "raw_row": raw_row,
                }
            )
    return rows


def build_conditions() -> list[Condition]:
    conditions: list[Condition] = [
        Condition("raw", "Never trigger denoise; raw V5/V14 baseline.", lambda row: False),
        Condition("all_denoise", "Always use denoised command-audio output.", lambda row: True),
        Condition("post_blocked", "Trigger when raw V5 post-ASR block fired.", lambda row: as_bool(row, "post_asr_blocked")),
        Condition("rejected", "Trigger for all raw rejected samples.", lambda row: as_bool(row, "rejected")),
    ]
    for threshold in [7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18]:
        conditions.append(
            Condition(
                f"snr_le_{threshold}",
                f"Trigger when cmd_snr_db <= {threshold}.",
                lambda row, threshold=threshold: as_float(row, "cmd_snr_db", 99.0) <= threshold,
            )
        )
    for threshold in [0.10, 0.12, 0.15, 0.18, 0.20, 0.25, 0.30]:
        conditions.append(
            Condition(
                f"speech_ratio_le_{threshold:.2f}",
                f"Trigger when cmd_speech_ratio <= {threshold:.2f}.",
                lambda row, threshold=threshold: as_float(row, "cmd_speech_ratio", 1.0) <= threshold,
            )
        )
    for low, high in [(0.18, 0.28), (0.20, 0.30), (0.22, 0.34), (0.25, 0.35), (0.28, 0.38), (0.30, 0.42)]:
        conditions.append(
            Condition(
                f"segment_mean_{low:.2f}_{high:.2f}",
                f"Trigger when segment_mean_score is in [{low:.2f}, {high:.2f}].",
                lambda row, low=low, high=high: low <= as_float(row, "segment_mean_score") <= high,
            )
        )
    for threshold in [8, 9, 10, 11, 12]:
        conditions.append(
            Condition(
                f"post_blocked_and_snr_le_{threshold}",
                f"Trigger only when post-ASR block fired and cmd_snr_db <= {threshold}.",
                lambda row, threshold=threshold: as_bool(row, "post_asr_blocked")
                and as_float(row, "cmd_snr_db", 99.0) <= threshold,
            )
        )
    for threshold in [0.15, 0.18, 0.20, 0.25]:
        conditions.append(
            Condition(
                f"post_blocked_and_speech_ratio_le_{threshold:.2f}",
                f"Trigger only when post-ASR block fired and cmd_speech_ratio <= {threshold:.2f}.",
                lambda row, threshold=threshold: as_bool(row, "post_asr_blocked")
                and as_float(row, "cmd_speech_ratio", 1.0) <= threshold,
            )
        )
    for threshold in [0.24, 0.26, 0.28, 0.30, 0.34]:
        conditions.append(
            Condition(
                f"post_blocked_and_segment_mean_le_{threshold:.2f}",
                f"Trigger only when post-ASR block fired and segment_mean_score <= {threshold:.2f}.",
                lambda row, threshold=threshold: as_bool(row, "post_asr_blocked")
                and as_float(row, "segment_mean_score", 99.0) <= threshold,
            )
        )
    for snr in [9, 10, 11]:
        for speech in [0.18, 0.20, 0.22]:
            conditions.append(
                Condition(
                    f"snr_le_{snr}_and_speech_ratio_le_{speech:.2f}",
                    f"Trigger when cmd_snr_db <= {snr} and cmd_speech_ratio <= {speech:.2f}.",
                    lambda row, snr=snr, speech=speech: as_float(row, "cmd_snr_db", 99.0) <= snr
                    and as_float(row, "cmd_speech_ratio", 1.0) <= speech,
                )
            )
    for snr in [10, 11]:
        for seg in [0.28, 0.32, 0.34]:
            conditions.append(
                Condition(
                    f"snr_le_{snr}_and_segment_mean_le_{seg:.2f}",
                    f"Trigger when cmd_snr_db <= {snr} and segment_mean_score <= {seg:.2f}.",
                    lambda row, snr=snr, seg=seg: as_float(row, "cmd_snr_db", 99.0) <= snr
                    and as_float(row, "segment_mean_score", 99.0) <= seg,
                )
            )
    conditions.extend(
        [
            Condition(
                "low_snr_or_low_speech_with_segment_gray",
                "Trigger when (cmd_snr_db <= 10 or cmd_speech_ratio <= 0.15) and segment_mean_score <= 0.34.",
                lambda row: (
                    as_float(row, "cmd_snr_db", 99.0) <= 10
                    or as_float(row, "cmd_speech_ratio", 1.0) <= 0.15
                )
                and as_float(row, "segment_mean_score", 99.0) <= 0.34,
            ),
            Condition(
                "segment_gray_low_domain",
                "Trigger when segment_mean_score is in [0.18, 0.34] and domain_score <= 0.35.",
                lambda row: 0.18 <= as_float(row, "segment_mean_score") <= 0.34
                and as_float(row, "domain_score") <= 0.35,
            ),
            Condition(
                "low_speech_low_domain",
                "Trigger when cmd_speech_ratio <= 0.20 and domain_score <= 0.35.",
                lambda row: as_float(row, "cmd_speech_ratio", 1.0) <= 0.20
                and as_float(row, "domain_score") <= 0.35,
            ),
        ]
    )
    return conditions


def evaluate_condition(
    condition: Condition,
    rows: list[dict[str, Any]],
    raw_runtime_s: float | None,
    denoise_runtime_s: float | None,
    max_trigger_rate: float,
    max_runtime_overhead: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    pos_edits = 0
    pos_ref_chars = 0
    neg_rejects = 0
    pos_total = 0
    neg_total = 0
    trigger_count = 0
    pos_trigger_count = 0
    neg_trigger_count = 0
    pos_improved = 0
    pos_regressed = 0
    neg_improved = 0
    neg_regressed = 0
    changed_rows: list[dict[str, Any]] = []

    for item in rows:
        raw_row = item["raw_row"]
        trigger = condition.predicate(raw_row)
        if trigger:
            trigger_count += 1
        selected_edits = item["denoise_edits"] if trigger else item["raw_edits"]
        selected_content = item["denoise_content"] if trigger else item["raw_content"]
        if item["split"] == "pos":
            pos_total += 1
            pos_trigger_count += int(trigger)
            pos_edits += selected_edits
            pos_ref_chars += item["ref_chars"]
            if trigger and item["denoise_edits"] < item["raw_edits"]:
                pos_improved += 1
            elif trigger and item["denoise_edits"] > item["raw_edits"]:
                pos_regressed += 1
        else:
            neg_total += 1
            neg_trigger_count += int(trigger)
            neg_rejects += int(selected_edits == 0)
            if trigger and item["denoise_edits"] < item["raw_edits"]:
                neg_improved += 1
            elif trigger and item["denoise_edits"] > item["raw_edits"]:
                neg_regressed += 1
        if trigger and (
            item["denoise_edits"] != item["raw_edits"]
            or normalize_text(item["denoise_content"]) != normalize_text(item["raw_content"])
        ):
            changed_rows.append(
                {
                    "id": item["id"],
                    "split": item["split"],
                    "condition": condition.name,
                    "label": item["label"],
                    "raw_content": item["raw_content"],
                    "denoise_content": item["denoise_content"],
                    "selected_content": selected_content,
                    "raw_edits": item["raw_edits"],
                    "denoise_edits": item["denoise_edits"],
                    "delta_edits": item["denoise_edits"] - item["raw_edits"],
                    "ref_chars": item["ref_chars"] if item["split"] == "pos" else "",
                    "cmd_snr_db": raw_row.get("cmd_snr_db", ""),
                    "cmd_speech_ratio": raw_row.get("cmd_speech_ratio", ""),
                    "segment_mean_score": raw_row.get("segment_mean_score", ""),
                    "domain_score": raw_row.get("domain_score", ""),
                    "post_asr_blocked": raw_row.get("post_asr_blocked", ""),
                    "raw_rejected": raw_row.get("rejected", ""),
                }
            )

    cer = pos_edits / pos_ref_chars if pos_ref_chars else None
    rr = neg_rejects / neg_total if neg_total else None
    trigger_rate = trigger_count / len(rows) if rows else 0.0
    quality_score = None if cer is None or rr is None else 0.4 * (1.0 - cer) + 0.4 * rr
    extra_runtime_s = None
    estimated_runtime_s = None
    runtime_overhead = None
    if raw_runtime_s is not None and denoise_runtime_s is not None:
        extra_runtime_s = denoise_runtime_s * trigger_rate
        estimated_runtime_s = raw_runtime_s + extra_runtime_s
        runtime_overhead = extra_runtime_s / raw_runtime_s if raw_runtime_s else None

    result = {
        "condition": condition.name,
        "description": condition.description,
        "cer": cer,
        "edits": pos_edits,
        "ref_chars": pos_ref_chars,
        "rr": rr,
        "neg_rejects": neg_rejects,
        "neg_total": neg_total,
        "quality_score_0p4_0p4": quality_score,
        "trigger_count": trigger_count,
        "trigger_rate": trigger_rate,
        "pos_trigger_count": pos_trigger_count,
        "pos_trigger_rate": pos_trigger_count / pos_total if pos_total else 0.0,
        "neg_trigger_count": neg_trigger_count,
        "neg_trigger_rate": neg_trigger_count / neg_total if neg_total else 0.0,
        "pos_improved": pos_improved,
        "pos_regressed": pos_regressed,
        "neg_improved": neg_improved,
        "neg_regressed": neg_regressed,
        "changed_rows": len(changed_rows),
        "extra_runtime_est_s": extra_runtime_s,
        "estimated_runtime_s": estimated_runtime_s,
        "runtime_overhead": runtime_overhead,
        "passes_trigger_gate": trigger_rate <= max_trigger_rate,
        "passes_runtime_gate": runtime_overhead is None or runtime_overhead <= max_runtime_overhead,
    }
    return result, changed_rows


def choose_best(
    candidates: list[dict[str, Any]],
    raw: dict[str, Any],
    max_trigger_rate: float,
    max_runtime_overhead: float,
) -> dict[str, Any]:
    viable = []
    for row in candidates:
        if row["condition"] in {"raw", "all_denoise"}:
            continue
        if row["cer"] is None or row["rr"] is None:
            continue
        if row["cer"] <= raw["cer"] and row["rr"] >= raw["rr"]:
            if row["trigger_rate"] <= max_trigger_rate and (
                row["runtime_overhead"] is None or row["runtime_overhead"] <= max_runtime_overhead
            ):
                viable.append(row)
    if viable:
        return sorted(
            viable,
            key=lambda row: (
                row["quality_score_0p4_0p4"],
                -row["trigger_rate"],
                -(row["runtime_overhead"] or 0.0),
            ),
            reverse=True,
        )[0]
    return sorted(
        candidates,
        key=lambda row: (row["quality_score_0p4_0p4"] or -1.0, -(row["runtime_overhead"] or 0.0)),
        reverse=True,
    )[0]


def load_runtime_totals(path: str | None) -> tuple[float | None, float | None]:
    if not path:
        return None, None
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    raw_runtime = payload.get("raw", {}).get("runtime", {})
    denoise_runtime = payload.get("denoise", {}).get("runtime", {})
    return raw_runtime.get("duration_s"), denoise_runtime.get("duration_s")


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


def render_report(summary: dict[str, Any], candidates: list[dict[str, Any]], changes: list[dict[str, Any]], top_n: int) -> str:
    raw = summary["raw"]
    all_denoise = summary["all_denoise"]
    best = summary["best_candidate"]
    top = sorted(
        candidates,
        key=lambda row: (row["quality_score_0p4_0p4"] or -1.0, -(row["runtime_overhead"] or 0.0)),
        reverse=True,
    )[:top_n]
    lines = [
        "# V15 条件触发前端降噪离线搜索",
        "",
        "## 结论",
        "",
        "- 本轮不修改默认 `v5_post_block`，只在已生成的 raw/denoise 结果上做离线路由 replay。",
        "- 触发条件只使用 raw 推理阶段可获得的字段，例如 `post_asr_blocked`、`cmd_snr_db`、`cmd_speech_ratio`、`segment_mean_score`。",
        "- 当前最佳候选是低触发率的 post-block 低 SNR 救援；它在固定压力集上改善 CER 且不降低 RR，但样本量很小，不能直接升默认。",
        "",
        "## Baseline",
        "",
        "| Variant | CER | RR | Quality(0.4/0.4) | Trigger | Runtime est |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        f"| raw | {fmt(raw['cer'])} | {fmt(raw['rr'])} | {fmt(raw['quality_score_0p4_0p4'])} | 0 | {fmt(raw.get('estimated_runtime_s'), 3)}s |",
        f"| all denoise | {fmt(all_denoise['cer'])} | {fmt(all_denoise['rr'])} | {fmt(all_denoise['quality_score_0p4_0p4'])} | {all_denoise['trigger_count']} | {fmt(all_denoise.get('estimated_runtime_s'), 3)}s |",
        "",
        "## Best Candidate",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| condition | `{best['condition']}` |",
        f"| description | {best['description']} |",
        f"| CER | {fmt(best['cer'])} ({best['edits']}/{best['ref_chars']}) |",
        f"| RR | {fmt(best['rr'])} ({best['neg_rejects']}/{best['neg_total']}) |",
        f"| quality | {fmt(best['quality_score_0p4_0p4'])} |",
        f"| trigger_count | {best['trigger_count']} / {summary['sample_count']} |",
        f"| trigger_rate | {fmt(best['trigger_rate'])} |",
        f"| pos_trigger_count | {best['pos_trigger_count']} |",
        f"| neg_trigger_count | {best['neg_trigger_count']} |",
        f"| pos_improved / pos_regressed | {best['pos_improved']} / {best['pos_regressed']} |",
        f"| neg_improved / neg_regressed | {best['neg_improved']} / {best['neg_regressed']} |",
        f"| runtime_overhead_est | {fmt(best.get('runtime_overhead'))} |",
        "",
        "## Top Candidates",
        "",
        "| condition | CER | RR | quality | trigger | overhead_est | pos +/- | neg +/- | gate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in top:
        gate = "pass" if row.get("passes_pressure_gate") else "hold"
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{row['condition']}`",
                    fmt(row["cer"]),
                    fmt(row["rr"]),
                    fmt(row["quality_score_0p4_0p4"]),
                    f"{row['trigger_count']} ({fmt(row['trigger_rate'], 3)})",
                    fmt(row.get("runtime_overhead"), 3),
                    f"{row['pos_improved']}/{row['pos_regressed']}",
                    f"{row['neg_improved']}/{row['neg_regressed']}",
                    gate,
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Best Candidate Changed Samples",
            "",
            "| id | split | raw | denoise | delta_edits | snr | speech | segment_mean |",
            "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in changes[:top_n]:
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{row['id']}`",
                    str(row["split"]),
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
            "- 该候选符合“只在灰区/低 SNR 小比例触发”的方向，但当前证据来自同一压力集 replay，且触发样本只有少量正样本。",
            "- 下一步应在 full A 或独立 stress 上只验证该固定触发条件，不再调阈值；若 RR 或效率变差，保持 research-only。",
            "",
            "## 生成文件",
            "",
            "- `outputs/v15_conditional_denoise_trigger_search.csv`",
            "- `outputs/v15_conditional_denoise_trigger_best_changes.csv`",
            "- `outputs/v15_conditional_denoise_trigger_summary.json`",
            "- `docs/v15_conditional_denoise_trigger_results.md`",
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


def main() -> None:
    args = parse_args()
    rows = load_rows(args)
    raw_runtime_s, denoise_runtime_s = load_runtime_totals(args.ablation_summary)
    candidates: list[dict[str, Any]] = []
    changes_by_condition: dict[str, list[dict[str, Any]]] = {}

    for condition in build_conditions():
        result, changes = evaluate_condition(
            condition,
            rows,
            raw_runtime_s,
            denoise_runtime_s,
            args.max_trigger_rate,
            args.max_runtime_overhead,
        )
        candidates.append(result)
        changes_by_condition[condition.name] = changes

    raw = next(row for row in candidates if row["condition"] == "raw")
    all_denoise = next(row for row in candidates if row["condition"] == "all_denoise")
    for row in candidates:
        row["delta_cer_vs_raw"] = None if row["cer"] is None or raw["cer"] is None else row["cer"] - raw["cer"]
        row["delta_rr_vs_raw"] = None if row["rr"] is None or raw["rr"] is None else row["rr"] - raw["rr"]
        row["delta_quality_vs_raw"] = (
            None
            if row["quality_score_0p4_0p4"] is None or raw["quality_score_0p4_0p4"] is None
            else row["quality_score_0p4_0p4"] - raw["quality_score_0p4_0p4"]
        )
        row["passes_pressure_gate"] = (
            row["condition"] not in {"raw", "all_denoise"}
            and row["cer"] is not None
            and row["rr"] is not None
            and row["cer"] <= raw["cer"]
            and row["rr"] >= raw["rr"]
            and row["trigger_rate"] <= args.max_trigger_rate
            and (row["runtime_overhead"] is None or row["runtime_overhead"] <= args.max_runtime_overhead)
        )

    best = choose_best(candidates, raw, args.max_trigger_rate, args.max_runtime_overhead)
    best_changes = sorted(
        changes_by_condition[best["condition"]],
        key=lambda row: (row["split"] != "pos", -abs(int(row["delta_edits"])), row["id"]),
    )
    verdict = "fixed_candidate_for_next_validation" if best.get("passes_pressure_gate") else "do_not_promote_to_default"
    summary = {
        "schema_version": 1,
        "experiment": "v15_conditional_denoise_trigger_search",
        "sample_count": len(rows),
        "pos_count": sum(1 for row in rows if row["split"] == "pos"),
        "neg_count": sum(1 for row in rows if row["split"] == "neg"),
        "raw": raw,
        "all_denoise": all_denoise,
        "best_candidate": best,
        "max_trigger_rate": args.max_trigger_rate,
        "max_runtime_overhead": args.max_runtime_overhead,
        "verdict": verdict,
        "notes": [
            "Predicates use only raw online fields; labels and CER are used only for offline scoring.",
            "Runtime is estimated as raw pass plus a denoise rerun cost proportional to trigger rate.",
            "Do not promote to the default submission profile without full A and stress validation.",
        ],
    }

    write_csv(args.search_csv, candidates)
    write_csv(args.best_changes_csv, best_changes)
    Path(args.summary_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary_json).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    Path(args.report_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report_md).write_text(render_report(summary, candidates, best_changes, args.report_top_n), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"search_csv: {args.search_csv}")
    print(f"best_changes_csv: {args.best_changes_csv}")
    print(f"summary_json: {args.summary_json}")
    print(f"report_md: {args.report_md}")


if __name__ == "__main__":
    main()
