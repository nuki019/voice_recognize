from __future__ import annotations

import argparse
import csv
import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .metrics import cer_counts
from .metrics import normalize_text
from .post_asr_block import unique_char_ratio
from .post_asr_router import to_bool
from .post_asr_router import to_float


FEATURES = [
    "speaker_score",
    "decision_speaker_score",
    "calibrated_model_score",
    "domain_score",
    "domain_grammar_score",
    "segment_mean_score",
    "segment_max_score",
    "segment_top2_mean_score",
    "segment_kept_ratio",
    "raw_text_len",
    "raw_unique_char_ratio",
    "cmd_duration_s",
    "cmd_speech_ratio",
    "cmd_snr_db",
    "f0_similarity",
    "hnr_similarity",
    "noise_floor_flag_num",
    "cmd_spectral_flatness_mean",
    "cmd_spectral_centroid_mean_hz",
    "cmd_zero_crossing_rate_mean",
    "cmd_f0_voiced_ratio",
    "cmd_hnr_mean_db",
    "kws_snr_db",
]


@dataclass(frozen=True)
class Atom:
    feature: str
    op: str
    threshold: float

    def matches(self, row: dict[str, str]) -> bool:
        value = feature_value(row, self.feature)
        if self.op == ">=":
            return value >= self.threshold
        if self.op == "<=":
            return value <= self.threshold
        raise ValueError(f"Unsupported op: {self.op}")

    def describe(self) -> str:
        return f"{self.feature}{self.op}{self.threshold:.6g}"


@dataclass(frozen=True)
class Rule:
    atoms: tuple[Atom, ...]

    def matches(self, row: dict[str, str]) -> bool:
        return all(atom.matches(row) for atom in self.atoms)

    def describe(self) -> str:
        return " AND ".join(atom.describe() for atom in self.atoms)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Search local rescue rules only for samples blocked by V5 post-ASR block."
    )
    parser.add_argument("--features-csv", default="outputs/v11_full_a_v5_acoustic_features.csv")
    parser.add_argument("--output", default="outputs/v11_local_post_block_rescue_search.csv")
    parser.add_argument("--best-pos-output", default="outputs/v11_local_post_block_rescue_pos_errors.csv")
    parser.add_argument("--best-neg-output", default="outputs/v11_local_post_block_rescue_neg_errors.csv")
    parser.add_argument("--summary-json", default="outputs/v11_local_post_block_rescue_summary.json")
    parser.add_argument("--summary-md", default="docs/v11_local_post_block_rescue_results.md")
    parser.add_argument("--max-atoms", type=int, default=2)
    parser.add_argument("--max-extra-false-accepts", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=200)
    parser.add_argument("--fixed-rule", default="", help="Apply one fixed rule instead of searching.")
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


def is_positive(row: dict[str, str]) -> bool:
    split = str(row.get("split") or "").strip().lower()
    return split == "pos" or "pos" in split


def is_negative(row: dict[str, str]) -> bool:
    split = str(row.get("split") or "").strip().lower()
    return split == "neg" or "neg" in split


def candidate_text(row: dict[str, str]) -> str:
    return row.get("raw_asr_text") or ""


def feature_value(row: dict[str, str], feature: str) -> float:
    if feature == "raw_text_len":
        return float(len(normalize_text(candidate_text(row))))
    if feature == "raw_unique_char_ratio":
        return unique_char_ratio(candidate_text(row))
    if feature == "noise_floor_flag_num":
        return 1.0 if to_bool(row.get("noise_floor_flag")) else 0.0
    return to_float(row.get(feature), default=0.0)


def baseline_content(row: dict[str, str]) -> str:
    return row.get("content") or ""


def apply_rule(rows: list[dict[str, str]], rule: Rule | None) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for row in rows:
        blocked = to_bool(row.get("post_asr_blocked"))
        rescue = bool(rule is not None and blocked and rule.matches(row) and normalize_text(candidate_text(row)))
        content = candidate_text(row) if rescue else baseline_content(row)
        out = dict(row)
        out["v11_local_rescue_rule"] = rule.describe() if rule is not None else ""
        out["v11_local_rescue_applied"] = "True" if rescue else "False"
        out["pre_v11_local_rescue_content"] = baseline_content(row)
        out["content"] = content
        out["rejected"] = "False" if normalize_text(content) else "True"
        if is_positive(row):
            edits, chars = cer_counts(row.get("label") or "", content)
            out["cer"] = f"{(edits / max(chars, 1)):.6f}"
        else:
            out["cer"] = ""
        output.append(out)
    return output


def metrics(rows: list[dict[str, str]]) -> dict[str, Any]:
    pos = [row for row in rows if is_positive(row)]
    neg = [row for row in rows if is_negative(row)]
    edits = 0
    ref_chars = 0
    false_rejects = 0
    for row in pos:
        edit, chars = cer_counts(row.get("label") or "", row.get("content") or "")
        edits += edit
        ref_chars += chars
        if not normalize_text(row.get("content") or ""):
            false_rejects += 1
    false_accepts = sum(1 for row in neg if normalize_text(row.get("content") or ""))
    cer = edits / max(ref_chars, 1)
    rr = 1.0 - false_accepts / max(len(neg), 1)
    return {
        "pos_rows": len(pos),
        "neg_rows": len(neg),
        "edits": edits,
        "ref_chars": ref_chars,
        "cer": cer,
        "rr": rr,
        "quality": 0.4 * (1.0 - cer) + 0.4 * rr,
        "false_rejects": false_rejects,
        "false_accepts": false_accepts,
    }


def evaluate_rule_delta(blocked_rows: list[dict[str, str]], rule: Rule, baseline: dict[str, Any]) -> dict[str, Any]:
    delta_edits = 0
    false_reject_delta = 0
    rescued_pos = 0
    rescued_neg = 0
    for row in blocked_rows:
        if not rule.matches(row) or not normalize_text(candidate_text(row)):
            continue
        if is_positive(row):
            base_edit, _ = cer_counts(row.get("label") or "", baseline_content(row))
            candidate_edit, _ = cer_counts(row.get("label") or "", candidate_text(row))
            delta_edits += candidate_edit - base_edit
            rescued_pos += 1
            if not normalize_text(baseline_content(row)):
                false_reject_delta -= 1
        elif is_negative(row):
            rescued_neg += 1
    edits = int(baseline["edits"]) + delta_edits
    false_accepts = int(baseline["false_accepts"]) + rescued_neg
    false_rejects = int(baseline["false_rejects"]) + false_reject_delta
    cer = edits / max(int(baseline["ref_chars"]), 1)
    rr = 1.0 - false_accepts / max(int(baseline["neg_rows"]), 1)
    score = {
        "pos_rows": baseline["pos_rows"],
        "neg_rows": baseline["neg_rows"],
        "edits": edits,
        "ref_chars": baseline["ref_chars"],
        "cer": cer,
        "rr": rr,
        "quality": 0.4 * (1.0 - cer) + 0.4 * rr,
        "false_rejects": false_rejects,
        "false_accepts": false_accepts,
    }
    return {
        **score,
        "delta_cer": score["cer"] - baseline["cer"],
        "delta_rr": score["rr"] - baseline["rr"],
        "delta_quality": score["quality"] - baseline["quality"],
        "rescued_total": rescued_pos + rescued_neg,
        "rescued_pos": rescued_pos,
        "rescued_neg": rescued_neg,
        "extra_false_accepts": max(0, score["false_accepts"] - baseline["false_accepts"]),
        "false_reject_delta": score["false_rejects"] - baseline["false_rejects"],
    }


def atom_candidates(blocked_rows: list[dict[str, str]]) -> list[Atom]:
    atoms: list[Atom] = []
    for feature in FEATURES:
        values = sorted({feature_value(row, feature) for row in blocked_rows})
        if not values:
            continue
        if len(values) > 24:
            # Keep the search compact: use observed quantile-like pivots for dense features.
            indices = sorted({round(i * (len(values) - 1) / 23) for i in range(24)})
            values = [values[int(index)] for index in indices]
        for value in values:
            atoms.append(Atom(feature, ">=", float(value)))
            atoms.append(Atom(feature, "<=", float(value)))
    return atoms


def rule_candidates(blocked_rows: list[dict[str, str]], max_atoms: int) -> list[Rule]:
    atoms = atom_candidates(blocked_rows)
    rules: list[Rule] = [Rule((atom,)) for atom in atoms]
    if max_atoms >= 2:
        for left, right in itertools.combinations(atoms, 2):
            if left.feature == right.feature and left.op == right.op:
                continue
            rules.append(Rule((left, right)))
    return rules


def search(rows: list[dict[str, str]], args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    baseline_rows = apply_rule(rows, None)
    baseline = metrics(baseline_rows)
    blocked_rows = [row for row in rows if to_bool(row.get("post_asr_blocked"))]
    if args.fixed_rule:
        rule = parse_rule_description(args.fixed_rule)
        stats = evaluate_rule_delta(blocked_rows, rule, baseline)
        result = {
            "rule": rule.describe(),
            **{key: (f"{value:.8f}" if isinstance(value, float) else value) for key, value in stats.items()},
        }
        return [result], baseline, apply_rule(rows, rule)
    results: list[dict[str, Any]] = []
    seen_rules: set[str] = set()
    for rule in rule_candidates(blocked_rows, args.max_atoms):
        desc = rule.describe()
        if desc in seen_rules:
            continue
        seen_rules.add(desc)
        stats = evaluate_rule_delta(blocked_rows, rule, baseline)
        if stats["rescued_total"] <= 0:
            continue
        results.append(
            {
                "rule": desc,
                **{key: (f"{value:.8f}" if isinstance(value, float) else value) for key, value in stats.items()},
            }
        )
    results.sort(
        key=lambda row: (
            int(row["extra_false_accepts"]) > args.max_extra_false_accepts,
            -float(row["delta_quality"]),
            float(row["cer"]),
            -float(row["rr"]),
            row["rule"],
        )
    )
    best_rows: list[dict[str, Any]] = []
    best_result = results[0] if results else {}
    if best_result:
        best_rule = parse_rule_description(str(best_result["rule"]))
        best_rows = apply_rule(rows, best_rule)
    return results[: args.top_k], baseline, best_rows


def parse_rule_description(text: str) -> Rule:
    atoms: list[Atom] = []
    for part in text.split(" AND "):
        if ">=" in part:
            feature, threshold = part.split(">=", 1)
            atoms.append(Atom(feature, ">=", float(threshold)))
        elif "<=" in part:
            feature, threshold = part.split("<=", 1)
            atoms.append(Atom(feature, "<=", float(threshold)))
        else:
            raise ValueError(f"Cannot parse rule atom: {part}")
    return Rule(tuple(atoms))


def render_summary(path: str | Path, summary: dict[str, Any]) -> None:
    lines: list[str] = []
    lines.append("# XH-202615 V11 Local Post-Block Rescue 搜索结果")
    lines.append("")
    lines.append("本文档只评估 V5 post-block 已经拦截的 32 条样本上的局部救援规则，不修改默认 `v5_post_block`。")
    lines.append("")
    lines.append("## 1. 基线")
    lines.append("")
    base = summary["baseline"]
    lines.append(f"- V5 CER/RR/近似 A 分：`{base['cer']:.6f}` / `{base['rr']:.6f}` / `{base['quality']:.6f}`")
    lines.append(f"- V5 正样本误拒/负样本误接受：`{base['false_rejects']}` / `{base['false_accepts']}`")
    lines.append("")
    lines.append("## 2. 最佳候选")
    lines.append("")
    best = summary.get("best") or {}
    if best:
        lines.append(f"- 规则：`{best['rule']}`")
        lines.append(f"- CER/RR/近似 A 分：`{float(best['cer']):.6f}` / `{float(best['rr']):.6f}` / `{float(best['quality']):.6f}`")
        lines.append(f"- delta CER/RR/quality：`{float(best['delta_cer']):.6f}` / `{float(best['delta_rr']):.6f}` / `{float(best['delta_quality']):.6f}`")
        lines.append(f"- rescued pos/neg：`{best['rescued_pos']}` / `{best['rescued_neg']}`")
        lines.append(f"- extra false accepts：`{best['extra_false_accepts']}`")
    else:
        lines.append("- 未找到任何会触发的规则。")
    lines.append("")
    lines.append("## 3. 判断")
    lines.append("")
    if best and float(best["delta_quality"]) > 0 and int(best["extra_false_accepts"]) <= summary["max_extra_false_accepts"]:
        lines.append("- 存在 A 集局部收益候选，但由于搜索空间直接来自 full-A post-block 样本，只能作为待人工试听和 stress 复核的候选，不能直接进入默认。")
    else:
        lines.append("- 未找到满足低风险约束且质量优于 V5 的局部救援规则，默认仍保持 V5。")
    lines.append("- 下一步若推进，必须先人工试听被救援正样本和可能误放负样本，再在独立 stress 上验证。")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    rows = read_csv(args.features_csv)
    results, baseline, best_rows = search(rows, args)
    write_csv(args.output, results)
    pos_rows = [row for row in best_rows if is_positive(row)]
    neg_rows = [row for row in best_rows if is_negative(row)]
    write_csv(args.best_pos_output, pos_rows)
    write_csv(args.best_neg_output, neg_rows)
    best = results[0] if results else {}
    summary = {
        "schema_version": 1,
        "features_csv": args.features_csv,
        "output": args.output,
        "best_pos_output": args.best_pos_output,
        "best_neg_output": args.best_neg_output,
        "max_extra_false_accepts": args.max_extra_false_accepts,
        "baseline": baseline,
        "best": best,
        "candidate_count": len(results),
    }
    Path(args.summary_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary_json).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    render_summary(args.summary_md, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
