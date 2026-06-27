from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from .domain_grammar import score_domain_command
from .metrics import cer_counts, normalize_text


NUMERIC_FEATURES = [
    "speaker_score",
    "decision_speaker_score",
    "calibrated_model_score",
    "domain_score",
    "domain_grammar_score",
    "domain_grammar_blacklist_hits",
    "domain_grammar_syntax_valid_num",
    "cmd_duration_s",
    "cmd_rms",
    "cmd_peak",
    "cmd_speech_ratio",
    "cmd_clipped_ratio",
    "cmd_snr_db",
    "rms_ratio",
    "segment_count",
    "segment_scored_count",
    "segment_speech_ratio",
    "segment_max_score",
    "segment_top2_mean_score",
    "segment_mean_score",
    "segment_score_std",
    "segment_kept_ratio",
    "segment_kept_speech_ratio",
    "segment_fallback_used_num",
    "enhancer_kept_segments",
    "enhancer_total_segments",
    "enhancer_kept_ratio",
    "enhancer_max_segment_score",
    "enhancer_mean_kept_score",
    "domain_device_hits",
    "domain_action_hits",
    "domain_unit_hits",
    "domain_scene_hits",
    "domain_media_hits",
    "domain_life_hits",
    "text_len",
    "raw_text_len",
    "unique_char_ratio",
    "raw_unique_char_ratio",
    "domain_reason_len",
]

LEAKAGE_FIELDS = {
    "label",
    "cer",
    "ref_chars",
}


@dataclass(frozen=True)
class Atom:
    feature: str
    op: str
    threshold: float

    def describe(self) -> str:
        value = f"{self.threshold:.6g}"
        return f"{self.feature}{self.op}{value}"


@dataclass(frozen=True)
class Rule:
    atoms: tuple[Atom, ...]

    def describe(self) -> str:
        return " AND ".join(atom.describe() for atom in self.atoms)


@dataclass
class EvalSet:
    name: str
    pos_rows: list[dict[str, str]]
    neg_rows: list[dict[str, str]]
    pos_features: dict[str, np.ndarray]
    neg_features: dict[str, np.ndarray]
    pos_base_edits: np.ndarray
    pos_reject_edits: np.ndarray
    pos_ref_chars: np.ndarray
    pos_accepted: np.ndarray
    neg_accepted: np.ndarray

    @property
    def ref_chars(self) -> int:
        return int(self.pos_ref_chars.sum())

    @property
    def pos_count(self) -> int:
        return len(self.pos_rows)

    @property
    def neg_count(self) -> int:
        return len(self.neg_rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search post-ASR block rules from existing inference CSVs.")
    parser.add_argument("--a-pos-csv", required=True, help="Full-A positive error CSV with labels.")
    parser.add_argument("--a-neg-csv", required=True, help="Full-A negative error CSV.")
    parser.add_argument("--stress-pos-csv", required=True, help="Stress positive error CSV with labels.")
    parser.add_argument("--stress-neg-csv", required=True, help="Stress negative error CSV.")
    parser.add_argument("--a-pos-feature-csv", default=None, help="Optional feature CSV matched by id for A positives.")
    parser.add_argument("--a-neg-feature-csv", default=None, help="Optional feature CSV matched by id for A negatives.")
    parser.add_argument("--stress-pos-feature-csv", default=None, help="Optional feature CSV matched by id for stress positives.")
    parser.add_argument("--stress-neg-feature-csv", default=None, help="Optional feature CSV matched by id for stress negatives.")
    parser.add_argument("--output", default="outputs/post_asr_block_search.csv")
    parser.add_argument("--top-k", type=int, default=200)
    parser.add_argument("--max-a-cer", type=float, default=0.402019)
    parser.add_argument("--min-a-rr", type=float, default=0.898734)
    parser.add_argument("--max-stress-cer-increase", type=float, default=0.025)
    parser.add_argument("--max-atoms", type=int, default=2, choices=[1, 2])
    parser.add_argument("--pair-pool", type=int, default=160)
    parser.add_argument("--quantiles", default="0.02,0.05,0.1,0.15,0.2,0.25,0.3,0.4,0.5,0.6,0.7,0.8,0.85,0.9,0.95,0.98")
    return parser.parse_args()


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_feature_rows(base_rows: list[dict[str, str]], feature_csv: str | None) -> list[dict[str, str]]:
    if not feature_csv:
        return base_rows
    feature_rows = read_csv(feature_csv)
    by_id = {row.get("id", ""): row for row in feature_rows}
    merged: list[dict[str, str]] = []
    for row in base_rows:
        feature_row = by_id.get(row.get("id", ""), {})
        combined = dict(row)
        for key, value in feature_row.items():
            if key in LEAKAGE_FIELDS:
                continue
            combined[key] = value
        merged.append(combined)
    return merged


def to_float(value: object, default: float = 0.0) -> float:
    try:
        if value in {None, ""}:
            return default
        output = float(value)
        if math.isnan(output) or math.isinf(output):
            return default
        return output
    except (TypeError, ValueError):
        return default


def to_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value or "").strip().lower()
    return text in {"1", "true", "yes", "y", "on"}


def text_lengths(text: str) -> tuple[int, float]:
    normalized = normalize_text(text)
    if not normalized:
        return 0, 0.0
    return len(normalized), len(set(normalized)) / len(normalized)


def feature_dict(row: dict[str, str]) -> dict[str, float]:
    content = row.get("content") or ""
    raw_text = row.get("raw_asr_text") or content
    text_len, unique_ratio = text_lengths(content)
    raw_text_len, raw_unique_ratio = text_lengths(raw_text)
    domain_signals = score_domain_command(content)
    values: dict[str, float] = {
        "domain_grammar_syntax_valid_num": 1.0 if to_bool(row.get("domain_grammar_syntax_valid")) else 0.0,
        "segment_fallback_used_num": 1.0 if to_bool(row.get("segment_fallback_used")) else 0.0,
        "text_len": float(text_len),
        "raw_text_len": float(raw_text_len),
        "unique_char_ratio": unique_ratio,
        "raw_unique_char_ratio": raw_unique_ratio,
        "domain_reason_len": float(len(str(row.get("domain_reason") or domain_signals.reason))),
    }
    for key in NUMERIC_FEATURES:
        if key in values:
            continue
        default = -1.0 if key in {"enhancer_max_segment_score", "enhancer_mean_kept_score"} else 0.0
        values[key] = to_float(row.get(key), default=default)
    return values


def build_feature_matrix(rows: list[dict[str, str]]) -> dict[str, np.ndarray]:
    per_row = [feature_dict(row) for row in rows]
    return {
        feature: np.asarray([row[feature] for row in per_row], dtype=np.float64)
        for feature in NUMERIC_FEATURES
    }


def build_eval_set(
    name: str,
    pos_csv: str,
    neg_csv: str,
    pos_feature_csv: str | None = None,
    neg_feature_csv: str | None = None,
) -> EvalSet:
    pos_rows = read_csv(pos_csv)
    neg_rows = read_csv(neg_csv)
    pos_feature_rows = read_feature_rows(pos_rows, pos_feature_csv)
    neg_feature_rows = read_feature_rows(neg_rows, neg_feature_csv)
    pos_base_edits: list[int] = []
    pos_reject_edits: list[int] = []
    pos_ref_chars: list[int] = []
    pos_accepted: list[bool] = []
    for row in pos_rows:
        label = row.get("label") or ""
        content = row.get("content") or ""
        edits, ref_chars = cer_counts(label, content)
        reject_edits, _ = cer_counts(label, "")
        pos_base_edits.append(edits)
        pos_reject_edits.append(reject_edits)
        pos_ref_chars.append(ref_chars)
        pos_accepted.append(bool(normalize_text(content)))
    neg_accepted = [bool(normalize_text(row.get("content") or "")) for row in neg_rows]
    return EvalSet(
        name=name,
        pos_rows=pos_rows,
        neg_rows=neg_rows,
        pos_features=build_feature_matrix(pos_feature_rows),
        neg_features=build_feature_matrix(neg_feature_rows),
        pos_base_edits=np.asarray(pos_base_edits, dtype=np.int64),
        pos_reject_edits=np.asarray(pos_reject_edits, dtype=np.int64),
        pos_ref_chars=np.asarray(pos_ref_chars, dtype=np.int64),
        pos_accepted=np.asarray(pos_accepted, dtype=bool),
        neg_accepted=np.asarray(neg_accepted, dtype=bool),
    )


def atom_mask(features: dict[str, np.ndarray], atom: Atom) -> np.ndarray:
    values = features[atom.feature]
    if atom.op == "<=":
        return values <= atom.threshold
    if atom.op == ">=":
        return values >= atom.threshold
    raise ValueError(f"Unsupported op: {atom.op}")


def rule_mask(features: dict[str, np.ndarray], rule: Rule) -> np.ndarray:
    if not rule.atoms:
        raise ValueError("Rule must contain at least one atom.")
    mask = np.ones(next(iter(features.values())).shape, dtype=bool)
    for atom in rule.atoms:
        mask &= atom_mask(features, atom)
    return mask


def evaluate_rule(eval_set: EvalSet, rule: Rule) -> dict[str, float | int]:
    pos_block = eval_set.pos_accepted & rule_mask(eval_set.pos_features, rule)
    neg_block = eval_set.neg_accepted & rule_mask(eval_set.neg_features, rule)
    pos_edits = eval_set.pos_base_edits.copy()
    pos_edits[pos_block] = eval_set.pos_reject_edits[pos_block]
    false_rejects = int((~eval_set.pos_accepted | pos_block).sum())
    false_accepts = int((eval_set.neg_accepted & ~neg_block).sum())
    ref_chars = max(eval_set.ref_chars, 1)
    return {
        "cer": float(pos_edits.sum() / ref_chars),
        "rr": 1.0 - false_accepts / max(eval_set.neg_count, 1),
        "false_rejects": false_rejects,
        "false_accepts": false_accepts,
        "pos_blocked": int(pos_block.sum()),
        "neg_blocked": int(neg_block.sum()),
        "pos_accepts_before": int(eval_set.pos_accepted.sum()),
        "neg_accepts_before": int(eval_set.neg_accepted.sum()),
    }


def baseline_metrics(eval_set: EvalSet) -> dict[str, float | int]:
    false_rejects = int((~eval_set.pos_accepted).sum())
    false_accepts = int(eval_set.neg_accepted.sum())
    return {
        "cer": float(eval_set.pos_base_edits.sum() / max(eval_set.ref_chars, 1)),
        "rr": 1.0 - false_accepts / max(eval_set.neg_count, 1),
        "false_rejects": false_rejects,
        "false_accepts": false_accepts,
    }


def parse_quantiles(value: str) -> list[float]:
    output: list[float] = []
    for item in value.split(","):
        item = item.strip()
        if item:
            output.append(float(item))
    return output


def candidate_thresholds(values: np.ndarray, quantiles: list[float]) -> list[float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return []
    thresholds = set(float(np.quantile(finite, q)) for q in quantiles)
    thresholds.update(float(v) for v in np.unique(finite) if np.unique(finite).size <= 8)
    thresholds.update([0.0, 0.1, 0.2, 0.28, 0.34, 0.45, 0.5, 0.65, 0.8, 1.0])
    return sorted(round(value, 8) for value in thresholds if math.isfinite(value))


def build_atoms(eval_sets: Iterable[EvalSet], quantiles: list[float]) -> list[Atom]:
    atoms: list[Atom] = []
    for feature in NUMERIC_FEATURES:
        accepted_values: list[np.ndarray] = []
        for eval_set in eval_sets:
            accepted_values.append(eval_set.pos_features[feature][eval_set.pos_accepted])
            accepted_values.append(eval_set.neg_features[feature][eval_set.neg_accepted])
        values = np.concatenate(accepted_values) if accepted_values else np.zeros(0, dtype=np.float64)
        thresholds = candidate_thresholds(values, quantiles)
        for threshold in thresholds:
            atoms.append(Atom(feature=feature, op="<=", threshold=threshold))
            atoms.append(Atom(feature=feature, op=">=", threshold=threshold))
    seen: set[str] = set()
    unique: list[Atom] = []
    for atom in atoms:
        key = atom.describe()
        if key not in seen:
            seen.add(key)
            unique.append(atom)
    return unique


def candidate_row(
    rule: Rule,
    a_metrics: dict[str, float | int],
    stress_metrics: dict[str, float | int],
    a_base: dict[str, float | int],
    stress_base: dict[str, float | int],
    max_a_cer: float,
    min_a_rr: float,
    max_stress_cer_increase: float,
) -> dict[str, object]:
    a_cer_delta = float(a_metrics["cer"]) - float(a_base["cer"])
    a_rr_delta = float(a_metrics["rr"]) - float(a_base["rr"])
    stress_cer_delta = float(stress_metrics["cer"]) - float(stress_base["cer"])
    stress_rr_delta = float(stress_metrics["rr"]) - float(stress_base["rr"])
    passes = (
        float(a_metrics["cer"]) <= max_a_cer
        and float(a_metrics["rr"]) >= min_a_rr
        and stress_cer_delta <= max_stress_cer_increase
        and (stress_rr_delta > 0.0 or a_rr_delta > 0.0)
    )
    score = (
        5.0 * stress_rr_delta
        + 2.0 * a_rr_delta
        - 3.0 * max(stress_cer_delta, 0.0)
        - 2.0 * max(a_cer_delta, 0.0)
    )
    return {
        "rule": rule.describe(),
        "atom_count": len(rule.atoms),
        "passes_gate": passes,
        "score": round(score, 8),
        "a_cer": round(float(a_metrics["cer"]), 6),
        "a_rr": round(float(a_metrics["rr"]), 6),
        "a_cer_delta": round(a_cer_delta, 6),
        "a_rr_delta": round(a_rr_delta, 6),
        "a_false_rejects": int(a_metrics["false_rejects"]),
        "a_false_accepts": int(a_metrics["false_accepts"]),
        "a_pos_blocked": int(a_metrics["pos_blocked"]),
        "a_neg_blocked": int(a_metrics["neg_blocked"]),
        "stress_cer": round(float(stress_metrics["cer"]), 6),
        "stress_rr": round(float(stress_metrics["rr"]), 6),
        "stress_cer_delta": round(stress_cer_delta, 6),
        "stress_rr_delta": round(stress_rr_delta, 6),
        "stress_false_rejects": int(stress_metrics["false_rejects"]),
        "stress_false_accepts": int(stress_metrics["false_accepts"]),
        "stress_pos_blocked": int(stress_metrics["pos_blocked"]),
        "stress_neg_blocked": int(stress_metrics["neg_blocked"]),
    }


def main() -> None:
    args = parse_args()
    a_eval = build_eval_set(
        "full_a",
        args.a_pos_csv,
        args.a_neg_csv,
        args.a_pos_feature_csv,
        args.a_neg_feature_csv,
    )
    stress_eval = build_eval_set(
        "stress_20x20",
        args.stress_pos_csv,
        args.stress_neg_csv,
        args.stress_pos_feature_csv,
        args.stress_neg_feature_csv,
    )
    a_base = baseline_metrics(a_eval)
    stress_base = baseline_metrics(stress_eval)
    atoms = build_atoms([a_eval, stress_eval], parse_quantiles(args.quantiles))

    rows: list[dict[str, object]] = []
    atom_scores: list[tuple[float, Atom]] = []
    for atom in atoms:
        rule = Rule((atom,))
        a_metrics = evaluate_rule(a_eval, rule)
        stress_metrics = evaluate_rule(stress_eval, rule)
        if int(a_metrics["neg_blocked"]) == 0 and int(stress_metrics["neg_blocked"]) == 0:
            continue
        row = candidate_row(
            rule,
            a_metrics,
            stress_metrics,
            a_base,
            stress_base,
            args.max_a_cer,
            args.min_a_rr,
            args.max_stress_cer_increase,
        )
        rows.append(row)
        atom_scores.append((float(row["score"]), atom))

    if args.max_atoms >= 2:
        atom_scores.sort(key=lambda item: item[0], reverse=True)
        pool = [atom for _, atom in atom_scores[: args.pair_pool]]
        for left_index, left in enumerate(pool):
            for right in pool[left_index + 1 :]:
                if left.feature == right.feature:
                    continue
                rule = Rule((left, right))
                a_metrics = evaluate_rule(a_eval, rule)
                stress_metrics = evaluate_rule(stress_eval, rule)
                if int(a_metrics["neg_blocked"]) == 0 and int(stress_metrics["neg_blocked"]) == 0:
                    continue
                rows.append(
                    candidate_row(
                        rule,
                        a_metrics,
                        stress_metrics,
                        a_base,
                        stress_base,
                        args.max_a_cer,
                        args.min_a_rr,
                        args.max_stress_cer_increase,
                    )
                )

    rows.sort(
        key=lambda row: (
            bool(row["passes_gate"]),
            float(row["score"]),
            float(row["stress_rr_delta"]),
            -float(row["stress_cer_delta"]),
            float(row["a_rr_delta"]),
        ),
        reverse=True,
    )
    if args.top_k > 0:
        rows = rows[: args.top_k]

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "rule",
        "atom_count",
        "passes_gate",
        "score",
        "a_cer",
        "a_rr",
        "a_cer_delta",
        "a_rr_delta",
        "a_false_rejects",
        "a_false_accepts",
        "a_pos_blocked",
        "a_neg_blocked",
        "stress_cer",
        "stress_rr",
        "stress_cer_delta",
        "stress_rr_delta",
        "stress_false_rejects",
        "stress_false_accepts",
        "stress_pos_blocked",
        "stress_neg_blocked",
    ]
    with output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(
        "baseline:",
        {
            "a_cer": round(float(a_base["cer"]), 6),
            "a_rr": round(float(a_base["rr"]), 6),
            "a_false_accepts": int(a_base["false_accepts"]),
            "stress_cer": round(float(stress_base["cer"]), 6),
            "stress_rr": round(float(stress_base["rr"]), 6),
            "stress_false_accepts": int(stress_base["false_accepts"]),
        },
    )
    if rows:
        print("best:", rows[0])
    print(f"wrote: {output} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
