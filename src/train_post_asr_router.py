from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from .metrics import cer_counts
from .metrics import normalize_text
from .post_asr_router import FEATURE_NAMES
from .post_asr_router import apply_router_to_rows
from .post_asr_router import build_training_arrays
from .post_asr_router import feature_matrix
from .post_asr_router import fit_router
from .post_asr_router import is_accepted


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train/evaluate an offline V6 expected-utility post-ASR router.")
    parser.add_argument("--train-pos-csv", required=True)
    parser.add_argument("--train-neg-csv", required=True)
    parser.add_argument("--eval-pos-csv", default=None)
    parser.add_argument("--eval-neg-csv", default=None)
    parser.add_argument("--mode", choices=["oof", "eval"], default="oof")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=202615)
    parser.add_argument("--l2", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=0.2)
    parser.add_argument("--max-iter", type=int, default=2000)
    parser.add_argument("--threshold-grid", default="0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5,0.55,0.6,0.65,0.7,0.75,0.8,0.85,0.9,0.95")
    parser.add_argument("--max-train-cer", type=float, default=None, help="Only select thresholds whose training CER is at most this value.")
    parser.add_argument("--min-train-rr", type=float, default=None, help="Only select thresholds whose training RR is at least this value.")
    parser.add_argument(
        "--constraint-fallback",
        choices=["no_op", "unconstrained"],
        default="no_op",
        help="Threshold behavior when no candidate satisfies training constraints.",
    )
    parser.add_argument("--profile-name", default="v6_expected_utility_router")
    parser.add_argument("--pos-output", required=True)
    parser.add_argument("--neg-output", required=True)
    parser.add_argument("--summary-output", required=True)
    parser.add_argument("--config-output", default=None)
    return parser.parse_args()


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: str | Path, rows: list[dict[str, str]]) -> None:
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


def parse_thresholds(value: str, probabilities: np.ndarray) -> list[float]:
    thresholds = {float(item.strip()) for item in value.split(",") if item.strip()}
    if probabilities.size:
        for q in (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99):
            thresholds.add(float(np.quantile(probabilities, q)))
        thresholds.add(float(probabilities.max()) + 1e-6)
    thresholds.add(1.000001)
    return sorted(v for v in thresholds if 0.0 <= v <= 1.000001)


def make_folds(n_pos: int, n_neg: int, folds: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    pos_result = np.zeros(n_pos, dtype=np.int64)
    neg_result = np.zeros(n_neg, dtype=np.int64)
    for rank, index in enumerate(rng.permutation(n_pos)):
        pos_result[index] = rank % folds
    for rank, index in enumerate(rng.permutation(n_neg)):
        neg_result[index] = rank % folds
    return pos_result, neg_result


def metrics(pos_rows: list[dict[str, str]], neg_rows: list[dict[str, str]]) -> dict[str, Any]:
    pos_edits = 0
    ref_chars = 0
    false_rejects = 0
    for row in pos_rows:
        edits, chars = cer_counts(row.get("label") or "", row.get("content") or "")
        pos_edits += edits
        ref_chars += chars
        false_rejects += int(not bool(normalize_text(row.get("content") or "")))
    false_accepts = sum(1 for row in neg_rows if normalize_text(row.get("content") or ""))
    return {
        "pos_rows": len(pos_rows),
        "neg_rows": len(neg_rows),
        "ref_chars": ref_chars,
        "cer": pos_edits / max(ref_chars, 1),
        "rr": 1.0 - false_accepts / max(len(neg_rows), 1),
        "false_rejects": false_rejects,
        "false_accepts": false_accepts,
        "accepted_pos": sum(1 for row in pos_rows if is_accepted(row)),
        "accepted_neg": sum(1 for row in neg_rows if is_accepted(row)),
        "router_rejected_pos": sum(1 for row in pos_rows if row.get("post_asr_router_decision") == "reject"),
        "router_rejected_neg": sum(1 for row in neg_rows if row.get("post_asr_router_decision") == "reject"),
    }


def quality_score(result: dict[str, Any]) -> float:
    return 0.4 * (1.0 - float(result["cer"])) + 0.4 * float(result["rr"])


def select_threshold(
    pos_rows: list[dict[str, str]],
    neg_rows: list[dict[str, str]],
    fit_result: Any,
    threshold_grid: str,
    profile_name: str,
    max_cer: float | None = None,
    min_rr: float | None = None,
    constraint_fallback: str = "no_op",
) -> tuple[float, dict[str, Any]]:
    rows = pos_rows + neg_rows
    probabilities = fit_result.model.predict_proba(feature_matrix(rows, fit_result.model.feature_names)) if rows else np.zeros(0)
    best_threshold = 0.5
    best_metrics: dict[str, Any] | None = None
    best_score = -1e9
    best_unconstrained_threshold = 1.000001
    best_unconstrained_metrics: dict[str, Any] | None = None
    best_unconstrained_score = -1e9
    noop_threshold = 1.000001
    noop_metrics: dict[str, Any] | None = None
    for threshold in parse_thresholds(threshold_grid, probabilities):
        candidate_pos = apply_router_to_rows(pos_rows, fit_result.model, threshold, profile_name)
        candidate_neg = apply_router_to_rows(neg_rows, fit_result.model, threshold, profile_name)
        result = metrics(candidate_pos, candidate_neg)
        score = quality_score(result)
        result["quality_score"] = score
        result["threshold_constraints_satisfied"] = (
            (max_cer is None or float(result["cer"]) <= max_cer)
            and (min_rr is None or float(result["rr"]) >= min_rr)
        )
        if score > best_unconstrained_score:
            best_unconstrained_score = score
            best_unconstrained_threshold = threshold
            best_unconstrained_metrics = dict(result)
        if threshold > 1.0:
            noop_threshold = threshold
            noop_metrics = dict(result)
        if not result["threshold_constraints_satisfied"]:
            continue
        if score > best_score:
            best_score = score
            best_threshold = threshold
            best_metrics = dict(result)
    if best_metrics is None:
        if constraint_fallback == "unconstrained":
            best_threshold = best_unconstrained_threshold
            best_metrics = dict(best_unconstrained_metrics or metrics(pos_rows, neg_rows))
        else:
            best_threshold = noop_threshold
            best_metrics = dict(noop_metrics or metrics(pos_rows, neg_rows))
            best_metrics["quality_score"] = quality_score(best_metrics)
        best_metrics["threshold_constraints_fallback"] = True
        best_metrics["threshold_constraints_fallback_mode"] = constraint_fallback
    else:
        best_metrics["threshold_constraints_fallback"] = False
        best_metrics["threshold_constraints_fallback_mode"] = "none"
    return best_threshold, best_metrics


def train_model(
    pos_rows: list[dict[str, str]],
    neg_rows: list[dict[str, str]],
    args: argparse.Namespace,
) -> Any:
    x, y, weights = build_training_arrays(pos_rows, neg_rows, FEATURE_NAMES)
    return fit_router(
        x,
        y,
        weights,
        FEATURE_NAMES,
        l2=args.l2,
        learning_rate=args.learning_rate,
        max_iter=args.max_iter,
    )


def run_eval(args: argparse.Namespace) -> dict[str, Any]:
    if not args.eval_pos_csv or not args.eval_neg_csv:
        raise ValueError("--mode eval requires --eval-pos-csv and --eval-neg-csv.")
    train_pos = read_csv(args.train_pos_csv)
    train_neg = read_csv(args.train_neg_csv)
    eval_pos = read_csv(args.eval_pos_csv)
    eval_neg = read_csv(args.eval_neg_csv)
    fit_result = train_model(train_pos, train_neg, args)
    threshold, train_threshold_metrics = select_threshold(
        train_pos,
        train_neg,
        fit_result,
        args.threshold_grid,
        args.profile_name,
        args.max_train_cer,
        args.min_train_rr,
        args.constraint_fallback,
    )
    output_pos = apply_router_to_rows(eval_pos, fit_result.model, threshold, args.profile_name)
    output_neg = apply_router_to_rows(eval_neg, fit_result.model, threshold, args.profile_name)
    write_csv(args.pos_output, output_pos)
    write_csv(args.neg_output, output_neg)
    return {
        "mode": "eval",
        "threshold": threshold,
        "train_threshold_metrics": train_threshold_metrics,
        "fit": fit_summary(fit_result),
        "baseline": metrics(eval_pos, eval_neg),
        "candidate": metrics(output_pos, output_neg),
    }


def run_oof(args: argparse.Namespace) -> dict[str, Any]:
    pos_rows = read_csv(args.train_pos_csv)
    neg_rows = read_csv(args.train_neg_csv)
    folds = max(args.folds, 2)
    pos_folds, neg_folds = make_folds(len(pos_rows), len(neg_rows), folds, args.seed)
    output_pos = [dict(row) for row in pos_rows]
    output_neg = [dict(row) for row in neg_rows]
    fold_summaries: list[dict[str, Any]] = []
    for fold in range(folds):
        train_pos = [row for index, row in enumerate(pos_rows) if pos_folds[index] != fold]
        train_neg = [row for index, row in enumerate(neg_rows) if neg_folds[index] != fold]
        val_pos_indices = [index for index, value in enumerate(pos_folds) if value == fold]
        val_neg_indices = [index for index, value in enumerate(neg_folds) if value == fold]
        val_pos = [pos_rows[index] for index in val_pos_indices]
        val_neg = [neg_rows[index] for index in val_neg_indices]
        fit_result = train_model(train_pos, train_neg, args)
        threshold, train_threshold_metrics = select_threshold(
            train_pos,
            train_neg,
            fit_result,
            args.threshold_grid,
            args.profile_name,
            args.max_train_cer,
            args.min_train_rr,
            args.constraint_fallback,
        )
        routed_pos = apply_router_to_rows(val_pos, fit_result.model, threshold, args.profile_name)
        routed_neg = apply_router_to_rows(val_neg, fit_result.model, threshold, args.profile_name)
        for index, row in zip(val_pos_indices, routed_pos):
            output_pos[index] = row
        for index, row in zip(val_neg_indices, routed_neg):
            output_neg[index] = row
        fold_summaries.append(
            {
                "fold": fold,
                "threshold": threshold,
                "fit": fit_summary(fit_result),
                "train_threshold_metrics": train_threshold_metrics,
                "validation_baseline": metrics(val_pos, val_neg),
                "validation_candidate": metrics(routed_pos, routed_neg),
            }
        )
    write_csv(args.pos_output, output_pos)
    write_csv(args.neg_output, output_neg)
    return {
        "mode": "oof",
        "folds": folds,
        "fold_summaries": fold_summaries,
        "baseline": metrics(pos_rows, neg_rows),
        "candidate": metrics(output_pos, output_neg),
    }


def fit_summary(fit_result: Any) -> dict[str, Any]:
    model = fit_result.model
    return {
        "train_examples": fit_result.train_examples,
        "positive_targets": fit_result.positive_targets,
        "weighted_positive_rate": fit_result.weighted_positive_rate,
        "iterations": fit_result.iterations,
        "constant_probability": model.constant_probability,
        "feature_names": model.feature_names,
        "weights": [float(value) for value in model.weights],
        "standardizer_mean": [float(value) for value in model.standardizer.mean],
        "standardizer_std": [float(value) for value in model.standardizer.std],
    }


def write_config(path: str | Path, args: argparse.Namespace, summary: dict[str, Any]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    candidate = summary.get("candidate", {})
    text = "\n".join(
        [
            "profile: speaker_aware_v6_router",
            "status: offline_research_not_default",
            "default_recommended: false",
            "base_profile: v42_balanced",
            "router_type: expected_utility_post_asr",
            f"mode: {summary.get('mode')}",
            f"summary_output: {args.summary_output}",
            f"pos_output: {args.pos_output}",
            f"neg_output: {args.neg_output}",
            f"candidate_cer: {candidate.get('cer')}",
            f"candidate_rr: {candidate.get('rr')}",
            "notes:",
            "  - \"Offline V6 router research artifact only; not wired into run_final.ps1.\"",
            "  - \"Features exclude label, cer, ref_chars, and manual corrections.\"",
            "  - \"Do not replace v5_post_block unless independent validation and significance tests pass.\"",
            "",
        ]
    )
    output.write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.mode == "eval":
        summary = run_eval(args)
    else:
        summary = run_oof(args)
    summary.update(
        {
            "schema_version": 1,
            "profile": args.profile_name,
            "feature_names": FEATURE_NAMES,
            "leakage_fields_excluded": ["label", "cer", "ref_chars"],
            "train_pos_csv": args.train_pos_csv,
            "train_neg_csv": args.train_neg_csv,
            "eval_pos_csv": args.eval_pos_csv,
            "eval_neg_csv": args.eval_neg_csv,
            "seed": args.seed,
            "l2": args.l2,
            "max_train_cer": args.max_train_cer,
            "min_train_rr": args.min_train_rr,
            "constraint_fallback": args.constraint_fallback,
        }
    )
    Path(args.summary_output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary_output).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.config_output:
        write_config(args.config_output, args, summary)
    print(f"wrote: {args.summary_output}")
    print(json.dumps({"baseline": summary["baseline"], "candidate": summary["candidate"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
