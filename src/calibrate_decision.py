from __future__ import annotations

import argparse
import csv
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .domain_grammar import score_domain_command
from .metrics import cer_counts, normalize_text


BASE_FEATURE_NAMES = [
    "speaker_score",
    "domain_score",
    "text_len",
    "unique_char_ratio",
    "cmd_duration_s",
    "cmd_speech_ratio",
    "cmd_snr_db",
    "rms_ratio",
    "segment_max_score",
    "segment_kept_ratio",
    "segment_fallback_used",
]

ERES2NET_FEATURE_NAMES = [
    "eres2net_score",
    "score_gap",
    "score_mean",
    "score_min",
    "score_max",
    "eres2net_available",
]

FEATURE_SETS = {
    "v4_base": BASE_FEATURE_NAMES,
    "v41_eres2net": [*BASE_FEATURE_NAMES, *ERES2NET_FEATURE_NAMES],
}


@dataclass(frozen=True)
class Dataset:
    rows: list[dict[str, str]]
    feature_names: list[str]
    features: np.ndarray
    target: np.ndarray
    is_positive: np.ndarray
    folds: np.ndarray
    baseline_accept: np.ndarray
    accept_edits: np.ndarray
    baseline_edits: np.ndarray
    reject_edits: np.ndarray
    ref_chars: np.ndarray


@dataclass(frozen=True)
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mean) / self.std


@dataclass(frozen=True)
class LogisticModel:
    standardizer: Standardizer
    weights: np.ndarray

    def predict_proba(self, values: np.ndarray) -> np.ndarray:
        x = add_intercept(self.standardizer.transform(values))
        return sigmoid(x @ self.weights)


@dataclass(frozen=True)
class SegmentedModel:
    low: LogisticModel
    gray: LogisticModel
    high: LogisticModel

    def predict_proba(self, values: np.ndarray) -> np.ndarray:
        scores = values[:, 0]
        result = np.zeros(values.shape[0], dtype=np.float64)
        low_mask = scores < 0.22
        gray_mask = (scores >= 0.22) & (scores < 0.38)
        high_mask = scores >= 0.38
        if low_mask.any():
            result[low_mask] = self.low.predict_proba(values[low_mask])
        if gray_mask.any():
            result[gray_mask] = self.gray.predict_proba(values[gray_mask])
        if high_mask.any():
            result[high_mask] = self.high.predict_proba(values[high_mask])
        return result


@dataclass(frozen=True)
class Stump:
    feature_index: int
    threshold: float
    polarity: int
    alpha: float


@dataclass(frozen=True)
class StumpEnsemble:
    standardizer: Standardizer
    prior_logit: float
    stumps: list[Stump]

    def predict_proba(self, values: np.ndarray) -> np.ndarray:
        x = self.standardizer.transform(values)
        score = np.full(values.shape[0], self.prior_logit, dtype=np.float64)
        for stump in self.stumps:
            pred = np.where(x[:, stump.feature_index] >= stump.threshold, 1.0, -1.0)
            score += stump.alpha * pred * stump.polarity
        return sigmoid(score)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrate second-stage rejection from V3.1 error CSV files.")
    parser.add_argument("--combined-csv", default=None, help="Optional combined CSV with split=pos/neg rows.")
    parser.add_argument("--pos-csv", default="outputs/pos_v31_segment_evidence_full_errors.csv")
    parser.add_argument("--neg-csv", default="outputs/neg_v31_segment_evidence_full_errors.csv")
    parser.add_argument("--feature-set", choices=sorted(FEATURE_SETS), default="v4_base")
    parser.add_argument("--profile-name", default=None)
    parser.add_argument("--baseline-name", default="v2")
    parser.add_argument("--summary-output", default="outputs/decision_calibration_v4.csv")
    parser.add_argument("--oof-output", default="outputs/v4_oof_predictions.csv")
    parser.add_argument("--pareto-output", default="outputs/v4_pareto_front.csv")
    parser.add_argument("--diff-output", default="outputs/v4_confusion_diff_vs_v2.csv")
    parser.add_argument("--config-output", default="configs/speaker_aware_v4_calibrated.yaml")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=202615)
    parser.add_argument("--bootstrap-iters", type=int, default=1000)
    parser.add_argument("--cost-fa", type=float, default=5.0)
    parser.add_argument("--cost-fr", type=float, default=1.0)
    parser.add_argument("--max-summary-rows", type=int, default=200)
    return parser.parse_args()


def read_rows(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def to_float(value: str | None, default: float = 0.0) -> float:
    try:
        if value in {None, ""}:
            return default
        parsed = float(value)
        if math.isnan(parsed) or math.isinf(parsed):
            return default
        return parsed
    except ValueError:
        return default


def candidate_text(row: dict[str, str]) -> str:
    return row.get("raw_asr_text") or row.get("content") or ""


def feature_map(row: dict[str, str]) -> dict[str, float]:
    text = normalize_text(candidate_text(row))
    unique_ratio = len(set(text)) / max(len(text), 1) if text else 0.0
    domain = score_domain_command(text)
    speaker_score = to_float(row.get("speaker_score"))
    has_eres2net = str(row.get("eres2net_status") or "").startswith("scored_")
    eres2net_score = to_float(row.get("eres2net_score"), default=speaker_score)
    return {
        "speaker_score": speaker_score,
        "domain_score": domain.score,
        "text_len": float(len(text)),
        "unique_char_ratio": unique_ratio,
        "cmd_duration_s": to_float(row.get("cmd_duration_s")),
        "cmd_speech_ratio": to_float(row.get("cmd_speech_ratio")),
        "cmd_snr_db": to_float(row.get("cmd_snr_db")),
        "rms_ratio": to_float(row.get("rms_ratio"), default=1.0),
        "segment_max_score": to_float(row.get("segment_max_score"), default=-1.0),
        "segment_kept_ratio": to_float(row.get("segment_kept_ratio")),
        "segment_fallback_used": 1.0 if str(row.get("segment_fallback_used")).lower() == "true" else 0.0,
        "eres2net_score": eres2net_score,
        "score_gap": to_float(row.get("score_gap"), default=0.0),
        "score_mean": to_float(row.get("score_mean"), default=speaker_score),
        "score_min": to_float(row.get("score_min"), default=min(speaker_score, eres2net_score)),
        "score_max": to_float(row.get("score_max"), default=max(speaker_score, eres2net_score)),
        "eres2net_available": 1.0 if has_eres2net else 0.0,
    }


def row_features(row: dict[str, str], feature_names: list[str]) -> list[float]:
    values = feature_map(row)
    return [values[name] for name in feature_names]


def make_folds(n_pos: int, n_neg: int, folds: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pos_order = rng.permutation(n_pos)
    neg_order = rng.permutation(n_neg)
    result = np.zeros(n_pos + n_neg, dtype=np.int64)
    for rank, index in enumerate(pos_order):
        result[index] = rank % folds
    for rank, index in enumerate(neg_order):
        result[n_pos + index] = rank % folds
    return result


def build_dataset(
    pos_rows: list[dict[str, str]],
    neg_rows: list[dict[str, str]],
    feature_names: list[str],
    folds: int,
    seed: int,
) -> Dataset:
    rows = pos_rows + neg_rows
    features = np.asarray([row_features(row, feature_names) for row in rows], dtype=np.float64)
    target = np.asarray([1.0] * len(pos_rows) + [0.0] * len(neg_rows), dtype=np.float64)
    is_positive = target.astype(bool)
    fold_ids = make_folds(len(pos_rows), len(neg_rows), folds, seed)
    baseline_accept = np.asarray([row.get("rejected") != "True" for row in rows], dtype=bool)

    accept_edits: list[int] = []
    baseline_edits: list[int] = []
    reject_edits: list[int] = []
    ref_chars: list[int] = []
    for row, positive in zip(rows, is_positive, strict=True):
        if not positive:
            accept_edits.append(0)
            baseline_edits.append(0)
            reject_edits.append(0)
            ref_chars.append(0)
            continue
        label = row.get("label") or ""
        # Existing accepted rows already include the production after-decision
        # correction in content. Newly rescued rows can only use the raw ASR text
        # available in this offline CSV.
        accept_text = row.get("content") if row.get("rejected") != "True" else candidate_text(row)
        accept_edit, chars = cer_counts(label, accept_text or "")
        baseline_edit, _ = cer_counts(label, row.get("content") or "")
        reject_edit, _ = cer_counts(label, "")
        accept_edits.append(accept_edit)
        baseline_edits.append(baseline_edit)
        reject_edits.append(reject_edit)
        ref_chars.append(chars)

    return Dataset(
        rows=rows,
        feature_names=feature_names,
        features=features,
        target=target,
        is_positive=is_positive,
        folds=fold_ids,
        baseline_accept=baseline_accept,
        accept_edits=np.asarray(accept_edits, dtype=np.int64),
        baseline_edits=np.asarray(baseline_edits, dtype=np.int64),
        reject_edits=np.asarray(reject_edits, dtype=np.int64),
        ref_chars=np.asarray(ref_chars, dtype=np.int64),
    )


def fit_standardizer(values: np.ndarray) -> Standardizer:
    mean = values.mean(axis=0)
    std = values.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return Standardizer(mean=mean, std=std)


def add_intercept(values: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(values.shape[0], dtype=np.float64), values])


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -40.0, 40.0)))


def fit_logistic(
    x_train: np.ndarray,
    y_train: np.ndarray,
    sample_weight: np.ndarray,
    l2: float = 0.2,
    iterations: int = 1800,
    lr: float = 0.08,
) -> LogisticModel:
    standardizer = fit_standardizer(x_train)
    x = add_intercept(standardizer.transform(x_train))
    weights = np.zeros(x.shape[1], dtype=np.float64)
    weight_sum = max(float(sample_weight.sum()), 1e-6)
    for _ in range(iterations):
        pred = sigmoid(x @ weights)
        grad = (x.T @ ((pred - y_train) * sample_weight)) / weight_sum
        grad[1:] += l2 * weights[1:] / x.shape[0]
        weights -= lr * grad
    return LogisticModel(standardizer=standardizer, weights=weights)


def fit_segmented(x_train: np.ndarray, y_train: np.ndarray, sample_weight: np.ndarray) -> SegmentedModel:
    score = x_train[:, 0]
    global_model = fit_logistic(x_train, y_train, sample_weight, l2=0.4, iterations=1400, lr=0.07)

    def fit_slice(mask: np.ndarray) -> LogisticModel:
        if mask.sum() < 20 or len(set(y_train[mask].astype(int).tolist())) < 2:
            return global_model
        return fit_logistic(x_train[mask], y_train[mask], sample_weight[mask], l2=0.5, iterations=1400, lr=0.07)

    return SegmentedModel(
        low=fit_slice(score < 0.22),
        gray=fit_slice((score >= 0.22) & (score < 0.38)),
        high=fit_slice(score >= 0.38),
    )


def fit_stump_ensemble(
    x_train: np.ndarray,
    y_train: np.ndarray,
    sample_weight: np.ndarray,
    rounds: int = 24,
) -> StumpEnsemble:
    standardizer = fit_standardizer(x_train)
    x = standardizer.transform(x_train)
    signed_y = np.where(y_train >= 0.5, 1.0, -1.0)
    weights = sample_weight.astype(np.float64).copy()
    weights /= max(weights.sum(), 1e-9)
    prior = np.clip((sample_weight * y_train).sum() / max(sample_weight.sum(), 1e-9), 1e-4, 1 - 1e-4)
    stumps: list[Stump] = []
    for _ in range(rounds):
        best: tuple[float, int, float, int] | None = None
        for feature_index in range(x.shape[1]):
            values = x[:, feature_index]
            thresholds = np.quantile(values, [0.1, 0.25, 0.5, 0.75, 0.9])
            for threshold in thresholds:
                base_pred = np.where(values >= threshold, 1.0, -1.0)
                for polarity in (1, -1):
                    pred = base_pred * polarity
                    error = float(weights[pred != signed_y].sum())
                    if best is None or error < best[0]:
                        best = (error, feature_index, float(threshold), polarity)
        if best is None:
            break
        error, feature_index, threshold, polarity = best
        error = min(max(error, 1e-6), 1.0 - 1e-6)
        alpha = 0.5 * math.log((1.0 - error) / error)
        pred = np.where(x[:, feature_index] >= threshold, 1.0, -1.0) * polarity
        weights *= np.exp(-alpha * signed_y * pred)
        weights /= max(weights.sum(), 1e-9)
        stumps.append(Stump(feature_index=feature_index, threshold=threshold, polarity=polarity, alpha=alpha))
    return StumpEnsemble(standardizer=standardizer, prior_logit=float(math.log(prior / (1 - prior))), stumps=stumps)


def oof_predict(
    dataset: Dataset,
    trainer: Callable[[np.ndarray, np.ndarray, np.ndarray], object],
    folds: int,
    cost_fa: float,
    cost_fr: float,
) -> np.ndarray:
    result = np.zeros(dataset.target.shape[0], dtype=np.float64)
    for fold in range(folds):
        train_mask = dataset.folds != fold
        valid_mask = dataset.folds == fold
        sample_weight = np.where(dataset.target[train_mask] >= 0.5, cost_fr, cost_fa).astype(np.float64)
        model = trainer(dataset.features[train_mask], dataset.target[train_mask], sample_weight)
        result[valid_mask] = model.predict_proba(dataset.features[valid_mask])
    return result


def evaluate_accept(dataset: Dataset, accept: np.ndarray) -> dict[str, float | int]:
    pos_mask = dataset.is_positive
    neg_mask = ~dataset.is_positive
    edits = np.where(accept & pos_mask, dataset.accept_edits, dataset.reject_edits)
    ref_sum = max(int(dataset.ref_chars[pos_mask].sum()), 1)
    cer = float(edits[pos_mask].sum() / ref_sum)
    false_rejects = int((~accept[pos_mask]).sum())
    false_accepts = int(accept[neg_mask].sum())
    rr = 1.0 - false_accepts / max(int(neg_mask.sum()), 1)
    objective = 0.4 * (1.0 - min(cer, 1.0)) + 0.4 * rr
    return {
        "cer": cer,
        "rr": rr,
        "false_rejects": false_rejects,
        "false_accepts": false_accepts,
        "objective_wo_efficiency": objective,
    }


def baseline_metrics(dataset: Dataset) -> dict[str, float | int]:
    pos_mask = dataset.is_positive
    neg_mask = ~dataset.is_positive
    ref_sum = max(int(dataset.ref_chars[pos_mask].sum()), 1)
    cer = float(dataset.baseline_edits[pos_mask].sum() / ref_sum)
    false_rejects = int((~dataset.baseline_accept[pos_mask]).sum())
    false_accepts = int(dataset.baseline_accept[neg_mask].sum())
    rr = 1.0 - false_accepts / max(int(neg_mask.sum()), 1)
    return {
        "cer": cer,
        "rr": rr,
        "false_rejects": false_rejects,
        "false_accepts": false_accepts,
        "objective_wo_efficiency": 0.4 * (1.0 - min(cer, 1.0)) + 0.4 * rr,
    }


def threshold_grid(probabilities: np.ndarray) -> list[float]:
    base = np.linspace(0.02, 0.98, 97)
    quantiles = np.quantile(probabilities, np.linspace(0.02, 0.98, 49))
    values = sorted(set(round(float(item), 6) for item in np.concatenate([base, quantiles])))
    return values


def mcnemar_p_value(baseline_correct: np.ndarray, candidate_correct: np.ndarray) -> float:
    b = int((baseline_correct & ~candidate_correct).sum())
    c = int((~baseline_correct & candidate_correct).sum())
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    prob = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return min(1.0, 2.0 * prob)


def bootstrap_cer_p_value(
    dataset: Dataset,
    accept: np.ndarray,
    iterations: int,
    seed: int,
) -> float:
    pos_indices = np.flatnonzero(dataset.is_positive)
    rng = np.random.default_rng(seed)
    candidate_edits = np.where(accept, dataset.accept_edits, dataset.reject_edits)
    worse_or_equal = 0
    for _ in range(iterations):
        sample = rng.choice(pos_indices, size=len(pos_indices), replace=True)
        ref = max(int(dataset.ref_chars[sample].sum()), 1)
        base_cer = float(dataset.baseline_edits[sample].sum() / ref)
        candidate_cer = float(candidate_edits[sample].sum() / ref)
        if candidate_cer >= base_cer:
            worse_or_equal += 1
    return worse_or_equal / max(iterations, 1)


def correctness_for_mcnemar(dataset: Dataset, accept: np.ndarray) -> np.ndarray:
    return np.where(dataset.is_positive, accept, ~accept)


def summarize_candidate(
    dataset: Dataset,
    model_name: str,
    policy_mode: str,
    threshold: float | str,
    accept: np.ndarray,
    baseline: dict[str, float | int],
) -> dict[str, float | int | str]:
    metrics = evaluate_accept(dataset, accept)
    return {
        "model_type": model_name,
        "policy_mode": policy_mode,
        "threshold": threshold,
        "objective_wo_efficiency": round(float(metrics["objective_wo_efficiency"]), 6),
        "cer": round(float(metrics["cer"]), 6),
        "rr": round(float(metrics["rr"]), 6),
        "false_rejects": int(metrics["false_rejects"]),
        "false_accepts": int(metrics["false_accepts"]),
        "delta_cer_vs_baseline": round(float(metrics["cer"]) - float(baseline["cer"]), 6),
        "delta_rr_vs_baseline": round(float(metrics["rr"]) - float(baseline["rr"]), 6),
        "delta_cer_vs_v2": round(float(metrics["cer"]) - float(baseline["cer"]), 6),
        "delta_rr_vs_v2": round(float(metrics["rr"]) - float(baseline["rr"]), 6),
        "bootstrap_p_value": "pending",
        "mcnemar_p_value": "pending",
    }


def candidate_rows(
    dataset: Dataset,
    model_name: str,
    probabilities: np.ndarray,
    baseline: dict[str, float | int],
) -> list[tuple[dict[str, float | int | str], np.ndarray]]:
    rows: list[tuple[dict[str, float | int | str], np.ndarray]] = []
    thresholds = threshold_grid(probabilities)
    for threshold in thresholds:
        replace_accept = probabilities >= threshold
        block_accept = dataset.baseline_accept & (probabilities >= threshold)
        rescue_accept = dataset.baseline_accept | (probabilities >= threshold)
        rows.append((summarize_candidate(dataset, model_name, "replace", threshold, replace_accept, baseline), replace_accept))
        rows.append((summarize_candidate(dataset, model_name, "block_only", threshold, block_accept, baseline), block_accept))
        rows.append((summarize_candidate(dataset, model_name, "rescue_only", threshold, rescue_accept, baseline), rescue_accept))

    block_thresholds = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]
    rescue_thresholds = [0.50, 0.60, 0.70, 0.80, 0.90, 0.95]
    for block_threshold in block_thresholds:
        for rescue_threshold in rescue_thresholds:
            accept = (dataset.baseline_accept & (probabilities >= block_threshold)) | (
                (~dataset.baseline_accept) & (probabilities >= rescue_threshold)
            )
            threshold = f"block={block_threshold:.2f};rescue={rescue_threshold:.2f}"
            rows.append((summarize_candidate(dataset, model_name, "refine", threshold, accept, baseline), accept))
    return rows


def add_significance(
    row: dict[str, float | int | str],
    accept: np.ndarray,
    dataset: Dataset,
    baseline_correct: np.ndarray,
    bootstrap_iters: int,
    seed: int,
) -> dict[str, float | int | str]:
    candidate_correct = correctness_for_mcnemar(dataset, accept)
    row = dict(row)
    row["bootstrap_p_value"] = round(bootstrap_cer_p_value(dataset, accept, bootstrap_iters, seed), 6)
    row["mcnemar_p_value"] = round(mcnemar_p_value(baseline_correct, candidate_correct), 6)
    return row


def pareto_front(rows: list[dict[str, float | int | str]]) -> list[dict[str, float | int | str]]:
    front: list[dict[str, float | int | str]] = []
    for row in rows:
        cer = float(row["cer"])
        rr = float(row["rr"])
        dominated = False
        for other in rows:
            if other is row:
                continue
            other_cer = float(other["cer"])
            other_rr = float(other["rr"])
            if other_cer <= cer and other_rr >= rr and (other_cer < cer or other_rr > rr):
                dominated = True
                break
        if not dominated:
            front.append(row)
    return sorted(front, key=lambda item: (float(item["cer"]), -float(item["rr"])))


def write_csv(path: str | Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select_recommendation(rows: list[dict[str, float | int | str]], baseline: dict[str, float | int]) -> dict[str, float | int | str]:
    logistic = [row for row in rows if row["model_type"] == "l2_logistic"]
    if not logistic:
        candidates = rows
        if not candidates:
            raise ValueError("No calibration candidates were generated.")
        return sorted(
            candidates,
            key=lambda row: (
                float(row["objective_wo_efficiency"]),
                -float(row["cer"]),
                float(row["rr"]),
            ),
            reverse=True,
        )[0]
    passing = [
        row
        for row in logistic
        if float(row["cer"]) <= float(baseline["cer"]) and float(row["rr"]) >= float(baseline["rr"])
    ]
    candidates = passing or logistic
    return sorted(
        candidates,
        key=lambda row: (
            float(row["objective_wo_efficiency"]),
            -float(row["cer"]),
            float(row["rr"]),
        ),
        reverse=True,
    )[0]


def fit_full_logistic(dataset: Dataset, cost_fa: float, cost_fr: float) -> LogisticModel:
    weights = np.where(dataset.target >= 0.5, cost_fr, cost_fa).astype(np.float64)
    return fit_logistic(dataset.features, dataset.target, weights)


def write_config(
    path: str | Path,
    model: LogisticModel,
    recommendation: dict[str, float | int | str],
    args: argparse.Namespace,
    feature_names: list[str],
) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    coef_lines = "\n".join(
        f"    {name}: {value:.10f}" for name, value in zip(["intercept", *feature_names], model.weights, strict=True)
    )
    mean_lines = "\n".join(f"    {name}: {value:.10f}" for name, value in zip(feature_names, model.standardizer.mean, strict=True))
    std_lines = "\n".join(f"    {name}: {value:.10f}" for name, value in zip(feature_names, model.standardizer.std, strict=True))
    try:
        threshold_value = float(recommendation["threshold"])
    except ValueError:
        threshold_value = 0.0
    replace_default = (
        float(recommendation["cer"]) <= 0.402019
        and float(recommendation["rr"]) >= 0.898734
        and float(recommendation["mcnemar_p_value"]) < 0.05
        and float(recommendation["bootstrap_p_value"]) < 0.05
    )
    profile_name = args.profile_name or (
        "speaker_aware_v41_fused" if args.feature_set == "v41_eres2net" else "speaker_aware_v4_calibrated"
    )
    if args.combined_csv:
        source_lines = f"source_combined_csv: {args.combined_csv}\nsource_combined_sha256: {sha256(args.combined_csv)}"
    else:
        source_lines = (
            f"source_pos_csv: {args.pos_csv}\n"
            f"source_neg_csv: {args.neg_csv}\n"
            f"source_pos_sha256: {sha256(args.pos_csv)}\n"
            f"source_neg_sha256: {sha256(args.neg_csv)}"
        )
    content = f"""profile: {profile_name}
status: offline_replay_candidate
replace_default_recommended: {str(replace_default).lower()}
{source_lines}
seed: {args.seed}
folds: {args.folds}
feature_set: {args.feature_set}
baseline_name: {args.baseline_name}
model_type: l2_logistic
policy_mode: {recommendation["policy_mode"]}
accept_threshold: {threshold_value:.6f}
threshold_spec: "{recommendation["threshold"]}"
oof_metrics:
  cer: {float(recommendation["cer"]):.6f}
  rr: {float(recommendation["rr"]):.6f}
  false_rejects: {int(recommendation["false_rejects"])}
  false_accepts: {int(recommendation["false_accepts"])}
  bootstrap_p_value: {float(recommendation["bootstrap_p_value"]):.6f}
  mcnemar_p_value: {float(recommendation["mcnemar_p_value"]):.6f}
features:
{chr(10).join(f"  - {name}" for name in feature_names)}
standardizer_mean:
{mean_lines}
standardizer_std:
{std_lines}
coefficients:
{coef_lines}
notes:
  - "Offline replay candidate; infer.py can consume this config only after matching online feature extraction exists."
  - "V2 remains the safe default unless significance and paired metrics justify replacement."
  - "No label, CER, ref_chars, or full dev-label lexicon fields are used as inference features."
"""
    output.write_text(content, encoding="utf-8")


def write_oof(
    path: str | Path,
    dataset: Dataset,
    probabilities: dict[str, np.ndarray],
    recommendation: dict[str, float | int | str],
) -> None:
    model_name = str(recommendation["model_type"])
    best_prob = probabilities[model_name]
    best_accept = accept_from_recommendation(best_prob, dataset.baseline_accept, recommendation)
    rows: list[dict[str, object]] = []
    for index, row in enumerate(dataset.rows):
        feature_values = {
            name: dataset.features[index, feature_index]
            for feature_index, name in enumerate(dataset.feature_names)
        }
        rows.append(
            {
                "id": row.get("id"),
                "split": row.get("split"),
                "is_positive": bool(dataset.is_positive[index]),
                "fold": int(dataset.folds[index]),
                "baseline_accept": bool(dataset.baseline_accept[index]),
                "prob_l2_logistic": probabilities["l2_logistic"][index],
                "prob_segmented_linear": probabilities["segmented_linear"][index],
                "prob_stump_ensemble": probabilities["stump_ensemble"][index],
                "best_model": model_name,
                "best_policy_mode": recommendation["policy_mode"],
                "best_threshold": recommendation["threshold"],
                "best_accept": bool(best_accept[index]),
                **feature_values,
            }
        )
    write_csv(
        path,
        rows,
        [
            "id",
            "split",
            "is_positive",
            "fold",
            "baseline_accept",
            "prob_l2_logistic",
            "prob_segmented_linear",
            "prob_stump_ensemble",
            "best_model",
            "best_policy_mode",
            "best_threshold",
            "best_accept",
            *dataset.feature_names,
        ],
    )


def write_diff(
    path: str | Path,
    dataset: Dataset,
    probabilities: dict[str, np.ndarray],
    recommendation: dict[str, float | int | str],
) -> None:
    model_name = str(recommendation["model_type"])
    accept = accept_from_recommendation(probabilities[model_name], dataset.baseline_accept, recommendation)
    baseline_correct = correctness_for_mcnemar(dataset, dataset.baseline_accept)
    candidate_correct = correctness_for_mcnemar(dataset, accept)
    rows: list[dict[str, object]] = []
    for index, row in enumerate(dataset.rows):
        if baseline_correct[index] == candidate_correct[index] and dataset.baseline_accept[index] == accept[index]:
            continue
        feature_values = {
            name: dataset.features[index, feature_index]
            for feature_index, name in enumerate(dataset.feature_names)
        }
        rows.append(
            {
                "id": row.get("id"),
                "split": row.get("split"),
                "is_positive": bool(dataset.is_positive[index]),
                "baseline_accept": bool(dataset.baseline_accept[index]),
                "v4_accept": bool(accept[index]),
                "baseline_correct": bool(baseline_correct[index]),
                "v4_correct": bool(candidate_correct[index]),
                "change": "fixed" if (not baseline_correct[index] and candidate_correct[index]) else "regressed",
                **feature_values,
            }
        )
    write_csv(
        path,
        rows,
        [
            "id",
            "split",
            "is_positive",
            "baseline_accept",
            "v4_accept",
            "baseline_correct",
            "v4_correct",
            "change",
            *dataset.feature_names,
        ],
    )


def accept_from_recommendation(
    probabilities: np.ndarray,
    baseline_accept: np.ndarray,
    recommendation: dict[str, float | int | str],
) -> np.ndarray:
    mode = str(recommendation["policy_mode"])
    threshold = str(recommendation["threshold"])
    if mode == "replace":
        return probabilities >= float(threshold)
    if mode == "block_only":
        return baseline_accept & (probabilities >= float(threshold))
    if mode == "rescue_only":
        return baseline_accept | (probabilities >= float(threshold))
    if mode == "refine":
        parts = dict(part.split("=") for part in threshold.split(";"))
        block_threshold = float(parts["block"])
        rescue_threshold = float(parts["rescue"])
        return (baseline_accept & (probabilities >= block_threshold)) | (
            (~baseline_accept) & (probabilities >= rescue_threshold)
        )
    raise ValueError(f"Unknown policy mode: {mode}")


def main() -> None:
    args = parse_args()
    if args.combined_csv:
        combined_rows = read_rows(args.combined_csv)
        pos_rows = [row for row in combined_rows if row.get("split") == "pos"]
        neg_rows = [row for row in combined_rows if row.get("split") == "neg"]
    else:
        pos_rows = read_rows(args.pos_csv)
        neg_rows = read_rows(args.neg_csv)
    feature_names = FEATURE_SETS[args.feature_set]
    dataset = build_dataset(pos_rows, neg_rows, feature_names, args.folds, args.seed)
    baseline = baseline_metrics(dataset)

    probabilities = {
        "l2_logistic": oof_predict(
            dataset,
            lambda x, y, w: fit_logistic(x, y, w),
            args.folds,
            args.cost_fa,
            args.cost_fr,
        ),
        "segmented_linear": oof_predict(
            dataset,
            fit_segmented,
            args.folds,
            args.cost_fa,
            args.cost_fr,
        ),
        "stump_ensemble": oof_predict(
            dataset,
            fit_stump_ensemble,
            args.folds,
            args.cost_fa,
            args.cost_fr,
        ),
    }

    all_pairs: list[tuple[dict[str, float | int | str], np.ndarray]] = []
    for model_name, prob in probabilities.items():
        all_pairs.extend(candidate_rows(dataset, model_name, prob, baseline))
    all_pairs.sort(
        key=lambda pair: (
            float(pair[0]["objective_wo_efficiency"]),
            -float(pair[0]["cer"]),
            float(pair[0]["rr"]),
        ),
        reverse=True,
    )
    baseline_correct = correctness_for_mcnemar(dataset, dataset.baseline_accept)
    summary_pairs = all_pairs[: args.max_summary_rows]
    summary_rows = [
        {
            **add_significance(row, accept, dataset, baseline_correct, args.bootstrap_iters, args.seed),
            "baseline_name": args.baseline_name,
        }
        for row, accept in summary_pairs
    ]
    pending_front = pareto_front([row for row, _ in all_pairs])
    pair_by_key = {
        (str(row["model_type"]), str(row["policy_mode"]), str(row["threshold"])): (row, accept)
        for row, accept in all_pairs
    }
    pareto_rows = []
    for row in pending_front:
        _, accept = pair_by_key[(str(row["model_type"]), str(row["policy_mode"]), str(row["threshold"]))]
        pareto_rows.append(
            {
                **add_significance(row, accept, dataset, baseline_correct, args.bootstrap_iters, args.seed),
                "baseline_name": args.baseline_name,
            }
        )
    fieldnames = [
        "model_type",
        "policy_mode",
        "threshold",
        "baseline_name",
        "objective_wo_efficiency",
        "cer",
        "rr",
        "false_rejects",
        "false_accepts",
        "delta_cer_vs_baseline",
        "delta_rr_vs_baseline",
        "delta_cer_vs_v2",
        "delta_rr_vs_v2",
        "bootstrap_p_value",
        "mcnemar_p_value",
    ]
    write_csv(args.summary_output, summary_rows, fieldnames)
    write_csv(args.pareto_output, pareto_rows, fieldnames)
    recommendation = select_recommendation(summary_rows, baseline)
    write_oof(args.oof_output, dataset, probabilities, recommendation)
    write_diff(args.diff_output, dataset, probabilities, recommendation)
    full_model = fit_full_logistic(dataset, args.cost_fa, args.cost_fr)
    write_config(args.config_output, full_model, recommendation, args, feature_names)

    print(f"baseline: {baseline}")
    print(f"best: {summary_rows[0]}")
    print(f"recommended_logistic: {recommendation}")
    print(f"wrote: {args.summary_output}")
    print(f"wrote: {args.pareto_output}")
    print(f"wrote: {args.oof_output}")
    print(f"wrote: {args.diff_output}")
    print(f"wrote: {args.config_output}")


if __name__ == "__main__":
    main()
