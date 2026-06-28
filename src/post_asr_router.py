from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .domain_grammar import score_domain_command
from .metrics import cer_counts
from .metrics import normalize_text
from .post_asr_block import unique_char_ratio


FEATURE_NAMES = [
    "speaker_score",
    "calibrated_model_score",
    "domain_score",
    "domain_grammar_score",
    "domain_grammar_blacklist_hits",
    "domain_grammar_syntax_valid_num",
    "cmd_duration_s",
    "cmd_speech_ratio",
    "cmd_snr_db",
    "rms_ratio",
    "segment_max_score",
    "segment_mean_score",
    "segment_score_std",
    "segment_kept_ratio",
    "segment_fallback_used_num",
    "text_len",
    "unique_char_ratio",
    "raw_text_len",
    "raw_unique_char_ratio",
    "domain_device_hits",
    "domain_action_hits",
    "domain_unit_hits",
    "domain_scene_hits",
    "domain_media_hits",
    "domain_life_hits",
]

LEAKAGE_FIELDS = {"label", "cer", "ref_chars"}


@dataclass(frozen=True)
class RouterStandardizer:
    mean: np.ndarray
    std: np.ndarray

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mean) / self.std


@dataclass(frozen=True)
class RouterModel:
    feature_names: list[str]
    standardizer: RouterStandardizer
    weights: np.ndarray
    constant_probability: float | None = None

    def predict_proba(self, values: np.ndarray) -> np.ndarray:
        if values.size == 0:
            return np.zeros(values.shape[0], dtype=np.float64)
        if self.constant_probability is not None:
            return np.full(values.shape[0], self.constant_probability, dtype=np.float64)
        x = add_intercept(self.standardizer.transform(values))
        return sigmoid(x @ self.weights)


@dataclass(frozen=True)
class RouterFitResult:
    model: RouterModel
    iterations: int
    weighted_positive_rate: float
    train_examples: int
    positive_targets: int


def sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def add_intercept(values: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(values.shape[0], dtype=np.float64), values])


def to_float(value: object, default: float = 0.0) -> float:
    try:
        if value in {None, ""}:
            return default
        parsed = float(value)
        if math.isnan(parsed) or math.isinf(parsed):
            return default
        return parsed
    except (TypeError, ValueError):
        return default


def to_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value or "").strip().lower()
    return text in {"1", "true", "yes", "y", "on"}


def is_accepted(row: dict[str, str]) -> bool:
    return bool(normalize_text(row.get("content") or ""))


def is_positive_row(row: dict[str, str]) -> bool:
    split = str(row.get("split") or "").strip().lower()
    return split == "pos" or bool(row.get("label"))


def feature_map(row: dict[str, str]) -> dict[str, float]:
    content = row.get("content") or ""
    raw_text = row.get("raw_asr_text") or content
    normalized = normalize_text(content)
    raw_normalized = normalize_text(raw_text)
    domain_signals = score_domain_command(content)
    return {
        "speaker_score": to_float(row.get("speaker_score")),
        "calibrated_model_score": to_float(row.get("calibrated_model_score")),
        "domain_score": to_float(row.get("domain_score"), default=domain_signals.score),
        "domain_grammar_score": to_float(row.get("domain_grammar_score")),
        "domain_grammar_blacklist_hits": to_float(row.get("domain_grammar_blacklist_hits")),
        "domain_grammar_syntax_valid_num": 1.0 if to_bool(row.get("domain_grammar_syntax_valid")) else 0.0,
        "cmd_duration_s": to_float(row.get("cmd_duration_s")),
        "cmd_speech_ratio": to_float(row.get("cmd_speech_ratio")),
        "cmd_snr_db": to_float(row.get("cmd_snr_db")),
        "rms_ratio": to_float(row.get("rms_ratio"), default=1.0),
        "segment_max_score": to_float(row.get("segment_max_score"), default=-1.0),
        "segment_mean_score": to_float(row.get("segment_mean_score"), default=-1.0),
        "segment_score_std": to_float(row.get("segment_score_std")),
        "segment_kept_ratio": to_float(row.get("segment_kept_ratio")),
        "segment_fallback_used_num": 1.0 if to_bool(row.get("segment_fallback_used")) else 0.0,
        "text_len": float(len(normalized)),
        "unique_char_ratio": unique_char_ratio(content),
        "raw_text_len": float(len(raw_normalized)),
        "raw_unique_char_ratio": unique_char_ratio(raw_text),
        "domain_device_hits": to_float(row.get("domain_device_hits"), default=float(domain_signals.device_hits)),
        "domain_action_hits": to_float(row.get("domain_action_hits"), default=float(domain_signals.action_hits)),
        "domain_unit_hits": to_float(row.get("domain_unit_hits"), default=float(domain_signals.unit_hits)),
        "domain_scene_hits": to_float(row.get("domain_scene_hits"), default=float(domain_signals.scene_hits)),
        "domain_media_hits": to_float(row.get("domain_media_hits"), default=float(domain_signals.media_hits)),
        "domain_life_hits": to_float(row.get("domain_life_hits"), default=float(domain_signals.life_hits)),
    }


def row_features(row: dict[str, str], feature_names: list[str] | None = None) -> list[float]:
    features = feature_map(row)
    names = feature_names or FEATURE_NAMES
    return [features[name] for name in names]


def feature_matrix(rows: Iterable[dict[str, str]], feature_names: list[str] | None = None) -> np.ndarray:
    names = feature_names or FEATURE_NAMES
    return np.asarray([row_features(row, names) for row in rows], dtype=np.float64)


def total_ref_chars(rows: Iterable[dict[str, str]]) -> int:
    total = 0
    for row in rows:
        if is_positive_row(row):
            _, chars = cer_counts(row.get("label") or "", row.get("content") or "")
            total += chars
    return total


def router_target_and_weight(
    row: dict[str, str],
    all_pos_ref_chars: int,
    all_neg_rows: int,
    cer_weight: float = 0.4,
    rr_weight: float = 0.4,
) -> tuple[int, float, float, float] | None:
    if not is_accepted(row):
        return None
    if is_positive_row(row):
        label = row.get("label") or ""
        keep_edits, ref_chars = cer_counts(label, row.get("content") or "")
        reject_edits, _ = cer_counts(label, "")
        denom = max(all_pos_ref_chars, 1)
        keep_loss = cer_weight * keep_edits / denom
        reject_loss = cer_weight * reject_edits / denom
    else:
        denom = max(all_neg_rows, 1)
        keep_loss = rr_weight / denom
        reject_loss = 0.0
    target = 1 if reject_loss < keep_loss else 0
    sample_weight = abs(keep_loss - reject_loss)
    return target, sample_weight, keep_loss, reject_loss


def build_training_arrays(
    pos_rows: list[dict[str, str]],
    neg_rows: list[dict[str, str]],
    feature_names: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = pos_rows + neg_rows
    ref_chars = total_ref_chars(pos_rows)
    neg_count = len(neg_rows)
    selected_rows: list[dict[str, str]] = []
    targets: list[int] = []
    weights: list[float] = []
    for row in rows:
        target = router_target_and_weight(row, ref_chars, neg_count)
        if target is None:
            continue
        value, weight, _, _ = target
        if weight <= 0.0:
            continue
        selected_rows.append(row)
        targets.append(value)
        weights.append(weight)
    if not selected_rows:
        return (
            np.zeros((0, len(feature_names or FEATURE_NAMES)), dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.float64),
        )
    x = feature_matrix(selected_rows, feature_names)
    y = np.asarray(targets, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    mean_weight = float(w.mean()) if w.size else 1.0
    if mean_weight > 0.0:
        w = w / mean_weight
    return x, y, w


def fit_router(
    x: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray,
    feature_names: list[str] | None = None,
    l2: float = 1.0,
    learning_rate: float = 0.2,
    max_iter: int = 2000,
    tol: float = 1e-7,
) -> RouterFitResult:
    names = feature_names or FEATURE_NAMES
    if x.shape[0] == 0:
        standardizer = RouterStandardizer(
            mean=np.zeros(len(names), dtype=np.float64),
            std=np.ones(len(names), dtype=np.float64),
        )
        model = RouterModel(names, standardizer, np.zeros(len(names) + 1, dtype=np.float64), constant_probability=0.0)
        return RouterFitResult(model=model, iterations=0, weighted_positive_rate=0.0, train_examples=0, positive_targets=0)

    weights = sample_weight.astype(np.float64)
    if not np.isfinite(weights).all() or weights.sum() <= 0.0:
        weights = np.ones_like(y, dtype=np.float64)
    weighted_positive_rate = float(np.average(y, weights=weights))
    weighted_positive_rate = min(max(weighted_positive_rate, 1e-6), 1.0 - 1e-6)

    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    standardizer = RouterStandardizer(mean=mean, std=std)

    if len(set(float(v) for v in y)) < 2:
        model = RouterModel(
            names,
            standardizer,
            np.zeros(len(names) + 1, dtype=np.float64),
            constant_probability=weighted_positive_rate,
        )
        return RouterFitResult(
            model=model,
            iterations=0,
            weighted_positive_rate=weighted_positive_rate,
            train_examples=int(x.shape[0]),
            positive_targets=int(y.sum()),
        )

    design = add_intercept(standardizer.transform(x))
    coef = np.zeros(design.shape[1], dtype=np.float64)
    coef[0] = math.log(weighted_positive_rate / (1.0 - weighted_positive_rate))
    weight_sum = max(float(weights.sum()), 1e-9)
    iterations = 0
    for iteration in range(max_iter):
        prob = sigmoid(design @ coef)
        gradient = (design.T @ ((prob - y) * weights)) / weight_sum
        gradient[1:] += (l2 / weight_sum) * coef[1:]
        update = learning_rate * gradient
        coef -= update
        iterations = iteration + 1
        if float(np.max(np.abs(update))) < tol:
            break
    model = RouterModel(names, standardizer, coef)
    return RouterFitResult(
        model=model,
        iterations=iterations,
        weighted_positive_rate=weighted_positive_rate,
        train_examples=int(x.shape[0]),
        positive_targets=int(y.sum()),
    )


def apply_router_to_rows(
    rows: list[dict[str, str]],
    model: RouterModel,
    threshold: float,
    profile_name: str = "v6_router",
) -> list[dict[str, str]]:
    if rows:
        probabilities = model.predict_proba(feature_matrix(rows, model.feature_names))
    else:
        probabilities = np.zeros(0, dtype=np.float64)
    output_rows: list[dict[str, str]] = []
    for row, probability in zip(rows, probabilities):
        output = dict(row)
        original_content = row.get("content") or ""
        accepted = is_accepted(row)
        should_reject = bool(accepted and probability >= threshold)
        output["pre_router_content"] = original_content
        output["post_asr_router_enabled"] = "True"
        output["post_asr_router_profile"] = profile_name
        output["post_asr_router_probability"] = f"{float(probability):.8f}"
        output["post_asr_router_threshold"] = f"{threshold:.8f}"
        output["post_asr_router_decision"] = "reject" if should_reject else ("keep" if accepted else "not_applicable")
        output["post_asr_router_reason"] = (
            f"probability>={threshold:.6g}" if should_reject else ("below_threshold" if accepted else "not_accepted")
        )
        if should_reject:
            output["content"] = ""
            output["rejected"] = "True"
            reason = output.get("reason") or ""
            suffix = "post_asr_router"
            output["reason"] = suffix if not reason else f"{reason}|{suffix}"
            if row.get("label"):
                edits, chars = cer_counts(row.get("label"), "")
                output["cer"] = f"{(edits / max(chars, 1)):.6f}"
        output_rows.append(output)
    return output_rows
