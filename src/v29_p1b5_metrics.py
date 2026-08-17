"""Pure CPU metrics for the V29-P1b5 enrollment diagnostic.

The functions in this module operate only on caller-supplied arrays and rows.
They do not read Dataset A (or any other dataset), write artifacts, or create a
CUDA context.  This makes them suitable for unit tests and for a later
receipt-producing runner whose data boundary is enforced separately.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


PROTOTYPE_AGGREGATIONS = frozenset({"centroid", "max", "top2_mean"})
WINDOW_EVIDENCE_RULES = frozenset(
    {"max", "top2_mean", "adjacent_min", "length_corrected_max"}
)


def clopper_pearson_upper(
    errors: int,
    total: int,
    confidence: float = 0.95,
) -> float:
    """Return the exact one-sided Clopper-Pearson upper bound.

    ``errors`` is the observed count of binomial failures (for example false
    accepts), and ``total`` is the number of trials.  An empty sample returns
    1.0 because it provides no evidence for an upper bound.  The endpoint for
    zero errors is evaluated analytically to avoid numerical loss.
    """

    if isinstance(errors, bool) or isinstance(total, bool):
        raise TypeError("errors and total must be integers, not booleans")
    if not isinstance(errors, (int, np.integer)) or not isinstance(total, (int, np.integer)):
        raise TypeError("errors and total must be integers")
    errors = int(errors)
    total = int(total)
    if total < 0 or errors < 0 or errors > total:
        raise ValueError("require 0 <= errors <= total")
    if not 0.0 < float(confidence) < 1.0:
        raise ValueError("confidence must lie strictly between zero and one")
    if total == 0 or errors == total:
        return 1.0
    alpha = 1.0 - float(confidence)
    if errors == 0:
        return float(1.0 - alpha ** (1.0 / total))

    # SciPy is already part of the project's statistical evaluation runtime.
    # Importing lazily keeps simple embedding/evidence use independent of it.
    from scipy.stats import beta

    return float(beta.ppf(float(confidence), errors + 1, total - errors))


def _unit_rows(values: Sequence[Sequence[float]] | np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty two-dimensional array")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains a non-finite value")
    norms = np.linalg.norm(array, axis=1)
    if np.any(norms <= 1e-12):
        raise ValueError(f"{name} contains a zero-norm vector")
    return array / norms[:, None]


def score_windows_against_prototypes(
    window_embeddings: Sequence[Sequence[float]] | np.ndarray,
    prototype_embeddings: Sequence[Sequence[float]] | np.ndarray,
    aggregation: str,
) -> np.ndarray:
    """Score each window against enrollment prototypes using cosine similarity.

    ``centroid`` averages unit prototype vectors, re-normalizes the centroid,
    then scores each window against that vector.  ``max`` and ``top2_mean``
    retain individual prototypes and aggregate their per-window cosine scores.
    With one prototype, ``top2_mean`` is identical to that prototype's score.
    The returned array follows the original window order.
    """

    if aggregation not in PROTOTYPE_AGGREGATIONS:
        raise ValueError(
            f"unknown prototype aggregation {aggregation!r}; "
            f"expected one of {sorted(PROTOTYPE_AGGREGATIONS)}"
        )
    windows = _unit_rows(window_embeddings, "window_embeddings")
    prototypes = _unit_rows(prototype_embeddings, "prototype_embeddings")
    if windows.shape[1] != prototypes.shape[1]:
        raise ValueError("window and prototype embedding dimensions differ")

    if aggregation == "centroid":
        centroid = prototypes.mean(axis=0)
        norm = float(np.linalg.norm(centroid))
        if norm <= 1e-12:
            raise ValueError("prototype centroid has zero norm")
        return np.asarray(windows @ (centroid / norm), dtype=np.float64)

    similarities = windows @ prototypes.T
    if aggregation == "max":
        return np.asarray(np.max(similarities, axis=1), dtype=np.float64)
    top_count = min(2, similarities.shape[1])
    top = np.partition(similarities, similarities.shape[1] - top_count, axis=1)[:, -top_count:]
    return np.asarray(np.mean(top, axis=1), dtype=np.float64)


def window_evidence(
    window_scores: Sequence[float] | np.ndarray,
    rule: str,
    length_coefficient: float = 0.05,
) -> float:
    """Aggregate ordered window scores into one case-level evidence value.

    ``adjacent_min`` is the maximum, over consecutive window pairs, of the
    pair's lower score.  A single-window case falls back to that score.
    ``length_corrected_max`` subtracts ``length_coefficient * log(n_windows)``
    from the maximum to compensate for multiple comparisons.
    """

    if rule not in WINDOW_EVIDENCE_RULES:
        raise ValueError(
            f"unknown window evidence rule {rule!r}; "
            f"expected one of {sorted(WINDOW_EVIDENCE_RULES)}"
        )
    scores = np.asarray(window_scores, dtype=np.float64)
    if scores.ndim != 1 or scores.size == 0:
        raise ValueError("window_scores must be a non-empty one-dimensional array")
    if not np.isfinite(scores).all():
        raise ValueError("window_scores contains a non-finite value")
    if not math.isfinite(float(length_coefficient)) or float(length_coefficient) < 0.0:
        raise ValueError("length_coefficient must be finite and non-negative")

    if rule == "max":
        return float(np.max(scores))
    if rule == "top2_mean":
        count = min(2, scores.size)
        return float(np.mean(np.partition(scores, scores.size - count)[-count:]))
    if rule == "adjacent_min":
        if scores.size == 1:
            return float(scores[0])
        return float(np.max(np.minimum(scores[:-1], scores[1:])))
    return float(np.max(scores) - float(length_coefficient) * math.log(scores.size))


def _evidence_array(values: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional array")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains a non-finite value")
    return array


def select_joint_cp_threshold(
    target_absent_evidence: Sequence[float] | np.ndarray,
    wrong_enrollment_evidence: Sequence[float] | np.ndarray,
    cp_limit: float = 0.01,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Select the lowest threshold satisfying both independent CP gates.

    A row is counted as an error when ``evidence >= threshold``.  Candidate
    thresholds come from the union of both evidence groups, plus the immediate
    floating-point successor of the largest value so that rejecting every row
    is representable.  If even zero observed errors cannot meet ``cp_limit``
    because either group is too small, the function returns ``feasible=False``
    and ``threshold=None`` instead of hiding the data-capacity No-Go.
    """

    absent = _evidence_array(target_absent_evidence, "target_absent_evidence")
    wrong = _evidence_array(wrong_enrollment_evidence, "wrong_enrollment_evidence")
    if not 0.0 < float(cp_limit) < 1.0:
        raise ValueError("cp_limit must lie strictly between zero and one")

    candidates = sorted(set(np.concatenate((absent, wrong)).tolist()))
    candidates.append(float(np.nextafter(candidates[-1], np.inf)))
    minimum_bounds = {
        "target_absent": clopper_pearson_upper(0, int(absent.size), confidence),
        "wrong_enrollment": clopper_pearson_upper(0, int(wrong.size), confidence),
    }
    selected: dict[str, Any] | None = None
    for threshold in candidates:
        absent_errors = int(np.count_nonzero(absent >= threshold))
        wrong_errors = int(np.count_nonzero(wrong >= threshold))
        absent_cp = clopper_pearson_upper(absent_errors, int(absent.size), confidence)
        wrong_cp = clopper_pearson_upper(wrong_errors, int(wrong.size), confidence)
        if absent_cp <= cp_limit and wrong_cp <= cp_limit:
            selected = {
                "threshold": float(threshold),
                "target_absent_errors": absent_errors,
                "target_absent_cp_upper": absent_cp,
                "wrong_enrollment_errors": wrong_errors,
                "wrong_enrollment_cp_upper": wrong_cp,
            }
            break

    result: dict[str, Any] = {
        "feasible": selected is not None,
        "threshold": None if selected is None else selected["threshold"],
        "confidence": float(confidence),
        "cp_limit": float(cp_limit),
        "candidate_count": len(candidates),
        "target_absent_total": int(absent.size),
        "wrong_enrollment_total": int(wrong.size),
        "zero_error_cp_upper": minimum_bounds,
    }
    if selected is None:
        result["reason"] = "zero_error_cp_upper_exceeds_limit"
        result["target_absent_errors"] = 0
        result["target_absent_cp_upper"] = minimum_bounds["target_absent"]
        result["wrong_enrollment_errors"] = 0
        result["wrong_enrollment_cp_upper"] = minimum_bounds["wrong_enrollment"]
    else:
        result.update(selected)
    return result


def _rate(numerator: int, denominator: int) -> float | None:
    return float(numerator / denominator) if denominator else None


def evaluate_presence_rows(
    rows: Sequence[Mapping[str, Any]],
    threshold: float,
    *,
    clean_conditions: Sequence[str] = ("clean_target_present", "target_only"),
    wrong_enrollment_condition: str = "wrong_enrollment",
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Compute frozen-threshold presence, identity, and condition metrics.

    Each row must contain ``condition``, ``target_present``, ``evidence``, and
    ``identity_correct``.  Wrong-enrollment rows are identified by condition
    and are excluded from the ordinary target-absent FPR denominator.  Identity
    accuracy is measured over all target-present rows, independent of whether
    the presence gate accepted the row, matching the external identity probe.
    Empty metric strata are reported as ``None`` rather than as a fabricated
    zero.
    """

    if not rows:
        raise ValueError("rows must not be empty")
    if not math.isfinite(float(threshold)):
        raise ValueError("threshold must be finite")
    clean_set = {str(value) for value in clean_conditions}
    normalized: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        missing = {"condition", "target_present", "evidence", "identity_correct"} - set(row)
        if missing:
            raise ValueError(f"row {index} is missing required fields: {sorted(missing)}")
        evidence = float(row["evidence"])
        if not math.isfinite(evidence):
            raise ValueError(f"row {index} has non-finite evidence")
        condition = str(row["condition"])
        target_present = bool(row["target_present"])
        normalized.append(
            {
                "condition": condition,
                "target_present": target_present,
                "wrong_enrollment": condition == wrong_enrollment_condition,
                "identity_correct": bool(row["identity_correct"]),
                "accepted": evidence >= float(threshold),
            }
        )

    present = [row for row in normalized if row["target_present"]]
    clean = [row for row in present if row["condition"] in clean_set]
    complex_rows = [row for row in present if row["condition"] not in clean_set]
    wrong = [row for row in normalized if row["wrong_enrollment"]]
    absent = [
        row
        for row in normalized
        if not row["target_present"] and not row["wrong_enrollment"]
    ]
    false_accepts = sum(row["accepted"] for row in absent)
    wrong_errors = sum(row["accepted"] for row in wrong)

    conditions: dict[str, Any] = {}
    for condition in sorted({row["condition"] for row in normalized}):
        subset = [row for row in normalized if row["condition"] == condition]
        subset_present = [row for row in subset if row["target_present"]]
        subset_absent = [row for row in subset if not row["target_present"]]
        accepted = sum(row["accepted"] for row in subset)
        conditions[condition] = {
            "rows": len(subset),
            "target_present_rows": len(subset_present),
            "target_absent_rows": len(subset_absent),
            "accepted": accepted,
            "acceptance_rate": _rate(accepted, len(subset)),
            "recall": _rate(sum(row["accepted"] for row in subset_present), len(subset_present)),
            "false_accept_rate": _rate(
                sum(row["accepted"] for row in subset_absent), len(subset_absent)
            ),
            "identity_accuracy": _rate(
                sum(row["identity_correct"] for row in subset_present), len(subset_present)
            ),
        }

    return {
        "threshold": float(threshold),
        "rows": len(normalized),
        "clean_target_present_rows": len(clean),
        "clean_recall": _rate(sum(row["accepted"] for row in clean), len(clean)),
        "complex_target_present_rows": len(complex_rows),
        "complex_recall": _rate(
            sum(row["accepted"] for row in complex_rows), len(complex_rows)
        ),
        "target_present_rows": len(present),
        "target_present_recall": _rate(
            sum(row["accepted"] for row in present), len(present)
        ),
        "identity_accuracy": _rate(
            sum(row["identity_correct"] for row in present), len(present)
        ),
        "target_absent_rows": len(absent),
        "false_accepts": false_accepts,
        "fpr": _rate(false_accepts, len(absent)),
        "fpr_cp_upper": clopper_pearson_upper(false_accepts, len(absent), confidence),
        "wrong_enrollment_rows": len(wrong),
        "wrong_enrollment_errors": wrong_errors,
        "wrong_enrollment_error_rate": _rate(wrong_errors, len(wrong)),
        "wrong_enrollment_cp_upper": clopper_pearson_upper(
            wrong_errors, len(wrong), confidence
        ),
        "condition_metrics": conditions,
    }


def speaker_cluster_paired_bootstrap(
    rows: Sequence[Mapping[str, Any]],
    *,
    speaker_key: str = "speaker_id",
    candidate_key: str = "A2",
    baseline_keys: Sequence[str] = ("A0", "A1"),
    higher_is_better: bool = True,
    seed: int = 20260816,
    replicates: int = 2000,
) -> dict[str, Any]:
    """Compare A2 with A0/A1 by paired speaker-cluster bootstrap.

    Rows are paired observations containing a speaker ID and numeric values for
    all profiles.  Each replicate samples speaker clusters with replacement and
    carries every row in a sampled cluster with the same multiplicity.  Deltas
    are always reported as candidate minus baseline.  ``p_not_better`` is the
    bootstrap mass at or below zero when higher is better, and at or above zero
    when lower is better.
    """

    if not rows:
        raise ValueError("rows must not be empty")
    if isinstance(replicates, bool) or not isinstance(replicates, (int, np.integer)):
        raise TypeError("replicates must be an integer")
    replicates = int(replicates)
    if replicates <= 0:
        raise ValueError("replicates must be positive")
    baselines = tuple(str(key) for key in baseline_keys)
    if not baselines or len(set(baselines)) != len(baselines):
        raise ValueError("baseline_keys must contain unique entries")
    if candidate_key in baselines:
        raise ValueError("candidate_key cannot also be a baseline")

    grouped: dict[str, list[dict[str, float]]] = defaultdict(list)
    required = {speaker_key, candidate_key, *baselines}
    for index, row in enumerate(rows):
        missing = required - set(row)
        if missing:
            raise ValueError(f"row {index} is missing required fields: {sorted(missing)}")
        speaker = str(row[speaker_key])
        if not speaker:
            raise ValueError(f"row {index} has an empty speaker cluster")
        values = {candidate_key: float(row[candidate_key])}
        values.update({baseline: float(row[baseline]) for baseline in baselines})
        if not all(math.isfinite(value) for value in values.values()):
            raise ValueError(f"row {index} contains a non-finite profile value")
        grouped[speaker].append(values)

    speakers = sorted(grouped)
    observed = {
        baseline: float(
            np.mean(
                [
                    value[candidate_key] - value[baseline]
                    for speaker in speakers
                    for value in grouped[speaker]
                ],
                dtype=np.float64,
            )
        )
        for baseline in baselines
    }
    samples = {baseline: np.empty(replicates, dtype=np.float64) for baseline in baselines}
    rng = np.random.default_rng(int(seed))
    for replicate in range(replicates):
        selected = rng.integers(0, len(speakers), size=len(speakers))
        counts = np.bincount(selected, minlength=len(speakers))
        for baseline in baselines:
            numerator = 0.0
            denominator = 0
            for speaker_index, multiplicity in enumerate(counts):
                if multiplicity == 0:
                    continue
                cluster = grouped[speakers[speaker_index]]
                cluster_sum = sum(
                    value[candidate_key] - value[baseline] for value in cluster
                )
                numerator += int(multiplicity) * cluster_sum
                denominator += int(multiplicity) * len(cluster)
            samples[baseline][replicate] = numerator / denominator

    comparisons: dict[str, Any] = {}
    for baseline in baselines:
        values = samples[baseline]
        p_not_better = (
            float(np.mean(values <= 0.0))
            if higher_is_better
            else float(np.mean(values >= 0.0))
        )
        comparisons[baseline] = {
            "delta_candidate_minus_baseline": observed[baseline],
            "ci95": [
                float(np.quantile(values, 0.025)),
                float(np.quantile(values, 0.975)),
            ],
            "median": float(np.median(values)),
            "p_not_better": p_not_better,
        }

    return {
        "candidate": str(candidate_key),
        "baselines": list(baselines),
        "higher_is_better": bool(higher_is_better),
        "seed": int(seed),
        "replicates": replicates,
        "speaker_clusters": len(speakers),
        "rows": len(rows),
        "comparisons": comparisons,
    }


def cluster_bootstrap_rate_upper(
    rows: Sequence[Mapping[str, Any]],
    *,
    cluster_key: str,
    error_key: str = "error",
    seed: int = 20260816,
    replicates: int = 2000,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Bootstrap a row-rate upper bound while resampling whole clusters.

    This is a dependence sensitivity analysis, not a replacement for a truly
    untouched collection.  Every occurrence of a sampled cluster carries all
    of its rows, preserving within-cluster correlation.
    """

    if not rows:
        raise ValueError("rows must not be empty")
    if isinstance(replicates, bool) or not isinstance(replicates, (int, np.integer)):
        raise TypeError("replicates must be an integer")
    replicates = int(replicates)
    if replicates <= 0:
        raise ValueError("replicates must be positive")
    if not 0.0 < float(confidence) < 1.0:
        raise ValueError("confidence must lie strictly between zero and one")
    grouped: dict[str, list[float]] = defaultdict(list)
    for index, row in enumerate(rows):
        missing = {cluster_key, error_key} - set(row)
        if missing:
            raise ValueError(f"row {index} is missing required fields: {sorted(missing)}")
        cluster = str(row[cluster_key])
        if not cluster:
            raise ValueError(f"row {index} has an empty cluster")
        value = float(row[error_key])
        if value not in (0.0, 1.0):
            raise ValueError(f"row {index} error must be binary")
        grouped[cluster].append(value)
    clusters = sorted(grouped)
    rng = np.random.default_rng(int(seed))
    samples = np.empty(replicates, dtype=np.float64)
    for replicate in range(replicates):
        selected = rng.integers(0, len(clusters), size=len(clusters))
        numerator = 0.0
        denominator = 0
        for cluster_index in selected:
            values = grouped[clusters[int(cluster_index)]]
            numerator += sum(values)
            denominator += len(values)
        samples[replicate] = numerator / denominator
    observed = float(np.mean([value for values in grouped.values() for value in values]))
    return {
        "cluster_key": str(cluster_key),
        "clusters": len(clusters),
        "rows": sum(len(values) for values in grouped.values()),
        "observed_rate": observed,
        "seed": int(seed),
        "replicates": replicates,
        "confidence": float(confidence),
        "upper": float(np.quantile(samples, float(confidence))),
        "median": float(np.median(samples)),
    }
